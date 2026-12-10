"""Build validated lift approach and boarding demonstrations on the current map."""

from copy import deepcopy

import numpy as np
import torch

from .cuda_simulator import CudaSimulator, WorldField, encode_world
from .physics import Action, CONTACT_EPSILON
from .test_room import FLOOR_Y
from .train import Trainer, _array
from .training_env import TrainingEnv


@torch.no_grad()
def waiting_stats(trainer: Trainer, episodes: int = 100, *, seed_offset: int = 0) -> dict:
    """Count idle inputs from riders at spawn-evaluation starts before the lift first reaches the top."""
    horizon = 1600
    simulator = CudaSimulator(episodes, max_steps=horizon, device=trainer.device, **trainer.env_options)
    seed = trainer.args.seed + 10_000 + seed_offset
    rng = torch.Generator(device=trainer.device).manual_seed(seed)
    result = simulator.allocate_results()
    counts = torch.zeros(4, dtype=torch.int64, device=trainer.device)
    for _ in range(horizon):
        # The fifth observation field records whether this agent is supported by the lift.
        riders = simulator.observations[..., 4].bool()
        before_top = simulator.world_field(WorldField.LIFT_REACHED)[:, None] == 0
        full = riders.all(dim=-1, keepdim=True)
        waiting = riders & ~full & before_top
        ascending = riders & full & before_top
        logits = trainer.actor(simulator.observations).reshape(-1, len(Action))
        moves = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).reshape(episodes, -1)
        idle = moves == Action.IDLE
        counts += torch.stack((waiting.sum(), (waiting & idle).sum(), ascending.sum(), (ascending & idle).sum()))
        simulator.step(moves, result, auto_reset=False)
    simulator.check()
    waiting, waiting_idle, ascending, ascending_idle = counts.tolist()
    return {"episodes": episodes, "seed": seed, "max_ticks": horizon,
            "waiting_inputs": waiting, "waiting_idle_inputs": waiting_idle,
            "ascending_inputs": ascending, "ascending_idle_inputs": ascending_idle}


@torch.no_grad()
def _policy_approaches(trainer: Trainer, seed: int) -> list[TrainingEnv]:
    """Reconstruct states near the lift from the original policy's spawn rollouts."""
    sim = trainer.simulator
    reference = TrainingEnv(**trainer.env_options)
    lift = reference.stage.lift
    d1_right = reference.stage.gaps.d1.right
    width = reference.stage.world.config.agent_width
    rng = torch.Generator(device=trainer.device).manual_seed(seed)
    result = sim.allocate_results()
    start_ticks = torch.full((sim.batch,), -1, dtype=torch.int64, device=trainer.device)
    history = []
    sim.reset()
    for tick in range(900):
        positions = sim.agent_states[..., 0]
        far_side = (positions >= d1_right).all(dim=-1)
        near_lift = positions.amax(dim=-1) + width >= lift.platform.x - 60
        at_base = sim.world_field(WorldField.LIFT_Y) >= lift.start_y - CONTACT_EPSILON
        start_ticks = torch.where((start_ticks < 0) & far_side & near_lift & at_base, tick, start_ticks)
        if tick % 32 == 0 and (start_ticks >= 0).all().item():
            break
        logits = trainer.actor(sim.observations).reshape(-1, len(Action))
        moves = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).reshape(sim.batch, -1)
        history.append(moves)
        sim.step(moves, result, auto_reset=False)
    sim.check()
    rows = torch.stack(history, dim=1).cpu().tolist()
    worlds = []
    for episode, tick in zip(rows, start_ticks.tolist(), strict=True):
        if tick < 0:
            continue
        env = TrainingEnv(max_steps=tick + 900, **trainer.env_options)
        env.reset()
        for moves in episode[:tick]:
            env.step(dict(enumerate(moves)))
        if (env.agents and not env.stage.lift_reached and not env.stage.lift.activated
                and all(agent.bounds.x >= d1_right - CONTACT_EPSILON for agent in env.stage.world.agents)):
            worlds.append(env)
    return worlds


def _varied_approach(env_options: dict, rng: np.random.Generator, boarded: int) -> TrainingEnv:
    env = TrainingEnv(max_steps=900, **env_options)
    env.reset()
    stage = env.stage
    platform = stage.lift.platform
    size = len(env.possible_agents)
    width = stage.world.config.agent_width
    height = stage.world.config.agent_height
    walking = size - boarded
    # Distribute spare space along the bank while keeping the hitboxes separate.
    spare = platform.x - stage.gaps.d1.right - walking * width - 4
    offsets = np.sort(rng.uniform(0, spare, walking))
    floor = [(stage.gaps.d1.right + index * width + float(offset), FLOOR_Y - height)
             for index, offset in enumerate(offsets)]
    # Already-boarded characters wait at varied positions on the right of the deck.
    seats = [(platform.right - (boarded - index) * (width + 5) - float(rng.uniform(0, 4)),
              platform.y - height) for index in range(boarded)]
    order = rng.permutation(size).tolist()
    stage.world.update_scene(dict(zip(order, (*floor, *seats), strict=True)))
    env.best_d1 = size
    if stage.coins:
        for index, agent in enumerate(stage.world.agents):
            if agent.bounds.right >= stage.coins[0].x:
                slot = index * len(stage.coins) if stage.personal_coins else 0
                stage.collected_coin_mask |= 1 << slot
    stage._advance_camera()
    return env


def _board_and_wait(env: TrainingEnv) -> tuple[list[np.ndarray], list[list[Action]], list[int]]:
    platform = env.stage.lift.platform
    agents = env.stage.world.agents
    order = sorted(range(len(agents)), key=lambda index: agents[index].bounds.x)
    width = agents[0].bounds.width
    # Leave room behind each rider so the next agent can land directly on the deck.
    targets = {
        index: platform.x + 14 + rank * (width + 14)
        for rank, index in enumerate(order)
    }
    observations, actions, phases = [], [], []
    observation = env._observations()
    while env.agents and not env.stage.lift_reached and len(actions) < 400:
        platform = env.stage.lift.platform
        riders = env.stage.lift.riders
        full = len(riders) == len(agents)
        moves = []
        for index, agent in enumerate(env.stage.world.agents):
            near_edge = platform.x - 18 <= agent.bounds.right and agent.bounds.x <= platform.x + CONTACT_EPSILON
            needs_jump = index not in riders and near_edge and agent.grounded and agent.bounds.bottom > platform.y
            if full:
                move = Action.IDLE
            elif needs_jump:
                move = Action.RIGHT_JUMP
            elif agent.bounds.x < targets[index]:
                move = Action.RIGHT
            else:
                move = Action.IDLE
            moves.append(move)
        observations.append(_array(observation))
        actions.append(moves)
        phases.append(int(full))
        observation, *_ = env.step(dict(enumerate(moves)))
    if not env.stage.lift_reached or env.respawns:
        return [], [], []
    return observations, actions, phases


def approach_demonstrations(trainer: Trainer, seed: int, edge_steps: tuple[int, ...], dismount):
    """Return expert labels with phase IDs and disjoint approach evaluation states."""
    natural = _policy_approaches(trainer, seed + 20_000)
    evaluation = _policy_approaches(trainer, seed + 21_000)
    if not natural or not evaluation:
        raise ValueError("Both source-policy approach splits need replayable states")
    eval_worlds = torch.tensor([encode_world(env, reset_clock=True) for env in evaluation], dtype=torch.float64)
    rng = np.random.default_rng(seed)
    constructed = [_varied_approach(trainer.env_options, rng, boarded) for _ in range(16) for boarded in range(4)]
    observations, labels, phases, lengths, train_worlds = [], [], [], [], []
    successes = {"policy": 0, "constructed": 0}
    for origin, worlds in (("policy", natural), ("constructed", constructed)):
        for start in worlds:
            env = deepcopy(start)
            state, actions, leg = _board_and_wait(env)
            if not actions:
                continue
            last_observation = env._observations()
            # Verify the landing after a few possible takeoff positions.
            variants = [dismount(deepcopy(env), last_observation, overlap) for overlap in edge_steps]
            valid = [(finish, moves) for finish, moves in variants if moves]
            if not valid:
                continue
            successes[origin] += 1
            train_worlds.append(encode_world(start, reset_clock=True))
            # Keep one copy of the approach and ascent labels for each layout.
            for index, (finish, moves) in enumerate(valid):
                if index == 0:
                    observations.extend(state)
                    labels.extend(actions)
                    phases.extend(leg)
                    lengths.append(len(actions) + len(moves))
                else:
                    lengths.append(len(moves))
                observations.extend(finish)
                labels.extend(moves)
                phases.extend([2] * len(moves))
    if not all(successes.values()):
        raise ValueError(f"Expected successful expert demos from both approach sources, got {successes}")
    training = torch.tensor(train_worlds, dtype=torch.float64)
    metadata = {"policy_layouts": len(natural), "constructed_layouts": len(constructed),
                "expert_successes": successes, "approach_eval_layouts": len(evaluation),
                "phase_ticks": np.bincount(phases, minlength=3).tolist()}
    return (np.concatenate(observations), np.asarray(labels, dtype=np.int64).ravel(),
            np.repeat(phases, len(natural[0].possible_agents)),
            lengths, training, eval_worlds, metadata)
