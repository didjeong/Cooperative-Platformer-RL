"""Record D2 starts from the lift policies and verify tower demonstrations in CUDA."""

from dataclasses import dataclass

import torch

from .cuda_simulator import CudaSimulator, WorldField
from .lift_handoff import lift_logits
from .physics import Action
from .test_room import FLOOR_Y
from .training_env import TrainingEnv


@torch.no_grad()
def d2_snapshots(policy, dismount, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    simulator = CudaSimulator(count, max_steps=6000, device=policy.device, **policy.env_options)
    rng = torch.Generator(device=policy.device).manual_seed(seed)

    def select_actions(batch):
        probabilities = lift_logits(batch, policy.actor, dismount).flatten(0, 1).softmax(-1)
        return torch.multinomial(probabilities, 1, generator=rng).reshape(count, -1)

    worlds, observations = simulator.first_snapshots(
        select_actions, lambda batch: batch.world_field(WorldField.TEAM_AT_D2).bool(), stop_on_termination=True,
    )
    if not len(worlds):
        raise ValueError("The prefix policies never gathered at D2")
    # Score the local stage from its own start while restoring the real physics state.
    for field in (WorldField.TICKS, WorldField.RESPAWNS, WorldField.MAX_D2_TOWER_LAYERS, WorldField.TOWER_BEFORE_RESPAWN):
        worlds[:, simulator.world_offset + field] = 0
    return worlds, observations


@dataclass(frozen=True)
class TowerDemonstrations:
    observations: torch.Tensor
    actions: torch.Tensor
    phases: torch.Tensor
    stats: dict


@torch.no_grad()
def tower_snapshots(policy, starts, actor, temperature: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    initial_worlds, initial_observations = starts
    count = len(initial_worlds)
    simulator = CudaSimulator(count, max_steps=1200, device=policy.device, **policy.env_options)
    simulator.worlds.copy_(initial_worlds)
    simulator.observations.copy_(initial_observations)
    rng = torch.Generator(device=policy.device).manual_seed(seed)

    def select_actions(batch):
        logits = actor(batch.observations).flatten(0, 1)
        moves = (torch.multinomial((logits / temperature).softmax(-1), 1, generator=rng)
                 if temperature else logits.argmax(-1))
        return moves.reshape(count, -1)

    def ready(batch):
        four_high = batch.world_field(WorldField.MAX_D2_TOWER_LAYERS) == 4
        return four_high & ~batch.world_field(WorldField.D2_LANDED).bool()

    worlds, observations = simulator.first_snapshots(select_actions, ready)
    if not len(worlds):
        raise ValueError("The tower policy did not produce any four-layer starts in this split")
    worlds[:, simulator.world_offset + WorldField.TICKS] = 0
    worlds[:, simulator.world_offset + WorldField.RESPAWNS] = 0
    return worlds, observations


def _direction(position: torch.Tensor, target: torch.Tensor, epsilon: float) -> torch.Tensor:
    return torch.where(position < target - epsilon, int(Action.RIGHT),
                       torch.where(position > target + epsilon, int(Action.LEFT), int(Action.IDLE)))


@torch.no_grad()
def tower_demonstrations(policy, worlds: torch.Tensor, initial: torch.Tensor) -> TowerDemonstrations:
    stage = TrainingEnv(**policy.env_options).stage
    width = stage.world.config.agent_width
    height = stage.world.config.agent_height
    step = stage.world.config.move_speed * stage.world.config.dt
    count, agents = initial.shape[:2]
    horizon = 900
    simulator = CudaSimulator(count, max_steps=horizon, device=policy.device, **policy.env_options)
    simulator.worlds.copy_(worlds)
    simulator.observations.copy_(initial)
    result = simulator.allocate_results()
    order = simulator.agent_states[..., 0].argsort(dim=-1, stable=True)
    order_fields = order[..., None].expand_as(simulator.agent_states)

    # Match the four ground positions and 21 px overhangs of the verified clear route.
    slots = worlds.new_tensor((-37, -19, 0, 19)) * step + stage.approach.x + 169.3333333333333
    overhang = 9 * step
    target_edge = stage.gaps.d2.x - 7.0
    phase = torch.zeros(count, dtype=torch.int64, device=policy.device)
    phase_start = torch.zeros_like(phase)
    completed = torch.zeros(count, dtype=torch.bool, device=policy.device)
    launched = torch.zeros_like(completed)
    launch_positions = worlds.new_zeros((count, 2))
    observations, labels, phases, live = [], [], [], []
    # (mover, target anchor, offset, support needed to finish this leg).
    jumps = {
        1: (3, 2, overhang, 2), 2: (1, 3, -width, 2), 3: (1, 3, overhang, 3),
        5: (0, 3, -width, 2), 6: (0, 1, -width, 3), 7: (0, 1, overhang, 1),
    }
    for tick in range(horizon):
        actors = simulator.agent_states.gather(1, order_fields)
        x, y, _, _, grounded, parents = actors.unbind(-1)
        phase_age = tick - phase_start
        flat = (grounded.bool() & ((y + height - FLOOR_Y).abs() <= 1e-7)).all(-1)
        aligned = ((x - slots).abs() <= step * .54).all(-1) & flat
        move = torch.zeros_like(order)
        advance = ((phase == 0) & aligned) | ((phase == 4) & (x[:, 0] >= x[:, 2] - width - step * .54))
        advance |= ((phase == 8) & (x[:, 2] >= target_edge)) | (
            (phase == 9) & simulator.world_field(WorldField.BRIDGE).bool()
        )
        for leg, (mover, anchor, offset, support) in jumps.items():
            at_target = (x[:, mover] - x[:, anchor] - offset).abs() <= step * .54
            advance |= ((phase == leg) & (phase_age > 0) & at_target
                        & grounded[:, mover].bool() & (parents[:, mover] == order[:, support]))
        phase += advance
        phase_start = torch.where(advance, tick, phase_start)
        first = phase_start == tick
        launching = (phase == 9) & first
        launch_positions = torch.where(launching[:, None], actors[:, 0, :2], launch_positions)
        launched |= launching

        move = torch.where((phase == 0)[:, None], _direction(x, slots, step * .54), move)
        move[:, 0] = torch.where(phase == 4, int(Action.RIGHT), move[:, 0])
        move[:, 2] = torch.where(phase == 8, int(Action.RIGHT), move[:, 2])
        for leg, (mover, anchor, offset, _) in jumps.items():
            toward = _direction(x[:, mover], x[:, anchor] + offset, step * .54)
            initial_jump = Action.LEFT_JUMP if leg == 1 else Action.RIGHT_JUMP
            move[:, mover] = torch.where(phase == leg, torch.where(first, int(initial_jump), toward), move[:, mover])
        move[:, 0] = torch.where(phase == 9, torch.where(first, int(Action.RIGHT_JUMP), int(Action.RIGHT)), move[:, 0])
        move = torch.where((phase == 10)[:, None], int(Action.RIGHT), move)
        actions = torch.empty_like(move).scatter_(1, order, move).contiguous()

        observations.append(simulator.observations.clone())
        labels.append(actions)
        phases.append(phase.clone())
        live.append(~completed)
        simulator.step(actions, result, auto_reset=False)
        completed |= simulator.world_field(WorldField.COMPLETED).bool()
        if (tick + 1) % 32 == 0 and completed.all().item():
            break
    simulator.check()
    valid = completed & (simulator.world_field(WorldField.RESPAWNS) == 0)
    used = torch.stack(live) & valid
    stats = {
        "starts": count, "valid": int(valid.sum()), "phase_at_end": phase.bincount(minlength=11).tolist(),
        "tower": int((simulator.world_field(WorldField.MAX_D2_TOWER_LAYERS) == 4).sum()),
        "landed": int(simulator.world_field(WorldField.D2_LANDED).sum()),
        "switches": int(simulator.world_field(WorldField.BRIDGE).sum()),
    }
    if launched.any().item():
        positions = launch_positions[launched]
        stats["launch_left_x_range"] = [float(positions[:, 0].min()), float(positions[:, 0].max())]
        stats["launch_top_y_range"] = [float(positions[:, 1].min()), float(positions[:, 1].max())]
    return TowerDemonstrations(
        torch.stack(observations)[used].flatten(0, 1), torch.stack(labels)[used].flatten(),
        torch.stack(phases)[used].repeat_interleave(agents), stats,
    )


@torch.no_grad()
def launch_demonstrations(policy, worlds, initial) -> TowerDemonstrations:
    stage = TrainingEnv(**policy.env_options).stage
    step = stage.world.config.move_speed * stage.world.config.dt
    count, agents = initial.shape[:2]
    simulator = CudaSimulator(count, max_steps=600, device=policy.device, **policy.env_options)
    simulator.worlds.copy_(worlds)
    simulator.observations.copy_(initial)
    result = simulator.allocate_results()
    order = simulator.agent_states[..., 1].argsort(dim=-1, descending=True, stable=True)
    phase = torch.zeros(count, dtype=torch.int64, device=policy.device)
    completed = torch.zeros(count, dtype=torch.bool, device=policy.device)
    observations, labels, phases, live = [], [], [], []
    for tick in range(600):
        x = simulator.agent_states[..., 0].gather(1, order)
        target_x = x[:, :-1] + 9 * step
        stem = _direction(x[:, 1:], target_x, step * .54)
        base = _direction(x[:, 0], stage.gaps.d2.x - 7, step * .54)
        advance = (phase == 3) & (base == Action.IDLE)
        for leg in range(3):
            advance |= (phase == leg) & (stem[:, leg] == Action.IDLE)
        advance |= (phase == 4) & simulator.world_field(WorldField.BRIDGE).bool()
        phase = phase + advance

        move = torch.zeros_like(order)
        for leg in range(3):
            move[:, leg + 1] = torch.where(phase == leg, stem[:, leg], move[:, leg + 1])
        move[:, 0] = torch.where(phase == 3, base, move[:, 0])
        move[:, -1] = torch.where(phase == 4, torch.where(advance, int(Action.RIGHT_JUMP), int(Action.RIGHT)), move[:, -1])
        move = torch.where((phase == 5)[:, None], int(Action.RIGHT), move)
        actions = torch.empty_like(order).scatter_(1, order, move).contiguous()

        observations.append(simulator.observations.clone())
        labels.append(actions)
        phases.append(phase)
        live.append(~completed)
        simulator.step(actions, result, auto_reset=False)
        completed |= simulator.world_field(WorldField.COMPLETED).bool()
        if (tick + 1) % 32 == 0 and completed.all().item():
            break
    simulator.check()
    valid = completed & (simulator.world_field(WorldField.RESPAWNS) == 0)
    used = torch.stack(live) & valid
    stats = {"starts": count, "valid": int(valid.sum()),
             "landed": int(simulator.world_field(WorldField.D2_LANDED).sum()),
             "switches": int(simulator.world_field(WorldField.BRIDGE).sum())}
    return TowerDemonstrations(torch.stack(observations)[used].flatten(0, 1), torch.stack(labels)[used].flatten(),
                               torch.stack(phases)[used].repeat_interleave(agents), stats)
