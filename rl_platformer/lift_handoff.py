"""Generate validated, staggered dismount demonstrations from policy rollouts."""

from pathlib import Path

import torch

from .cuda_simulator import CudaSimulator, WorldField
from .physics import Action
from .train import Trainer
from .training_env import TrainingEnv


def lift_logits(simulator: CudaSimulator, approach, dismount) -> torch.Tensor:
    on_lift = simulator.world_field(WorldField.LIFT_REACHED).bool() & ~simulator.world_field(WorldField.TEAM_DISMOUNTED).bool()
    observations = simulator.observations
    return torch.where(on_lift[:, None, None], dismount(observations), approach(observations))


@torch.no_grad()
def _top_snapshots(trainer: Trainer, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    sim = CudaSimulator(count, max_steps=6000, device=trainer.device, **trainer.env_options)
    rng = torch.Generator(device=trainer.device).manual_seed(seed)

    def select_actions(batch):
        probabilities = trainer.actor(batch.observations).flatten(0, 1).softmax(-1)
        return torch.multinomial(probabilities, 1, generator=rng).reshape(count, -1)

    worlds, observations = sim.first_snapshots(
        select_actions, lambda batch: batch.world_field(WorldField.LIFT_REACHED).bool(),
    )
    if not len(worlds):
        raise ValueError("The source policy never reached the lift top")
    # Preserve the physical state and progress flags while giving each start a fresh horizon.
    worlds[:, sim.world_offset + WorldField.TICKS] = 0
    return worlds, observations


@torch.no_grad()
def _staggered_labels(
    trainer: Trainer, worlds: torch.Tensor, initial: torch.Tensor,
    *, gaps: tuple[int, ...] = (1, 2, 3),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    stage = TrainingEnv(**trainer.env_options).stage
    count, agents = initial.shape[:2]
    batch = count * len(gaps)
    sim = CudaSimulator(batch, max_steps=180, device=trainer.device, **trainer.env_options)
    sim.worlds.copy_(worlds.repeat(len(gaps), 1))
    sim.observations.copy_(initial.repeat(len(gaps), 1, 1))
    result = sim.allocate_results()
    width = stage.world.config.agent_width
    step = stage.world.config.move_speed * stage.world.config.dt
    # Slots are assigned from the back to the front of each actual formation.
    ranks = sim.agent_states[:count, :, 0].argsort(dim=-1, stable=True).argsort(dim=-1)
    from_front = agents - 1 - ranks
    delays = torch.cat([from_front * gap for gap in gaps])
    targets = (stage.lift.platform.right - 7 * step - from_front * width).repeat(len(gaps), 1)
    started = torch.full((batch, 1), -1, dtype=torch.int64, device=trainer.device)
    finished = torch.zeros(batch, dtype=torch.bool, device=trainer.device)
    observations, actions, active, phases = [], [], [], []
    for tick in range(180):
        advancing = sim.agent_states[..., 0] < targets - 1e-7
        ready = ~advancing.any(-1, keepdim=True)
        started = torch.where(ready & (started < 0), tick, started)
        elapsed = tick - started
        jump = (started >= 0) & (elapsed == delays)
        right = ((started < 0) & advancing) | ((started >= 0) & (elapsed > delays))
        moves = torch.where(right, int(Action.RIGHT), int(Action.IDLE))
        moves = torch.where(jump, int(Action.RIGHT_JUMP), moves)
        moves = torch.where(finished[:, None], int(Action.IDLE), moves)
        phase = torch.where(started < 0, 2, torch.where(elapsed <= delays.amax(-1, keepdim=True), 3, 4))
        observations.append(sim.observations.clone())
        actions.append(moves)
        active.append(~finished)
        phases.append(phase)
        sim.step(moves.contiguous(), result, auto_reset=False)
        finished |= sim.world_field(WorldField.TEAM_DISMOUNTED).bool()
        if (tick + 1) % 16 == 0 and finished.all().item():
            break
    sim.check()
    valid = finished & (sim.world_field(WorldField.RESPAWNS) == 0)
    if not valid.any().item():
        raise ValueError("No staggered demonstration landed all four agents")
    used = torch.stack(active) & valid
    route_ticks = used.sum(dim=0)[valid].cpu().tolist()
    report = {
        "training_top_states": count,
        "verified_routes_by_jump_gap": dict(zip(gaps, valid.reshape(len(gaps), count).sum(dim=1).tolist(), strict=True)),
        "handoff_demo_ticks": route_ticks,
    }
    return (torch.stack(observations)[used].flatten(0, 1),
            torch.stack(actions)[used].flatten(),
            torch.stack(phases)[used].flatten().repeat_interleave(agents),
            worlds[valid.reshape(len(gaps), count).any(dim=0)], report)


def handoff_demonstrations(trainer: Trainer, seed: int, approach_run: Path) -> tuple:
    """Join the verified new handoffs with the earlier boarding and ascent examples."""
    trajectories = torch.load(approach_run / "demonstrations.pt", map_location=trainer.device, weights_only=True)
    approach = torch.load(approach_run / "approach.pt", map_location=trainer.device, weights_only=True)
    keep = approach["phases"] < 2
    worlds, initial = _top_snapshots(trainer, 160, seed + 30_000)
    features, actions, phases, training, report = _staggered_labels(trainer, worlds, initial)
    evaluation, _ = _top_snapshots(trainer, 100, seed + 31_000)
    report.update({"held_out_top_states": len(evaluation), "prior_approach": str(approach_run),
                   "training_state_seed": seed + 30_000, "held_out_state_seed": seed + 31_000})
    return (torch.cat((trajectories["observations"][keep], features)),
            torch.cat((trajectories["actions"][keep], actions)),
            torch.cat((approach["phases"][keep], phases)),
            training, evaluation, report)
