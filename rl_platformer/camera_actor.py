"""A shared policy over the agents and visible gimmicks in the team camera."""

import torch
from torch import nn
from torch.nn import functional as F

from .physics import Action
from .test_room import ROOM_HEIGHT, ROOM_WIDTH


def _camera_layout(observation_size: int, team_size: int = 4) -> tuple[tuple[int, ...], int]:
    teammate_width = 7 * (team_size - 1)
    coin_width = observation_size - 36 - teammate_width
    if coin_width not in (0, 4, 6):
        raise ValueError("Camera attention requires a camera observation layout")
    coins = coin_width // 2
    # The team-camera encoders in TrainingEnv and cuda_world.h emit the same blocks.
    return (5, teammate_width, 3, 10, 3, 1, coins, 2, 10, 1, 1, coins), 26 + 2 * coins


def _camera_features(
    observations: torch.Tensor, blocks: tuple[int, ...], *, shared_teammate_state: bool = False,
) -> tuple[torch.Tensor, ...]:
    (self_state, teammates, ground, landmarks, lift, bridge, coins, camera_edges,
     landmark_visible, lift_visible, bridge_visible, coin_visible) = observations.split(blocks, dim=-1)
    landmark_visible = landmark_visible.bool()
    landmarks = landmarks.masked_fill(~landmark_visible, 0)
    gaps, lift_edges, switch_position, route = landmarks.split((4, 2, 1, 3), dim=-1)
    gaps_visible, lift_edges_visible, switch_visible, route_visible = landmark_visible.split((4, 2, 1, 3), dim=-1)
    lift_visible = lift_visible.bool()
    bridge = bridge.masked_fill(~bridge_visible.bool(), 0)
    coins = coins.masked_fill(~coin_visible.bool(), 0)
    # The D2 bridge can be visible while the switch itself is outside the camera.
    own = torch.cat((self_state, ground, gaps, route, gaps_visible, route_visible,
                     bridge, bridge_visible, coins, camera_edges, coin_visible), dim=-1)
    teammates = teammates.unflatten(-1, (blocks[1] // 7, 7))
    if shared_teammate_state:
        # Undo the observer-relative units in TrainingEnv to get shared camera coordinates.
        x = camera_edges[:, None, :1] + teammates[..., :1] * (256 / ROOM_WIDTH)
        y = self_state[:, None, :1] + teammates[..., 1:2] * (128 / ROOM_HEIGHT)
        teammates = torch.cat((x, y, teammates[..., 2:5]), dim=-1)
    lift = torch.cat((lift_edges, lift_edges_visible, lift), dim=-1).masked_fill(~lift_visible, 0)
    switch = torch.cat((switch_position, bridge), dim=-1).masked_fill(~switch_visible, 0)
    return own, teammates, lift, switch, lift_visible, switch_visible


class CameraAttentionActor(nn.Module):
    """The first camera actor, retained for existing checkpoints."""

    def __init__(self, observation_size: int, width: int) -> None:
        super().__init__()
        self.observation_blocks, own_width = _camera_layout(observation_size)
        token_width = 128
        self.self_encoder = nn.Linear(own_width, token_width)
        self.teammate_encoder = nn.Linear(7, token_width)
        self.lift_encoder = nn.Linear(7, token_width)
        self.switch_encoder = nn.Linear(2, token_width)
        self.embedding_norm = nn.LayerNorm(token_width)
        self.attention = nn.MultiheadAttention(token_width, 4, batch_first=True)
        self.attention_norm = nn.LayerNorm(token_width)
        self.policy = nn.Sequential(nn.Linear(2 * token_width, width), nn.LayerNorm(width), nn.ReLU())
        self.move = nn.Linear(width, 3)
        self.jump = nn.Linear(width, 2)
        for head in (self.move, self.jump):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def _encode_entities(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        own, teammates, lift, switch, lift_visible, switch_visible = _camera_features(
            observations, self.observation_blocks,
        )
        tokens = torch.cat((
            self.self_encoder(own).unsqueeze(1),
            self.teammate_encoder(teammates),
            self.lift_encoder(lift).unsqueeze(1),
            self.switch_encoder(switch).unsqueeze(1),
        ), dim=1)
        # The team camera contains all four characters. Gimmicks can leave the view.
        hidden = torch.cat((lift_visible.new_zeros((len(observations), 4)), ~lift_visible, ~switch_visible), dim=1)
        return self.embedding_norm(tokens), hidden

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        tokens, hidden = self._encode_entities(observations.reshape(-1, observations.shape[-1]))
        attended, _ = self.attention(tokens, tokens, tokens, key_padding_mask=hidden, need_weights=False)
        updated = self.attention_norm(tokens + attended).masked_fill(hidden.unsqueeze(-1), 0)
        pooled = updated.sum(dim=1) / (~hidden).sum(dim=1, keepdim=True)
        features = self.policy(torch.cat((tokens[:, 0], pooled), dim=-1))
        # Jump-major order matches Action: idle/left/right, then their jump variants.
        logits = self.jump(features).unsqueeze(-1) + self.move(features).unsqueeze(-2)
        return logits.reshape(*observations.shape[:-1], len(Action))


class RelationalCameraActor(nn.Module):
    """A feed-forward policy with directed support relations in self-attention."""

    def __init__(self, observation_size: int, width: int, *, personal_coins: bool = False,
                 team_size: int = 4, include_laser: bool = False) -> None:
        super().__init__()
        self.team_size = team_size
        self.laser_features = 2 if include_laser else 0
        observation_size -= self.laser_features
        # Each coin has two map features and, in this mode, one contact per character.
        extra_width = observation_size - (36 + 7 * (team_size - 1) + team_size)
        self.coin_features = extra_width // (2 + team_size) if personal_coins else 0
        self.observation_blocks, own_width = _camera_layout(
            observation_size - team_size * (1 + self.coin_features), team_size,
        )
        own_width += self.coin_features + self.laser_features
        self.heads = 4
        self.head_width = 32
        token_width = self.heads * self.head_width
        self.self_encoder = nn.Linear(own_width, token_width)
        self.teammate_encoder = nn.Linear(own_width + 5 + self.coin_features, token_width)
        self.lift_encoder = nn.Linear(own_width + 7, token_width)
        self.switch_encoder = nn.Linear(own_width + 2, token_width)
        self.embedding_norm = nn.LayerNorm(token_width)
        self.qkv = nn.Linear(token_width, 3 * token_width)
        self.stands_on_bias = nn.Parameter(torch.zeros(self.heads, 1, 1))
        self.supports_bias = nn.Parameter(torch.zeros(self.heads, 1, 1))
        self.attention_output = nn.Linear(token_width, token_width)
        self.attention_norm = nn.LayerNorm(token_width)
        self.policy = nn.Sequential(nn.Linear(2 * token_width, width), nn.LayerNorm(width), nn.ReLU())
        self.action_head = nn.Linear(width, len(Action))
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.zeros_(self.action_head.bias)

    def _encode_entities(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.laser_features:
            observations, laser = observations.split(
                (observations.shape[-1] - self.laser_features, self.laser_features), dim=-1,
            )
        base = observations[:, :-self.team_size]
        if self.coin_features:
            base, contacts = base.split((sum(self.observation_blocks), self.team_size * self.coin_features), dim=-1)
            contacts = contacts.unflatten(-1, (self.team_size, self.coin_features))
        own, teammates, lift, switch, _, _ = _camera_features(
            base, self.observation_blocks, shared_teammate_state=True,
        )
        if self.coin_features:
            own = torch.cat((own, contacts[:, 0]), dim=-1)
            teammates = torch.cat((teammates, contacts[:, 1:]), dim=-1)
        if self.laser_features:
            own = torch.cat((own, laser), dim=-1)
        tokens = torch.cat((
            self.self_encoder(own).unsqueeze(1),
            self.teammate_encoder(torch.cat((own.unsqueeze(1).expand(-1, self.team_size - 1, -1), teammates), dim=-1)),
            self.lift_encoder(torch.cat((own, lift), dim=-1)).unsqueeze(1),
            self.switch_encoder(torch.cat((own, switch), dim=-1)).unsqueeze(1),
        ), dim=1)
        # Entry [i, j] means character token i is standing on character token j.
        stands_on = observations[:, -self.team_size:, None] == torch.arange(self.team_size, device=observations.device)
        return self.embedding_norm(tokens), F.pad(stands_on, (0, 2, 0, 2))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        tokens, stands_on = self._encode_entities(observations.reshape(-1, observations.shape[-1]))
        queries, keys, values = self.qkv(tokens).reshape(
            len(tokens), tokens.shape[1], 3, self.heads, self.head_width,
        ).permute(2, 0, 3, 1, 4).unbind()
        scores = queries @ keys.transpose(-1, -2) * self.head_width ** -0.5
        stands_on = stands_on.unsqueeze(1)
        scores = scores + self.stands_on_bias * stands_on + self.supports_bias * stands_on.transpose(-1, -2)
        attended = scores.softmax(dim=-1) @ values
        attended = self.attention_output(attended.transpose(1, 2).flatten(-2))
        pooled = self.attention_norm(tokens + attended).mean(dim=1)
        features = self.policy(torch.cat((tokens[:, 0], pooled), dim=-1))
        return self.action_head(features).reshape(*observations.shape[:-1], len(Action))
