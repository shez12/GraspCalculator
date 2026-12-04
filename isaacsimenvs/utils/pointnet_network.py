"""End-to-end PointNet Actor-Critic network builder for RL-Games (PPO & SAPG).

Expects a flat observation vector laid out as:
    [proprio (D_p) | object_pointcloud (N * C) | optional SAPG tail (D_t)]
where `object_pointcloud` is placed as the LAST field of `obs_list` / `state_list`,
and SAPG optionally appends its 1-column `pid_idx` / `coef_id_idx` at the very end.

In `forward()`:
  1. Slices out `proprio`, `cloud (B, N, C)`, and optional `tail`.
  2. Encodes `cloud` with a permutation-invariant PointNet (shared MLP + MaxPool).
  3. Applies LayerNorm to `proprio` (so `normalize_input: False` can be used without
     breaking PointNet permutation invariance).
  4. Concatenates `[proprio_norm, geo_feat, tail]` and delegates to `A2CBuilder.Network`
     (LSTM + MLP + mu/sigma/value, including SAPG `extra_param` & `coef_cond`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_games.algos_torch.model_builder import register_network
from rl_games.algos_torch.network_builder import A2CBuilder


class PointNetEncoder(nn.Module):
    def __init__(self, in_dim: int, units: list[int], out_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in units:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ELU(inplace=True))
            prev = h
        if prev != out_dim:
            layers.append(nn.Linear(prev, out_dim))
            layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.ELU(inplace=True))
        self.mlp = nn.Sequential(*layers)

    def forward(self, pts: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        # pts: (B, N, C) -> (B, out_dim)
        feat = self.mlp(pts)
        return feat.max(dim=1).values


class ConditionedPointNetEncoder(nn.Module):
    """FiLM + Multi-Group Semantic Cross-Attention Point Cloud Encoder.

    Eliminates unconditional MaxPool blindness by modulating per-point features
    with the 39D mode condition (FiLM) and attending with K=6 hand-group queries
    (palm + 5 fingers) over the 128 object points alongside global MaxPool.
    """

    def __init__(
        self,
        in_dim: int,
        units: list[int],
        out_dim: int,
        cond_dim: int = 39,
        num_queries: int = 6,
        attn_dim: int = 64,
    ):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.num_queries = int(num_queries)
        self.attn_dim = int(attn_dim)

        h1 = units[0] if len(units) > 0 else 64
        h2 = units[1] if len(units) > 1 else 128
        h3 = units[2] if len(units) > 2 else 128

        self.cond_net = nn.Sequential(
            nn.LayerNorm(cond_dim),
            nn.Linear(cond_dim, 128),
            nn.ELU(inplace=True),
        )
        self.lin1 = nn.Linear(in_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.film1 = nn.Linear(128, h1 * 2)

        self.lin2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.film2 = nn.Linear(128, h2 * 2)

        self.lin3 = nn.Linear(h2, h3)
        self.ln3 = nn.LayerNorm(h3)

        self.q_proj = nn.Linear(128, num_queries * attn_dim)
        self.k_proj = nn.Linear(h3, attn_dim)
        self.v_proj = nn.Linear(h3, attn_dim)

        fused_dim = h3 + num_queries * attn_dim
        self.out_proj = nn.Sequential(
            nn.Linear(fused_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ELU(inplace=True),
        )

        nn.init.normal_(self.film1.weight, std=0.01)
        nn.init.zeros_(self.film1.bias)
        nn.init.normal_(self.film2.weight, std=0.01)
        nn.init.zeros_(self.film2.bias)

    def forward(self, pts: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c_emb = self.cond_net(cond)  # (B, 128)

        g1, b1 = self.film1(c_emb).chunk(2, dim=-1)
        x = F.elu(self.ln1(self.lin1(pts)) * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1))

        g2, b2 = self.film2(c_emb).chunk(2, dim=-1)
        x = F.elu(self.ln2(self.lin2(x)) * (1.0 + g2.unsqueeze(1)) + b2.unsqueeze(1))

        h = F.elu(self.ln3(self.lin3(x)))  # (B, N, h3)

        bsz = pts.shape[0]
        q = self.q_proj(c_emb).view(bsz, self.num_queries, self.attn_dim)
        k = self.k_proj(h)
        v = self.v_proj(h)
        attn_out = F.scaled_dot_product_attention(q, k, v).reshape(bsz, self.num_queries * self.attn_dim)
        g_max = h.max(dim=1).values
        return self.out_proj(torch.cat([g_max, attn_out], dim=-1))


class PointNetA2CBuilder(A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load(self, params):
        self.params = params

    class Network(A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            pn_cfg = params.get("pointnet", {})
            self.pn_num_points = int(pn_cfg.get("num_points", 128))
            self.pn_point_dim = int(pn_cfg.get("point_dim", 7))
            self.pn_units = list(pn_cfg.get("units", [64, 128, 128]))
            self.pn_out_dim = int(pn_cfg.get("out_dim", 128))
            self.pn_cond_dim = int(pn_cfg.get("cond_dim", 0))
            self.pn_num_queries = int(pn_cfg.get("num_queries", 6))
            self.pn_flat_dim = self.pn_num_points * self.pn_point_dim

            orig_shape = kwargs["input_shape"]
            orig_dim = int(orig_shape[0])

            # SAPG appends 1 column at the end (`pid_idx` / `coef_id_idx`) when present
            has_pid = "pid_idx" in kwargs and kwargs["pid_idx"] is not None
            has_coef = "coef_id_idx" in kwargs and kwargs["coef_id_idx"] is not None
            tail_dim = 0
            if has_pid:
                tail_dim = max(tail_dim, orig_dim - int(kwargs["pid_idx"]))
            if has_coef:
                tail_dim = max(tail_dim, orig_dim - int(kwargs["coef_id_idx"]))

            self.pn_proprio_dim = orig_dim - self.pn_flat_dim - tail_dim
            if self.pn_proprio_dim < 0:
                raise ValueError(
                    f"PointNetA2CBuilder: input_shape={orig_shape} smaller than "
                    f"pointcloud flat dim {self.pn_flat_dim} + tail {tail_dim}"
                )

            delta = self.pn_out_dim - self.pn_flat_dim
            new_kwargs = dict(kwargs)
            new_kwargs["input_shape"] = (orig_dim + delta,)
            if has_pid:
                new_kwargs["pid_idx"] = int(kwargs["pid_idx"]) + delta
            if has_coef:
                new_kwargs["coef_id_idx"] = int(kwargs["coef_id_idx"]) + delta

            super().__init__(params, **new_kwargs)

            self.proprio_ln = nn.LayerNorm(self.pn_proprio_dim)
            if self.pn_cond_dim > 0:
                if self.pn_cond_dim > self.pn_proprio_dim:
                    raise ValueError(
                        f"pointnet.cond_dim={self.pn_cond_dim} exceeds proprio dim {self.pn_proprio_dim}"
                    )
                self.pointnet = ConditionedPointNetEncoder(
                    self.pn_point_dim,
                    self.pn_units,
                    self.pn_out_dim,
                    cond_dim=self.pn_cond_dim,
                    num_queries=self.pn_num_queries,
                )
            else:
                self.pointnet = PointNetEncoder(self.pn_point_dim, self.pn_units, self.pn_out_dim)

        def forward(self, obs_dict):
            obs = obs_dict["obs"]
            bsz = obs.shape[0]
            p_end = self.pn_proprio_dim
            c_end = p_end + self.pn_flat_dim

            raw_proprio = obs[:, :p_end]
            proprio = self.proprio_ln(raw_proprio)
            cloud = obs[:, p_end:c_end].reshape(bsz, self.pn_num_points, self.pn_point_dim)
            if self.pn_cond_dim > 0:
                cond = raw_proprio[:, p_end - self.pn_cond_dim : p_end]
                geo = self.pointnet(cloud, cond)
            else:
                geo = self.pointnet(cloud)

            if c_end < obs.shape[1]:
                tail = obs[:, c_end:]
                packed = torch.cat([proprio, geo, tail], dim=-1)
            else:
                packed = torch.cat([proprio, geo], dim=-1)

            new_obs_dict = dict(obs_dict)
            new_obs_dict["obs"] = packed
            return super().forward(new_obs_dict)

    def build(self, name, **kwargs):
        return PointNetA2CBuilder.Network(self.params, **kwargs)


register_network("pointnet_actor_critic", PointNetA2CBuilder)
