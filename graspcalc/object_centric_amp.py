"""Cross-Embodiment Object-Centric Conditional Adversarial Grasp Prior (cAMP).

Replaces hand-crafted geometric scoring formulas (F1 * gate(F4p) * F4d * F_loc)
with a retargeting-free, object-centric palmar force-contact field and an online
LSGAN + R1-GP conditional discriminator trained jointly with RL.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hands import HandState

GROUP_NAMES = ("palm", "thumb", "index", "middle", "ring", "little")
GROUP_PIDS = (
    (0,),
    (1, 2, 3),
    (4, 5, 6),
    (7, 8, 9),
    (10, 11, 12),
    (13, 14, 15),
)
POINT_FIELD_DIM = 17        # Legacy: p_norm(3) + aff_mask(1) + c_tight(6) + c_prox(6) + c_any(1)
POINT_FIELD_DIM_UNIV = 20   # Universal: p_norm(3) + n_obj(3) + aff_mask(1) + c_tight(6) + c_prox(6) + c_any(1)
MODE_FEAT_DIM = 39          # group_weighted_mu(18) + group_act(6) + R_palm_canon(9) + aff_purity(1) + aff_centroid(3) + intent(2)
GEOM_SUM_DIM = 37           # Pure-geometry summary without 2D intent_code
SURF_SIG_DIM = 24           # group_weighted_nrm(18) + normal_opposition(6)
REF_GEOM_DIM = GEOM_SUM_DIM + SURF_SIG_DIM  # 61D universal pure-geometry ref descriptor
MAX_PALMAR_PTS_PER_GROUP = 64


def _palm_scale_batched(fingers: dict[str, torch.Tensor], wrist: torch.Tensor) -> torch.Tensor:
    w_palm = torch.norm(fingers["index"][:, 0] - fingers["little"][:, 0], dim=-1)
    l_palm = torch.norm(fingers["middle"][:, 0] - wrist, dim=-1)
    return torch.clamp(0.5 * (w_palm + l_palm), min=0.04)


def _palm_axes_batched(
    fingers: dict[str, torch.Tensor],
    wrist: torch.Tensor,
    sign: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormal 3D hand frame (hand_dir, u_lat, n_palm) where u_lat always points pinky -> index."""
    mid_base = 0.5 * (fingers["index"][:, 0] + fingers["middle"][:, 0])
    hand_dir = F.normalize(mid_base - wrist, dim=-1)
    raw_lat = fingers["index"][:, 0] - fingers["little"][:, 0]
    u_lat = F.normalize(raw_lat - (raw_lat * hand_dir).sum(dim=-1, keepdim=True) * hand_dir, dim=-1)
    n_palm = F.normalize(torch.cross(u_lat, hand_dir, dim=-1), dim=-1) * float(sign)
    return hand_dir, u_lat, n_palm


_GROUP_INDEX_CACHE: dict[tuple, list[torch.Tensor]] = {}


def _palmar_group_indices(
    part_ids: torch.Tensor,
    palmar_mask: torch.Tensor | None,
    device: torch.device,
) -> list[torch.Tensor]:
    pids = (part_ids[0] if part_ids.ndim == 2 else part_ids).to(device)
    pm = None if palmar_mask is None else (palmar_mask[0] if palmar_mask.ndim == 2 else palmar_mask).to(device).bool()
    key = (
        str(device),
        int(pids.numel()),
        int(pids.sum().item()),
        -1 if pm is None else int(pm.sum().item()),
    )
    cached = _GROUP_INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    out: list[torch.Tensor] = []
    for gpids in GROUP_PIDS:
        m = torch.zeros(pids.numel(), dtype=torch.bool, device=device)
        for p in gpids:
            m |= (pids == p)
        if pm is not None:
            m_palmar = m & pm
            if m_palmar.any():
                m = m_palmar
        idx = m.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() > MAX_PALMAR_PTS_PER_GROUP:
            sub = torch.linspace(0, idx.numel() - 1, MAX_PALMAR_PTS_PER_GROUP, device=device).long()
            idx = idx[sub]
        out.append(idx)
    _GROUP_INDEX_CACHE[key] = out
    return out


def extract_surface_normal_signature(point_field: torch.Tensor) -> torch.Tensor:
    """Universal 24D surface-orientation & force-opposition signature from 20D point_field.

    Uses sharpened contact weights (c_tight^3) so thin handles/blades resolve the exact touched
    side without bleeding onto the opposite face. Zero object-specific rules.
    """
    n_obj = point_field[..., 3:6]
    c_tight = point_field[..., 7:13]
    c_sharp = c_tight.pow(3)
    g_act = c_tight.amax(dim=-2)                              # (B, 6)
    w_sum = c_sharp.sum(dim=-2).clamp(min=1e-5)               # (B, 6)
    mean_n = torch.einsum("bmg,bmk->bgk", c_sharp, n_obj) / w_sum.unsqueeze(-1)  # (B, 6, 3)
    weighted_n = (mean_n * g_act.unsqueeze(-1)).reshape(point_field.shape[0], 18)

    opp_thumb = -(mean_n[:, 1:2, :] * mean_n[:, 2:6, :]).sum(dim=-1) * (g_act[:, 1:2] * g_act[:, 2:6])
    opp_palm = -(mean_n[:, 0:1, :] * mean_n[:, 2:4, :]).sum(dim=-1) * (g_act[:, 0:1] * g_act[:, 2:4])
    return torch.cat([weighted_n, opp_thumb, opp_palm], dim=-1)


def universal_grasp_manifold_distance(
    sum_a: torch.Tensor,
    sig_a: torch.Tensor,
    sum_b: torch.Tensor,
    sig_b: torch.Tensor,
) -> torch.Tensor:
    """Pairwise (Na, Nb) category-agnostic geometric grasp distance across position, surface normals,
    force-opposition, 3D palm SO(3) orientation, and finger participation."""
    d_pos = torch.cdist(sum_a[:, 0:18], sum_b[:, 0:18]) / (6.0 ** 0.5)
    d_act = torch.cdist(sum_a[:, 18:24], sum_b[:, 18:24]) / (6.0 ** 0.5)
    d_rot = torch.cdist(sum_a[:, 24:33], sum_b[:, 24:33]) / (8.0 ** 0.5)
    d_nrm = torch.cdist(sig_a[:, 0:18], sig_b[:, 0:18]) / (6.0 ** 0.5)
    d_opp = torch.cdist(sig_a[:, 18:24], sig_b[:, 18:24]) / (6.0 ** 0.5)
    return torch.sqrt(
        d_pos.pow(2) + d_nrm.pow(2) + d_rot.pow(2) + d_opp.pow(2) + d_act.pow(2) + 1e-8
    )


def paired_grasp_manifold_distance(
    sum_a: torch.Tensor,
    sig_a: torch.Tensor,
    sum_b: torch.Tensor,
    sig_b: torch.Tensor,
) -> torch.Tensor:
    """Elementwise (B,) unbiased equal-weight geometric grasp distance between paired candidate and ref."""
    d_pos = (sum_a[:, 0:18] - sum_b[:, 0:18]).norm(dim=-1) / (6.0 ** 0.5)
    d_act = (sum_a[:, 18:24] - sum_b[:, 18:24]).norm(dim=-1) / (6.0 ** 0.5)
    d_rot = (sum_a[:, 24:33] - sum_b[:, 24:33]).norm(dim=-1) / (8.0 ** 0.5)
    d_nrm = (sig_a[:, 0:18] - sig_b[:, 0:18]).norm(dim=-1) / (6.0 ** 0.5)
    d_opp = (sig_a[:, 18:24] - sig_b[:, 18:24]).norm(dim=-1) / (6.0 ** 0.5)
    return torch.sqrt(
        d_pos.pow(2) + d_nrm.pow(2) + d_rot.pow(2) + d_opp.pow(2) + d_act.pow(2) + 1e-8
    )


def extract_object_centric_interaction(
    hand: HandState,
    sign: float,
    obj_canon_pts: torch.Tensor,       # (B, M, 3) canonical object points
    obj_canon_nrm: torch.Tensor,       # (B, M, 3) canonical object normals
    aff_mask: torch.Tensor,            # (B, M) float {0, 1}
    obj_extents: torch.Tensor,         # (B, 3) canonical bbox extents
    intent_code: torch.Tensor | None = None,  # (B, 2) [is_use, is_handover]
    obj_rot_w: torch.Tensor | None = None,    # (B, 3, 3) if hand is in world frame
    obj_pos_w: torch.Tensor | None = None,    # (B, 3) if hand is in world frame
    include_normals: bool = False,            # True -> 20D universal field with canonical surface normals
    chunk: int = 1024,
) -> dict[str, torch.Tensor]:
    """Extract retargeting-free object-centric palmar contact field + 39D summary + physical validity."""
    dev = hand.points.device
    B = hand.points.shape[0]
    M = obj_canon_pts.shape[1]

    if obj_rot_w is not None and obj_pos_w is not None:
        Rt = obj_rot_w.transpose(1, 2)
        t = obj_pos_w.unsqueeze(1)
        h_pts = torch.einsum("bij,bnj->bni", Rt, hand.points - t)
        h_nrm = (
            torch.einsum("bij,bnj->bni", Rt, hand.normals)
            if hand.normals is not None
            else None
        )
        wrist_c = torch.einsum("bij,bj->bi", Rt, hand.wrist - obj_pos_w)
        fingers_c = {
            k: torch.einsum("bij,bkj->bki", Rt, v - t)
            for k, v in hand.fingers.items()
        }
    else:
        h_pts = hand.points
        h_nrm = hand.normals
        wrist_c = hand.wrist
        fingers_c = hand.fingers

    L_palm = _palm_scale_batched(fingers_c, wrist_c)  # (B,)
    L_obj = obj_extents.norm(dim=-1).clamp(min=0.08)  # (B,)
    p_norm = obj_canon_pts / L_obj[:, None, None]     # (B, M, 3)

    hand_dir_c, u_lat_c, n_palm_c = _palm_axes_batched(fingers_c, wrist_c, sign)
    r_palm_flat = torch.cat([hand_dir_c, u_lat_c, n_palm_c], dim=-1)  # (B, 9)

    g_indices = _palmar_group_indices(hand.part_ids, hand.palmar_mask, dev)
    c_tight = torch.zeros(B, M, 6, device=dev, dtype=torch.float32)
    c_prox = torch.zeros(B, M, 6, device=dev, dtype=torch.float32)

    sig_tight = 0.14 * L_palm  # (B,)
    sig_prox = 0.36 * L_palm   # (B,)

    for s0 in range(0, B, chunk):
        s1 = min(B, s0 + chunk)
        pts_sub = h_pts[s0:s1]
        nrm_sub = h_nrm[s0:s1] if h_nrm is not None else None
        obj_sub = obj_canon_pts[s0:s1]
        on_sub = obj_canon_nrm[s0:s1]
        st_sub = sig_tight[s0:s1, None]
        sp_sub = sig_prox[s0:s1, None]

        for gi, gidx in enumerate(g_indices):
            if gidx.numel() == 0:
                continue
            gp = pts_sub[:, gidx]             # (b, Ng, 3)
            d_all = torch.cdist(gp, obj_sub)  # (b, Ng, M)
            d_min, nn_idx = d_all.min(dim=1)  # (b, M)

            if nrm_sub is not None:
                gn = nrm_sub[:, gidx]  # (b, Ng, 3)
                idx_exp = nn_idx.unsqueeze(-1).expand(-1, -1, 3)
                p_near = torch.gather(gp, 1, idx_exp)
                n_near = torch.gather(gn, 1, idx_exp)
                # Signed offset along palmar outward normal: blocks back-of-finger contacts
                signed_proj = ((obj_sub - p_near) * n_near).sum(dim=-1)
                front_gate = torch.sigmoid((signed_proj + 0.005) / 0.0025)
                # Winding-invariant normal alignment suppresses grazing side contacts
                cos_abs = (n_near * on_sub).sum(dim=-1).abs().clamp(max=1.0)
                align_gate = 0.25 + 0.75 * cos_abs
            else:
                front_gate = torch.ones_like(d_min)
                align_gate = torch.ones_like(d_min)

            ct = torch.exp(-0.5 * (d_min / st_sub).pow(2)) * front_gate * align_gate
            cp = torch.exp(-0.5 * (d_min / sp_sub).pow(2)) * (0.25 + 0.75 * front_gate)
            c_tight[s0:s1, :, gi] = ct
            c_prox[s0:s1, :, gi] = cp

    c_any = c_tight[:, :, 1:6].max(dim=-1, keepdim=True).values  # (B, M, 1)
    aff_col = (aff_mask > 0.5).float().unsqueeze(-1)              # (B, M, 1)

    if include_normals:
        n_unit = F.normalize(obj_canon_nrm, dim=-1)
        point_field = torch.cat([p_norm, n_unit, aff_col, c_tight, c_prox, c_any], dim=-1)  # (B, M, 20)
    else:
        point_field = torch.cat([p_norm, aff_col, c_tight, c_prox, c_any], dim=-1)          # (B, M, 17)

    # 39D Object-Centric Summary (centroids expressed in affordance-local normalized frame!)
    aff_f = aff_col.squeeze(-1)  # (B, M)
    aff_cnt = aff_f.sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, 1)
    aff_mean_m = (obj_canon_pts * aff_col).sum(dim=1) / aff_cnt  # (B, 3) in meters
    aff_centered_m = obj_canon_pts - aff_mean_m.unsqueeze(1)     # (B, M, 3)
    aff_rad = (aff_centered_m.norm(dim=-1) * aff_f).amax(dim=-1).clamp(min=0.03)  # (B,)
    p_aff_rel = (aff_centered_m / aff_rad[:, None, None]).clamp(-2.5, 2.5)        # (B, M, 3)

    group_act = c_tight.max(dim=1).values  # (B, 6)
    w_sum = c_tight.sum(dim=1).clamp(min=1e-5)  # (B, 6)
    mu_g = torch.einsum("bmg,bmk->bgk", c_tight, p_aff_rel) / w_sum.unsqueeze(-1)  # (B, 6, 3)
    weighted_mu = (mu_g * group_act.unsqueeze(-1)).reshape(B, 18)

    aff_tot = (c_tight.sum(dim=-1) * aff_f).sum(dim=-1)
    all_tot = c_tight.sum(dim=(1, 2))
    aff_purity = (aff_tot / (all_tot + 1e-5)).unsqueeze(-1)  # (B, 1)
    aff_centroid = aff_mean_m / L_obj.unsqueeze(-1)          # (B, 3) in object-normalized coords

    if intent_code is None:
        intent_code = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(B, -1)
    else:
        intent_code = intent_code.to(device=dev, dtype=torch.float32)

    summary_39d = torch.cat(
        [weighted_mu, group_act, r_palm_flat, aff_purity, aff_centroid, intent_code],
        dim=-1,
    )  # (B, 39)

    # Physical validity multiplier (outside discriminator input -> zero embodiment domain leak)
    nonthumb_tips = torch.stack(
        [fingers_c[fn][:, -1] for fn in ("index", "middle", "ring", "little")],
        dim=1,
    )  # (B, 4, 3)
    lat_proj = (nonthumb_tips * u_lat_c.unsqueeze(1)).sum(dim=-1) / L_palm.unsqueeze(-1)  # (B, 4)
    # Natural anatomical order: index >= middle >= ring >= little along u_lat (allow 0.09*L_palm slack)
    cross_viol = F.relu(lat_proj[:, 1:] - lat_proj[:, :-1] - 0.09).sum(dim=-1)
    order_ok = torch.exp(-4.0 * cross_viol)

    top2_act = torch.topk(group_act, k=2, dim=-1).values.mean(dim=-1)
    engage_ok = torch.clamp(top2_act / 0.28, min=0.0, max=1.0)
    # Opposing thumb/palm vs fingers clamping gate (blocks one-sided scoops; >95% of OakInk experts > 0.30)
    bi_engage = torch.minimum(
        group_act[:, 0:2].max(dim=-1).values,
        group_act[:, 2:6].max(dim=-1).values,
    )
    clamp_ok = torch.clamp(bi_engage / 0.30, min=0.0, max=1.0)
    phys_valid = order_ok * engage_ok * clamp_ok

    return {
        "point_field": point_field,
        "summary_39d": summary_39d,
        "phys_valid": phys_valid,
        "group_act": group_act,
        "aff_purity": aff_purity.squeeze(-1),
    }


def average_mode_prototypes(summaries: torch.Tensor) -> torch.Tensor:
    """Average (N, 39) expert summaries into a clean 39D mode prototype with orthonormalized 9D palm frame."""
    proto = summaries.mean(dim=0).clone()
    r_raw = proto[24:33].reshape(3, 3)
    h_dir = F.normalize(r_raw[0], dim=-1)
    u_lat = F.normalize(r_raw[1] - (r_raw[1] * h_dir).sum() * h_dir, dim=-1)
    n_orth = r_raw[2] - (r_raw[2] * h_dir).sum() * h_dir - (r_raw[2] * u_lat).sum() * u_lat
    if n_orth.norm() < 1e-4:
        n_orth = -torch.cross(u_lat, h_dir, dim=-1)
    n_palm = F.normalize(n_orth, dim=-1)
    proto[24:33] = torch.stack([h_dir, u_lat, n_palm], dim=0).reshape(9)
    return proto


class FiLMPointLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, cond_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.film = nn.Linear(cond_dim, out_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.lin(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        return F.silu(h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1))


class ObjectCentricCAMPDiscriminator(nn.Module):
    """Conditional LSGAN discriminator over object-centric palmar contact fields.

    When `pure_geom_61d=True`:
      - Drops the hardcoded 2D `intent_code` and drops discrete `proto_keys`/`proto_surf_sigs` lookup tables.
      - Conditions directly on an arbitrary continuous 61D pure-geometry ref descriptor:
        `ref_61d = [ref_summary_37d, ref_surf_sig_24d]`.
      - Enables hot-plugging any new ref gesture for the same object without changing architecture or num_modes.
    """

    def __init__(
        self,
        point_dim: int = POINT_FIELD_DIM,
        cond_dim: int = MODE_FEAT_DIM,
        d_model: int = 128,
        num_modes: int = 0,
        use_surface_sig: bool = False,
        pure_geom_61d: bool = False,
        energy_mode: bool = False,
        energy_prior_weight: float = 0.0,
        energy_prior_eps: float = 0.02,
    ):
        super().__init__()
        self.point_dim = int(point_dim)
        self.pure_geom_61d = bool(pure_geom_61d)
        self.energy_mode = bool(energy_mode)
        self.energy_prior_weight = float(energy_prior_weight)
        self.energy_prior_eps = float(energy_prior_eps)
        self.use_surface_sig = bool(use_surface_sig) and not self.pure_geom_61d
        eff_cond_dim = REF_GEOM_DIM if self.pure_geom_61d else int(cond_dim)

        self.cond_mlp = nn.Sequential(
            nn.Linear(eff_cond_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        # Augment per-point input with displacement to mode target affordance centroid (3D)
        self.pt_layer1 = FiLMPointLayer(point_dim + 3, 96, d_model)
        self.pt_layer2 = FiLMPointLayer(96, d_model, d_model)

        in_head = d_model * 2 + eff_cond_dim * 4
        if self.use_surface_sig:
            if num_modes <= 0:
                raise ValueError("num_modes must be > 0 when use_surface_sig=True")
            self.register_buffer("proto_keys", torch.zeros(num_modes, cond_dim))
            self.register_buffer("proto_surf_sigs", torch.zeros(num_modes, SURF_SIG_DIM))
            in_head += SURF_SIG_DIM * 4

        self.head = nn.Sequential(
            nn.Linear(in_head, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        point_field: torch.Tensor,   # (B, M, point_dim)
        cand_summary: torch.Tensor,  # (B, 39) or (B, 37)
        mode_cond: torch.Tensor,     # (B, 61) when pure_geom_61d=True, else (B, 39)
    ) -> torch.Tensor:
        c_emb = self.cond_mlp(mode_cond)
        target_aff_c = mode_cond[:, 34:37].unsqueeze(1)  # (B, 1, 3) (same indices in 39D and 61D)
        rel_aff = point_field[:, :, :3] - target_aff_c
        x = torch.cat([point_field, rel_aff], dim=-1)

        h = self.pt_layer1(x, c_emb)
        h = self.pt_layer2(h, c_emb)
        h_max = h.max(dim=1).values
        h_mean = h.mean(dim=1)

        if self.pure_geom_61d:
            cand_37 = cand_summary[:, :GEOM_SUM_DIM]
            cand_surf = extract_surface_normal_signature(point_field)
            cand_vec = torch.cat([cand_37, cand_surf], dim=-1)
            diff = (cand_vec - mode_cond).abs()
            prod = cand_vec * mode_cond
            parts = [h_max, h_mean, cand_vec, mode_cond, diff, prod]
        else:
            diff = (cand_summary - mode_cond).abs()
            prod = cand_summary * mode_cond
            parts = [h_max, h_mean, cand_summary, mode_cond, diff, prod]

            if self.use_surface_sig:
                cand_surf = extract_surface_normal_signature(point_field)
                with torch.no_grad():
                    mid = (mode_cond.unsqueeze(1) - self.proto_keys.unsqueeze(0)).abs().sum(dim=-1).argmin(dim=-1)
                ref_surf = self.proto_surf_sigs[mid]
                parts.extend([cand_surf, ref_surf, (cand_surf - ref_surf).abs(), cand_surf * ref_surf])

        glob = torch.cat(parts, dim=-1)
        out = self.head(glob).squeeze(-1)
        if self.energy_mode:
            e_res = F.softplus(out)
            if self.energy_prior_weight > 0.0 and self.pure_geom_61d:
                d_m = paired_grasp_manifold_distance(
                    cand_37, cand_surf, mode_cond[:, :GEOM_SUM_DIM], mode_cond[:, GEOM_SUM_DIM:]
                )
                eps = self.energy_prior_eps
                e_prior = self.energy_prior_weight * (torch.sqrt(d_m.pow(2) + eps * eps) - eps)
                return e_res + e_prior
            return e_res
        return out

    def forward_energy_components(
        self,
        point_field: torch.Tensor,
        cand_summary: torch.Tensor,
        mode_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (e_total, e_res, e_prior) for training calibrated residual energy models."""
        c_emb = self.cond_mlp(mode_cond)
        target_aff_c = mode_cond[:, 34:37].unsqueeze(1)
        rel_aff = point_field[:, :, :3] - target_aff_c
        x = torch.cat([point_field, rel_aff], dim=-1)

        h = self.pt_layer1(x, c_emb)
        h = self.pt_layer2(h, c_emb)
        h_max = h.max(dim=1).values
        h_mean = h.mean(dim=1)

        cand_37 = cand_summary[:, :GEOM_SUM_DIM]
        cand_surf = extract_surface_normal_signature(point_field)
        cand_vec = torch.cat([cand_37, cand_surf], dim=-1)
        diff = (cand_vec - mode_cond).abs()
        prod = cand_vec * mode_cond
        glob = torch.cat([h_max, h_mean, cand_vec, mode_cond, diff, prod], dim=-1)
        e_res = F.softplus(self.head(glob).squeeze(-1))
        if self.energy_prior_weight > 0.0 and self.pure_geom_61d:
            d_m = paired_grasp_manifold_distance(
                cand_37, cand_surf, mode_cond[:, :GEOM_SUM_DIM], mode_cond[:, GEOM_SUM_DIM:]
            )
            eps = self.energy_prior_eps
            e_prior = self.energy_prior_weight * (torch.sqrt(d_m.pow(2) + eps * eps) - eps)
        else:
            e_prior = torch.zeros_like(e_res)
        return e_res + e_prior, e_res, e_prior

    @torch.no_grad()
    def predict_amp_score(
        self,
        point_field: torch.Tensor,
        cand_summary: torch.Tensor,
        mode_cond: torch.Tensor,
    ) -> torch.Tensor:
        out = self.forward(point_field, cand_summary, mode_cond)
        if self.energy_mode:
            # Non-negative scalar energy E >= 0 -> smooth score S = exp(-E) in (0, 1]
            return torch.exp(-out.clamp(min=0.0, max=20.0))
        # Legacy LSGAN smooth, dead-zone-free mapping: logit=+1 -> 0.924, 0 -> 0.500, -1 -> 0.076.
        return torch.sigmoid(2.5 * out)

    @torch.no_grad()
    def predict_multimodal_score(
        self,
        point_field: torch.Tensor,
        cand_summary: torch.Tensor,
        multi_ref_cond: torch.Tensor,  # (B, K, 61)
        tau: float = 0.15,
    ) -> torch.Tensor:
        """Evaluate multimodal Soft-Min free energy over K distinct reference grasps per candidate."""
        B, K, D = multi_ref_cond.shape
        pf_rep = point_field.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, *point_field.shape[1:])
        cs_rep = cand_summary.unsqueeze(1).expand(B, K, -1).reshape(B * K, cand_summary.shape[-1])
        rc_rep = multi_ref_cond.reshape(B * K, D)
        out = self.forward(pf_rep, cs_rep, rc_rep).view(B, K)
        if self.energy_mode:
            e_softmin = -float(tau) * torch.logsumexp(-out / float(tau), dim=-1)
            return torch.exp(-e_softmin.clamp(min=0.0, max=20.0))
        scores = torch.sigmoid(2.5 * out)
        return scores.max(dim=-1).values


def _orthonormalize_palm_flat(r_flat: torch.Tensor) -> torch.Tensor:
    """Project (B, 9) perturbed palm frame [h_dir, u_lat, n_palm] back onto SO(3)."""
    r = r_flat.reshape(-1, 3, 3)
    h_dir = F.normalize(r[:, 0], dim=-1)
    u_raw = r[:, 1] - (r[:, 1] * h_dir).sum(dim=-1, keepdim=True) * h_dir
    u_lat = F.normalize(u_raw, dim=-1)
    n_raw = (
        r[:, 2]
        - (r[:, 2] * h_dir).sum(dim=-1, keepdim=True) * h_dir
        - (r[:, 2] * u_lat).sum(dim=-1, keepdim=True) * u_lat
    )
    n_norm = n_raw.norm(dim=-1, keepdim=True)
    fallback = -torch.cross(u_lat, h_dir, dim=-1)
    n_palm = F.normalize(torch.where(n_norm > 1e-4, n_raw, fallback), dim=-1)
    return torch.stack([h_dir, u_lat, n_palm], dim=1).reshape(-1, 9)


def sample_random_so3(batch_size: int, device: torch.device) -> torch.Tensor:
    """Sample Haar-uniform random 3D rotation matrices R in SO(3) of shape (B, 3, 3)."""
    q = F.normalize(torch.randn(batch_size, 4, device=device, dtype=torch.float32), dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def rotate_camp_batch_so3(
    point_field: torch.Tensor,  # (B, M, 20)
    cand_summary: torch.Tensor, # (B, 39)
    ref_61d: torch.Tensor,      # (B, 61)
    rot_mats: torch.Tensor,     # (B, 3, 3)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact simultaneous SO(3) rotation of (20D point_field, 39D summary, 61D ref).

    Preserves paired_grasp_manifold_distance and extract_surface_normal_signature equivariance
    to machine precision, teaching zero-shot orientation-agnostic 3D contact geometry.
    """
    pf = point_field.clone()
    pf[:, :, 0:3] = torch.einsum("bmj,bij->bmi", pf[:, :, 0:3], rot_mats)
    pf[:, :, 3:6] = F.normalize(torch.einsum("bmj,bij->bmi", pf[:, :, 3:6], rot_mats), dim=-1)

    cs = cand_summary.clone()
    cs[:, 0:18] = torch.einsum("bgj,bij->bgi", cs[:, 0:18].reshape(-1, 6, 3), rot_mats).reshape(-1, 18)
    cs[:, 24:33] = torch.einsum("bkj,bij->bki", cs[:, 24:33].reshape(-1, 3, 3), rot_mats).reshape(-1, 9)
    cs[:, 34:37] = torch.einsum("bj,bij->bi", cs[:, 34:37], rot_mats)

    rf = ref_61d.clone()
    rf[:, 0:18] = torch.einsum("bgj,bij->bgi", rf[:, 0:18].reshape(-1, 6, 3), rot_mats).reshape(-1, 18)
    rf[:, 24:33] = torch.einsum("bkj,bij->bki", rf[:, 24:33].reshape(-1, 3, 3), rot_mats).reshape(-1, 9)
    rf[:, 34:37] = torch.einsum("bj,bij->bi", rf[:, 34:37], rot_mats)
    rf[:, 37:55] = torch.einsum("bgj,bij->bgi", rf[:, 37:55].reshape(-1, 6, 3), rot_mats).reshape(-1, 18)
    return pf, cs, rf


def apply_symmetric_camp_jitter(
    fields: torch.Tensor,
    summaries: torch.Tensor,
    include_normals: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Manifold-preserving jitter applied identically to BOTH positive and negative batches.

    Prevents the discriminator from exploiting asymmetric noise artifacts (e.g. non-orthonormal
    r_palm or negative group_act on experts only).
    """
    f = fields.clone()
    s = summaries.clone()
    bsz = f.shape[0]
    dev = f.device

    f[:, :, :3] += torch.randn_like(f[:, :, :3]) * 0.010
    if include_normals:
        f[:, :, 3:6] = F.normalize(f[:, :, 3:6] + torch.randn_like(f[:, :, 3:6]) * 0.015, dim=-1)
        scale_c = torch.empty(bsz, 1, 12, device=dev).uniform_(0.88, 1.12)
        f[:, :, 7:19] = (f[:, :, 7:19] * scale_c).clamp(0.0, 1.0)
        f[:, :, 19:20] = f[:, :, 8:13].max(dim=-1, keepdim=True).values
    else:
        scale_c = torch.empty(bsz, 1, 12, device=dev).uniform_(0.88, 1.12)
        f[:, :, 4:16] = (f[:, :, 4:16] * scale_c).clamp(0.0, 1.0)
        f[:, :, 16:17] = f[:, :, 5:10].max(dim=-1, keepdim=True).values

    s[:, :18] += torch.randn_like(s[:, :18]) * 0.012
    act_scale = torch.empty(bsz, 6, device=dev).uniform_(0.92, 1.08)
    s[:, 18:24] = (s[:, 18:24] * act_scale).clamp(0.0, 1.0)
    s[:, 24:33] = _orthonormalize_palm_flat(s[:, 24:33] + torch.randn_like(s[:, 24:33]) * 0.012)
    return f, s


def apply_strict_self_ref_jitter(
    fields: torch.Tensor,
    summaries: torch.Tensor,
    *,
    pos_strength: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Strict Self-Ref (cand_pos_field, cand_pos_sum, ref_61d) from single-frame experts.

    - `ref_61d` stays strictly on the single-frame SO(3) + surface-normal manifold (tiny sensor jitter).
    - `(cand_pos_field, cand_pos_sum)` adds calibrated cross-hand (MANO -> robot) & cross-instance
      geometry tolerance around the SAME single grasp so the discriminator enforces strict 1-to-1
      pose/finger alignment without overfitting to zero-difference self-identity.
    """
    bsz = fields.shape[0]
    dev = fields.device
    st = float(pos_strength)

    # 1. Single-frame reference (mild manifold-preserving jitter -> prevents memorizing exact discrete rows)
    rf = fields.clone()
    rs = summaries.clone()
    rf[:, :, :3] += torch.randn_like(rf[:, :, :3]) * 0.006
    rf[:, :, 3:6] = F.normalize(rf[:, :, 3:6] + torch.randn_like(rf[:, :, 3:6]) * 0.010, dim=-1)
    r_sc = torch.empty(bsz, 1, 12, device=dev).uniform_(0.94, 1.06)
    rf[:, :, 7:19] = (rf[:, :, 7:19] * r_sc).clamp(0.0, 1.0)
    rf[:, :, 19:20] = rf[:, :, 8:13].max(dim=-1, keepdim=True).values
    rs[:, :18] += torch.randn_like(rs[:, :18]) * 0.008
    rs[:, 18:24] = (rs[:, 18:24] * torch.empty(bsz, 6, device=dev).uniform_(0.95, 1.05)).clamp(0.0, 1.0)
    rs[:, 24:33] = _orthonormalize_palm_flat(rs[:, 24:33] + torch.randn_like(rs[:, 24:33]) * 0.008)
    rs[:, 33:34] = (rs[:, 33:34] + torch.randn_like(rs[:, 33:34]) * 0.008).clamp(0.0, 1.0)
    rs[:, 34:37] += torch.randn_like(rs[:, 34:37]) * 0.008
    ref_61d = torch.cat([rs[:, :GEOM_SUM_DIM], extract_surface_normal_signature(rf)], dim=-1)

    # 2. Positive candidate around the SAME single grasp (cross-hand & cross-instance tolerance)
    pf = fields.clone()
    ps = summaries.clone()
    pf[:, :, :3] += torch.randn_like(pf[:, :, :3]) * (0.014 * st)
    pf[:, :, 3:6] = F.normalize(pf[:, :, 3:6] + torch.randn_like(pf[:, :, 3:6]) * (0.030 * st), dim=-1)
    c_sc = torch.empty(bsz, 1, 12, device=dev).uniform_(1.0 - 0.18 * st, 1.0 + 0.18 * st)
    pf[:, :, 7:19] = (pf[:, :, 7:19] * c_sc + torch.randn_like(pf[:, :, 7:19]) * (0.015 * st)).clamp(0.0, 1.0)
    pf[:, :, 19:20] = pf[:, :, 8:13].max(dim=-1, keepdim=True).values

    ps[:, :18] += torch.randn_like(ps[:, :18]) * (0.032 * st)
    a_sc = torch.empty(bsz, 6, device=dev).uniform_(1.0 - 0.14 * st, 1.0 + 0.14 * st)
    ps[:, 18:24] = (ps[:, 18:24] * a_sc).clamp(0.0, 1.0)
    ps[:, 24:33] = _orthonormalize_palm_flat(ps[:, 24:33] + torch.randn_like(ps[:, 24:33]) * (0.045 * st))
    ps[:, 33:34] = (ps[:, 33:34] + torch.randn_like(ps[:, 33:34]) * (0.025 * st)).clamp(0.0, 1.0)
    ps[:, 34:37] += torch.randn_like(ps[:, 34:37]) * (0.020 * st)
    return pf, ps, ref_61d


def compute_camp_disc_loss(
    disc: ObjectCentricCAMPDiscriminator,
    exp_field: torch.Tensor,
    exp_sum: torch.Tensor,
    exp_cond: torch.Tensor,
    neg_field: torch.Tensor,
    neg_sum: torch.Tensor,
    neg_cond: torch.Tensor,
    w_gp: float = 5.0,
    w_logit: float = 0.01,
    n_pol: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """LSGAN + R1 Gradient Penalty on expert manifold + mild logit decay."""
    exp_f = exp_field.detach().float().requires_grad_(True)
    exp_s = exp_sum.detach().float().requires_grad_(True)
    exp_c = exp_cond.detach().float()

    neg_f = neg_field.detach().float()
    neg_s = neg_sum.detach().float()
    neg_c = neg_cond.detach().float()

    d_exp = disc(exp_f, exp_s, exp_c)
    d_neg = disc(neg_f, neg_s, neg_c)

    loss_pos = 0.5 * (d_exp - 1.0).pow(2).mean()
    loss_neg = 0.5 * (d_neg + 1.0).pow(2).mean()
    loss_logit = w_logit * (d_exp.pow(2).mean() + d_neg.pow(2).mean())

    grads = torch.autograd.grad(
        outputs=d_exp.sum(),
        inputs=[exp_f, exp_s],
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    gp_f = grads[0].reshape(exp_f.shape[0], -1).pow(2).sum(dim=-1)
    gp_s = grads[1].reshape(exp_s.shape[0], -1).pow(2).sum(dim=-1)
    loss_gp = 0.5 * w_gp * (gp_f + gp_s).mean()

    total_loss = loss_pos + loss_neg + loss_logit + loss_gp

    with torch.no_grad():
        acc_pos = (d_exp > 0.0).float().mean().item()
        acc_neg = (d_neg < 0.0).float().mean().item()
        stats = {
            "camp_disc_loss": float(total_loss.item()),
            "camp_d_expert": float(d_exp.mean().item()),
            "camp_d_neg_mix": float(d_neg.mean().item()),
            "camp_d_policy": float(d_neg[:n_pol].mean().item()) if (n_pol is not None and n_pol > 0) else float(d_neg.mean().item()),
            "camp_gp": float(loss_gp.item()),
            "camp_acc": 0.5 * (acc_pos + acc_neg),
        }
        if n_pol is not None and 0 < n_pol < d_neg.shape[0]:
            acc_pol = (d_neg[:n_pol] < 0.0).float().mean().item()
            acc_hard = (d_neg[n_pol:] < 0.0).float().mean().item()
            stats["camp_d_hard"] = float(d_neg[n_pol:].mean().item())
            stats["camp_acc_pol"] = 0.5 * (acc_pos + acc_pol)
            stats["camp_acc_hard"] = 0.5 * (acc_pos + acc_hard)
    return total_loss, stats


class OnlineCAMPRunner:
    """Manages expert bank, policy replay buffer, online discriminator updates, and fast batched RL scoring."""

    def __init__(
        self,
        bank_path: str,
        device: str | torch.device = "cuda",
        lr: float = 3e-4,
        w_gp: float = 5.0,
        replay_capacity: int = 24576,
        hard_neg_ratio: float = 0.30,
        chunk: int = 1024,
        geom_weight: float | None = None,
        geom_sigma: float = 0.75,
    ):
        self.device = torch.device(device)
        self.w_gp = float(w_gp)
        self.hard_neg_ratio = float(hard_neg_ratio)
        self.chunk = int(chunk)
        self.geom_sigma = float(geom_sigma)
        self._geom_weight_override = geom_weight

        payload = torch.load(bank_path, map_location="cpu", weights_only=False)
        self.modes: list[dict] = list(payload["modes"])
        self.categories: list[str] = list(payload["categories"])
        self.num_modes = len(self.modes)

        self.mode_prototypes = payload["mode_prototypes"].to(self.device, dtype=torch.float32)  # (R, 39)

        # Expert positive pool on GPU (compact: ~15-30 MB total)
        self.exp_fields = payload["expert_fields"].to(self.device, dtype=torch.float32)       # (Ne, M, POINT_FIELD_DIM)
        self.exp_summaries = payload["expert_summaries"].to(self.device, dtype=torch.float32) # (Ne, 39)
        self.exp_mode_ids = payload["expert_mode_ids"].to(self.device, dtype=torch.long)      # (Ne,)
        self.mode_to_exp_idx: dict[int, torch.Tensor] = {}
        for mid in range(self.num_modes):
            idx = (self.exp_mode_ids == mid).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                self.mode_to_exp_idx[mid] = idx

        # Synthetic / cross-mode hard negative pool on GPU (anchors boundary on unlifted / wrong modes)
        self.neg_fields = payload["hard_neg_fields"].to(self.device, dtype=torch.float32)
        self.neg_summaries = payload["hard_neg_summaries"].to(self.device, dtype=torch.float32)
        self.neg_mode_ids = payload["hard_neg_mode_ids"].to(self.device, dtype=torch.long)
        self.mode_to_neg_idx: dict[int, torch.Tensor] = {}
        for mid in range(self.num_modes):
            idx = (self.neg_mode_ids == mid).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                self.mode_to_neg_idx[mid] = idx

        m_cfg = payload.get("disc_cfg", {})
        self.disc = ObjectCentricCAMPDiscriminator(**m_cfg).to(self.device)
        if "disc_state_dict" in payload:
            self.disc.load_state_dict(payload["disc_state_dict"])
        self.disc.eval()

        self.optimizer = torch.optim.AdamW(self.disc.parameters(), lr=lr, weight_decay=1e-4)

        # Online per-mode ring buffer of lifted policy states (prevents easy modes crowding out hard modes)
        M = self.exp_fields.shape[1]
        self.point_dim = int(self.exp_fields.shape[-1])
        self.include_normals = self.point_dim == POINT_FIELD_DIM_UNIV

        # Build discriminator condition table:
        # - pure_geom_61d=True  -> (R, 61) [ref_summary_37d, ref_surf_sig_24d] (no intent_code, no lookup table)
        # - pure_geom_61d=False -> (R, 39) legacy mode_prototypes
        # Note: self.mode_prototypes ALWAYS stays (R, 39) for seamless 39D policy observation compatibility.
        self.mode_multi_refs_61d: torch.Tensor | None = None
        self.exp_ref_61d: torch.Tensor | None = None
        self.single_ref_mode: bool = bool(payload.get("single_ref_mode", False))
        self.softmin_tau: float = float(payload.get("softmin_tau", 0.15))
        if self.disc.pure_geom_61d:
            if "expert_ref_61d" in payload and payload["expert_ref_61d"] is not None:
                self.exp_ref_61d = payload["expert_ref_61d"].to(self.device, dtype=torch.float32)
            elif self.exp_fields.shape[0] > 0:
                with torch.no_grad():
                    exp_surfs = extract_surface_normal_signature(self.exp_fields)
                    self.exp_ref_61d = torch.cat([self.exp_summaries[:, :GEOM_SUM_DIM], exp_surfs], dim=-1)
            if "mode_ref_61d" in payload:
                self.mode_ref_61d = payload["mode_ref_61d"].to(self.device, dtype=torch.float32)
            else:
                ref_surfs = torch.zeros(self.num_modes, SURF_SIG_DIM, device=self.device, dtype=torch.float32)
                for mid, idx in self.mode_to_exp_idx.items():
                    ref_surfs[mid] = extract_surface_normal_signature(self.exp_fields[idx]).mean(dim=0)
                self.mode_ref_61d = torch.cat(
                    [self.mode_prototypes[:, :GEOM_SUM_DIM], ref_surfs], dim=-1
                )
            if "mode_multi_refs_61d" in payload and payload["mode_multi_refs_61d"] is not None:
                self.mode_multi_refs_61d = payload["mode_multi_refs_61d"].to(self.device, dtype=torch.float32)
            self.disc_cond_table = self.mode_ref_61d
            default_gw = float(payload.get("geom_weight", 0.0 if self.disc.energy_mode else 0.5))
            self.geom_weight = default_gw if self._geom_weight_override is None else float(self._geom_weight_override)
        else:
            self.mode_ref_61d = None
            self.disc_cond_table = self.mode_prototypes
            self.geom_weight = 0.0 if self._geom_weight_override is None else float(self._geom_weight_override)
        self.per_mode_capacity = max(2048, int(replay_capacity) // max(1, self.num_modes))
        self.replay_capacity = self.per_mode_capacity * self.num_modes
        self.replay_fields = torch.zeros(
            self.num_modes, self.per_mode_capacity, M, self.point_dim, device=self.device, dtype=torch.float32
        )
        self.replay_summaries = torch.zeros(
            self.num_modes, self.per_mode_capacity, MODE_FEAT_DIM, device=self.device, dtype=torch.float32
        )
        self.replay_ptrs = [0] * self.num_modes
        self.replay_sizes = [0] * self.num_modes
        self.replay_size = 0
        self.acc_throttle = 0.85
        self.max_skip_streak = 4
        self._skip_streak = 0
        self.last_stats: dict[str, float] = {}

    @torch.no_grad()
    def push_replay(
        self,
        point_field: torch.Tensor,
        cand_summary: torch.Tensor,
        mode_ids: torch.Tensor,
        max_push: int = 512,
    ) -> None:
        n_total = point_field.shape[0]
        if n_total == 0:
            return
        max_per_mode = max(16, max_push // max(1, self.num_modes) * 2)
        pf_det = point_field.detach()
        cs_det = cand_summary.detach()
        mids_det = mode_ids.detach()

        for mid in torch.unique(mids_det).tolist():
            mid_int = int(mid)
            if mid_int < 0 or mid_int >= self.num_modes:
                continue
            idx = (mids_det == mid_int).nonzero(as_tuple=False).squeeze(-1)
            n = int(idx.numel())
            if n == 0:
                continue
            if n > max_per_mode:
                perm = torch.randperm(n, device=idx.device)[:max_per_mode]
                idx = idx[perm]
                n = max_per_mode

            pf_m = pf_det[idx]
            cs_m = cs_det[idx]
            ptr = self.replay_ptrs[mid_int]
            cap = self.per_mode_capacity
            end = ptr + n
            if end <= cap:
                self.replay_fields[mid_int, ptr:end] = pf_m
                self.replay_summaries[mid_int, ptr:end] = cs_m
            else:
                first = cap - ptr
                self.replay_fields[mid_int, ptr:] = pf_m[:first]
                self.replay_summaries[mid_int, ptr:] = cs_m[:first]
                rem = n - first
                self.replay_fields[mid_int, :rem] = pf_m[first:]
                self.replay_summaries[mid_int, :rem] = cs_m[first:]
            self.replay_ptrs[mid_int] = (ptr + n) % cap
            self.replay_sizes[mid_int] = min(cap, self.replay_sizes[mid_int] + n)
        self.replay_size = sum(self.replay_sizes)

    def _sample_mode_balanced_experts(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mids = list(self.mode_to_exp_idx.keys())
        picks_mid = [valid_mids[i % len(valid_mids)] for i in range(batch_size)]
        mid_tensor = torch.tensor(picks_mid, device=self.device, dtype=torch.long)
        exp_indices = torch.empty(batch_size, device=self.device, dtype=torch.long)
        for mid in valid_mids:
            m = mid_tensor == mid
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            pool = self.mode_to_exp_idx[mid]
            r = torch.randint(0, pool.numel(), (cnt,), device=self.device)
            exp_indices[m] = pool[r]

        ef = self.exp_fields[exp_indices]
        es = self.exp_summaries[exp_indices]
        ec = self.disc_cond_table[mid_tensor]
        return ef, es, ec

    def _sample_mode_balanced_policy(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mode-balanced sampling across all modes that have lifted policy samples in replay."""
        active_mids = [m for m, sz in enumerate(self.replay_sizes) if sz >= 8]
        if not active_mids:
            active_mids = [m for m, sz in enumerate(self.replay_sizes) if sz > 0]
        picks_mid = [active_mids[i % len(active_mids)] for i in range(batch_size)]
        mid_tensor = torch.tensor(picks_mid, device=self.device, dtype=torch.long)

        pf = torch.empty(
            batch_size, self.replay_fields.shape[2], self.point_dim, device=self.device, dtype=torch.float32
        )
        ps = torch.empty(batch_size, MODE_FEAT_DIM, device=self.device, dtype=torch.float32)
        for mid in active_mids:
            m = mid_tensor == mid
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            r = torch.randint(0, self.replay_sizes[mid], (cnt,), device=self.device)
            pf[m] = self.replay_fields[mid, r]
            ps[m] = self.replay_summaries[mid, r]
        pc = self.disc_cond_table[mid_tensor]
        return pf, ps, pc

    def _sample_mode_balanced_negatives(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mode-balanced hard negatives: round-robin over modes that have negatives,
        then uniform within each mode (the neg's tagged mode also conditions D)."""
        valid_mids = list(self.mode_to_neg_idx.keys())
        picks_mid = [valid_mids[i % len(valid_mids)] for i in range(batch_size)]
        mid_tensor = torch.tensor(picks_mid, device=self.device, dtype=torch.long)
        neg_indices = torch.empty(batch_size, device=self.device, dtype=torch.long)
        for mid in valid_mids:
            m = mid_tensor == mid
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            pool = self.mode_to_neg_idx[mid]
            r = torch.randint(0, pool.numel(), (cnt,), device=self.device)
            neg_indices[m] = pool[r]

        hf = self.neg_fields[neg_indices]
        hs = self.neg_summaries[neg_indices]
        hc = self.disc_cond_table[mid_tensor]
        return hf, hs, hc

    def update_discriminator(self, n_updates: int = 3, batch_size: int = 512) -> dict[str, float]:
        if self.replay_size < 64:
            return self.last_stats

        # Adaptive throttling: if D already dominates policy (acc_pol > 0.85), throttle updates to 1-in-5 epochs
        # so D doesn't crush G into saturation during cold start while still keeping boundaries fresh.
        prev_acc_pol = float(self.last_stats.get("camp_acc_pol", 0.0))
        if prev_acc_pol > self.acc_throttle and self._skip_streak < self.max_skip_streak:
            self._skip_streak += 1
            out = dict(self.last_stats)
            out["camp_disc_updated"] = 0.0
            out["camp_replay_size"] = float(self.replay_size)
            out["camp_replay_active_modes"] = float(sum(1 for sz in self.replay_sizes if sz >= 8))
            self.last_stats = out
            return out
        self._skip_streak = 0

        self.disc.train()
        agg: dict[str, float] = {}
        n_hard = max(64, int(batch_size * self.hard_neg_ratio))
        n_pol = batch_size - n_hard

        for _ in range(n_updates):
            ef_raw, es_raw, ec = self._sample_mode_balanced_experts(batch_size)
            pf_raw, ps_raw, pc = self._sample_mode_balanced_policy(n_pol)
            hf_raw, hs_raw, hc = self._sample_mode_balanced_negatives(n_hard)

            nf_raw = torch.cat([pf_raw, hf_raw], dim=0)
            ns_raw = torch.cat([ps_raw, hs_raw], dim=0)
            nc = torch.cat([pc, hc], dim=0)

            # Symmetric, manifold-preserving jitter on BOTH experts and negatives (eliminates noise shortcut)
            ef, es = apply_symmetric_camp_jitter(ef_raw, es_raw, self.include_normals)
            nf, ns = apply_symmetric_camp_jitter(nf_raw, ns_raw, self.include_normals)

            loss, stats = compute_camp_disc_loss(
                self.disc, ef, es, ec, nf, ns, nc, w_gp=self.w_gp, n_pol=n_pol
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 2.0)
            self.optimizer.step()

            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v / n_updates

        self.disc.eval()
        agg["camp_disc_updated"] = 1.0
        agg["camp_replay_size"] = float(self.replay_size)
        agg["camp_replay_active_modes"] = float(sum(1 for sz in self.replay_sizes if sz >= 8))
        self.last_stats = agg
        return agg

    @torch.no_grad()
    def sample_mode_single_refs(
        self,
        mode_ids: torch.Tensor,
        fixed_exp_offset: int | None = None,
    ) -> torch.Tensor:
        """Sample a real single-frame 61D expert ref for each entry in `mode_ids` (no mean averaging)."""
        mids = mode_ids.to(device=self.device, dtype=torch.long)
        if self.exp_ref_61d is None or not self.disc.pure_geom_61d:
            return self.disc_cond_table[mids].clone()
        out = self.mode_ref_61d[mids].clone()
        for mid in torch.unique(mids).tolist():
            mid_int = int(mid)
            pool = self.mode_to_exp_idx.get(mid_int)
            if pool is None or pool.numel() == 0:
                continue
            mask = mids == mid_int
            cnt = int(mask.sum().item())
            if fixed_exp_offset is not None:
                pick = torch.full((cnt,), int(fixed_exp_offset) % int(pool.numel()), device=self.device, dtype=torch.long)
            else:
                pick = torch.randint(0, int(pool.numel()), (cnt,), device=self.device)
            out[mask] = self.exp_ref_61d[pool[pick]]
        return out

    @torch.no_grad()
    def score_batch(
        self,
        hand: HandState,
        sign: float,
        obj_canon_pts: torch.Tensor,
        obj_canon_nrm: torch.Tensor,
        aff_mask: torch.Tensor,
        obj_extents: torch.Tensor,
        mode_ids: torch.Tensor,
        obj_rot_w: torch.Tensor | None = None,
        obj_pos_w: torch.Tensor | None = None,
        record_replay: bool = False,
        ref_geom_61d: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        use_custom_ref = ref_geom_61d is not None and self.disc.pure_geom_61d
        disc_cond = (
            ref_geom_61d.to(device=self.device, dtype=torch.float32)
            if use_custom_ref
            else self.disc_cond_table[mode_ids]
        )
        intent_code = None if self.disc.pure_geom_61d else self.mode_prototypes[mode_ids][:, 37:39]
        feats = extract_object_centric_interaction(
            hand=hand,
            sign=sign,
            obj_canon_pts=obj_canon_pts,
            obj_canon_nrm=obj_canon_nrm,
            aff_mask=aff_mask,
            obj_extents=obj_extents,
            intent_code=intent_code,
            obj_rot_w=obj_rot_w,
            obj_pos_w=obj_pos_w,
            include_normals=self.include_normals,
            chunk=self.chunk,
        )
        pf = feats["point_field"]
        cs = feats["summary_39d"]
        phys = feats["phys_valid"]

        if record_replay:
            self.push_replay(pf, cs, mode_ids)

        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if (not use_custom_ref) and self.mode_multi_refs_61d is not None:
                    amp_s = self.disc.predict_multimodal_score(
                        pf, cs, self.mode_multi_refs_61d[mode_ids], tau=self.softmin_tau
                    ).float()
                else:
                    amp_s = self.disc.predict_amp_score(pf, cs, disc_cond).float()
        else:
            if (not use_custom_ref) and self.mode_multi_refs_61d is not None:
                amp_s = self.disc.predict_multimodal_score(
                    pf, cs, self.mode_multi_refs_61d[mode_ids], tau=self.softmin_tau
                )
            else:
                amp_s = self.disc.predict_amp_score(pf, cs, disc_cond)

        if self.disc.pure_geom_61d and self.geom_weight > 0.0:
            cand_surf = extract_surface_normal_signature(pf)
            d_geom = paired_grasp_manifold_distance(
                cs, cand_surf, disc_cond[:, :GEOM_SUM_DIM], disc_cond[:, GEOM_SUM_DIM:]
            )
            s_geom = torch.exp(-d_geom / self.geom_sigma)
            blended = self.geom_weight * s_geom + (1.0 - self.geom_weight) * amp_s
        else:
            s_geom = amp_s
            blended = amp_s

        total = blended * phys
        return {
            "total": total,
            "f1": phys,
            "f4p": feats["aff_purity"],
            "f4d": amp_s,
            "s_geom": s_geom,
            "f_loc": feats["group_act"].max(dim=-1).values,
        }

    @torch.no_grad()
    def score_with_custom_ref(
        self,
        hand: HandState,
        sign: float,
        obj_canon_pts: torch.Tensor,
        obj_canon_nrm: torch.Tensor,
        aff_mask: torch.Tensor,
        obj_extents: torch.Tensor,
        ref_geom_61d: torch.Tensor,
        obj_rot_w: torch.Tensor | None = None,
        obj_pos_w: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score grasps directly against ANY arbitrary (B, 61) pure-geometry ref descriptor (hot-plug)."""
        if not self.disc.pure_geom_61d:
            raise RuntimeError("score_with_custom_ref requires a pure_geom_61d=True discriminator bank.")
        feats = extract_object_centric_interaction(
            hand=hand,
            sign=sign,
            obj_canon_pts=obj_canon_pts,
            obj_canon_nrm=obj_canon_nrm,
            aff_mask=aff_mask,
            obj_extents=obj_extents,
            intent_code=None,
            obj_rot_w=obj_rot_w,
            obj_pos_w=obj_pos_w,
            include_normals=True,
            chunk=self.chunk,
        )
        pf = feats["point_field"]
        cs = feats["summary_39d"]
        phys = feats["phys_valid"]
        ref_61 = ref_geom_61d.to(device=self.device, dtype=torch.float32)
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                amp_s = self.disc.predict_amp_score(pf, cs, ref_61).float()
        else:
            amp_s = self.disc.predict_amp_score(pf, cs, ref_61)
        cand_surf = extract_surface_normal_signature(pf)
        d_geom = paired_grasp_manifold_distance(
            cs, cand_surf, ref_61[:, :GEOM_SUM_DIM], ref_61[:, GEOM_SUM_DIM:]
        )
        s_geom = torch.exp(-d_geom / self.geom_sigma)
        blended = self.geom_weight * s_geom + (1.0 - self.geom_weight) * amp_s
        return {
            "total": blended * phys,
            "f1": phys,
            "f4p": feats["aff_purity"],
            "f4d": amp_s,
            "s_geom": s_geom,
            "f_loc": feats["group_act"].max(dim=-1).values,
        }
