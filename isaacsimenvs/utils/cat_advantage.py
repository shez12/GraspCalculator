"""Per-category GAE Advantage normalization and per-category Critic diagnostics.

Hooks into RL-Games `ContinuousA2CBase` without modifying external `rl_games`:
- `play_steps`: attaches `batch_dict["cat_ids"]` of shape `(N * T,)` so SAPG's
  `augment_batch_for_mixed_expl` and `shuffle_batch` automatically keep category
  IDs aligned 1-to-1 with `returns`, `values`, and `advantages`.
- `prepare_dataset`:
  1. Actor side: replaces global advantage normalization with per-category
     group normalization:
         A_hat_i = clamp((A_i - mu_{c(i)}) / max(sigma_{c(i)}, floor_ratio * sigma_global), -clip, clip)
     with NO global re-scaling afterward.
  2. Critic side: leaves critic loss untouched, and logs per-category
     `value_loss_cat/<cat>`, `explained_var_cat/<cat>`, and raw `adv_std_cat/<cat>`
     to TensorBoard every epoch.
"""
from __future__ import annotations

import functools
import torch


def _resolve_env_categories(env) -> tuple[torch.Tensor | None, list[str]]:
    raw = getattr(env, "unwrapped", env)
    if getattr(raw, "_grasp_multi_mode", False) and getattr(raw, "_grasp_ref_names", None) and getattr(raw, "_grasp_env_ref_ids", None) is not None:
        return raw._grasp_env_ref_ids.to(dtype=torch.long), list(raw._grasp_ref_names)
    cats = list(getattr(raw, "_asset_categories", []) or [])
    cat_ids_per_asset = getattr(
        raw, "_grasp_asset_cat_ids", getattr(raw, "_asset_category_ids", None)
    )
    obj_idx = getattr(raw, "_object_asset_index_per_env", None)
    if not cats or cat_ids_per_asset is None or obj_idx is None:
        return None, []
    env_cat_ids = cat_ids_per_asset[obj_idx].to(dtype=torch.long)
    return env_cat_ids, cats


def install_per_cat_advantage_hook(
    env,
    *,
    floor_ratio: float = 0.2,
    clip_val: float = 8.0,
) -> bool:
    """Install per-category (or per-ref in multi-ref mode) advantage normalization + critic diagnostics."""
    env_cat_ids_init, categories = _resolve_env_categories(env)
    if env_cat_ids_init is None or len(categories) <= 1:
        print(
            "[cat_advantage] Skipping install (single-category or no asset categories found).",
            flush=True,
        )
        return False

    from rl_games.common.a2c_common import ContinuousA2CBase

    if getattr(ContinuousA2CBase, "_per_cat_adv_hooked", False):
        return True

    orig_play_steps = ContinuousA2CBase.play_steps
    orig_prepare_dataset = ContinuousA2CBase.prepare_dataset

    @functools.wraps(orig_play_steps)
    def wrapped_play_steps(self, *args, **kwargs):
        batch_dict, extras = orig_play_steps(self, *args, **kwargs)
        live_ids, _ = _resolve_env_categories(env)
        if live_ids is None:
            live_ids = env_cat_ids_init
        n_envs = int(live_ids.numel())
        total_rows = int(batch_dict["returns"].shape[0])
        if n_envs > 0 and total_rows % n_envs == 0:
            horizon = total_rows // n_envs
            # swap_and_flatten01 maps (T, N) -> (N, T) -> (N * T,), so env i occupies [i*T : (i+1)*T]
            cids = (
                live_ids.to(device=batch_dict["returns"].device)
                .unsqueeze(1)
                .expand(n_envs, horizon)
                .reshape(total_rows)
            )
            batch_dict["cat_ids"] = cids
        return batch_dict, extras

    @functools.wraps(orig_prepare_dataset)
    def wrapped_prepare_dataset(self, batch_dict, train_value_mean_std=True):
        cat_ids = batch_dict.pop("cat_ids", None)
        if cat_ids is None or not self.normalize_advantage:
            return orig_prepare_dataset(self, batch_dict, train_value_mean_std=train_value_mean_std)

        obses = batch_dict["obses"]
        returns = batch_dict["returns"]
        dones = batch_dict["dones"]
        values = batch_dict["values"]
        actions = batch_dict["actions"]
        neglogpacs = batch_dict["neglogpacs"]
        mus = batch_dict["mus"]
        sigmas = batch_dict["sigmas"]
        rnn_states = batch_dict.get("rnn_states", None)
        rnn_masks = batch_dict.get("rnn_masks", None)

        advantages = returns - values

        if self.normalize_value:
            if train_value_mean_std:
                self.value_mean_std.train()
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)
            self.value_mean_std.eval()

        advantages = torch.sum(advantages, axis=1)

        with torch.no_grad():
            if rnn_masks is not None:
                valid = rnn_masks.reshape(-1) > 0
            else:
                valid = torch.ones_like(advantages, dtype=torch.bool)

            valid_adv = advantages[valid]
            sigma_global = (
                valid_adv.std(unbiased=False)
                if valid_adv.numel() > 1
                else torch.tensor(1.0, device=advantages.device, dtype=advantages.dtype)
            )
            sigma_floor = floor_ratio * sigma_global

            adv_norm = torch.zeros_like(advantages)
            v_pred_1d = values.reshape(-1)
            v_ret_1d = returns.reshape(-1)
            writer = getattr(self, "writer", None)
            frame = int(getattr(self, "frame", 0))

            for cid, cname in enumerate(categories):
                m = (cat_ids == cid) & valid
                if not m.any():
                    continue
                a_c = advantages[m]
                mu_c = a_c.mean()
                sigma_c = a_c.std(unbiased=False) if a_c.numel() > 1 else torch.zeros_like(mu_c)
                denom_c = torch.maximum(sigma_c, sigma_floor) + 1e-8
                norm_c = (a_c - mu_c) / denom_c
                if clip_val > 0.0:
                    norm_c = norm_c.clamp(-clip_val, clip_val)
                adv_norm[m] = norm_c

                if writer is not None:
                    vp_c = v_pred_1d[m]
                    vr_c = v_ret_1d[m]
                    err_c = vr_c - vp_c
                    v_loss_c = 0.5 * (err_c * err_c).mean().item()
                    var_ret_c = vr_c.var(unbiased=False).item()
                    var_err_c = err_c.var(unbiased=False).item()
                    exp_var_c = 1.0 - var_err_c / (var_ret_c + 1e-8)
                    writer.add_scalar(f"value_loss_cat/{cname}", float(v_loss_c), frame)
                    writer.add_scalar(f"explained_var_cat/{cname}", float(exp_var_c), frame)
                    writer.add_scalar(f"adv_std_cat/{cname}", float(sigma_c.item()), frame)

            if writer is not None:
                writer.add_scalar("adv_std_global", float(sigma_global.item()), frame)

        dataset_dict = {
            "old_values": values,
            "old_logp_actions": neglogpacs,
            "advantages": adv_norm,
            "returns": returns,
            "actions": actions,
            "obs": obses,
            "dones": dones,
            "rnn_states": rnn_states,
            "rnn_masks": rnn_masks,
            "mu": mus,
            "sigma": sigmas,
            "off_policy_mask": batch_dict.get("off_policy_mask", None),
        }
        self.dataset.update_values_dict(dataset_dict)

        if self.has_central_value:
            cv_dict = {
                "old_values": values,
                "advantages": adv_norm,
                "returns": returns,
                "actions": actions,
                "obs": batch_dict["states"],
                "dones": dones,
                "rnn_masks": rnn_masks,
            }
            self.central_value_net.update_dataset(cv_dict)

    ContinuousA2CBase.play_steps = wrapped_play_steps
    ContinuousA2CBase.prepare_dataset = wrapped_prepare_dataset
    ContinuousA2CBase._per_cat_adv_hooked = True
    print(
        f"[cat_advantage] Installed per-category GAE advantage norm "
        f"(cats={len(categories)}, floor={floor_ratio}*sigma_global, clip={clip_val}) "
        f"+ per-cat critic diagnostics (value_loss_cat / explained_var_cat / adv_std_cat).",
        flush=True,
    )
    return True
