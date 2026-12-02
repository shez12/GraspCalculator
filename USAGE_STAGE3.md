# Stage 3 Usage: Multi-Reference Dexterous Tool-Use Policy

This repo contains both halves of the pipeline:

```
graspcalc/                  hand-agnostic grasp scoring library (InvariantGraspScorer, MANO/URDF hands)
simtoolreal/                Isaac Sim / Isaac Lab RL environment + training entry (git subtree of simtoolreal)
refs_by_cat/                Stage 1/2 per-category OakInk MANO reference grasps (index.json + *.pt)
refs_multi_by_cat/          Stage 3: 20 refs = 10 categories x {use, handover} (multi_index.json + *.pt)
integrations/               scripts that glue the two repos (ref building, training launch, reports)
```

## 1. Environments

Two conda envs are used (paths shown are the author's; recreate with your own):

| Env | Purpose | Key deps |
|---|---|---|
| `simtoolreal_isaacsim` | Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + RL-Games SAPG training/rollout | `isaaclab`, `rl_games`, `torch` |
| `oakink` | MANO reference building + rendering | `chumpy`, `smplx`-style MANO loader, `trimesh` |

Data that is **not** in this repo (license/size): OakInk-Shape/OakBase datasets and the MANO model.
Point `graspcalc/paths.py` env vars at your copies:

```bash
export OAKINK_SHAPE_DIR=/path/to/OakInk/shape
export OAKBASE_DIR=/path/to/OakBase
export MANO_ROOT=/path/to/mano_v1_2          # contains models/MANO_RIGHT.pkl
```

Simulation assets (USD + 2048-pt point clouds + manifest) are produced by
`simtoolreal/isaacsimenvs/tasks/simtoolreal/utils/prepare_oakink_assets.py`
and `validate_oakink_affordance.py` (checks affordance parts vs refs).
Stage manifests used in the paper runs:

- Stage 1: 12 categories x 1 asset — `manifest_12cat_1each.json`
- Stage 2/3: 10 categories x 30 assets — `manifest_10cat_30obj.json`

## 2. Checkpoint

Best Stage 3 checkpoint (single policy, 10 categories x 30 objects x 2 grasp modes,
~11.6 B frames, `epoch 5800`):

- **Download**: see the GitHub Release asset `stage3_ep5800_model.pth` attached to this repo
  (`gh release download` or browser).
- Architecture: PointNet (8-ch point features) + MLP + LSTM, 29-D action space
  (7-DoF KUKA iiwa14 + 22-DoF Sharpa left hand), trained with RL-Games SAPG.
- Per-reference grasp-score curriculum at that point: all 10 `use` modes at threshold
  `0.60` (pose tolerance tightened to 0.04 m), handover modes between `0.20`–`0.60`.
  A thresholds snapshot compatible with the current ref names lives in
  `integrations/` (`stage3_10cat_20refs_thresholds_fix2_latest.json` example usage
  inside the launch script).

## 3. Training (resume)

```bash
# simtoolreal_isaacsim env
bash integrations/run_train_oakink_stage3_10cat_30obj_20refs_fix2_n12288.sh
```

Edit inside the script:

- `CKPT` — path to the downloaded `stage3_ep5800_model.pth`
- `MANIFEST` — path to your `manifest_10cat_30obj.json`
- `THR_JSON` — per-mode curriculum init thresholds
- `REF_DIR` — `refs_multi_by_cat/` (already in this repo)

`--checkpoint_load_mode resume` restores weights + optimizer + critic stats.
`PYTHONPATH` must contain both repo root (for `graspcalc`) and `simtoolreal/` —
the script sets this for you.

## 4. Evaluation / visualization

- Deterministic per-object best-grasp capture
  (`is_deterministic`, 4 trials x 580 steps, tol 0.04 m, gate 0.60, no goal viz,
  close-up camera):
  `simtoolreal/isaacsimenvs/capture_det_sim_best_grasps.py`
  (flags: `--ref_mode_idx 0|1` for use vs handover, `--asset_substr` to filter).
- Paired use-vs-handover rollout videos:
  `simtoolreal/isaacsimenvs/rollout_all_objects_video.py`
- Sim-vs-MANO side-by-side PNG/PDF report:
  `integrations/build_sim_vs_mano_ref_report.py` (run under the `oakink` env).

## 5. Reference modes

`refs_multi_by_cat/multi_index.json` lists the 20 modes. Each `*.pt` stores the
mirrored left MANO `HandState`, the object point cloud + normals, the OakBase part
vocab, and the reference `ref_a_hat` functional axis. At env reset each env samples
one mode; the 39-D morphology-invariant `ref_feature_vector()`
(24 pose + 12 contact-matrix + 3 axis/orientation) conditions the policy, and the
same scorer provides the reward/curriculum gate (`S = F_pose * sigmoid(F_aff) * F_dist * F_loc`).
