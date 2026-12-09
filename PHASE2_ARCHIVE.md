# Phase 2 Archive: 22-Cat Intent-Agnostic Universal Base Policy, Energy V4, Tier-2 Fast Adaptation & Thin-Wall Scissors Diagnosis

> Archived: **2026-12-09**  
> Base Policy Checkpoint: `simtoolreal/outputs/2026-12-07/11-56-18/0_simtoolreal_pointnet_sapg/last/model.pth` (`ep 30,000`, 2.96B frames, 45.6h, 16/22 cats graduated to `tol=0.04m, thr=0.65`)  
> Scorer Checkpoint: `refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt` (4.2 MB, zero virtual-mesh / zero 11-unseen leakage)  
> Raw JSON Reports: [`docs/phase2_reports/`](docs/phase2_reports/)

---

## 1. 22-Cat Intent-Agnostic Energy V4 & Universal Base Policy

- **Train Split (22 categories, 54 real OakInk assets, 1,555 desktop-feasible single-ref grasps)**:
  - Seen 10: `flashlight, fryingpan, hammer, knife, pincer, power_drill, screwdriver, toothbrush, trigger_sprayer, wrench`
  - New 12: `bottle, bowl, cup, lotion_pump, pen, scissors, stapler, gamecontroller, mouse, phone, apple, donut`
  - Dual-track `aff_mask` (50% pure-geometry contact neighborhood `r ∈ {2.8, 3.8, 4.8} cm` + 50% semantic part mask), fully decoupled from intent buckets.
- **Strictly Held-Out 11 Unseen Categories (20 assets, zero Energy V4 / RL leakage)**:
  - `mug, teapot, cameras, squeezable, cylinder_bottle, wineglass, eyeglasses, headphones, binoculars, lightbulb, banana`
- **Energy V4 Validation**:
  - `pair = 98.32%` (`geo = 97.88%`, `sem = 98.75%`), `rigid = 88.5%`, `R1b = 0.010`, `R0p = 0.012`;
  - Held-out unseen zero-shot: `sem_part` `self=0.998 vs cross=0.111 (9.0× SNR)`, `geo35mm` `self=0.999 vs cross=0.182 (5.5× SNR, mr=96.9%)`.
- **Key SAPG Hot-Start Engineering Laws**:
  1. Preserve native pretrained SAPG `sigma` across blocks (`[1.04, 0.97, 0.91, 0.86, 0.80, 0.90]`); artificially spreading cross-block `sigma` inflates Leader-Follower cross-block `policy_kl` and chokes `AdaptiveScheduler` `last_lr → 1e-6`.
  2. Never execute `Adam.step()` at `lr = 0` during critic warmup (accumulates stale momentum causing `KL` spikes on unfreeze).
  3. For single-sample fast adaptation, restore `exp_avg_sq` from base checkpoint optimizer with zeroed `exp_avg` (`--warm_adam_v`), native SAPG `sigma`, `lr = 2e-5`, `kl_threshold = 0.020`, `critic_warmup_epochs = 0` → zero Epoch-1 KL shock.

---

## 2. Strictly Held-Out 11 Unseen Categories Head-to-Head (Phase 1 vs Phase 2)

- Script: `integrations/eval_unseen_11cats_head2head.py`
- Raw JSON: [`docs/phase2_reports/eval_unseen_11cats_p1_vs_p2_ep30000.json`](docs/phase2_reports/eval_unseen_11cats_p1_vs_p2_ep30000.json)
- Protocol: 20 assets × 240 episodes/pass, `tol = 0.04m`, neutral dual V3 & V4 scoring.

| Pass | Lift | 6D Succ (`/6`) | Done6 | V3 Mean (`sw / SNR`) | V4 Mean (`pk / sw / SNR`) |
|---|---:|---:|---:|---:|---:|
| `P1_Sem` (`15-41-52/best`, 10-cat) | 87.9% | 1.86 | 22.5% | 0.117 (`64.5%`) | 0.102 (`62.1%`) |
| **`P2_Sem`** (`11-56-18/last`, 22-cat) | **90.8%** | **2.55 (+37%)** | **38.3% (+70%)** | **0.234 (2.00× / `84.9%` / 5.87×)** | **0.238 (2.33× / `85.3%` / 7.32×)** |
| **`P2_Geo35`** (zero semantic labels!) | **92.5%** | **2.53** | **37.5%** | **(`88.3%` / 7.32×)** | **0.246 (`pk=0.518`)** |
| **`P2_Geo35_SyncedCF`** (same pose) | — | — | — | **`83.7%` sw** | **`82.3%` sw (`32.7cm / 128°`)** |

- Category highlights (`P2`): `squeezable 5.75/6`, `cameras 5.25/6`, `cylinder_bottle 5.29/6`, `banana 4.92/6 (4.2×)`, `lightbulb 4.88/6`, `binoculars 4.25/6 (3.5×)`, `mug 100% lift / 0.96/6 (4.6×)`.

---

## 3. 22-Cat 54-Asset Deterministic Evaluation (Sem vs Pure-Geo 38mm)

- Script: `integrations/eval_22cat_det_sem_vs_geo.py`
- Raw JSON: [`docs/phase2_reports/eval_phase2_22cat_ep30000_det_sem_vs_geo.json`](docs/phase2_reports/eval_phase2_22cat_ep30000_det_sem_vs_geo.json)
- Protocol: 432 episodes/pass, `tol = 0.04m`, `thr = 0.65`.

| Pass | Lift | 6D Succ (`/6`) | Done6 | V4 Mean (`pk`) | Switch Acc (`SNR`) |
|---|---:|---:|---:|---:|---:|
| `Sem_Strict` | **97.0%** | **3.26** (Seen10 `3.98` / New12 `2.36`) | **49.3%** | 0.424 (`0.589`) | `90.9%` (**14.93×**) |
| `Geo38_Strict` (zero semantic labels) | 95.1% | 3.16 (Seen10 **`4.47`** / New12 `1.52`) | 48.8% | **0.432 (`0.612`)** | **`95.6%`** (`pur=0.865, 43.9cm/158°`) |
| `Sem_SyncedCF` / `Geo38_SyncedCF` | — | — | — | — | `84.8% (11.68×)` / **`86.9% (8.12×, 41.1cm/147°)`** |

---

## 4. Tier 1 → Tier 2: 5-Minute Pure-Geometry Fast Adaptation Curves

- Script: `integrations/fast_adapt_single_ref.py` (`--warm_adam_v`, native SAPG `sigma`, `num_envs=1536`, `lr=2e-5`, `kl_threshold=0.020`, pure-geo `3.5cm` `aff_mask`, zero semantic labels, frozen Energy V4).

| Hard Unseen Object (Pure-Geo 3.5cm Mask) | 0 min (Zero-Shot) | 2 min | **5 min (Adapted)** | Report |
|---|---|---|---|---|
| **`mug/S10001`** (handle+body, 21% surf) | `2.61/6`, done6 `34.4%`, strict65 `1.34/6` | `4.20/6`, done6 `60.9%`, strict65 `2.12/6` | **`5.55/6`, done6 `92.2%`, lift `98.4%`, strict65 `2.56/6`, fall `3.1%`, meanV4 `0.469`, pur `0.851`** | [`fast_adapt_p2_mug_S10001_handle_geo35mm.json`](docs/phase2_reports/fast_adapt_p2_mug_S10001_handle_geo35mm.json) |
| **`wineglass/C14001`** (use, 38% surf) | `0.47/6`, done6 `0%`, strict65 `0.02/6`, fall `62.5%` | `3.83/6`, done6 `56.2%`, strict65 `1.97/6` | **`5.52/6` (`11.7×`), done6 `87.5%`, lift `100%`, strict65 `3.31/6` (`165×`), fall `3.1%`, meanV4 `0.546`, pkV4 `0.670`, pur `0.825`** | [`fast_adapt_p2_wineglass_C14001_use_geo35mm.json`](docs/phase2_reports/fast_adapt_p2_wineglass_C14001_use_geo35mm.json) |
| **`teapot/C13001`** (spout+body, 15% surf) | `0.20/6`, done6 `0%`, strict65 `0.00/6` | `1.00/6`, done6 `7.8%`, strict65 `0.17/6` | **`2.69/6` (`13.5×`), done6 `29.7%`, lift `92.2%`, strict65 `0.62/6`, meanV4 `0.265`, pur `0.662`** | [`fast_adapt_p2_teapot_C13001_spout_geo35mm.json`](docs/phase2_reports/fast_adapt_p2_teapot_C13001_spout_geo35mm.json) |

---

## 5. Thin-Wall Dual-Loop Boundary Diagnosis (`scissors/Y35037`)

- **Asset & Reference**: Fine 31-hull open-loop CoACD (`scissors_fine/Y35037`, 20.3cm; thumb hole `28×21mm`, finger hole `52×19mm`, verified 100% open in PhysX; Sharpa HA4 thumb DP width `17.1mm`) + real OakInk in-loop grasp `gid=9b22e2544f`.
- **Controlled Ablation Matrix (all with frozen Energy V4, zero hard-coding, verified by strict `z=0` hole-plane bone piercing)**:

| Run | Config | Lift | 6D Succ | `pkV4 / meanV4` | Strict `z=0` Hole Piercing | Report |
|---|---|---:|---:|---:|---:|---|
| 1 | Full handle `geo25mm`, `pre_lift=0.0`, flat table, 30m | 100% | `6.00/6` (100% done6) | `0.824 / 0.738` | `0%` (outer-rim pinch) | [`fast_adapt_p2_scissors_Y35037_inloop_geo25mm.json`](docs/phase2_reports/fast_adapt_p2_scissors_Y35037_inloop_geo25mm.json) |
| 2 | Option A medial inner wall (`30/256` pts), `pre_lift=0.2`, flat table, 10m | 100% | `5.94/6` (96.9% done6) | `0.682 / 0.534` | `0%` (ring curled `-2cm` below handle) | [`fast_adapt_p2_scissors_Y35037_optA_medial_prelift02.json`](docs/phase2_reports/fast_adapt_p2_scissors_Y35037_optA_medial_prelift02.json) |
| 3 | Option A medial inner wall, `pre_lift=0.2`, **mid-air suspended `+13cm`** (`--hover_height_m 0.10 --hover_hold_steps 120`), untouched V4, 10m | 100% | `2.16/6` (Strict65 `1.05/6`) | `0.657 / 0.448` (`82.8% ≥ 0.65`, peak `0.80`) | **`0%`** (even `0m` accidental `3%` optimized down to `0%`) | [`fast_adapt_p2_scissors_Y35037_hover10cm_optA_v4.json`](docs/phase2_reports/fast_adapt_p2_scissors_Y35037_hover10cm_optA_v4.json) |

- **GPU CEM Adversarial Ceiling Proof (Real Sharpa HA4 URDF, strict non-collision `< 4mm`, 3 seeds × 60 iters, frozen Energy V4)**:
  - `Option A (medial inner wall)`: **`non_pierce` MAX V4 = `0.9250`** (`pur = 0.241`) **>** **`both_pierce` MAX V4 = `0.9163`**;
  - `Full geo25mm`: **`non_pierce` MAX V4 = `0.9091`** **>** **`both_pierce` MAX V4 = `0.8297`**.
- **Root Cause & Decision**:
  - Without an object-side outward-normal half-space gate (`obj_front_gate`) and opposing-normal sign check (`-n_hand · n_obj > 0`) in `graspcalc/object_centric_amp.py`, thin `6mm` ring walls leak proximity across the wall so non-piercing grasps outscore true in-loop grasps even above `thr = 0.85–0.90`.
  - **Stop-loss decision**: Keep Energy V4 untouched for Phase 2 archival, log this cleanly as a thin-wall topology boundary finding (deferred to future Energy V5 `obj_front_gate`), and move forward to **Phase 3** (360° yaw + action smoothness + Sim-to-Real DR).
