# SimToolReal × Energy V3/V4 无意图通用单帧灵巧手抓取总计划（IROS Sim + Real）

> 最后更新：2026-12-09  
> 代码仓库：`shez12/GraspCalculator`（含 `simtoolreal/` subtree，标签 `energy-v3-singleref-4intent`）

---

## 1. 核心科学定位（2026-12-07 范式升级）

- **目标**：面向 IROS，构建**与“意图分类标签”解耦的通用单帧参考灵巧手抓取与 6D 操控系统**（Sim + Real: KUKA iiwa14 + Sharpa HA4）。
- **核心理念**：抓取姿势本质上是连续的 3D 手-物几何交互，与人为划分的“意图类别（`use / handover / liftup / hold`）”无关。系统统一定义为：
  > 给定 **目标物体 3D 点云 + 单帧 61D 纯几何参考手势 + 目标接触区域 `aff_mask`（空间定位辅助）**，灵巧手即可按该参考手势抓取并完成连续 6D 操控。
- **双层部署契约（Dual-Tier Paradigm）**：
  1. **Tier 1 — Zero-Shot 通用底座**：对未见新抓姿、未见物体形状与未见物体类别，直接零样本执行抓取、手势切换与 6D 追踪；
  2. **Tier 2 — 3~8 分钟极速单样本后训练（Fast Post-Training）**：面对极端 OOD 几何/抓法（如从未见过的粗口径带耳马克杯、茶壶或特殊部位捏持），无需任何奖励工程，直接从底座权重出发配合冻结 Energy 能量打分器做 3~8 分钟轻量 PPO 适配即可达到高成功率。
- **观测接口（100% 兼容现有权重热启动）**：
  - 保持现有 `11D PointNet 点云 + 61D 纯几何单帧参考 + 本体状态 + palm_rot_in_obj` 接口不变；
  - **`aff_mask` 采用 50% / 50% 双轨混合训练（不做 61D Dropout）**：
    - 50% **纯几何接触邻近区**（由参考手势到物体表面的距离自动诱导，半径随机化 `2.5~5cm`，不依赖语义部件标注，解决杯/碗/鼠标/真机扫描无部件标签问题）；
    - 50% **语义部件 mask**（兼容跨物体粗略区域/VLM 提示迁移，并平滑承接现有权重）；
    - 始终输入 61D 参考手势，`aff_mask` 作为“抓哪里”的空间定位辅助，61D 定义“怎么抓”的精确手势。

---

## 2. 已完成里程碑与量化基线（Phase 1）

### 2.1 Energy V3 单帧零泄漏打分器（已完成）
- **模型**：`/home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v3_singleref_4intent.pt`（22.0 MB，`energy_mode=True, geom_weight=0.0, single_ref_mode=True`）
- **验收成绩**：
  - 33 类 OakInk：All 43 Mean Rank **3.91**（#1）、Unseen 23 Zero-Shot Mean Rank **5.16**（#1）、All 43 Top-1 **58.48%**；
  - 12cm → 0cm 原生单调 **95.5%** / 总分 **99.5%**；90° → 0° 原生单调 **96.9%**；
  - 真实 Sharpa HA4（7,200 帧）：Single-Ref `0.253 vs 0.060`（**4.22×** SNR，Use **7.21×**）。

### 2.2 Phase 1 底座（Seen 10 类 × 2 意图，`15-41-52/best/model.pth`）全量三维验收（已完成）
- 训练时长 65.7h（`ep 43,408` / 4.27B 帧），无崩盘/NaN；完整评测报告：
  - Seen 30 物体 & Unseen 新用途：[eval_phase1_energy_v3_best_det_and_zeroshot.json](file:///home/szc/work/graspcalculator/reports/eval_phase1_energy_v3_best_det_and_zeroshot.json)
  - Unseen 8 类严格零样本：[eval_phase1_energy_v3_best_unseen_8cats.json](file:///home/szc/work/graspcalculator/reports/eval_phase1_energy_v3_best_unseen_8cats.json)
- **三维度量化基线**：
  1. **Seen 30 物体 × 双模式严格确定性（`tol=0.04m, thr=0.65`）**：
     - 固定锚点：**100.0% 抬起**、`4.33/6` 严格成功（`65.8%` 满贯）、`V3 = 0.552 vs 0.093`（**5.91× 均值 / 21.34× 中位 SNR**）、**模式切换准确率 98.8%**、3D 掌心分离 **36.8 cm / 126.6°**；
     - 随机单帧（训练同分布）：`99.2%` 抬起、`4.34/6`、`6.71×` SNR、**98.7% 切换**；其中 16 个零泄漏 Virtual 形变体达 **`4.42/6`、`100.0%` 切换**；
     - 完全同桌面位姿反事实切换：`96.7%` 抬起、**91.4% 切换**（掌心分离 `32.8 cm / 114.9°`）。
  2. **零样本新用途 / 新部位单帧热插拔（10 条未见单帧，含全新部位 `knife__blade`、`trigger_sprayer__closure`）**：
     - 自然摆放：`83.3%` 抬起、`3.56/6` 6D 追踪、`Peak V3 = 0.558 vs 0.355/0.119`（**74.0% 双杀**）；`knife__blade` 纯度从 `0.03 → 0.86`（翻手 `171°`）；`wrench / screwdriver / hammer` 直接 `5.5–6.0/6` 且 `100%` 双杀；
     - 同位姿反事实对照：**`84.2%` 抬起、70.2% 峰值双杀**。
  3. **8 个严格零样本未见 OakInk 类别（`bottle, cameras, cup, cylinder_bottle, lotion_pump, mug, squeezable, teapot`，15 物体）**：
     - 自然摆放：**`89.4%` 抬起**、`2.59/6` 6D、`2.14×` SNR、切换 `59.6% / 64.0%`；同位姿反事实：**`86.7%` 抬起、切换 `68.6% / 71.2%`（2.30× SNR）**；
     - 细长/柱状类直接泛化极强：`squeezable`（`pk=0.706, 7.17× SNR, 95.2% 切换`）、`cameras`（`100% 抬起, 5.0/6`）、`cylinder_bottle`（`4.88/6`）、`lotion_pump`（`100% 抬起, 3.88/6`）；
     - 明确暴露几何盲区：**粗口径容器与环形侧耳（`mug 0.42/6`、`teapot 0.38/6`）**因 Seen 10 全为细柄工具而缺乏宽掌力闭合先验。

---

## 3. 当前执行路线（Phase 2 — 无意图通用单帧底座 + 极速后训练）

### Step 1（已完成并验证）：通用“单样本极速后训练”框架与 `mug/S10001` 6 分钟冒烟验证
- **脚本**：[fast_adapt_single_ref.py](file:///home/szc/work/graspcalculator/integrations/fast_adapt_single_ref.py)（支持任意单物体 + 任意单帧 61D 手势 + 纯几何接触区 `aff_mask`，零语义部件标注）
- **冒烟样本**：未见类最硬核样本 **`mug/S10001`（握耳手势 + 3.5cm 纯几何接触区）**，冻结 Energy V3，1,536 envs × 6 分钟（156 ep），64 次确定性评测报告：[fast_adapt_mug_S10001_handle_geo35mm.json](file:///home/szc/work/graspcalculator/reports/fast_adapt_mug_S10001_handle_geo35mm.json)
  - `0 min (Zero-Shot)`：`lift=68.8%`、`6D=0.02/6`、`pkV3=0.425`、`meanV3=0.070`、`pk≥0.50: 25.0%`、`pur=0.437`
  - `2 min (56 ep)`：`lift=75.0%`、`6D=0.67/6`、`pkV3=0.541`、`meanV3=0.145`、`pk≥0.50: 57.8%`、`pur=0.494`
  - `6 min (156 ep)`：**`lift=87.5%`、`6D=1.27/6`、`pkV3=0.604`、`meanV3=0.220 (3.1×)`、`pk≥0.50: 78.1%`、`pk≥0.65: 35.9%`、`pur=0.623`**（Before/After 3D Viewer 已生成至 `outputs/2026-12-07/fast_adapt_mug_S10001_handle_geo35mm/interactive_viewer/`）。

### Step 2（已完成并归档，2026-12-09）：22 类无意图通用底座 + Energy V4 + Tier 2 极速后训练 + 剪刀边界诊断
- **均衡 22 类训练 / 11 类严格零样本留出**（覆盖全几何家族，零虚拟体泄漏）：
  - **Train 22 类（54 资产，`manifest_22cat.json`）**：
    - 原 Seen 10 类：`flashlight, fryingpan, hammer, knife, pincer, power_drill, screwdriver, toothbrush, trigger_sprayer, wrench`
    - 新增 12 个跨几何家族类：`bottle, bowl, cup, lotion_pump, pen, scissors, stapler, gamecontroller, mouse, phone, apple, donut`（补齐宽口径容器、扁平/块状、环形、精细捏持）；
    - 彻底取消意图分桶：54 资产共 1,555 条桌面可达真实单帧手势均匀采样（`rl_22cat_agnostic_pool.pt`），每次 reset 以 `50% / 50%` 概率动态切换纯几何接触区（`r∈{2.8,3.8,4.8}cm`）与语义部件 mask。
  - **Held-Out 11 个严格零样本未见类**（Energy V4 与 RL 全程零泄漏，与 Phase 1 基线做严格前后对照）：
    - `mug, teapot, cameras, squeezable, cylinder_bottle, wineglass, eyeglasses, headphones, binoculars, lightbulb, banana`。
- **Energy V4 已训完并验收通过**：
  - 权重：[grasp_energy_61d_v4_22cat_agnostic.pt](file:///home/szc/work/graspcalculator/refs_camp_by_cat/grasp_energy_61d_v4_22cat_agnostic.pt)（4.2 MB，3,684 条双轨 L0–L5 阶梯 / 614 真实单帧，零虚拟体、零 11 类留出泄漏）；
  - 验证指标：`pair=98.32%`（`geo=97.88%, sem=98.75%`）、`rigid=88.5%`、`R1b=0.010`、`R0p=0.012`；留出 5 个未见类零样本：`sem_part self=0.998 vs cross=0.111 (SNR=9.0× > V3 8.5×)`、`geo35mm self=0.999 vs cross=0.182 (SNR=5.5×, mr=96.9%)`。
- **22 类无意图通用单帧 RL（已完成至 Epoch 30,000 / 2.96B 帧，45.6h，零崩盘/NaN）**：
  - 启动脚本：[run_train_oakink_22cat_agnostic_energy_v4_hotstart_h16_n6144.sh](file:///home/szc/work/graspcalculator/integrations/run_train_oakink_22cat_agnostic_energy_v4_hotstart_h16_n6144.sh)
  - 权重：`outputs/2026-12-07/11-56-18/0_simtoolreal_pointnet_sapg/last/model.pth`（`ep 30,000`；热启动自 `15-41-52/best/model.pth`，`lr=1.5e-5, cv_lr=5e-5, kl_thr=0.014, n=6144`，沿用成熟 SAPG `sigma`；16/22 类满毕业 `thr=0.65 & tol=0.04m`，19/22 类达 `thr=0.65`，~97% 抬起，`4.20/6`）。
  - **关键工程规律（SAPG 热启动三原则）**：(1) 绝不人为拉宽 SAPG 跨 block `sigma`（跨 block `policy_kl` 会把 `last_lr` 压死到 `1e-6`）；(2) Critic warmup 若需启用须跳过 `optimizer.step()` 并清 state，防止 `lr=0` 积攒陈旧动量导致解冻首步 `KL` 爆炸；(3) 单样本极速后训练恢复底座 `exp_avg_sq`（清零 `exp_avg`）+ 原生 SAPG `sigma`，彻底消除 Epoch-1 KL 冲击。
- **Phase 2 (`ep 30,000`) 全量双轨验收（已完成，2026-12-09）**：
  1. **11 个严格零样本未见类正面对照（Phase 1 `15-41-52/best` vs Phase 2 `11-56-18/last`，20 物体 × 240 局/Pass，`tol=0.04m`，V3/V4 双向中立打分）**：
     - 报告：[eval_unseen_11cats_p1_vs_p2_ep30000.json](file:///home/szc/work/graspcalculator/reports/eval_unseen_11cats_p1_vs_p2_ep30000.json)
     - `P1_Sem → P2_Sem`：抬起 `87.9% → 90.8%`、6D **`1.86 → 2.55/6 (+37%)`**、满贯 **`22.5% → 38.3% (+70%)`**、V3 均值 `0.117 → 0.234 (2.00×, SNR 5.87×, sw 84.9%)`、V4 均值 `0.102 → 0.238 (2.33×, SNR 7.32×, sw 85.3%)`；
     - 纯几何 `P2_Geo35`（零语义部件标签）：**`92.5%` 抬起、`2.53/6` 6D、`37.5%` 满贯、`V4=0.246 (pk=0.518)`、`V3 sw=88.3% (7.32× SNR)`**；完全同位姿反事实 `P2_Geo35_SyncedCF` 仍达 **`83.7%` V3 / `82.3%` V4 切换率（`32.7cm / 128°`）**；
     - 亮点类：`squeezable 5.75/6`、`cameras 5.25/6`、`cylinder_bottle 5.29/6`、`banana 4.92/6 (4.2×)`、`lightbulb 4.88/6`、`binoculars 4.25/6 (3.5×)`、`mug 100% 抬起 / 0.96/6 (4.6×)`。
  2. **22 类 54 物体全量确定性评测（`tol=0.04m, thr=0.65`，432 局/Pass，Sem vs Geo38mm 同位姿双轨对照）**：
     - 报告：[eval_phase2_22cat_ep30000_det_sem_vs_geo.json](file:///home/szc/work/graspcalculator/reports/eval_phase2_22cat_ep30000_det_sem_vs_geo.json)
     - `Sem_Strict`：`97.0%` 抬起、`3.26/6`（满贯 `49.3%`）、`V4=0.424 (pk=0.589)`、`SNR=14.93×`、`sw=90.9%`；
     - `Geo38_Strict`（零语义标注）：`95.1%` 抬起、`3.16/6`（Seen10 反超至 **`4.47/6` vs `3.98/6`**）、`V4=0.432 (pk=0.612)`、**`sw=95.6%`**、`pur=0.865`、`43.9cm/158°`；
     - 同位姿反事实：`Sem_SyncedCF sw=84.8% (11.68×)`、`Geo38_SyncedCF sw=86.9% (8.12×, 41.1cm/147°)`。
  3. **Tier 2 极速单样本后训练（Phase 2 底座 + Energy V4 + 预条件 Adam `exp_avg_sq`，纯几何 3.5cm mask，5 分钟预算）**：
     - **`mug/S10001`（握耳）**：`0m: 2.61/6 (done6 34.4%, strict65 1.34/6)` → `2m: 4.20/6 (60.9%)` → **`5m: 5.55/6 (done6 92.2%, lift 98.4%, strict65 2.56/6, meanV4 0.469, pur 0.851)`**（[报告](file:///home/szc/work/graspcalculator/reports/fast_adapt_p2_mug_S10001_handle_geo35mm.json)）；
     - **`teapot/C13001`（壶嘴侧 15% 局部接触区）**：`0m: 0.20/6 (0%, meanV4 0.092)` → `2m: 1.00/6 (7.8%)` → **`5m: 2.69/6 (done6 29.7%, 13.5×, lift 92.2%, meanV4 0.265, pur 0.662)`**（[报告](file:///home/szc/work/graspcalculator/reports/fast_adapt_p2_teapot_C13001_spout_geo35mm.json)）；
     - **`wineglass/C14001`（杯身 `use`）**：`0m: 0.47/6 (0%, strict65 0.02/6, fall 62.5%)` → `2m: 3.83/6 (done6 56.2%, strict65 1.97/6)` → **`5m: 5.52/6 (done6 87.5%, 11.7×, lift 100.0%, strict65 3.31/6 [165×], fall 3.1%, meanV4 0.546, pkV4 0.670, pur 0.825)`**（[报告](file:///home/szc/work/graspcalculator/reports/fast_adapt_p2_wineglass_C14001_use_geo35mm.json)）。
  4. **薄壁双环拓扑极限诊断与止损（`scissors/Y35037` 精细 31-hull 镂空 CoACD，严格 `z=0` 孔洞平面穿环判定）**：
     - 资产与目标：新建高精 31-hull 镂空 URDF（`scissors_fine/Y35037`，20.3cm，拇指孔 `28×21mm`、指孔 `52×19mm`，确认 PhysX 碰撞 100% 镂空）+ 真实 OakInk 双指入环参考 `gid=9b22e2544f`；
     - 3 组递进控制变量快测（均冻结 Energy V4，零 hard-coding）：
       - **(a) 全把手 `geo25mm` + `pre_lift=0.0`（30m，桌面）**：`lift=100%, 6D=6.00/6 (done6 100%), pkV4=0.824, meanV4=0.738`，但外环捏持、严格 `z=0` 穿环 `0%`（[报告](file:///home/szc/work/graspcalculator/reports/fast_adapt_p2_scissors_Y35037_inloop_geo25mm.json)）；
       - **(b) Option A 仅双环靠中间内壁（`30/256` 点）+ `pre_lift=0.2`（10m，桌面）**：`lift=100%, 6D=5.94/6 (done6 96.9%), pkV4=0.682`，指骨穿过 `z=0` 洞面仍为 `0%`（无名指在环下方 `-2.0cm` 托举，[报告](file:///home/szc/work/graspcalculator/reports/fast_adapt_p2_scissors_Y35037_optA_medial_prelift02.json)）；
       - **(c) 悬空 `+13cm`（`--hover_height_m 0.10 --hover_hold_steps 120`，完全无桌面阻挡）+ Option A + 原版 Energy V4（10m）**：`lift=100%, pkV4=0.657 (82.8% ≥ 0.65，单局峰 0.80)`，严格 `z=0` 真穿环仍被优化成 **`0%`**（[报告](file:///home/szc/work/graspcalculator/reports/fast_adapt_p2_scissors_Y35037_hover10cm_optA_v4.json)）；
     - **GPU CEM 理论上限实锤（真实 Sharpa HA4，严格无穿模 `< 4mm`，3-seed × 60 轮）**：
       - 现版 Energy V4 下：**完全不穿环 (`non_pierce`) 最高分 `0.9250`（Option A）/ `0.9091`（`geo25mm`）反超真正双指穿环 (`both_pierce`) 最高分 `0.9163` / `0.8297`**；
     - **根因与决策**：证实不改打分器时无论悬空还是拉高 `thr` 到 `0.85/0.90` 均无法逼出薄壁穿环；根因是 `object_centric_amp.py` 缺少通用的**物体外法向半空间门控 (`obj_front_gate`)** 与相向法向约束，使 `6mm` 薄壁外侧捏合“隔墙点亮”内壁特征。果断止损，保留为论文诚实的薄壁拓扑边界分析，并将 `obj_front_gate` 列为后续 **Energy V5** 通用升级项，当前优先推进 Phase 3。

---

## 4. 后续路线图（Phase 3 → Phase 4）

### Phase 3：全向朝向扩展、Sim-to-Real DR 与下游功能联调
- 在 22 类无意图底座收敛后：
  - 放宽桌面初始偏航至全 `360° (±180°)`；
  - 分档叠加动作平滑惩罚 `‖a_t - a_{t-1}‖²`、物理/位姿/延迟 DR 与 FoundationPose 遮挡冻结 DR；
- **系统评测矩阵（IROS 论文核心表）**：
  - 11 类严格零样本前后对比（Phase 1 10-cat 底座 vs Phase 2 22-cat 无意图底座）；
  - Tier 2 极速后训练曲线（`0 → 2 → 5 → 8 min`）在最难 OOD 物体（`mug / teapot / wineglass / eyeglasses`）上的收敛效率；
  - 下游功能动作联调（Ours vs Vanilla SimToolReal，含电钻扣扳机、喷壶按压等）。

### Phase 4：真机部署、Release 补齐与论文成稿
- GitHub Release 上传 Energy V3/V4 权重并完善文档；
- KUKA iiwa14 + Sharpa HA4 + FoundationPose 真机端到端演示（零样本抓握切换 + 极速后训练适配新物体 + 功能动作联调）。
