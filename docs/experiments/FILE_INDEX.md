# TacThru 实验文件与完整指标索引

数据与代码索引更新于 2026-12-13。最新的[23 段自动评估及分模块耗时报告](2026-12-13_automatic_benchmark.md)包含 10 段正式大位移、3 段静止基线、5 段动态阴影、5 段手指按压。代码入口见第 9 节。


项目根目录：

```text
/home/mayisang/projects/TacThruSensor/
```

下文代码中的路径均相对此根目录；Markdown 链接可直接打开相应文件或目录。

## 1. 录像保存地址与实验编号

**原始录像总目录：** [打开 recordings](../../data/standalone/recordings/)

```text
/home/mayisang/projects/TacThruSensor/data/standalone/recordings/
```

### 1.1 首批十三段正式录像

| 实验编号 | 用途 | 录像文件夹（点击打开） |
|---|---|---|
| B01-1 | 正常静止基线 | [20261209T103805_435217Z](../../data/standalone/recordings/20261209T103805_435217Z/) |
| B01-2 | 正常静止基线 | [20261209T103854_548159Z](../../data/standalone/recordings/20261209T103854_548159Z/) |
| B01-3 | 正常静止基线 | [20261209T103919_039883Z](../../data/standalone/recordings/20261209T103919_039883Z/) |
| DS01-1 | 开发录像 | [20261210T134602_062320Z](../../data/standalone/recordings/20261210T134602_062320Z/) |
| DS01-2 | 开发录像 | [20261210T134711_036436Z](../../data/standalone/recordings/20261210T134711_036436Z/) |
| DS01-3 | 留出录像 | [20261210T134801_119179Z](../../data/standalone/recordings/20261210T134801_119179Z/) |
| DS01-4 | 留出录像 | [20261210T134855_511615Z](../../data/standalone/recordings/20261210T134855_511615Z/) |
| DS01-5 | 留出录像 | [20261210T134942_552562Z](../../data/standalone/recordings/20261210T134942_552562Z/) |
| P01-1 | 开发录像 | [20261210T141232_421600Z](../../data/standalone/recordings/20261210T141232_421600Z/) |
| P01-2 | 开发录像 | [20261210T141437_674068Z](../../data/standalone/recordings/20261210T141437_674068Z/) |
| P01-3 | 留出录像 | [20261210T141628_201767Z](../../data/standalone/recordings/20261210T141628_201767Z/) |
| P01-4 | 留出录像 | [20261210T141853_351342Z](../../data/standalone/recordings/20261210T141853_351342Z/) |
| P01-5 | 留出录像 | [20261210T142113_193947Z](../../data/standalone/recordings/20261210T142113_193947Z/) |

文件夹名称结尾的 `Z` 表示 UTC 时间；本地实验记录采用北京时间，日期/时刻可能与文件夹表面显示不同。

### 1.2 每段录像里面保存什么

| 文件/目录 | 内容 |
|---|---|
| `raw/*.png` | 按帧保存的无损原始图像；目前录像不是单个 MP4 |
| `frames.csv` | 帧号、时间戳、原图路径、校验值，以及录制时每帧的数量/耗时等信息 |
| `displacements.csv` | 录制时所用算法的逐点坐标、有效标志、相对参考点位移 |
| `candidates.csv` | 录制时所用检测器的候选点坐标 |
| `events.csv` | 按 1/2 等操作的原始事件记录；后来的视觉边界另存，不覆盖此文件 |
| `config.yaml`、`metadata.json` | 本段配置、采集信息、图像几何等 |
| `reference.png`、`reference.npz`、`reference_px.npy` | 编号参考图、参考数据和参考点坐标 |
| `initial_tracker.npz` | 开始录制前的追踪/滤波状态，用于公平重放 |
| `intrinsics.yaml` | 本段使用的相机标定参数 |
| `source/` | 录制时相关源码快照 |

### 1.3 两段探索试录（不混入十三段正式结果）

| 试录 | 原始录像 | 分析输出 |
|---|---|---|
| 开关灯/外部照明切换 L01 | [20261209T143211_067414Z](../../data/standalone/recordings/20261209T143211_067414Z/) | [L01_pilot_20261209](results/L01_pilot_20261209/) |
| 灯带横转竖、局部阴影 | [20261209T173020_565935Z](../../data/standalone/recordings/20261209T173020_565935Z/) | [direction_pilot_20261210](results/direction_pilot_20261210/)、[早期自适应对比](results/direction_adaptive_20261210_b31_c5/) |

### 1.4 LD01 大位移实验

- [正式实验记录与录像登记表](2026-12-13_LD01_formal.md)含慢移、快移各 5 段。正式编号为 LD01-S-1 至 LD01-S-5、LD01-F-1 至 LD01-F-5。[干扰与往返边界](results/automatic_20261213/boundaries/)和[分阶段指标](results/automatic_20261213/summary/all_and_phases.csv)已归档。
- [试录方案及布置](2026-12-13_large_displacement_pilot.md)、[两段试录结果与录像链接](2026-12-13_LD01_results.md)、[试录分析归档](results/LD01_pilot/)。LD01-S、LD01-F 两段探索试录单独保存，不计入正式样本。

## 2. 算法处理录像后的输出地址

处理输出是逐帧/逐点数据表、指标 JSON 和对比摘要；没有自动为每一段额外生成完整的带追踪圈 MP4。可视化目录中的 PNG/PDF 是另外生成的展示材料。

| 数据范围 | 输出总目录（相对项目根目录） |
|---|---|
| 全部 23 段正式录像，两种方法，含模块计时 | [docs/experiments/results/automatic_20261213/](results/automatic_20261213/) |
| 四段开发：DS01-1/2、P01-1/2 | [docs/experiments/results/adaptive_development_20261211_b31_c5/](results/adaptive_development_20261211_b31_c5/) |
| 六段留出：DS01-3/4/5、P01-3/4/5 | [docs/experiments/results/adaptive_holdout_20261212_b31_c5/](results/adaptive_holdout_20261212_b31_c5/) |

在对应总目录后加实验编号，再加方法名：

```text
<输出总目录>/<实验编号>/baseline/    # 原算法离线重放
<输出总目录>/<实验编号>/adaptive/    # 自适应阈值离线重放
```

例如 DS01-3 新方法的逐点输出：

```text
docs/experiments/results/adaptive_holdout_20261212_b31_c5/DS01-3/adaptive/tracks.csv
```

| 文件 | 保存内容 |
|---|---|
| 方法目录下 `tracks.csv` | 全部帧、全部 marker 的坐标、有效标志和位移 |
| 方法目录下 `frames.csv` | 每帧有效点数、候选数及离线追踪平均耗时 |
| 方法目录下 `candidates.csv` | 每帧检测到的候选位置 |
| 方法目录下 `metrics.json` | 该方法全段及阶段自动指标、耗时分布 |
| 实验编号目录下 `comparison.json` | 两种方法完整对比、参数、三轮计时、环境和来源校验、原算法重放差异 |
| 实验编号目录下 `summary.csv`、`report.txt` | 该段自动对比的简表与可读摘要 |
| 留出总目录下 `freeze.json`、`frozen_code/` | 留出重放前保存的参数/实现校验和源码副本 |

注意：`baseline/tracks.csv` 是离线重放；原录像里的 `displacements.csv` 是录制时输出，名称相近但来源不同。两者的细小坐标差异已记录，不能混淆。

## 3. 人工标注保存在哪里；六段是否已经归档

### 3.1 网页自动保存的工作目录

都在原始录像的同级目录，文件夹名称增加后缀：

```text
data/standalone/recordings/<录像文件夹名>_review/                  # 原算法核对
data/standalone/recordings/<录像文件夹名>_review_adaptive_b31_c5/ # 新算法核对
```

每个工作目录包含 `annotations.json`、`annotations.csv`、`report.json`、`report.txt`。其中 `annotations.json` 保存抽样帧、编号对应的分类、可选中心以及来源指纹，是续标的重要文件。网页每次保存后会更新这些文件。

### 3.2 已归档、可随 Git 提交的人工结果

| 范围 | 归档位置 |
|---|---|
| 原算法十三段（330 帧、6600 个点帧） | [original_tracking_20261211/](results/original_tracking_20261211/)；每段内为 `annotations.json/csv`、`report.json/txt` |
| 新算法四段开发（120 帧、2400 个点帧，含中心） | [adaptive_reviewed_20261212_corrected/](results/adaptive_reviewed_20261212_corrected/)；使用修正版 |
| 新算法六段留出（180 帧、3600 个点帧，不要求中心） | [adaptive_holdout_reviewed_20261212/](results/adaptive_holdout_reviewed_20261212/) |

**六段留出的逐条标签均在下面，不只是把正确率写进了报告：**

| 实验 | 已归档分类数 | 正确 / 漏跟 | 原始标签快照 | 重算人工报告 |
|---|---:|---|---|
| DS01-3 | 600 | 600 / 0 | [adaptive_annotations.json](results/adaptive_holdout_reviewed_20261212/DS01-3/adaptive_annotations.json) | [adaptive_human_report.json](results/adaptive_holdout_reviewed_20261212/DS01-3/adaptive_human_report.json) |
| DS01-4 | 600 | 600 / 0 | [adaptive_annotations.json](results/adaptive_holdout_reviewed_20261212/DS01-4/adaptive_annotations.json) | [adaptive_human_report.json](results/adaptive_holdout_reviewed_20261212/DS01-4/adaptive_human_report.json) |
| DS01-5 | 600 | 600 / 0 | [adaptive_annotations.json](results/adaptive_holdout_reviewed_20261212/DS01-5/adaptive_annotations.json) | [adaptive_human_report.json](results/adaptive_holdout_reviewed_20261212/DS01-5/adaptive_human_report.json) |
| P01-3 | 600 | 591 / 9 | [adaptive_annotations.json](results/adaptive_holdout_reviewed_20261212/P01-3/adaptive_annotations.json) | [adaptive_human_report.json](results/adaptive_holdout_reviewed_20261212/P01-3/adaptive_human_report.json) |
| P01-4 | 600 | 576 / 24 | [adaptive_annotations.json](results/adaptive_holdout_reviewed_20261212/P01-4/adaptive_annotations.json) | [adaptive_human_report.json](results/adaptive_holdout_reviewed_20261212/P01-4/adaptive_human_report.json) |
| P01-5 | 600 | 583 / 17 | [adaptive_annotations.json](results/adaptive_holdout_reviewed_20261212/P01-5/adaptive_annotations.json) | [adaptive_human_report.json](results/adaptive_holdout_reviewed_20261212/P01-5/adaptive_human_report.json) |

每段同目录还保存：

- `adaptive_review_rows.csv`：新方法每个抽样帧、每个编号的分类和输出坐标；六段没有中心字段数值。
- `baseline_annotations.json`、`baseline_review_rows.csv`、`baseline_human_report.json`：同一批原算法抽样结果，便于直接配对比较。
- `evaluation.json`：该段全部自动指标、人工指标、恢复、耗时和边界敏感性。
- `comparison_snapshot.json`：算法对比输出及参数来源副本。

六段未标中心符合预设方案，不需要补标才能完成评估。所有中心距离的缺失值保留为空/null，而不是 0。

## 4. 各实验记录和报告写了什么

所有下列 Markdown 文件都位于：

```text
/home/mayisang/projects/TacThruSensor/docs/experiments/
```

### 4.1 采集条件和过程记录：回答“实验怎么做的”

| 记录文件 | 主要内容 |
|---|---|
| [2026-12-09_B01_baseline.md](2026-12-09_B01_baseline.md) | 正常静止条件、白纸/灯距/照明、内部 LED、相机控制快照、布置照片、三段录像登记、静止确认、原算法指标及旧测试清理登记 |
| [2026-12-10_dynamic_shadow_protocol.md](2026-12-10_dynamic_shadow_protocol.md) | 灯带横向/竖向/左移/右移四种姿态、照片与相机状态、原定录制流程、五段实际时长和目录、开发/留出划分、完整性检查、原始按键偏差及视觉边界修订、原算法汇总 |
| [2026-12-10_P01_finger_press.md](2026-12-10_P01_finger_press.md) | 手指操作布置与相机状态、六次采集中删除一段废样的登记、五段保留录像、按压与按键时刻偏差、P01-2 初始角部阴影/持续漏跟、重放坐标差异、视觉边界修订、原算法汇总 |

这些采集记录保留当时的计划和观察。旧段落中的“待核对/后续安排”是历史状态；算法当前结果请看下面的最终评估报告。

### 4.2 指标报告：回答“效果怎么样”

| 报告文件 | 范围与已展示内容 |
|---|---|
| [2026-12-11_original_tracking_results.md](2026-12-11_original_tracking_results.md) | 原算法十三段正式数据：有效性、人工正确/漏跟、阶段结果、恢复与连续丢失、耗时、B01 静止波动、开发/留出分组 |
| [2026-12-12_adaptive_reviewed_results.md](2026-12-12_adaptive_reviewed_results.md) | 四段开发的新旧配对结果：正确/漏跟、有效性、全点有效帧、丢失、恢复、耗时/候选数、人工中心辅助指标及 DS01-1 第20帧修正 |
| [2026-12-12_adaptive_holdout_results.md](2026-12-12_adaptive_holdout_results.md) | 六段留出最终结果：逐段及分组人工正确/漏跟、程序有效性、连续性/恢复、耗时、残留按压失效、与开发结果分别解释、归档与提交状态快照 |
| [2026-12-12_midterm_and_paper_summary.md](2026-12-12_midterm_and_paper_summary.md) | 当前整体成果、数据/工具/方法、开发与留出主要结论、局限、中期报告文字、论文结构及大位移/光流后续思路 |

**报告正文是主要结果摘要。** 例如全点失效率、每个 marker 的每次丢失起止、全部候选数分布、每一阶段的中位数/P95等，不一定在正文逐项铺开；这些内容在第5节的完整指标文件中。

### 4.3 历史探索与操作说明

| 文件 | 内容及用途 |
|---|---|
| [2026-12-09_L01_lighting_protocol.md](2026-12-09_L01_lighting_protocol.md) | 最初外部照明切换实验方案；不是最终 DS01 动态阴影协议 |
| [2026-12-09_L01_pilot.md](2026-12-09_L01_pilot.md) | 开关灯试录：亮度变化、瞬态失效、按键偏差、诊断窗口和后续判断 |
| [2026-12-10_direction_pilot.md](2026-12-10_direction_pilot.md) | 灯带横转竖试录：持续阴影、逐点失效/候选诊断、代表帧和曲线 |
| [2026-12-10_direction_adaptive_comparison.md](2026-12-10_direction_adaptive_comparison.md) | 自适应阈值早期试录比较；尚未人工核对时的自动结果，不能替代正式最终结果 |
| [2026-12-11_adaptive_development.md](2026-12-11_adaptive_development.md) | 四段正式开发录像第一次算法对比，保留当时状态 |
| [2026-12-11_progress_report.md](2026-12-11_progress_report.md) | 12月11日阶段汇报；最新状态以12月12日总结和留出报告为准 |
| [2026-12-12_holdout_review.md](2026-12-12_holdout_review.md) | 六段核对入口、无需中心的约定、冻结方案、Git操作；已补完成状态链接 |

## 5. 完整指标地址：要查全量数值就看这里

### 5.1 自动评估和人工核对归档

最新[全量自动评估](results/automatic_20261213/summary/)按录像编号保存完整的 `<ID>.json`。查追踪效果用[分阶段表](results/automatic_20261213/summary/all_and_phases.csv)、[分组表](results/automatic_20261213/summary/groups.csv)、[恢复表](results/automatic_20261213/summary/recovery.csv)和[大位移匹配诊断](results/automatic_20261213/summary/matching.csv)。查效率用[普通重放耗时](results/automatic_20261213/summary/timing.csv)、[分模块耗时](results/automatic_20261213/summary/modules.csv)和[分模块组统计](results/automatic_20261213/summary/module_groups.csv)。人工指标继续查以下历史归档。

| 范围 | 完整目录（相对项目根目录） |
|---|---|
| 原算法十三段 | [docs/experiments/results/original_tracking_20261211/](results/original_tracking_20261211/) |
| 四段开发的新旧方法配对 | [docs/experiments/results/adaptive_reviewed_20261212_corrected/](results/adaptive_reviewed_20261212_corrected/) |
| 六段留出的新旧方法配对 | [docs/experiments/results/adaptive_holdout_reviewed_20261212/](results/adaptive_holdout_reviewed_20261212/) |

原算法归档的总表叫 `all_recordings.csv` 和 `phases.csv`；后两个新旧配对归档把全段/各阶段合并为 `all_and_phases.csv`。

### 5.2 想查哪个指标，对应打开哪个文件

下表中的相对文件名，默认接在“开发修正版”或“留出最终版”目录后；`<ID>` 替换成例如 `DS01-3`。

| 指标 | 汇总/明细位置 |
|---|---|
| 程序有效率、全点有效帧率、全点失效帧率，有效/无效点帧数 | `all_and_phases.csv`；完整分布在 `<ID>/evaluation.json` 的 `methods.<方法>.automatic.<阶段>` |
| 每帧有效点数、逐帧候选数 | 第2节算法输出里的 `<ID>/<方法>/frames.csv`；分布在 `evaluation.json` 的 `valid_count`、`candidates` |
| 丢失次数、最长丢失帧数/时间 | `all_and_phases.csv`、`per_marker.csv` |
| 每次丢失事件的起止帧、持续时间、窗口边界标志 | `<ID>/evaluation.json` 的 `automatic.<阶段>.any_marker_invalid.loss_episodes` 及 `per_marker` 各点的 `loss_episodes`（位于对应方法内） |
| 干扰后恢复起点、连续5帧确认时间、之后是否持续有效、最终持续恢复时间 | `recovery.csv`；完整结果在 `evaluation.json` 的 `methods.<方法>.recovery` |
| 检测＋追踪、预处理、合计耗时的均值/中位数/P95/最大值 | `all_and_phases.csv` 中 `whole_clip_offline_*`；完整计时在 `evaluation.json` 的 `methods.<方法>.timing` 和算法输出的 `comparison.json` |
| 候选数分布、低于/超过20个的帧比例、零候选帧比例 | `evaluation.json` 的 `automatic.<阶段>.candidates`；部分常用值在 `all_and_phases.csv` |
| 相对参考点位移分布 | `evaluation.json` 的 `automatic.<阶段>.valid_displacement_from_reference_px`；逐点坐标/位移在算法输出 `tracks.csv` |
| 相邻有效帧位置变化 | `per_marker.csv` 的 `consecutive_valid_step_*`；全部分位数在 `evaluation.json` 各点的 `consecutive_valid_step_px` |
| 人工正确率、错跟率、漏跟率、有效输出中正确比例、排除/未核对比例 | `all_and_phases.csv`；完整统计在 `<ID>/adaptive_human_report.json` 或 `baseline_human_report.json` |
| 人工不可见却程序有效的数量和比例 | 两种方法各自的 `*_human_report.json`，字段 `invisible_but_program_valid*` |
| 每一条人工分类 | `<ID>/*_annotations.json` 和 `*_review_rows.csv` |
| 原→新类别变化（漏跟→正确、正确→错跟等） | `paired_human_transitions.json`，按同帧同编号配对 |
| 干扰中/后相对干扰前的下降百分点 | `all_and_phases.csv` 的 `human_correct_drop_from_pre_pp`、`program_valid_drop_from_pre_pp` |
| 多次录像的组均值、录像间样本标准差 | `groups.csv`、`summary.json`；开发与留出分别计算 |
| 人工中心距离均值、RMSE、中位数、P95、最大值、新旧共同有效点配对差异 | **仅四段开发**：`localization_auxiliary.csv`、`<ID>/adaptive_human_report.json` 的 `localization`；逐点 dx/dy/距离在 `adaptive_review_rows.csv` |
| 视觉起止边界改变几帧时，有效率的范围 | `<ID>/evaluation.json` 的 `methods.<方法>.boundary_sensitivity` |
| 静止位置 RMS 波动 | [B01 两种方法逐点表](results/automatic_20261213/summary/stationary.csv)、[逐段表](results/automatic_20261213/summary/stationary_clips.csv)和[原算法历史汇总](results/B01/summary.csv) |
| 采集端主机读帧率、帧间隔、写入耗时、写入超时比例 | 原算法正式归档 `<ID>/evaluation.json` 中 `all.performance`，以及原录像 `frames.csv`；不作为新算法离线速度 |

后两个配对归档中的阶段名为 `whole`（全段）、`before`（前）、`intervention`（中）、`after`（后）；方法名为 `baseline` / `adaptive`。原算法单独归档使用 `all` / `phases` 等结构，不能把 JSON 路径机械混用。

新旧配对归档还有 `provenance.json`、`artifact_sha256.json` 等校验文件，用于确认指标来源和文件未改变，不是额外的追踪效果指标。

### 5.3 目前没有的指标，避免把空值当作零

- 六段留出未标中心，所以没有该六段的定位误差数值；四段开发的中心指标仍完整保留。
- LD01 尚未进行人工抽样核对，B01 的自适应方法也只做了自动评估。
- 没有连续身份真值，因此未提供严格 ID-switch/MOTA；没有候选级真值，因此未提供检测器精确率/召回率。
- 相机控制文件是查询时的快照，没有逐帧曝光或力传感真值。
- 所有比例与有效恢复都有对应口径：程序 valid 不等于人工正确；没有失效时恢复时间为不适用，不填 0。

## 6. 照片、相机快照与干扰阶段边界

| 资料 | 地址与内容 |
|---|---|
| 实验布置照片和相机状态 | [docs/experiments/assets/](assets/) |
| B01相机状态 | [2026-12-09_B01_camera_controls.txt](assets/2026-12-09_B01_camera_controls.txt) |
| DS01相机状态 | [DS01_camera_controls_20261210_214502.txt](assets/DS01_camera_controls_20261210_214502.txt) |
| P01相机状态 | [P01_camera_controls_20261210_223743.txt](assets/P01_camera_controls_20261210_223743.txt) |
| 已校正的视觉干扰起止、相对按键偏移、判读范围 | [results/visual_boundaries/README.md](results/visual_boundaries/README.md)；每段 `<ID>.json`；[manifest.json](results/visual_boundaries/manifest.json) 保存编号→录像对应关系 |
| DS01采集完整性与历史抽样登记 | [results/DS01/](results/DS01/) |
| P01采集完整性、废样删除和重放差异 | [results/P01/](results/P01/) |

正式评估按 `visual_boundaries/<ID>.json` 分阶段。采集记录里的按键时间和更早的抽样登记保留历史意义；当前抽样帧以归档 `*_annotations.json` 中的 `plan` 为准。

## 7. 可视化、历史版本和优先阅读顺序

| 内容 | 地址/版本说明 |
|---|---|
| 给学长的三页阶段 PDF | [TacThru_阶段汇报_2026-12-12.pdf](results/progress_visuals_20261212/TacThru_阶段汇报_2026-12-12.pdf)；只展示四段开发结果，是六段核对完成前的历史快照，其中待完成状态不要当作现在状态 |
| 单页图片及逐页讲解 | [progress_visuals_20261212/README.md](results/progress_visuals_20261212/README.md) |
| 四段开发正确率/漏跟对比图 | [human_comparison.png](results/adaptive_reviewed_20261212_corrected/human_comparison.png) |
| 四段开发全段有效点数曲线 | [adaptive_validity_timeline.png](results/adaptive_development_20261211_b31_c5/adaptive_validity_timeline.png) |
| 中心标注修正前的旧归档 | [adaptive_reviewed_20261212/](results/adaptive_reviewed_20261212/)：历史备份，不作为当前中心指标来源 |
| 当前四段开发修正版 | [adaptive_reviewed_20261212_corrected/](results/adaptive_reviewed_20261212_corrected/)：日常使用此目录 |
| 中心交换审计与修正前备份 | [center_correction_20261212_DS01-1_frame20/](results/center_correction_20261212_DS01-1_frame20/) |

建议顺序：先读 [项目总结](2026-12-12_midterm_and_paper_summary.md)，再读 [开发结果](2026-12-12_adaptive_reviewed_results.md) 和 [六段留出结果](2026-12-12_adaptive_holdout_results.md)；需要作图/制表时读取对应 CSV；需要追溯某个点和某一帧时读取 JSON、逐点 CSV 及原始 PNG。

## 8. 打开与保存提示

在 WSL 中打开实验记录文件夹：

```bash
cd /home/mayisang/projects/TacThruSensor/docs/experiments
explorer.exe .
```

原录像和网页工作标注需要单独备份，不能仅靠 GitHub 恢复原图。`docs/experiments/results/` 已归档的人工标签和完整指标可随仓库保存，但不包含所有原始图像。

本索引创建时，本地最新提交仍为 `dfce70c`；本轮六段人工最终归档、相关报告和本索引尚在待提交内容中。上传状态会随后续提交变化，不能将文档里的历史状态当作永久状态。

2026-12-13 更新：本地最新提交已为 `5da220a`（完成六段留出录像人工核对并归档最终评估结果），包含上述归档。本次新增代码索引是另一次文档修改，本次未重新查询远端上传状态。

## 9. 代码索引：采集、算法、评估、人工核对和图表

以下按当前工作目录中的实际实现整理。`scripts/` 通常是命令行入口，`utils/` 是入口调用的功能实现，`cfg/` 是参数，`tests/` 是验证代码。这里同时列出研究过程中新增的工具和沿用、修改的基础代码，不能把全部文件都算作从零新增。

### 9.1 最常用的入口

| 要找什么 | 首先看哪个文件 |
|---|---|
| 打开实时追踪窗口，按 R 开始/停止记录 | [scripts/sensor_live.py](../../scripts/sensor_live.py) |
| 实际保存原始图像、逐帧数据及事件 | [utils/sensor_recording.py](../../utils/sensor_recording.py) |
| 原方法的固定阈值检测、点匹配和滤波 | [utils/proc_utils.py](../../utils/proc_utils.py) |
| 新方法的局部自适应阈值检测 | [utils/sensor_adaptive_detection.py](../../utils/sensor_adaptive_detection.py) |
| 用同一录像比较原、新方法 | [scripts/compare_adaptive_recording.py](../../scripts/compare_adaptive_recording.py) |
| 单段录像的自动评估 | [scripts/evaluate_recording.py](../../scripts/evaluate_recording.py) |
| 按实验编号启动人工核对 | [scripts/review_experiment.py](../../scripts/review_experiment.py) |
| 汇总人工核对后的两种方法指标 | [scripts/summarize_adaptive_reviews.py](../../scripts/summarize_adaptive_reviews.py) |

### 9.2 相机、参考点和录像保存

| 文件 | 关键入口 / 作用 |
|---|---|
| [scripts/sensor_live.py](../../scripts/sensor_live.py) | 实时采集主程序。调用相机、预处理、检测、匹配、滤波及显示；处理 R 录制开关、1/2 干扰事件、Q 退出；把每帧数据交给 `ExperimentRecorder`。 |
| [utils/sensor_recording.py](../../utils/sensor_recording.py) | `ExperimentRecorder` 负责创建录像目录、写入原始 PNG、帧/轨迹/候选点 CSV、事件、元数据、参考点及追踪初始状态；`source_snapshot` 保存相关源码快照。 |
| [utils/sensor_io.py](../../utils/sensor_io.py) | `SensorConfig` 读取配置；`SensorCamera` 打开相机；`FramePreprocessor` 处理去畸变等公共预处理；`make_detector` 创建原方法检测器。 |
| [scripts/capture_reference.py](../../scripts/capture_reference.py) | 采集并保存参考点的命令行入口。 |
| [utils/sensor_reference.py](../../utils/sensor_reference.py) | `ReferenceCollector` 及参考点保存、读取功能，为 marker 编号和位移计算提供初始位置。 |
| [utils/sensor_ui.py](../../utils/sensor_ui.py) | 显示 marker、位移箭头和预览等界面功能。此文件保留的 `DisplacementRecorder` 不是当前实时窗口保存完整原始 PNG 录像的入口。 |
| [cfg/sensor/standalone.yaml](../../cfg/sensor/standalone.yaml) | 当前独立采集配置：设备、分辨率、帧率请求、marker 数量、检测参数、匹配距离、参考点及输出路径。当前为20个 marker、匹配距离参数10像素；实际采集帧率以录像时间戳为准。 |
| [cfg/sensor/intrinsics_rational.yaml](../../cfg/sensor/intrinsics_rational.yaml) | 相机内参和畸变参数，供公共预处理使用。 |

保存的是相机读取后的原始图像，尚未叠加圆圈、编号或箭头，之后可以反复离线运行不同算法。按 R 开始录制时保存当时的追踪状态，并不重新初始化追踪。停止录制会结束数据写入，**不会自动运行后面的全部评估与多段汇总程序**。

### 9.3 原算法和改进算法

| 文件 / 函数或类 | 负责的阶段 |
|---|---|
| [utils/proc_utils.py](../../utils/proc_utils.py)：`get_default_tacthru_tracker` | 原检测方法：灰度化、固定阈值处理（默认阈值200，TOZERO）、归一化，再用 blob 检测及面积、形状等条件筛选候选点。 |
| 同文件：`match_keypoints` | 将候选点与各 marker 的已有位置进行距离约束下的一对一匹配。距离门限决定哪些匹配允许被接受。 |
| 同文件：`KeypointsKFProcessor` | 维护 marker 身份、有效标记和滤波位置，计算相对初始参考点的位移；未匹配时保留的位置不等于有效检测。 |
| 同文件：`marker_lexsort`、`keypoints_to_array` | 参考点排序及检测结果转换等辅助功能。 |
| [utils/sensor_adaptive_detection.py](../../utils/sensor_adaptive_detection.py)：`make_adaptive_detector` | 新检测方法：灰度化后使用局部高斯自适应阈值，再使用 blob 检测及相应筛选。当前研究参数为 `block_size=31`、`c=5`。 |
| [scripts/compare_adaptive_recording.py](../../scripts/compare_adaptive_recording.py)：`compare_recording` | 读取同一份录像，分别运行 baseline 和 adaptive，保存两套逐帧输出、指标及比较结果。 |

**当前改进主要发生在检测阶段，原、新方法共用匹配和滤波核心。** 离线比较从相同的已保存追踪初始状态开始，按顺序处理全部帧，之后才按阶段统计。实时采集默认使用原方法。LD01 使用 `--detector adaptive`，录制时的轨迹与候选来自自适应检测器，具体模式见各段 `metadata.json`。光流和大位移专项改进尚未实现。

### 9.4 自动评估、完整性检查和时间开销

| 文件 | 关键入口 / 计算内容 |
|---|---|
| [scripts/check_recording.py](../../scripts/check_recording.py) | `check_recording` 检查图像与表格完整性；可选择回放核对，检查保存的数据能否复现。 |
| [scripts/evaluate_recording.py](../../scripts/evaluate_recording.py) | `evaluate_recording` 是单段原始录像自动评估入口，读取录制时保存的数据；支持静止时间段、连续稳定帧数及回放检查等选项。 |
| [utils/sensor_evaluation.py](../../utils/sensor_evaluation.py) | `evaluate_tables` 汇总有效率、全点有效/失效、候选点、耗时等；`loss_episodes` 统计连续丢失；`recovery_metrics` 根据事件统计恢复；`stationary_metrics` 计算指定静止时间段的位置波动；`distribution` 给出均值、P50、P95、最大值等分布摘要。 |
| [utils/experiment_metrics.py](../../utils/experiment_metrics.py) | `recorded_window` 计算指定帧区间的完整指标，包括逐 marker 位移、相邻有效帧位置变化等；`recovery_after_boundary` 根据实际干扰结束边界计算恢复和恢复后持续有效情况。 |
| [scripts/compare_adaptive_recording.py](../../scripts/compare_adaptive_recording.py) | 在同一录像上重新运行两种方法，输出各自 `frames.csv`、`tracks.csv`、`candidates.csv`、`metrics.json`，以及 `comparison.json`、`summary.csv`、`report.txt`；也负责重复计时和来源核验。 |

单段评估中的按键事件时间与正式汇总采用的实际干扰帧边界要区分：正式实验边界配置位于 [visual_boundaries/](results/visual_boundaries/)。自动有效率表示程序认为有效的比例，真实正确率仍需人工核对。

两种方法的离线时间比较默认重复3次、使用单 OpenCV 线程并交替方法顺序。报告分别列检测/匹配/滤波耗时及公共预处理耗时；这些不是包含相机读取、PNG解码和网页显示的端到端实时速度。具体归档采用的计时参数和范围以对应 `comparison.json` 为准。

### 9.5 抽样、网页人工核对和中心点辅助指标

| 文件 | 关键入口 / 作用 |
|---|---|
| [scripts/review_experiment.py](../../scripts/review_experiment.py) | 根据 DS01、P01 等实验编号找到录像、阶段边界和算法输出，选择原方法或新方法并启动核对。开发集和留出集指向各自输出目录。 |
| [scripts/review_recording.py](../../scripts/review_recording.py) | 本地网页服务入口，提供帧图像、参考图、标注读写和报告；`ReviewImages` 负责生成与算法坐标一致的图像。 |
| [utils/sensor_review.py](../../utils/sensor_review.py) | `visual_phase_plan` 按实际阶段生成5/20/5抽样计划，干扰内分散覆盖时间区间；`ReviewSession` 管理计划、已保存标注、续标和来源检查；`metrics` 计算人工核对结果；`localization_metrics` 计算真实中心标注的定位误差。 |
| [utils/review_ui.html](../../utils/review_ui.html) | 浏览器界面：参考图与当前帧、marker 选择、正确/漏跟等判断、真实中心点击、缩放及保存状态提示。 |

原、新方法使用相同抽样帧，标注分别保存，原标注不会因为切换新方法而被覆盖。标注通过网页操作保存到本地文件，可以续标；应以页面保存成功提示为准。中心点是可选的辅助信息：四段开发录像已标中心，六段留出录像只做人工核对判断，不要求补中心。没有中心标注时，定位误差应保持缺失，不能解释成0像素。

### 9.6 多段指标汇总、归档和汇报图表

| 文件 | 输入、输出与用途 |
|---|---|
| [scripts/summarize_tracking_experiments.py](../../scripts/summarize_tracking_experiments.py) | 汇总原方法的 B01、DS01、P01 录像与人工核对；归档来源和标签，输出整段、分阶段、逐 marker、恢复及分组指标。对应结果见 [original_tracking_20261211/](results/original_tracking_20261211/)。 |
| [scripts/benchmark_tracking.py](../../scripts/benchmark_tracking.py) | 按正式清单重放两种算法，使用 `--profile` 单独测各模块耗时。 |
| [scripts/summarize_tracking_benchmark.py](../../scripts/summarize_tracking_benchmark.py) | 校验计时前后输出，汇总自动指标、组间比较和 LD01 匹配诊断。[实验方法与复现命令](2026-12-13_automatic_benchmark.md) |
| [scripts/summarize_adaptive_reviews.py](../../scripts/summarize_adaptive_reviews.py) | `summarize` 汇总两种方法的自动指标、人工标签和辅助定位误差，支持 development / holdout；`paired_labels` 对照同一点帧的判断变化，`paired_center_difference` 比较中心误差。输出完整 CSV/JSON、来源记录及人工标注归档。当前结果见 [开发修正版](results/adaptive_reviewed_20261212_corrected/) 和 [六段留出归档](results/adaptive_holdout_reviewed_20261212/)。 |
| [scripts/build_progress_visuals.py](../../scripts/build_progress_visuals.py) | `extract`、`build` 生成汇报用实例图、正确率和耗时比较图，以及三页 PDF；输出见 [progress_visuals_20261212/](results/progress_visuals_20261212/)。 |

现有三页汇报以四段开发结果为主，属于当时的汇报快照；不能因为六段留出标注已完成，就认为旧 PDF 已自动更新成全部十段的最终图表。实验报告 Markdown 也不是停止录制后自动全部重写，指标归档与文字报告需分别整理。

### 9.7 从录制到汇总的调用关系

```text
实时采集：scripts/sensor_live.py
  ├─ utils/sensor_io.py：相机和公共预处理
  ├─ utils/proc_utils.py：原检测、匹配、滤波
  ├─ utils/sensor_ui.py：窗口和箭头
  └─ utils/sensor_recording.py：保存 PNG、CSV、事件及初始状态

保存的录像
  ├─ scripts/check_recording.py：完整性 / 回放核对
  ├─ scripts/evaluate_recording.py → utils/sensor_evaluation.py：原记录自动评估
  └─ scripts/compare_adaptive_recording.py：两种方法离线比较
       ├─ utils/proc_utils.py：原检测 + 共用匹配和滤波
       └─ utils/sensor_adaptive_detection.py：新检测

录像 + 原/新方法输出 + 实际阶段边界
  └─ scripts/review_experiment.py → scripts/review_recording.py
       ├─ utils/sensor_review.py：抽样、标注持久化、人工指标
       └─ utils/review_ui.html：人工操作界面

完整自动数据 + 人工核对结果
  ├─ scripts/summarize_tracking_experiments.py：原方法汇总
  ├─ scripts/summarize_adaptive_reviews.py：两方法配对汇总
  │    └─ utils/experiment_metrics.py：分阶段和恢复等完整指标
  └─ scripts/build_progress_visuals.py：阶段汇报图表
```

### 9.8 配套说明与验证代码

使用说明：[独立采集说明](../standalone_sensor_zh.md)、[录像与评估说明](../recording_zh.md)、[自适应方法人工核对说明](../adaptive_review_zh.md)。独立采集说明中的早期示例参数可能与当前配置不同，例如 marker 数量应以当前配置及实际参考点为准。

| 验证文件 | 对应模块 |
|---|---|
| [tests/test_standalone_sensor.py](../../tests/test_standalone_sensor.py) | 独立采集、配置、参考点和基础追踪相关行为 |
| [tests/test_sensor_recording.py](../../tests/test_sensor_recording.py) | 录像保存与数据一致性 |
| [tests/test_sensor_evaluation.py](../../tests/test_sensor_evaluation.py) | 自动评估指标 |
| [tests/test_experiment_metrics.py](../../tests/test_experiment_metrics.py) | 分阶段指标和恢复统计 |
| [tests/test_sensor_adaptive_detection.py](../../tests/test_sensor_adaptive_detection.py) | 自适应检测器 |
| [tests/test_sensor_review.py](../../tests/test_sensor_review.py) | 抽样、人工核对、保存及中心指标 |
| [tests/test_adaptive_review_summary.py](../../tests/test_adaptive_review_summary.py) | 两方法人工结果汇总 |

本次只补充代码索引，没有修改采集、检测、追踪、评估或标注逻辑。
