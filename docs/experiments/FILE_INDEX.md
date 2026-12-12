# TacThru 实验文件与完整指标索引

核对日期：2026-12-12。本文件说明录像、算法输出、人工标注、实验记录、汇报材料及完整指标分别在哪里。

## 先回答三个问题

1. **六段留出人工标注已全部保存并归档。** DS01-3/4/5、P01-3/4/5 每段 600 条分类，共 3600 个点帧；正确 3550、漏跟 50，无待标、待确认、不可见或错跟。六份归档 `adaptive_annotations.json` 已与网页工作目录逐字节核对一致。
2. **报告正文没有逐项展开所有详细指标，这是汇总展示的安排，不是指标没有计算或丢失。** 正文保留主要表格、结论和局限；完整全段/阶段/逐点统计、分布、事件及来源保存在 CSV/JSON，下面给出对应位置。
3. **“本地保存/归档”与“上传 GitHub”分开。** 本索引和最新六段留出人工归档目前尚待提交；原始录像与网页工作目录被 Git 忽略。归档目录位于 `docs/experiments/results/`，可随代码提交。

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

### 1.1 十三段正式录像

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
| `displacements.csv` | 录制时原算法的逐点坐标、有效标志、相对参考点位移 |
| `candidates.csv` | 录制时原检测器的候选点坐标 |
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

## 2. 算法处理录像后的输出地址

处理输出是逐帧/逐点数据表、指标 JSON 和对比摘要；没有自动为每一段额外生成完整的带追踪圈 MP4。可视化目录中的 PNG/PDF 是另外生成的展示材料。

| 数据范围 | 输出总目录（相对项目根目录） |
|---|---|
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

### 5.1 三个主要归档目录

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
| 静止位置 RMS 波动 | **仅已评估的原算法 B01**：[B01汇总](results/B01/summary.csv)、[逐点表](results/B01/per_marker.csv)；原算法正式归档 `B01-1/2/3/evaluation.json` 中的 `stationary` |
| 采集端主机读帧率、帧间隔、写入耗时、写入超时比例 | 原算法正式归档 `<ID>/evaluation.json` 中 `all.performance`，以及原录像 `frames.csv`；不作为新算法离线速度 |

后两个配对归档中的阶段名为 `whole`（全段）、`before`（前）、`intervention`（中）、`after`（后）；方法名为 `baseline` / `adaptive`。原算法单独归档使用 `all` / `phases` 等结构，不能把 JSON 路径机械混用。

新旧配对归档还有 `provenance.json`、`artifact_sha256.json` 等校验文件，用于确认指标来源和文件未改变，不是额外的追踪效果指标。

### 5.3 目前没有的指标，避免把空值当作零

- 六段留出未标中心，所以没有该六段的定位误差数值；四段开发的中心指标仍完整保留。
- 新算法在 B01 正常静止录像上的完整对照及静止 RMS 仍未补做。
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
