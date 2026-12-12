# 自适应算法人工核对与中心定位误差

本轮四段开发录像的核对对象为 `adaptive_development_20261211_b31_c5` 中的新算法轨迹。原算法人工核对目录 `_review` 保留；新标注写入录像旁独立的 `_review_adaptive_b31_c5` 目录。

2026-12-12 增加六段留出录像入口：DS01-3/4/5、P01-3/4/5 使用 `adaptive_holdout_20261212_b31_c5` 中的冻结参数输出。留出核对只要求分类，不要求点击中心；下文的自动进入标中心及中心完成要求仅适用于四段开发录像。详见[留出核对命令和版本保存说明](experiments/2026-12-12_holdout_review.md)。

## 启动

先进入项目目录，再逐条运行。每次使用终端打印的完整网址打开浏览器；完成或暂停一段后在终端按 Ctrl+C，再运行下一条。

```bash
cd /home/mayisang/projects/TacThruSensor
.venv/bin/python scripts/review_experiment.py DS01-1 --method adaptive
.venv/bin/python scripts/review_experiment.py DS01-2 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-1 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-2 --method adaptive
```

每段直接复制原 `annotations.json` 的抽样计划，帧号及阶段完全相同，仍为干扰前 5 帧、干扰中 20 帧、干扰后 5 帧，共 30 帧、600 个点帧。只复制计划，不复制旧的人工判断或中心。再次运行同一命令可续标，不会重新抽帧。

六段留出录像的命令如下（每次只运行一条，完成后 Ctrl+C 再运行下一条）：

```bash
.venv/bin/python scripts/review_experiment.py DS01-3 --method adaptive
.venv/bin/python scripts/review_experiment.py DS01-4 --method adaptive
.venv/bin/python scripts/review_experiment.py DS01-5 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-3 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-4 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-5 --method adaptive
```

这六段只需逐点分类。不要勾选“标真实中心”；不点击中心也能完成任务。每段仍是 30 帧、600 个点帧，六段合计 180 帧、3600 个点帧。已有原算法分类不复制到新任务，避免把旧判断当作新结果。

## 如何操作

1. 看左侧参考图确认编号，在右图或下方编号按钮选择该点。
2. 按 1～5 分类：正确、跟错、可见但漏跟踪、不可见、待确认。有效点只能判断正确/跟错；无效但可见点判断漏跟踪。
3. 对正确、跟错、漏跟踪的点，工具会留在当前编号并进入“标真实中心”模式。在右图点击该物理黑点的真实中心，不能照着算法圆圈中心点击。保存后自动选下一个待核对点。
4. 看不清选不可见，身份无法确认选待确认；这两类不要求中心，也不计算定位误差。将已标中心的点改为这两类时，其中心会清除。
5. 点击不准时选回该编号，勾选“标真实中心”重新点击，或用“清除当前中心”。可以放大到 200%～300%，也可以取消显示追踪编号以减少遮挡。青色十字表示已保存的人工中心。

分类和中心每次提交均自动保存。右图上方会显示正在保存、已保存的帧号/编号/坐标，或具体错误；保存请求超过 15 秒会提示超时。重新打开已分类但未标中心的点时，会自动进入标中心模式。等待页面显示“已保存”、恢复可操作且无保存错误后可关闭；关闭网页不等于关闭终端服务。要结束服务，在对应终端按 Ctrl+C。新任务只有分类完成且所有已判断可见点的中心都补齐，才显示整体完成。Enter/“下一个未核对点”也会查找缺少中心的点。

## 定位距离怎么计算

人工中心为 `(gx, gy)`，算法滤波输出为 `(x, y)`：

```text
dx = x - gx
dy = y - gy
定位误差 e = sqrt(dx² + dy²)
平均定位误差 = mean(e)
定位 RMSE = sqrt(mean(e²))
```

单位是经过预处理后的原尺寸图像像素；界面缩放不改变统计单位。这是当前输出相对真实中心的定位误差，不是相对初始参考位置的运动位移。

- “正确”和“跟错”只要有人工中心、且程序有效，都纳入误差，避免只统计判断正确的点。
- 漏跟的保持位置不纳入有效定位误差；其距离单独保存为 `invalid_held_distance_px`，漏跟仍计入分类指标。
- 每个误差统计都给出样本量。只标部分中心时报告是部分样本统计，不能代表全部帧。
- 同一人工中心同时应用于原录像保存的原算法坐标。原/新配对定位统计只比较双方均有效的同一批点，并报告共同样本数；这样无需再次给原算法点击中心。此原算法位置来源为录制输出，不是本轮离线重放输出。
- 保留人工正确、错跟、漏跟比例；不根据点击误差自动设定分类阈值。

## 自动保存的文件

每段新核对目录中：

| 文件 | 内容 |
|---|---|
| `annotations.json` | 冻结抽样计划、新分类、人工中心、算法输出校验值、断点续标状态 |
| `annotations.csv` | 每个抽样点的算法坐标、人工中心、dx/dy、定位误差、无效保持位置距离及原算法误差 |
| `report.json` | 分类指标；整体、逐阶段、逐点的中心覆盖数及误差均值/RMSE/中位数/P95/最大值；双方有效点的配对比较 |
| `report.txt` | 中文摘要，随着每次操作更新 |

`status` 是分类完成状态，`center_status` 是中心完成状态，`review_complete` 是本次核对的整体完成状态。不可见或待确认即便已经核对，也不等于该点获得了中心真值。

底层入口 `scripts/review_recording.py` 支持 `--predictions`、`--sample-plan` 和 `--require-centers`，可用于后续其他参数版本。换算法输出必须使用新的核对目录；读取已有目录时会验证来源和抽样计划，防止混用结果。

## 本轮准备核验

2026-12-11 已准备 DS01-1/2、P01-1/2 四份空白新核对任务：逐项确认与旧计划相同、5/20/5 数量一致、新分类和中心均为空；原四份人工核对目录内文件的 SHA-256 均未改变。工具测试覆盖中心数值、误差分母、无效保持点排除、续标、来源隔离、HTTP 保存及上下文帧禁止写入；界面脚本检查覆盖分类后留在当前点、缩放坐标换算、中心保存后前进。
