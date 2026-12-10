# 独立的局部自适应阈值检测与离线对比

实验检测器位于 `utils/sensor_adaptive_detection.py`；入口为 `scripts/compare_adaptive_recording.py`。它们不接入实时追踪，不修改原 `make_detector`、原阈值检测、配置或录像。

## 方法

原方法按录像配置执行，当前为灰度图 → 固定阈值 200 的 TOZERO → 全图 min-max 归一化 → blob 检测。

新方法为灰度图 → Gaussian 局部自适应二值阈值 → blob 检测。默认邻域 31×31、C=5；每像素与其局部高斯加权均值减 C 比较。黑色标记、面积范围、惯性/圆度过滤、最小间距、有效图像 mask、检测 ROI 均沿用录像配置。没有额外形态学、对比度增强或参考位置约束。

匹配、10 px 门限及 Kalman 滤波仍调用原实现。两方法独立恢复录像开始时保存的 `kf_x`、`kf_cov`，沿用相同参考点及编号，逐帧处理同一段 PNG；不在诊断窗口起点重新初始化。该比较同时改变了阈值的局部性和输出形式（原 TOZERO 与新二值图），是两条检测预处理流程的比较，不是将其他因素全部控制后的阈值局部性消融。

方法依据：[OpenCV 自适应阈值说明](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)。31×31、C=5 为本轮先验选取的起始参数，不保证适用于所有传感器、分辨率、背景或运动。

## 运行

```bash
cd /home/mayisang/projects/TacThruSensor
OUTPUT="docs/experiments/results/adaptive_run_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python scripts/compare_adaptive_recording.py \
  data/standalone/recordings/20261209T173020_565935Z \
  --output "$OUTPUT" \
  --block-size 31 --c 5 --repeats 3 \
  --window before 0 5 \
  --window uneven 10 20 \
  --window after 25 30
```

不需要相机。输出须为原录像之外的新目录，拒绝覆盖。`--window NAME START END` 可重复，采用相对首帧的 `[START,END)` 秒；结束时间超过录像末尾时只选实际存在的帧。没有帧、名称重复或非法参数会报错。

程序首先检查录像完整性。原方法重放必须逐帧复现保存的候选、有效标志和滤波位置，否则终止；两种方法重复运行也必须得到一致输出。执行前后检查录像全部文件的 SHA-256。

## 耗时与统计口径

- 默认独立完整重放 3 轮，OpenCV 在本进程设为单线程；退出函数时恢复原线程设置。各方法先用可丢弃实例预热，再从保存状态开始正式计时。
- 每帧及每轮交替两方法执行顺序，减少固定顺序偏差。预处理图像在两方法间共享；每个跟踪器有独立状态。
- `offline_tracking_ms` 是本次离线检测、匹配、滤波的耗时，不包含图像解码、输出一致性校验、结果保存或界面。
- `offline_processing_ms` 加上同一次运行测得的共享预处理耗时；不是相机吞吐率。不能与原录制 CSV 中的处理耗时直接比较。
- 采集 FPS 是同一输入录像的属性，不是两种算法各自产生的新 FPS。新方法没有实际录制写入耗时。
- 有效率、连续丢失、候选数量、逐点统计与按键后连续 5 帧有效的结果，使用现有评估函数；没有人工中心坐标，不能计算真实定位误差。
- 原始按键不同步时，恢复值只能解释为按键后的程序状态。未出现丢失的方法没有实际失效恢复时间；首次连续 5 帧有效之后仍可能再次失效。
- 窗口内丢失段索引相对窗口计数；开头或末尾的丢失可能延续到窗口之外。

## 输出

| 路径 | 内容 |
|---|---|
| `comparison.json` | 参数、来源/代码校验值、完整指标、窗口和逐点指标、离线耗时、统计限制 |
| `report.txt` | 中文摘要 |
| `summary.csv` | 两方法的全段及窗口有效率、连续丢失对比 |
| `baseline/`、`adaptive/` 下的 `tracks.csv` | 各方法逐帧、逐点的有效标志、滤波坐标与位移；无效时位移留空 |
| 各方法的 `candidates.csv` | 逐帧候选坐标 |
| 各方法的 `frames.csv` | 时间、候选数量、有效点数量和每帧多轮平均离线耗时 |
| 各方法的 `metrics.json` | 该方法的完整统计 |

这些是派生对比结果，不是假装新采集的录像目录。现有人工核对入口直接打开原录像时，仍核对原算法输出；不能用它宣称新方法已人工核对。后续若对新轨迹进行人工核对，需要明确加载对应的派生输出。

## 验证

`tests/test_sensor_adaptive_detection.py` 包含已知中心的明暗渐变合成图、无点空白图、ROI、参数校验，以及保存中途滤波状态的录像重放集成测试。集成测试同时核对重复输出、原始文件不变、空白帧不被假报有效、输出拒绝覆盖和无效窗口拒绝执行。

```bash
.venv/bin/python -m unittest discover -s tests -p test_sensor_adaptive_detection.py -v
```

首轮真实录像结果见 [灯带方向试录的自适应检测对比](experiments/2026-12-10_direction_adaptive_comparison.md)。
