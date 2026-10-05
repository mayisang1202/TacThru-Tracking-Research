# 单传感器入门：从接入到位移记录

本流程使用 OpenCV 读取一个相机，不需要机器人、GPU、训练模型或 TacThruDeploy 服务。
默认配置是 640×480、60 FPS、12 个 marker。检测参数沿用原算法作为起点，需要对实机画面检查。
输出是 marker 相对无接触参考位置的二维**像素位移**，不是毫米、力或压力。

## 1. 准备环境与配置

在仓库根目录运行：

```bash
uv sync --python 3.10
```

这里只安装基础依赖，不需要 `--extra umi`。以下命令默认使用这个环境。
连接相机，打开传感器照明并保持亮度稳定。脚本不发送串口 LED 控制命令。
使用本机图形桌面进行参考点采集；纯 SSH 终端可运行后面的无窗口记录模式。

编辑 `cfg/sensor/standalone.yaml`：

- `camera_path`：相机设备，例如 `/dev/video4`。Linux 插拔后编号可能变化，优先使用 `/dev/v4l/by-id/` 下的稳定路径。相机编号也可以写为整数 `0`。
- `raw_w`、`raw_h`：必须与相机实际帧尺寸及标定分辨率一致；程序不会悄悄缩放内参。
- `num_kpts`：实际 marker 数量，当前为 `12`。
- `intrinsics_path`：相机内参文件。所有相对文件路径均以传感器 YAML 所在目录为基准。
- `camera.exposure`、`brightness`：相机驱动相关的数值。不支持时会提示；可设 `null` 不修改。`auto_exposure` 的数值也取决于驱动，不能跨设备照搬。

本仓库内参文件使用 `model / image_width / image_height / K / D / distortion_model`。
`D` 必须遵循 OpenCV 标准系数顺序，程序不自动重排：

```text
k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tauX, tauY
```

普通模型接受 4、5、8、12 或 14 项，名称列表长度须对应；fisheye 使用 `k1,k2,k3,k4`。
当前 `intrinsics_rational.yaml` 的数值保持不变，已修正原来的名称列表。
依据是 TacThruDeploy 的 `scripts/hand_eye/1_calib_chess.py` 直接保存
`cv2.calibrateCamera` 返回的 `dist`，`dclaw/tracking/camera_model.py` 直接将 `D` 传给 OpenCV。
`T_link2cam` 不参与二维位移计算。

不打开相机即可检查配置：

```bash
uv run scripts/sensor_live.py --config cfg/sensor/standalone.yaml --check-config
```

该命令只检查配置、标定及映射生成，不代表已检查相机或参考点。

## 2. 确认检测，采集参考点

```bash
uv run scripts/capture_reference.py --config cfg/sensor/standalone.yaml
```

保持硅胶无接触、已恢复形状，传感器安装固定。窗口左侧显示编号，右侧显示检测图。
先确认**每个真实 marker 恰好对应一个圆圈，总数为 12**，不能只看数量碰巧正确。

如果有漏检/误检，按 Q 退出，在 YAML 中调整后重新运行：

| 现象 | 优先检查 |
|---|---|
| marker 看不清 | 照明、曝光、焦距，再检查 `detection.threshold` |
| 小点被忽略或大点漏检 | `min_area`、`max_area`，单位是处理后图像中的像素面积 |
| 背景被当作 marker | 用 `detection.roi` 限定硅胶区域；检查阈值和面积 |
| marker 极性相反 | `polarity: black` 或 `white` |
| 边缘 marker 被裁掉 | 检查 `camera.crop` 和 `alpha`；`alpha: 1` 保留更大视野，但可能有无效边缘 |
| 检测图不适合当前照明 | 可尝试 `threshold_mode: binary`，再调阈值 |

操作顺序：

1. 按 **空格**开始采集，保持无接触且静止。
2. 默认收集 60 个合格帧。每帧必须恰好检测到 12 个点，并能与第一帧一对一匹配。
3. 程序按 marker 编号对齐后取坐标中位数，检查所有样本相对中位数的最大偏差。
4. 成功后画面冻结。检查编号，按 **S** 保存；按空格可重新采集，按 **Q/Esc** 退出不保存。

超过 `max_attempts` 仍不足合格帧，或抖动超过 `max_jitter`，不会保存不合格参考点。
检测器只负责找斑点，是否无接触以及是否找对 marker，需要通过上述画面检查。

默认生成：

```text
data/standalone/reference.npz   像素坐标、抖动、预处理参数、采集配置
data/standalone/reference.png   处理后的参考图像，带 marker 编号
```

坐标形状是 `(12, 2)`，列为 `(x, y)`。坐标已是像素值，**不要再乘 400**。
之后重新采集需明确允许替换：

```bash
uv run scripts/capture_reference.py --config cfg/sensor/standalone.yaml --overwrite
```

## 3. 实时跟踪与记录

```bash
uv run scripts/sensor_live.py --config cfg/sensor/standalone.yaml
```

- 绿色圆圈：当前有有效匹配；黄色箭头：相对参考点的位移，默认放大 4 倍显示。
- 红色圆圈：当前丢点，滤波位置保持上次估计，不能把它当作有效触觉测量。
- `OK / PARTIAL / LOST`：全部有效 / 部分丢点 / 全部丢点。窗口同时显示有效数量、检测数量与处理帧率。
- **R** 开始或停止记录，每次开始会建立独立目录；**Q/Esc** 退出。

先在无接触状态检查位移是否接近零，再轻压、释放，观察是否回零。
若一直丢点，检查参考点是否来自当前安装位置以及检测是否正常。移动过快时可检查
`tracking.max_distance`，但过大的值也容易串点。丢失太久后不要依赖自动恢复，先释放接触检查参考状态。

启动时立即记录：

```bash
uv run scripts/sensor_live.py --config cfg/sensor/standalone.yaml --record
```

不显示窗口，记录 600 帧后退出：

```bash
uv run scripts/sensor_live.py --config cfg/sensor/standalone.yaml --headless --record --max-frames 600
```

每次记录会生成：

```text
data/standalone/recordings/<UTC时间>/
  displacements.csv
  metadata.json
  reference_px.npy
```

CSV 每行对应一帧中的一个 marker，包含：

| 列 | 含义 |
|---|---|
| `frame` | 本次运行的帧序号，从 0 开始 |
| `timestamp_ns` | 主机取帧后的 Unix 纳秒时间，不是相机曝光时间 |
| `elapsed_s` | 从本次记录首帧开始的单调时钟秒数 |
| `marker_id` | 参考点中的编号，从 0 开始 |
| `valid` | 1 为当前有效匹配，0 为丢点 |
| `x_px, y_px` | 滤波位置；丢点时保持上次值 |
| `dx_px, dy_px, magnitude_px` | 相对参考的位移及模长；丢点时留空 |

分析前先筛选 `valid == 1`，例如：

```python
import pandas as pd

df = pd.read_csv("data/standalone/recordings/<UTC时间>/displacements.csv")
marker0 = df[(df.valid == 1) & (df.marker_id == 0)]
print(marker0[["elapsed_s", "dx_px", "dy_px", "magnitude_px"]].head())
```

## 坐标约定与何时重新采集

两个脚本共用：原始 BGR 图像 → 去畸变 → 裁剪 → 缩放 → 跟踪旋转。
位移以**跟踪图像**为坐标系，x 向右、y 向下。
`viewer.rotation` 和箭头放大倍数仅改变显示，不改变保存数据的坐标或单位。
编号参考 PNG 使用跟踪坐标，因此可能与旋转后的显示窗口方向不同。

修改内参、去畸变开关/alpha、裁剪、缩放或跟踪旋转后必须重新采集，程序会阻止加载不兼容参考点。
更换传感器、重新安装、硅胶零位发生变化也需要重新采集，这些物理变化不能完全通过配置自动检测。
参考点不会因调用 `tracker.reset()` 自动重新置零。

参考点与记录默认放在 Git 忽略的 `data/standalone/` 下，请自行备份有价值的实验数据。

## 开发者验证

```bash
uv run python -m unittest discover -s tests -v
```

测试使用合成 marker、临时标定文件及视频检查匹配、丢点、参考点一致性和 CSV 输出，不需要相机。
也可以将 `camera_path` 指向视频文件进行离线运行；此时帧尺寸仍须与配置一致，时间戳是主机处理时间。
