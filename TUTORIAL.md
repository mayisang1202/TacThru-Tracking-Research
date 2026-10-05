# 单传感器接入快速指南

几个重要文件的用途：

| 文件 | 功能 |
|---|---|
| `cfg/sensor/standalone.yaml` | 相机、marker 检测、跟踪和保存路径配置 |
| `cfg/sensor/intrinsics_rational.yaml` | 相机内参及畸变系数 |
| `scripts/capture_reference.py` | 采集无接触参考点，检查稳定性并保存 |
| `scripts/sensor_live.py` | 实时跟踪、显示位移、记录 CSV |
| `utils/sensor_io.py` | 共用的配置读取、相机采集和图像预处理 |
| `utils/sensor_reference.py` | 参考点匹配、保存及兼容性检查 |
| `utils/sensor_ui.py` | 可视化和数据记录 |

marker 跟踪算法原始代码在 `utils/proc_utils.py`，已支持可配置参数及丢点标记。

1. **连接与配置。** 接上相机并打开照明；编辑 `cfg/sensor/standalone.yaml`，确认 `camera_path`、分辨率、`num_kpts`（当前 12）和 `intrinsics_path`。所有相对文件路径以 YAML 所在目录为基准。
2. **安装依赖、采集参考点。** 在仓库根目录、本机图形桌面运行：

   ```bash
   uv sync --python 3.10
   uv run scripts/capture_reference.py
   ```

   保持硅胶无接触，确认每个 marker 恰好对应一个检测点；不准确时调整 YAML 的 `detection` 参数后重启。按**空格**采集，完成后按 **S** 保存；重新采集已有参考点时加 `--overwrite`。

3. **运行与记录。**

   ```bash
   uv run scripts/sensor_live.py
   ```

   按 **R** 开始/停止录制，**Q** 退出。绿色表示有效跟踪，红色表示丢点。参考点和记录默认保存到 `data/standalone/`。

两个脚本均可用 `--config 路径` 选择其他配置。输出是**二维像素位移**；改变安装位置、标定或图像预处理后，须重新采集参考点。

更多说明与排错见[完整中文指南](docs/standalone_sensor_zh.md)。

# 你的任务

将 TacThru Sensor 的 LED 照明强度、marker 追踪的各项参数等从当前的静态控制改成根据环境动态控制，从而提升追踪效果。
这是一个比较开放的问题，你可以相对自由地进行探索和研究，包括搜集资料、与大模型交流、利用手上的 sensor 进行实机测试等。
如果中途遇到任何问题可以随时和雨轩或者宇飏进行交流（或者直接在群里说，更方便一些）～