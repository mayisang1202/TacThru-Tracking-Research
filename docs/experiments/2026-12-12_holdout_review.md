# 六段留出录像核对与版本保存

日期：2026-12-12。当前分支：`tracking-improvement`。

**完成更新：六段人工核对现已全部通过复算并归档，见[最终留出评估报告](2026-12-12_adaptive_holdout_results.md)。此前提交 `dfce70c` 已在 GitHub 核实；本次新增归档尚待另一个提交。以下启动和准备说明保留作操作记录。**

## 评估约定

- 六段为 DS01-3/4/5 和 P01-3/4/5；四段开发录像及其标注保留。
- 在本轮离线重放之前保存了 [freeze.json](results/adaptive_holdout_20261212_b31_c5/freeze.json) 和算法源码副本：Gaussian 局部自适应阈值，31×31、C=5。沿用录像配置中的候选过滤、匹配、滤波和初始状态，不根据留出结果调整参数。
- 新旧算法在相同录像上完整重放，各 3 轮；耗时使用同进程、单 OpenCV 线程、交替执行的配对比较。
- 原算法重放必须与原记录的有效标志和候选数量一致；坐标差异显式记录在每段 `comparison.json` 中，不默默忽略。
- 每段严格复制原人工核对抽样计划：干扰前 5 帧、干扰中 20 帧、干扰后 5 帧。六段共 180 帧、3600 个点帧。
- 本轮只要求人工类别，不要求中心。定位距离不作为本轮指标；保留开发录像已有中心结果作为辅助参考。
- 自动结果不能替代人工正确/漏跟/错跟判断。核对完成后再汇总最终留出结果；本文件不是完成评估的声明。

## 启动命令

在 WSL 中进入项目：

```bash
cd /home/mayisang/projects/TacThruSensor
```

每次只执行一条，打开该次终端输出的完整网址。完成或暂停一段，等待保存成功后，在终端 Ctrl+C，再运行下一条：

```bash
.venv/bin/python scripts/review_experiment.py DS01-3 --method adaptive
.venv/bin/python scripts/review_experiment.py DS01-4 --method adaptive
.venv/bin/python scripts/review_experiment.py DS01-5 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-3 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-4 --method adaptive
.venv/bin/python scripts/review_experiment.py P01-5 --method adaptive
```

按左图参考编号确认身份，在右图或编号按钮选择点，使用 1～5 判断：正确、跟错、可见但漏跟、不可见、待确认。无需勾选“标真实中心”。每次分类自动保存；再次执行相同命令继续进度。不可见/待确认需如实记录，不强行判断正确。

原标注仍在录像旁的 `_review`；新标注位于独立 `_review_adaptive_b31_c5` 目录。原录像与标注未覆盖。准备核验见 [preparation_checks.json](results/adaptive_holdout_20261212_b31_c5/preparation_checks.json)。

## 保存到 GitHub

当前算法参数及代码快照已保存。按用户确认的顺序，先完成六段人工核对，再检查、汇总并归档新标注和结果，最后统一提交推送；核对期间保持算法不变即可。本轮已按冻结参数生成留出轨迹，所以建议标签为 `adaptive-v1`，不将它命名为“留出运行之前”的提交。以下命令同样可用于提前保存当前阶段，但尚未归档的人工标注不会被上传。

只暂存本轮实际修改的代码、文档和结果，不用 `git add .` 把无关换行符差异带入：

```bash
cd /home/mayisang/projects/TacThruSensor
git branch --show-current

git add -- \
  .gitattributes \
  docs/adaptive_detection_zh.md \
  docs/adaptive_review_zh.md \
  docs/experiments/ \
  scripts/compare_adaptive_recording.py \
  scripts/review_experiment.py \
  scripts/review_recording.py \
  scripts/summarize_adaptive_reviews.py \
  scripts/build_progress_visuals.py \
  utils/sensor_adaptive_detection.py \
  utils/sensor_review.py \
  utils/review_ui.html \
  tests/test_sensor_adaptive_detection.py \
  tests/test_sensor_review.py \
  tests/test_adaptive_review_summary.py

git --no-pager diff --cached --stat
git diff --cached --check
```

确认上述命令成功、暂存列表正确后：

```bash
git commit -m "feat: finalize adaptive tracking evaluation and prepare held-out reviews"
git tag -a adaptive-v1 -m "Freeze adaptive threshold 31x31 C=5 for held-out validation"
git push -u origin tracking-improvement
git push origin adaptive-v1
```

每条成功再运行下一条；如果报错不要跳过继续。当前 `origin` 是用户仓库 `git@github.com:mayisang1202/TacThru-Tracking-Research.git`。这些命令推送当前改进分支，不合并到主分支。

验证分支提交：

```bash
git rev-parse HEAD
git ls-remote origin refs/heads/tracking-improvement
```

两条命令显示的提交哈希应相同。标签也可检查：

```bash
git ls-remote origin 'refs/tags/adaptive-v1*'
```

`data/standalone/` 在 `.gitignore` 中，原始录像和工作中的人工标注不会随上述提交上传，应保留本地备份。已归档的开发集标注、报告和留出算法输出位于 `docs/experiments/results/`，会随本次提交保存。六段新人工核对完成后，再归档其标注与指标并另作一次提交。
