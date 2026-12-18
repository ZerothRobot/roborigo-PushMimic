# PushMimic

[原论文](https://arxiv.org/abs/2611.30077) · [官方项目与演示](https://silvery107.github.io/pushmimic/) · [English](README.md)

本项目是密歇根大学 Yulun Zhuang、Hanyu Zhang、Jingyu Liu 和 Yanran Ding 所著论文 [*PushMimic: Learning Adaptive Humanoid Box Pushing via Dynamic Motion Augmentation and Reference Distillation*](https://arxiv.org/abs/2611.30077) 的**第三方复现与改进实验**。

如果策略无法直接读取箱体质量和坡度，Unitree G1 能否自行调整姿态，把箱子推上坡？我们从一条推箱动作出发，为 176 种质量和坡度组合优化参考轨迹，训练同一个策略完成推箱。补充实验考察初始姿态对成功率的影响，并测试混合重置训练。

![MuJoCo 仿真中的 Unitree G1 沿 15° 斜坡推动 15 kg 箱体](docs/assets/g1-push.gif)

## [机载双目视觉实验](docs/g1-vision.md)

本分支在特征级仿真中通过箱面标记的双目角点估计箱体状态。演示和下表来自 `g1-reproduction-v1` 理想状态反馈基准。随附的 `examples/g1/mixed.pt` 仅适用于该基准。

在 Linux x86-64 环境安装 uv 后执行 `bash setup.sh` 校验资源并运行 CPU 测试。然后依照[参考轨迹生成与验收](docs/g1.md)准备完整的 `runs/accepted`，在 CUDA 环境执行以下命令。

```bash
bash train-vision.sh runs/accepted runs/vision0 cuda:1
```

蒸馏和混合重置训练分别保存在 `runs/vision0/distill` 与 `runs/vision0/mixed`。每个阶段自动执行固定工况和切换工况评估。

## 混合重置的效果

追加训练时，每次重置以相同概率选择同相位的基础参考或增强参考。奖励始终使用当前工况的增强参考。

| 策略 | 统一起姿 | 按工况起姿 |
|---|---:|---:|
| 基线 | 525/528 | 524/528 |
| 参考蒸馏 | 291/528 | 528/528 |
| 参考蒸馏与混合重置 | 528/528 | 528/528 |

每列覆盖三个种子和训练网格内的全部固定工况。按工况起姿需要在初始化时根据真实质量和坡度选择状态。统一起姿后，在推箱途中改变质量或坡度，混合重置策略成功 2/6 次。

论文报告的成功率由 57.8% 提升至 88.8%。本地统一起姿基线已达 99.43%，未复现该增幅。基础动作由逆运动学生成，被动平板手依据论文重建。训练采用 mjlab 和 MuJoCo Warp，论文使用 Isaac Lab。以上结果均来自仿真。

[各种子数据](docs/results/sensitivity.csv) · [实验报告](docs/results.md) · [训练与渲染](docs/g1.md)

训练需要 CUDA GPU 和生成的参考轨迹。仓库随附一份推理权重及其[基础轨迹](examples/g1/nominal.npy)。完整训练产物和视频保存在本地 `runs/`。
