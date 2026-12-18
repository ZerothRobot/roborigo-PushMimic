# PushMimic

> [模拟动捕训练与评估](docs/g1-mocap.md) · 本分支默认启用轻度动捕扰动。下方表格与 GIF 来自原始基准，随附权重用于零样本复测。

[Paper](https://arxiv.org/abs/2611.30077) · [Official project and demos](https://silvery107.github.io/pushmimic/) · [中文](README.zh-CN.md)

This is a **third-party reproduction and extension** of [*PushMimic: Learning Adaptive Humanoid Box Pushing via Dynamic Motion Augmentation and Reference Distillation*](https://arxiv.org/abs/2611.30077) by Yulun Zhuang, Hanyu Zhang, Jingyu Liu, and Yanran Ding (University of Michigan).

How does a Unitree G1 push a box uphill without receiving the box mass or slope angle as policy inputs? We reconstruct a single pushing motion, optimize it for 176 mass and slope combinations, and train one policy to track those motions. Our additional experiments test how much the starting posture matters and whether mixing two types of training resets helps.

![MuJoCo simulation of a Unitree G1 pushing a 15 kg box up a 15° ramp](docs/assets/g1-push.gif)

## Run a push on CPU

Use Linux x86-64, Bash and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run the setup script from the repository root.

```bash
bash setup.sh
```

The first run needs internet access and several GB of disk space for the full training dependencies. The script creates a Python 3.12 environment in `.venv`, installs the locked packages, and downloads the [Unitree G1 model](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) into `.assets/g1`. It checks [SHA-256 hashes](configs/g1.sha256) before running the [included mixed-reset policy](examples/g1/mixed.pt) in headless MuJoCo. No GPU or training run is required.

Expect **Evaluation: 1/1** for a 15 kg box on a 15° ramp. The G1 has 9 seconds to push the box 3 m. The script checks for a final position error of at most 10 cm, no fall, and no unintended body contact with the box. It writes metrics to `runs/demo/push.csv` and states to `runs/demo/push.npz`.

To use an existing model, export `G1_XML` with the absolute path to a compatible `g1_23dof.xml` before setup and keep it set for subsequent commands. The XML needs a sibling `meshes/` directory.

## Evaluate the included policy

```bash
source env.sh
python -m unittest discover -s tests -v
python -m pushmimic.g1.evaluate examples/g1 examples/g1/mixed.pt --output runs/demo/grid.csv
```

The checkpoint comes from seed 0 after 10,000 distillation updates and 2,400 mixed-reset updates. The grid covers 5–15 kg in 1 kg steps and 0–15° in 1° steps. To replay one case, add `--case 10 5` and use a separate output filename.

## What changed with mixed resets?

During additional training, each reset uses either the nominal state or the condition-specific state at the same phase, each with 50% probability. The reward still tracks the condition-specific motion.

| Policy | Same starting state | Condition-specific starting state |
|---|---:|---:|
| Baseline | 525/528 | 524/528 |
| Reference distillation | 291/528 | 528/528 |
| Distillation with mixed resets | 528/528 | 528/528 |

Each column covers three seeds on the fixed training grid. Condition-specific initialization uses the true mass and slope to select a starting state. When mass or slope changed halfway through a push, the mixed-reset policy succeeded in 2 of 6 trials from the same starting state.

The paper reports a gain from 57.8% to 88.8%. Our baseline already reached 99.43% with a common start, so we could not reproduce that gain. We reconstructed the motion with inverse kinematics and the passive hand plates from the paper. Training uses mjlab and MuJoCo Warp in place of Isaac Lab. All results here are from simulation.

[Per-seed results](docs/results/sensitivity.csv) · [Experiment report (Chinese)](docs/results.md) · [Training and rendering instructions (Chinese)](docs/g1.md)

Training requires a CUDA GPU and generated references. The repository includes one inference checkpoint and its [nominal trajectory](examples/g1/nominal.npy). Full training runs and generated videos stay under `runs/`.
