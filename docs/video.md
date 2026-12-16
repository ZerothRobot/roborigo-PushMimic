# G1 推箱短片设计

成片采用 1920 × 1080 横屏、25 帧每秒和 40 秒时长。以 15 kg、15° 工况为主线，先展示推箱，再对比同一蒸馏策略的两种起姿，随后展示混合重置训练及一次完整的九秒回放。结尾标注固定工况与突变试验的区别。画面来自本机仿真状态，坡度通过旋转坡面坐标系呈现。

media/score.py 生成 120 BPM 的原创电子乐音轨。media/film.py 负责相机、剪辑、字幕、工况图和编码。成片、封面、音轨输出至 runs/film。发布简介单独存放，不自动发布。

在仓库根目录运行以下命令。需要本机 G1 模型与 runs 下的仿真回放，FFMPEG 环境变量可指定编码器路径。成片不含旁白，使用中文字幕。发布文字见[简介](intro.md)。

```bash
source env.sh
python -m media.score
MUJOCO_GL=egl python -m media.film
```

画面采用白色背景、接触阴影和蓝色箱体。分镜依次为推箱特写、工况阵列、起姿对照、混合重置比例、原速回放与统计。字幕采用简短的事实陈述。参考 SuperMimic 站点的留白、动作对齐与数字动效，画面和配乐均由本地工程生成。

英文版使用同一组物理回放与配乐，单独输出 PushMimic-en.mp4、cover-en.jpg 和 preview-en.jpg。字幕按英文长度调整，片尾显示项目地址。

```bash
MUJOCO_GL=egl python -m media.film --lang en --preview
MUJOCO_GL=egl python -m media.film --lang en
```
