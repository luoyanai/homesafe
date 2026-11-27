# 从代码生成演示片

本目录**不含**最终成片、预录 rollout 或其他视频。目标机需实际运行原生 Isaac 仿真，再合成演示片；不能只靠解压数据离线拼出旧片。训练、续训和二次开发入口保留；生成演示片默认不启动训练。

## 安装与输入

公开代码仓库不含项目数据包，也没有公开的 Release 数据下载。以下步骤仅适用于已经另行获得授权数据包的使用者；先导入，再校验：

```sh
python3 scripts/import_data.py /absolute/path/to/SAFE-RSI-local-data.tar.gz
python3 scripts/verify.py --local
```

`configs/render_assets.json` 只记录静态输入与 metadata 的来源、大小和 SHA256，不要求任何预录视频。若目录里已经导入过项目数据，可直接 `verify.py --local`。

按 [Isaac 安装说明](SETUP_ISAAC.md) 安装 Isaac Sim 5.1，然后：

```sh
export ISAAC_SIM_ROOT=/absolute/path/to/isaac-sim
python3 scripts/fetch_assets.py --fetch
bash scripts/setup_isaac_env.sh
python3 scripts/fetch_assets.py --check
```

发行内容不含 Isaac 安装、`.runtime/`、vendor 或下载缓存。MotionBricks 仅拉取固定 commit 的 Git metadata，不采用其动作数据。项目私有房间/检查点等无公开 URL，不包含在此公开仓库中。

合成器另需 Python 3.10+、`configs/render_requirements.txt`、FFmpeg/FFprobe（含 libx264）和 Liberation Sans 字体；Ubuntu 可安装 `ffmpeg fonts-liberation2`。可用 `RENDER_FONT_REGULAR` / `RENDER_FONT_BOLD` 覆盖字体路径。

```sh
bash scripts/setup_film.sh
python3 scripts/reproduce.py --output outputs/reproduction
```

## 生成过程

`scripts/reproduce.py` 依次运行 native `intro`、`original`、`baseline`、`rsi`，经 `prepare_media` 整理新录像与测量，再调用 `presentation/render.py --assets-dir ...`。每项原生录制使用独立输出目录，顺序启动 Kit；需兼容 NVIDIA GPU。合成阶段用 CPU。参数以 `python3 scripts/reproduce.py --help` 为准。

仅需改剪辑时，可将本机已生成的素材目录传给 `presentation/render.py --assets-dir ...`。这是生成后的工作流，不是随包附带的录像。渲染器拒绝覆盖已有输出目录；`--sample` 仅用于诊断。

`original` 为连续原始任务；`baseline` / `rsi` 从约 49 秒可观察状态冷初始化，未恢复 PhysX 接触缓存。共享接近段与恢复分支有剪辑连接，不是同一在线 rollout。价值图展示记录结果，不是在线规划器或学习价值预测器。

## 已有验证及边界

原机器已完成 RSI 原生 8 秒运行。尚不能据此声称每台新电脑上完整录制+合成链均已通过。

2026-11-18 使用历史预录素材时，compositor 曾生成 1920×1080、25 fps、2801 帧 / 112.04 秒影片，与旧片字节一致（SHA256 `f213e602733744c602422e50efa9b9fed7e52ed23f729d9d3d97e2b21f8eba36`，见 `configs/render_validation.json`）。这只验证旧素材合成闭包；这些录像不随目录交付。重新模拟、编码器与库版本都可能改变新影片内容或字节，不承诺复现该历史哈希。
