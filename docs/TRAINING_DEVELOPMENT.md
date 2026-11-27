# RSI 训练与二次开发

本说明来自对冻结源码、原始命令 JSON 和 paired launch 脚本的只读检查；没有启动训练或 Kit。成片重渲染、原检查点评估、从共同父模型训练新分支、严格续训是四个独立流程。新增训练不能声称必然复现演示中的成功结果。

## 包内推荐启动器

从仓库根目录使用 `training/train.py`。它使用 bubblewrap 将归档映射到源码预期的历史路径；这些 `/home/ly/...` 是namespace内兼容路径，不要求接收方使用原用户名。归档只读，输出单独挂载。先安装 bubblewrap 并设置 `ISAAC_SIM_ROOT` 为本机 Isaac Sim 5.1安装目录。

```sh
export ISAAC_SIM_ROOT=/absolute/path/to/isaac-sim
python3 training/train.py --mode iterative --output outputs/phase1-iterative --dry-run
python3 training/train.py --mode off --output outputs/phase1-off --dry-run
```

移除 `--dry-run` 才会实际启动训练。默认已包含原phase1配置：2048环境、12轮、save4、seed191、lr3e-5 adaptive。无需手工设置下方底层命令的 `T/PARENT/ISAAC_PYTHON`。`--output` 是新的外层目录；训练文件位于其 `run/` 子目录，外层保留 `launch.json`。

严格续训的wrapper命令（仍先dry-run）：

```sh
python3 training/train.py --mode iterative \
  --resume outputs/phase1-iterative/run/model_final.pt \
  --output outputs/phase2-iterative --dry-run
```

新开发族：

```sh
python3 training/new_experiment.py my_rsi_v1
python3 training/train.py \
  --code-root simulation/archive/saferobot/training/releases/dev_my_rsi_v1/saferobot/training \
  --family my_rsi_v1 --mode iterative --output outputs/my-rsi-v1 --dry-run
```

`new_experiment.py`复制训练代码/本地输入并共享vendor，输出开发起点清单；修改该目录的代码后启动新分支，保留冻结原版。`--initialize-from /absolute/path/model.pt`可指定兼容父模型；省略时使用归档model130。wrapper的 `--resume`、`--initialize-from`互斥。仅设置 `--code-root` 不会自动修改family，开发族应同时明确 `--family`。

`--dry-run`只构建命令和预算，并不验证GPU、Isaac版本或训练可运行性，也不会启动Kit。它当前不承担完整训练闭包检查；先运行项目数据/依赖检查。代码或metadata不兼容时，底层strict guard仍会拒绝。

## 入口与必要模块

目标 release 是 `20261117_human_protection_rsi_pilot_v2`。包内训练根目录为：

```sh
T="$PWD/simulation/archive/saferobot/training/releases/20261117_human_protection_rsi_pilot_v2/saferobot/training"
```

实际训练入口是 `$T/safety_recovery/train.py`，不是通用 `train_task.py`，也不是另一条 natural-prefix 训练路线的 `native_train.py`。解释器应由项目提供的 Isaac Sim/Isaac Lab 环境启动器选择；下面的 `ISAAC_PYTHON` 表示该环境的 Python 启动程序，不能用普通系统 Python 代替。原始 `run_python.sh` 中的旧机器路径必须由根目录移植启动器处理。

- `train.py`：参数、actor warmstart、完整续训校验、PPO runner、checkpoint archive、数值保护和训练报告。
- `env.py`：301维 policy observation、43维 action，物理场景、奖励、成功/接触/跌倒测量和训练状态保存；该版本 privileged state space 为0。
- `env_rsi.py`：observable49初始化的 reset-only RSI 接入，原始49秒可观察冷初始化，不是恢复 PhysX warm-start 缓存；捕获机器人、瓶子、16个人体刚体、椅子关节和控制器记忆。
- `rsi_runtime.py`、`curriculum.py`：候选状态、整回合认证、RecoveryBank采样和状态格式。默认bank容量256、最大距canonical .25；adapter仅跟踪前32个环境，在 .25/.50/.75/1.0秒采样，窗口1.2秒，最多4个候选。只有整回合安全站立成功、无接触/跌倒且状态有效才提交早期状态。
- `masked_prefix.py`、`single_bottle/loaded_walk_ppo.py`：前缀与可训练actor样本隔离及 masked PPO。`controller_configuration.py`和各 support/recovery 模块定义控制语义，不能只保留train.py。
- `checkpoint_archive.py`、`finite_guard.py`：唯一归档、样本/optimizer步/episode/bank大小记录与非有限数值中止。
- `snapshot.py`、`native_scene.py`、chair/human/reset/contact模块、vendor运行时及本地物理输入构成训练闭包，依赖由包中simulation清单维护。

## Phase 1：共同父模型的两个分支

父模型的原始工程相对路径为 `training/logs/safety_recovery/natural_recovery_v3_gpu2048_20261116T152941Z/model_130.pt`，SHA-256为 `ab857ac9ab357dbad5392ce245a46e6739b14bb1e118d602bdfd71553e840a54`。设置 `PARENT` 为数据包中该模型的实际路径；其角色是共同 warmstart 父模型，不是演示选中的12-update成品检查点。

原phase1每组2048环境、12轮，每轮64步，计1,572,864样本、480次optimizer step。两组使用同一父模型、seed和预算，只改变 `rsi_mode`。`--initialize_from`复制actor及actor observation normalizer；critic、optimizer和训练统计从新分支开始，actor噪声置为 .03。它不是完整续训。

以下命令是底层入口的准确参数模板；必须先完成移植环境和数据检查，修改新的输出目录后才能运行。设置 `MODE=iterative` 或 `MODE=off` 分别运行两组。

```sh
MODE=iterative
FAMILY=human_protection_rsi_pilot_v2
"$ISAAC_PYTHON" "$T/safety_recovery/train.py" \
  --headless --enable_cameras --device cuda:0 --physics_backend gpu_readback \
  --initialization observable49 --num_envs 2048 --iterations 12 --save_interval 4 \
  --fixed_difficulty 1 --physics_substeps 8 --chair_max_joint_velocity 100 \
  --position_first_support --support_body_target_x 1.50 --preserve_agile_nominal \
  --recovery_feedback --bounded_arm_reference --humanlike_support_orientation \
  --smooth_support_release --adaptive_support_recovery --support_stand_hold \
  --rsi_mode "$MODE" --experiment_family "$FAMILY" --initial_noise_std .03 \
  --learning_rate .00003 --ppo_schedule adaptive --desired_kl .01 --seed 191 \
  --snapshot "$T/safety_recovery/research/observable_reset_49s.json" \
  --scene "$T/safety_recovery/assets/room_training_collision.usdc" \
  --schedule "$T/safety_recovery/research/exogenous_schedule_49s.json" \
  --output "$PWD/outputs/training/phase1-$MODE" --initialize_from "$PARENT"
```

`gpu_readback`的确切含义是GPU physics solver、CPU环境tensor/readback、指定device上的learner，不是纯GPU tensor环境。预算不能为了跑通而静默缩小后继续声称是原phase1。原模板另有 CPU4/1轮 warm-up配置，但它仅是运行检查，不是2048环境训练复现。

## 严格续训

保持上面所有配置，移除 `--initialize_from "$PARENT"`，改为 `--resume "$CHECKPOINT"`，输出使用新的目录。两个选项互斥。checkpoint应为同一分支的完整训练存档，例如phase1的 `model_final.pt`，不要用纯actor权重或另一组的模型替代。12轮续训后原stage2的累计值为3,145,728样本、960次optimizer step。

`validate_checkpoint()`逐项比较metadata，只有 `training_budget` 从比较中排除。它校验源码SHA、snapshot/scene/schedule的内容SHA、masked PPO/runner/wrapper源码、task/dimensions、num_envs、seed、controller、初始化模式、RSI开关、family和PPO超参等。可以调整调用预算（iterations、save_interval）和输出位置；换并行环境数、lr、seed或任何被记录源码都会拒绝。加载恢复actor/critic、两套normalizer、Adam、迭代/累计计数、bank及torch/CUDA RNG；bank必须在首个reset之前恢复。它仍不恢复原生PhysX接触/求解器缓存，未完成的物理轨迹不作为原轨迹连续推进。

原stage2通过外层 `stage2_readonly_observer_v1/entry.py` 加首reset审计；这是观测包装器，训练核心仍是同一冻结train.py。直接入口能严格续训，但不会自动产生该额外 `first_resume_reset_audit.json`。

## 二开与新family

保留冻结release作为证据。复制到新的开发目录，修改reward、RSI采样/认证、controller或observation后，用新的 `--experiment_family` 和新输出目录开展实验。只改family名字不会绕过严格续训校验；新family不应拿旧checkpoint直接 `--resume`。

兼容原301/43、相同task/initialization/input资产时，可用新family的 `--initialize_from` 创建新训练：此函数明确校验task、actions、observations、privileged_observations、initialization和inputs，不比较旧源码；因此适用于保持接口和输入不变的算法/奖励开发，且只转移actor+actor normalizer。若改变这些字段、observation布局/语义或网络尺寸，不能强行改metadata冒充兼容；应从新actor训练（不传family/initialize_from时走独立初始化），或实现有审计的显式迁移、维度/张量映射和新schema。新family产出的完整checkpoint随后只能在该新源码/config族内严格resume。

不要删除hash guard、篡改父metadata或把不同release哈希替换成当前值来“修复”resume。需要保留完整Adam/critic但改变源代码时，现有strict接口不提供这种迁移：须另写显式、可审计的migration，记录父子hash及保留/重置状态，并验证状态schema兼容，再生成新family。只读的路径迁移与内容哈希不变可接受，但vendor实际导入源码也须保持一致。

## 默认值与验收

裸入口默认值不是phase1：4096env、50轮、save25、natural_prefix、seed191、difficulty=-1、4 physics substeps、direct backend、lr3e-4 fixed KL.01，support/controller布尔开关默认关闭。phase1必须显式传上面的配置。

PPO默认：actor/critic各[256,256,128] ELU，初始配置噪声 .1（warmstart覆盖为 .03），gamma .995、lambda .97、5 epochs、8 minibatches、entropy .001、clip .2、value coefficient1、grad norm1、empirical normalization。实际测量以run_report/metadata/checkpoint为准，不能只凭请求参数判断optimizer已训练。

训练后至少核对 `warmstart_audit.json` exact_match、实际环境数、有限数值、样本/optimizer计数、checkpoint SHA及索引、bank size/admitted_states/bank_resets。`off`应无bank条目/复用reset；`iterative`只有确实有认证条目且发生bank reset才能称RSI生效。训练episode统计不是独立评估，演示里选出的成功rollout不能代替held-out对照实验。

本次文档检查源：冻结pilot_v2 `safety_recovery/train.py`、`env.py`、`env_rsi.py`、`rsi_runtime.py`；原 `training/logs/safety_comparison/20261117_paired_rsi_pilot_v1/native_v2_cpu4_warm1_command.json`、`launch_gpu2048_v2.py` 和 `launch_gpu2048_v2_stage2.py`。此审查没有验证另一台机器的GPU训练可运行性。
