# 工程与扩展点

## 两条独立链路

```mermaid
flowchart LR
  A[自然桌面起步] --> B[冻结抓取/行走策略]
  B --> C[水渍处滑动与人体接触]
  S[observable49 + 固定扰动] --> D[安全恢复环境]
  D --> E[混合控制 + 43维策略动作]
  E --> F[接触/影响/站立状态测量]
  F --> G[整回合成功认证]
  G --> H[RSI RecoveryBank]
  H --> D
  F --> I[Masked PPO]
  I --> E
```

第一条产生原始任务录像。第二条是安全恢复任务：使用相同可观察冷初态、显式外生滑动时序做策略训练和对照。它没有复原完整 PhysX warm-start。成片将这些真实录像按时间映射组合，再加入图形。`presentation/` 不参与策略优化。

## 代码分层

- **稳定入口**：`training/train.py`、`training/evaluate.py`、`simulation/native.py`。负责环境路径、GPU参数、输出目录；训练数值和奖励仍来自对应归档。
- **原片版本**：`simulation/archive/saferobot/training/releases/20261117_human_protection_rsi_pilot_v2/saferobot/training/`，保持原 SHA。
- **开发版本**：`training/new_experiment.py NAME` 创建 `releases/dev_NAME/saferobot/training/`；vendor 共享下载缓存，代码可写。
- **模型/输入**：parent130 为共同 warmstart 父；model_final 为影片12更新结果；observable49 与 exogenous_schedule 固定可观察初态及方向/时序/强度。
- **渲染资产**：只改变外观的材质、水面、人体皮肤与镜头不应隐式更改碰撞。物理配置改动必须明确建立新场景版本与评估。

## 状态与学习

此版本是301维 observation、43维 actor action。内部包含冻结 AGILE 下层及支撑/收臂恢复控制，不能将43维策略等同于原始关节扭矩控制。`LoadedWalkMaskedPPO` 只将实际参与控制的actor动作样本用于actor更新。RSI跟踪子集中的早期恢复状态，经整回合成功、无人体接触/跌倒等检查后入库，再在reset阶段抽样；它不是图形生成或在线搜索动作树。

训练checkpoint保存actor、critic、optimizer、normalizer、bank、RNG和meta。严格resume先验证输入/源/维度/参数，再恢复训练状态。未保存的PhysX缓存、在途物理episode不会恢复。

## 修改后的最小验证顺序

1. 新建开发族，修改环境/奖励/控制/RSI；不要覆盖原片族。
2. `--dry-run` 检查参数与预算。更改了结构/初态/场景时，选择新任务或明确迁移，不强制旧checkpoint通过。
3. 小环境短预算验证有限数值、真实初态与接触；明确这只是运行检查。
4. 同种子、同初态、同扰动、相同预算分别训练 iterative/off，输出分开，GPU顺序执行。
5. 独立推理并保存 raw trace；检查人体接触、双手卸载、足支撑、末段站立、椅子位移、瓶速度等，避免只看reward。
6. 更换素材前更新证据与成片数值。不要把旧 `presentation/assets/outcomes.json` 与新模型录像混用。

## 模型哈希与许可

所有自定义输入见 `manifests/local_data.json`；源代码完整性见 `simulation/source_manifest.json`；上游下载见 `manifests/downloads.json`。下载缓存和SDK不进入Git。数据包里派生的人物/场景与照片不自动获得代码许可，见根目录第三方说明。
