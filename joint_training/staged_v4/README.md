# staged_v4：上层采集收益 + 局部 age 输入

独立于 staged_v3 的新实验。从原仅上层350策略和单独下层V10策略迁移 actor，重新训练上层，然后冻结上层训练下层。不能直接 resume v3 checkpoint；v4 自身可以完整续跑。

## 上层 reward（每个 frame）

r_U = 0.5*S + mean_k(P8_union_collected(k)/2000) - 0.5*mean_k(Bmax_after(k))/2000 - D_upper

- S：本 frame 安排服务且结算后存活的架数，与 v3 的计数口径相同。
- collection：每个实际执行的物理 step，按去重 sensor 实际采集量计算 P8，再除以2000；最后对本 frame 实际执行的 step 求均值。多个 UAV 同时覆盖一个 sensor 不重复计数。不求跨step累计数据的P8。
- backlog：采集后系统最大值在 frame 内的平均，除以2000，系数0.5；取消原2400封顶。不是输入actor的真实backlog，只用于环境reward。
- D_upper：既有失败责任划分的上层权重之和；不把下层责任改成上层责任。每次完整上层责任罚1、半责任罚0.5。
- charging/waiting直接惩罚仍为0。没有给距离远、滞留外面或不返航额外奖励。

起始尺度示例：S=2给+1；mean P8=2000给+1；mean Bmax=2000/5000/15000分别给-0.5/-1.25/-3.75；完整上层责任失败给-1。collection与backlog均无硬上限，范围取决于实际数据。这些是初始实验系数，不是已验证的最优权重。由于目标改变，reward数值不能与v3直接作性能比较；比较serving、无法返航、实际死亡、backlog、覆盖率和连续服务窗口。

## 上层输入

Paper1 actor网络实际输入21→35维，critic38→50维，输出仍为每架UAV的request/serve两个logit。

保留原21维：自身SOC、状态onehot、charging/waiting占用、ID、全体SOC、全体返航SOC、自身返航SOC。
新增14维：全体6架各2项局部age摘要（12维），再明确附加自身2项（2维）。每架的2项是：
1. 当前位置覆盖半径173.2m内，sensor最大last-visit age。
2. 当前位置一物理步可达的覆盖范围353.2m内，sensor最大age。只表示可达范围，不代表一步能把范围内所有sensor全采完。

空集合取0；固定变换log1p(age_sec/6000)，不截断。只使用已知sensor位置、UAV当前位置、last-visit，不读取真实backlog或未来状态。critic附加全部12项。传入actor的原始中间数组为6x36；35维是Paper1 adapter变换后的实际神经网络输入。

先沿原映射将14维旧actor迁到21维，再把新增14列权重设为0；迁移瞬间与旧策略输出一致。新critic从头训练。不是直接载入旧联合版21维actor的续跑。

## 保留的设置

- gamma=0.95、GAE lambda=0.95、固定entropy=0.01。
- 跨episode拼满1024个上层frame，再执行4epoch、每批128frame。
- 默认先训练上层1000次PPO更新；此时下层actor/critic/alpha冻结、下层用mean。
- 然后上层冻结、argmax；critic收集1024样本后预热10000次，之后下层完整SAC。下层阶段总预算400万物理step，包含预热样本，完成当前frame后停止。
- 真实移动、返航能耗/时间；1架充电600W，2架各500W；充满后下一次上层决策看到CHARGING再释放；既有FIFO和失败责任划分。
- 下层输入、reward、SAC配置和探索不改；无20步强制重置。

## Server运行

在 ~/Code/JV_UAV 仓库根目录，push/pull新代码后（以下示例GPU0）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u joint_training/staged_v4/train.py --prepare-pretrained --upper-updates 1000 --lower-steps 4000000 --device cuda --output joint_training/staged_v4/runs/collection_local_age_seed43
```

默认上层来源 ~/Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000；默认下层来源 runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt。来源路径不同可加 --upper-source-run 和 --lower-source。准备脚本严格检查来源并固定快照，不会静默换权重。默认不设1–2小时上限；会跑完预算，可Ctrl+C保存。

v4自身续跑（中断后原目录；若日志比checkpoint新则使用新output目录）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u joint_training/staged_v4/train.py --resume joint_training/staged_v4/runs/collection_local_age_seed43/checkpoint.pt --device cuda --output joint_training/staged_v4/runs/collection_local_age_seed43
```

完整完成后延长下层，显式加 --add-lower-steps 4000000。不会重新训练已冻结的上层。

## eval / log / 打包

保留初始、最终、阶段边界、每2000上层frame的3-seed完整eval；每200frame轻量eval。完整eval自动输出上层SOC、serving、概率/角色，下层前300步轨迹、全程backlog/reward、安全事件、training/eval curves与loss。

新增 upper_reward_service_windows.png（上层分项累计与连续服务窗口分布）。frames.jsonl记录上层分项、局部age输入、返航SOC、决策前状态、SOC/requests/角色/责任事件；完整eval的frames记录上层分项与actor原始输入；eval摘要记录分项总和、至少20步服务窗口数量、最大服务窗口。末段服务窗口可能被eval结束截断。训练未达到良好serving/服务窗口时，应检查阶段结果，不因更新数达标便认定上层已学好。

```bash
python3 joint_training/staged_v4/pack_results.py joint_training/staged_v4/runs/collection_local_age_seed43
python3 joint_training/staged_v4/pack_results.py joint_training/staged_v4/runs/collection_local_age_seed43 --critic
```

## 检查

- tests/verify_collection.py：输入不依赖实际backlog、几何范围与age尺度、零列迁移、公式与实际采集P8去重、采集后backlog。
- tests/verify_staged.py：充电与100组旧上层分配对照、阶段冻结、critic-only预热、SAC、精确续跑。
- tests/upper_parity.py：完整1024/4/128 PPO/GAE与历史实现逐参数更新一致。
- tests/CLI_REPORT.json：端到端短跑与绘图/打包检查。测试fixture不是正式350性能的证明。
