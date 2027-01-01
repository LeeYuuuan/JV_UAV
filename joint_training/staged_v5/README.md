# staged_v5: upper overdue-renewal reward

在 staged_v4 上新建的独立实验。v4、v3 保留。只新增上层的超期采集奖励及对应日志/图，不改变下层 reward、输入输出、真实物理模型、失败责任、充电功率/释放时机、PPO/GAE 和分阶段训练设置。

## 上层 reward：每个上层 frame 结算

```
r_upper = 0.5*S
        + mean_k(P8(actual_union_collected_packets_k)/2000)
        - 0.5*mean_k(Bmax_after_collection_k)/2000
        - D_upper
        + overdue_renewal

overdue_renewal = min(3, 0.5*sum_unique_collected_in_frame g(age_before_collection))
g(age) = min(2, max(0, age/2400 - 1))
```

- 沿用 v4 的 serving、P8 collection、线性 backlog 和责任划分项，没有再改 backlog 系数或加分段惩罚；collection 也没有新加上限。charging/waiting 直接罚仍为0。
- S 沿用原口径：frame 中安排服务、结算后存活的架数；collection/backlog 对实际执行的下层 step 求均值，提前终止不虚补10步。
- 新项只使用实际采集事件。先执行移动、能耗和数据到达，再用清空前 age 评分；多个 UAV 同时覆盖同一 sensor 只计一次，同一上层 frame 内同一 sensor 最多计一次。没被采集的点不给这个 bonus。
- τ=2400秒=40个物理step=4个上层frame。单点采集时 age≤2400/3600/4800/7200秒，分别额外给0/0.25/0.5/1；再老也不再增大。每 frame 全队最多+3。
- **这些数值已经是最终上层 reward 单位，不再经过旧的 /10，也不对新项再除以10步。** 一个 age=4800秒的点给+0.5，相当于多一架 serving 的当frame直接收益。
- 新项不进入下层 SAC reward，避免在用户未要求时同时改变两层目标；也没有把真实 backlog 加入 actor 输入。

## τ 为什么先选2400秒

`TAU_SELECTION.json` 保存来源文件指纹、各条轨迹统计和1200–6000秒候选值比较。

使用单独下层最近三个保存节点972000、975000、978000，各seed1001/1002/1003，共9条完整300步轨迹；另参考旧联合版上层训练结束1024017和下层训练结束1424017的完整1000步轨迹。

- 单独下层各轨迹首次访问中位数约35–69步，重复访问的90分位约45–74步，95分位约71–119步。不能用大量相邻step重复覆盖造成的60秒中位数当全图巡回时间。
- τ=2400时，9条下层轨迹重新计分平均+1.695/frame，77.0%的frame拿到新奖励；episode前/中/后三段平均约+1.067/+1.994/+2.024。40.0%的frame达到+3上限，也记录此指标以观察饱和问题。
- τ=6000时平均仅+0.264/frame，前三分之一近乎为0；因此这次选更早开始提供反馈的2400秒。
- 两个旧联合阶段参考轨迹均值约+0.914/+0.688每frame，相对旧serving约+1.02有可见尺度。

这是历史轨迹的只读重算，不是新训练结果。单独下层有简化排班/重置，联合版没有，不能把这些数字当新策略性能保证。联合版三个seed的覆盖轨迹相同，不把它们当三个独立成功样本。episode最初约40个物理step未超期时，额外bonus为0是定义所致；新策略如果一直没实际采到超期点，这项也会为0，日志会直接显示。

## 保留的训练与迁移

- 两层均从原来源迁入 actor；上层仍从仅上层350策略来源 seed46/entropy0.01/u4000 导入；下层仍从单独下层V10固定返航罚v2、至少978000步的策略导入。critic/optimizer/replay重新初始化，准备时严格核对输入和来源并保存SHA256。
- 上层输入保持v4的35维actor特征、50维critic特征；增加输入列零初始化的原迁移方式不变。
- 先冻结下层actor/critic/alpha，下层用mean；上层以跨episode拼满1024个frame更新，4epoch、每批128，训练1000次PPO更新。
- 上层gamma=0.95、GAE lambda=0.95、固定entropy=0.01。
- 完成当前episode后冻结上层，使用argmax；先按原设置收集1024个新transition并预热下层critic10000次，再更新下层完整SAC。下层阶段总预算400万物理step，含预热采样，停止在完整frame边界。
- 100个上层frame/episode，10个60秒物理step/frame；真实能耗和返航，1架充电600W、2架各500W，原FIFO和充满后下次上层决策释放。没有20步强制瞬移/补满电。
- 全局死亡终止、既有下层terminal tail及失败责任处理原样保留。本版仅新增正向更新奖励，没有另行调整终止机制。

## Server：新实验，示例GPU1

本地通过VSCode提交并push，server仓库 `~/Code/JV_UAV` 中pull后运行：

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u joint_training/staged_v5/train.py --prepare-pretrained --upper-updates 1000 --lower-steps 4000000 --device cuda --output joint_training/staged_v5/runs/overdue_tau2400_seed43
```

也可运行 `bash joint_training/staged_v5/run_server_gpu1.sh`。不设1–2小时停止上限，按上述完整预算执行；运行时间取决于硬件。Ctrl+C在frame边界保存。

默认上层来源 `~/Code/P1_J/runs/fixed_g095_l095_seed46_entropy0.01_u4000`；默认下层来源当前JV_UAV仓库下 `runs/reward_v10_return_fixed_v2_serial_seed43/policy_latest.pt`。实际位置不同可显式传 `--upper-source-run`、`--lower-source`。不自动挑其他权重替代。

这次reward改变，不能resume旧v4/v3 checkpoint；新实验仍会迁移原预训练actor。v5自身可以续跑：

```bash
CUDA_VISIBLE_DEVICES=1 python3 -u joint_training/staged_v5/train.py --resume joint_training/staged_v5/runs/overdue_tau2400_seed43/checkpoint.pt --device cuda --output joint_training/staged_v5/runs/overdue_tau2400_seed43
```

完整跑完后增加下层训练，在续跑命令加 `--add-lower-steps 4000000`。若日志比最后checkpoint新，按CLI提示换一个新output目录续跑，避免混合重放日志。

## Log / eval

- `frames.jsonl`：每frame最终reward各项、bonus事件、原始bonus/实际支付bonus、是否封顶、sensor ID、清空前age、采集量、请求概率、SOC、分配/下一状态、失败责任。
- `upper_update_rewards.jsonl`：每次1024-frame PPO更新对应的整段reward均值、绝对值占比、非零比例和超期命中数，跨episode聚合。
- `episodes.jsonl`、`eval.jsonl`、每个完整eval的`summary.json`：分项总和/每frame均值、绝对贡献占比、bonus非零比例/封顶比例。绝对占比的分母是所有项绝对值之和，不除以相互抵消后的总reward。
- 完整eval `trace.json.gz`：逐物理step的实际采集ID、清空前age、每点采集量和新项支付情况；`upper_overdue`独立于下层`terms`，不会混入SAC。
- 保留每200frame轻量eval、每2000frame三seed完整eval、初始/结束/阶段边界完整eval；保存原上层SOC/serving/概率图，下层前300步轨迹、全程backlog、reward、安全事件、loss及training/eval curves。
- 新增每次完整eval的 `upper_overdue_reward.png`：逐frame各项、bonus实际/封顶前值、最大age、绝对贡献比例。根目录 `upper_reward_curves.png` 展示随训练episode的各项均值、bonus触发率/占比及eval bonus。
- `overdue_calibration.json`：运行时复制τ的选择依据，打包时自动带上。

打包：

```bash
python3 joint_training/staged_v5/pack_results.py joint_training/staged_v5/runs/overdue_tau2400_seed43
python3 joint_training/staged_v5/pack_results.py joint_training/staged_v5/runs/overdue_tau2400_seed43 --critic
```

## 验证

`tests/verify_overdue.py` 验证清空前age、重复覆盖去重、两级上限、提前终止、真实训练日志中非零bonus与下层reward不混入；`verify_collection.py`验证原collection/输入；`verify_staged.py`验证充电100组旧调度对照、冻结/预热/续跑；`upper_parity.py`验证1024/4/128 PPO与历史实现参数更新完全相同。

检查报告和端到端短跑摘要在 `tests/*REPORT.json`、`tests/PHYSICS_PARITY.json`。短跑使用2-frame episode来验证流程，不能用其为0的bonus评估正式100-frame实验效果。没有在本地启动正式长训练。
