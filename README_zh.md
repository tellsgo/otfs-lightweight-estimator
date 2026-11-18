# Cost Analysis of Anchored MIMO-OTFS Channel Estimators: Residual Structure, Finite-Sample Anchors and Small Networks

English: [README.md](README.md)

锚定式MIMO-OTFS信道估计器由线性LMMSE锚点和细化网络组成。本文问两件事：网络还能学到什么，权重存在哪里。联合锚点的残差重尾，网络能预测其中很大一部分。网络之后，线性预测器和小感知机几乎预测不出东西，但在较小网络之后再接一个网络，仍能再好最多0.59 dB。一步trailing扩散胜过默认的五步，同架构的回归网络又胜过二者，知识蒸馏没有一致收益。存储在锚点上，锚点是样本估计，它的超额误差由有效维数决定，重尾会抬高有效维数。各接收天线共享的锚点和可分离的Kronecker锚点都能把它降下来。Kronecker锚点配2.8M参数的网络，权重字节比联合锚点配8.3M参数网络少58倍。


## 目录

| 目录 | 内容 |
|---|---|
| `code/` | 仿真与模型代码（`otfs5/`是公共库，其余是本文的实验脚本） |
| `paths/` | DeepMIMO v3射线追踪路径（9个城市，纽约作为未见城市；使用条款见`paths/README.md`） |
| `configs/runs/` | 本文每个网络的训练配置（原始训练时保存的config.json） |
| `pipeline/` | 一键运行的步骤：`train_run.py`训练，`steps.sh`评估，`check_results.py`对比 |
| `reference_results/` | 论文里数字的出处（原始结果），用于对比你复现的结果 |
| `results/v21/`，`runs_v21/`，`lmmse_v21/` | 运行后生成：结果、网络、LMMSE锚点 |

## 环境

需要Linux和NVIDIA GPU。论文大部分结果在RTX PRO 6000 96 GB上得到，第IV-B节第二级网络的评估在RTX 3080上运行（见其参考文件的`gpu`字段），标注CPU的步骤在CPU上运行。

```
conda create -n otfs python=3.10 -y && conda activate otfs
# 先按 https://pytorch.org 安装与你的CUDA匹配的torch 2.9.1，再：
pip install -r requirements.txt
```

## 一键运行

```
bash run_all.sh smoke    # 先做环境检查：GPU上几分钟；没有GPU时加 OTFS_DEV=cpu，约半小时
bash run_all.sh weights  # 下载论文训练好的网络（397 MB，GitHub release），之后 eval、check 不必训练
bash run_all.sh          # 完整复现：训练全部网络，跑全部评估，最后和论文数字对比
```

也可以分步：`bash run_all.sh train`、`bash run_all.sh eval`、`bash run_all.sh check`。用哪块GPU由`CUDA_VISIBLE_DEVICES`决定，python由`PY`指定，例如：

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

中断后重新运行同一条命令即可：训练好的网络（目录里有`DONE`）和已有的结果会自动跳过，训练到一半的网络从`last.pt`继续。某一步评估失败不会中断其余步骤：`eval`会报告它、继续跑完剩下的步骤，并在最后列出全部失败项（日志在`results/v21/`）。长任务请放在`tmux`或`screen`里跑。

## 需要的算力

本文共训练24个网络，按每步约0.5秒估计，单卡训练约150 GPU小时，另加锚点构建和评估若干小时；用`run_all.sh weights`可免去训练，只需评估，但锚点构建和全部评估仍要若干GPU小时、占数十GB硬盘。LMMSE锚点按信噪比网格缓存在`lmmse_v21/`，可能占用数十GB硬盘，构建联合锚点时显存建议不少于48 GB。训练`boost_c16_c32`时要同时放下联合锚点和一个C=32网络，约10 GB显存。第IV、V节的CPU步骤（残差结构、训练帧数扫描）用16线程要跑数小时，内存最多约30 GB。

## 结果与论文的对应

| 论文内容 | 脚本（`code/`） | 结果文件（`results/v21/`，参考值在`reference_results/`） |
|---|---|---|
| 表I，仿真参数（只汇集正文已有数值） | — | — |
| 表II，锚点之后和网络之后的残差结构（CPU） | p2_residual.py，residual_test.py（用summ_residual.py打印） | p2_residual.json |
| 第IV-B节，结构在哪里：导频窗外能量、重尾（CPU） | p2_resid_followup.py | p2_resid_followup.json |
| 第IV-B节，C=16网络之后的第二级网络：A为`series_c16_c32`，B为`boost_c16_c32` | p2_second_stage.py（训练），p2_second_stage_eval.py | p2_second_stage.json（A、B对应键`A`、`B`） |
| 第IV-C节，扩散教师与回归网络的比较 | p2_r3.py | p2_r3.json |
| 第V节、图2和表III，锚点随训练帧数的变化、有效维数（CPU） | p2_fs_sweep.py，fig_fs.py | p2_fs_snr20.json，p2_fs_snr10.json，p2_fs_snr20_262k.json，anchor_frames.pdf |
| 表IV，小网络与蒸馏，C=16和C=8各三个种子 | otfs5.evaluate | p2_students.json，p2_seeds.json，p2_seeds_c8.json |
| 表IV的扩散行，以及三个扩散种子的步数与间隔矩阵（第VI-A节） | otfs5.evaluate | main_std.json，p1_steps.json，p2_steps_seeds.json |
| 表V，锚点结构、低秩、阈值与SOMP基线 | p2_anchor_struct.py，p2_rank.py，p2_r3.py | p2_struct.json，p2_rank.json，p2_r3.json |
| 表V的Kronecker锚点行（GPU，约1分钟） | p2_tab4_kron.py | p2_kron_tab4.json |
| 表VI，训练帧数 | p2_ndraws.py | p2_ndraws.json |
| 表VII，逐接收天线锚点消融 | p2_factor.py，p2_ablation.py，p2_r3.py | p2_factor.json，p2_ablation.json，p2_r3.json |
| 基线参数敏感性、窗口外能量下限（CPU） | p2_r4_cpu.py，p2_r5_cpu.py | p2_r4.json，p2_r5.json |
| 表VIII、表IX，成本、时延、工作点 | p2_latency.py，p2_e2e.py，otfs5.evaluate | p2_latency_gpu.json，p2_latency_cpu.json，p2_rx.json |
| 表IX的Kronecker行与时延列（所有行同一次运行测得） | p2_kron_op.py，p2_kron_e2e.py，p2_weight_timing_check.py | p2_kron_op.json，p2_kron_e2e_cpu.json（参考：p2_kron_e2e_m5_run2.json），p2_weight_timing_check.json |
| 表X，掩蔽Kronecker锚点上的C=16网络，对比共享逐接收天线锚点和完整设计 | p2_kron_net.py | p2_kron_net.json |
| 半精度锚点检查 | fp16_check.py | fp16_anchor_check.txt |

`bash run_all.sh check`会逐个文件比较你的结果和参考值，列出最大差值。重新训练的网络和不同的GPU会带来小差异，一般在百分之几到十分之一dB，论文的结论不应改变。

## 注意

- 每个结果对应的命令都在`pipeline/steps.sh`里，按论文顺序排列，可以单独复制出来运行。
- 带`(CPU)`的步骤按论文的做法在CPU上运行（`OTFS_DEV=cpu`）。CPU和GPU的随机数生成器不同，抽到的测试帧也不同，所以这些步骤要和CPU的参考值比。
- 论文中的CPU时延是在Apple M5笔记本上测的。你的机器测出的毫秒数会不同，要看的是各方案之间的比值。
- `reference_results/p2_kron_net.json`中的`joint_c32`（完整设计）来自同一评估在同一GPU、同一组帧上的另一次运行。`p2_kron_net.py`在一次运行中算出所有行。
- 参考文件中原来指向原始机器上文件的字段，已改为本仓库中的对应路径，数字不变。
- 因计算服务器中断，`series_c16_c32`分两段、`boost_c16_c32`分三段训练完成。`boost_c16_c32`的60,000步中最后5,000步换了GPU。第55,000步的权重与最终权重在`p2_second_stage.json`的帧上相差不超过0.004 dB。
- 路径数据来自DeepMIMO v3数据集（ITA 2019），使用时请引用。

## 许可

代码：MIT（见`LICENSE`）。射线追踪路径：见`paths/README.md`。
