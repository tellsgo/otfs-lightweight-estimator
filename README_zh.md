# Structured Linear Anchors for Learned MIMO-OTFS Channel Estimation: A Finite-Sample Analysis

English: [README.md](README.md)

锚定式MIMO-OTFS信道估计器先用线性LMMSE锚点给出初估，再用神经网络细化。本文回答三个问题：线性锚点要多少训练帧，结构化锚点为什么要得少，网络在锚点之上还要学什么。结论：存储几乎全在锚点，而锚点是样本估计；它的超额误差由一个有效维数决定，重尾信道把联合锚点的有效维数推到输入维数的1.44倍，理论预测与仿真吻合。逐接收天线处理并共享一张图，有效维数降6.9倍（两项没有分开），权重少16倍，到262,144帧仍看不出联合锚点占优。锚点残差有二阶以外的结构：网络能预测其43–67%，而用8倍训练帧重拟线性锚点只拿回约8%。Kronecker锚点配2.8M参数网络，比联合锚点配8.3M网络少存58倍，20 dB下测试城市差0.57 dB、未见城市差0.78 dB；它与共享锚点之差分不开训练波动，按存储推荐。 仓库同时保存arXiv长版的实验（蒸馏、扩散采样器、第二级网络）。

本版为v22（release v1.2）。`code/otfs5/sim.py`曾把线性的径功率当成dB读入，使每条径幅度相同，修复后全部网络重训、全部结果重算；时延文件除外，计时用随机权重，与信道无关。


## 目录

| 目录 | 内容 |
|---|---|
| `code/` | 仿真与模型代码（`otfs5/`是公共库，其余是本文的实验脚本） |
| `paths/` | DeepMIMO v3射线追踪路径（9个城市，纽约作为未见城市；使用条款见`paths/README.md`） |
| `configs/runs/` | 本文每个网络的训练配置（原始训练时保存的config.json） |
| `pipeline/` | 一键运行的步骤：`train_run.py`训练，`steps.sh`评估，`check_results.py`对比 |
| `reference_results/` | 论文里数字的出处（原始结果），用于对比你复现的结果 |
| `results/v22/`，`runs_v22/`，`lmmse_v22/` | 运行后生成：结果、网络、LMMSE锚点 |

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
bash run_all.sh weights  # 下载论文训练好的网络（469 MB，GitHub release），之后 eval、check 不必训练
bash run_all.sh          # 完整复现：训练全部网络，跑全部评估，最后和论文数字对比
```

也可以分步：`bash run_all.sh train`、`bash run_all.sh eval`、`bash run_all.sh check`。用哪块GPU由`CUDA_VISIBLE_DEVICES`决定，python由`PY`指定，例如：

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

中断后重新运行同一条命令即可：训练好的网络（目录里有`DONE`）和已有的结果会自动跳过，训练到一半的网络从`last.pt`继续。某一步评估失败不会中断其余步骤：`eval`会报告它、继续跑完剩下的步骤，并在最后列出全部失败项（日志在`results/v22/`）。长任务请放在`tmux`或`screen`里跑。

## 需要的算力

本文共训练30个网络（24个首训加6个重训），按每步约0.5秒估计，单卡训练约190 GPU小时，另加锚点构建和评估若干小时；用`run_all.sh weights`可免去训练，只需评估，但锚点构建和全部评估仍要若干GPU小时、占数十GB硬盘。LMMSE锚点按信噪比网格缓存在`lmmse_v22/`，可能占用数十GB硬盘，构建联合锚点时显存建议不少于48 GB。训练`boost_c16_c32`时要同时放下联合锚点和一个C=32网络，约10 GB显存。第IV、V节的CPU步骤（残差结构、训练帧数扫描）用16线程要跑数小时，内存最多约30 GB。

## 结果与论文的对应

| 论文内容 | 脚本（`code/`） | 结果文件（`results/v22/`，参考值在`reference_results/`） |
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
| 局限一节，30次训练的判据 | pipeline/judge_runs.py | judge_runs.json |
| 局限一节，每个回归网络对比自身输入（CPU） | p2_survival.py | p2_survival.json |
| 上面各项改用首训网络的对照 | 同上 | p2_rx_first.json，p2_kron_op_first.json，p2_kron_net_first.json，p2_r3_first.json，p2_second_stage_first.json，p2_seeds_first.json，p2_seeds_c8_first.json |

`bash run_all.sh check`会逐个文件比较你的结果和参考值，列出最大差值。重新训练的网络和不同的GPU会带来小差异，一般在百分之几到十分之一dB，论文的结论不应改变。

## 注意

- 每个结果对应的命令都在`pipeline/steps.sh`里，按论文顺序排列，可以单独复制出来运行。
- 带`(CPU)`的步骤按论文的做法在CPU上运行（`OTFS_DEV=cpu`）。CPU和GPU的随机数生成器不同，抽到的测试帧也不同，所以这些步骤要和CPU的参考值比。
- 论文中的CPU时延是在Apple M5笔记本上测的。你的机器测出的毫秒数会不同，要看的是各方案之间的比值。
- 参考文件中原来指向原始机器上文件的字段，已改为本仓库中的对应路径，数字不变。
- 30次训练中有10次按论文的训练判据没有离开损失的初始平台（`pipeline/judge_runs.py`，判据在看到最初几次失败后定下，只看训练损失）。每个失败的首训换种子3重训一次（`configs/runs/*_s3.json`），其中4个重训仍失败。论文的表用通过判据的网络和重训网络，`*_first.json`参考文件给出用首训网络的同一组评估。30个网络都在权重发布包里。
- 时延文件（`p2_latency_gpu.json`、`p2_latency_cpu_m5.json`、`p2_e2e_cpu_m5.json`、`p2_kron_e2e_m5_run2.json`、`p2_weight_timing_check.json`）沿用第一版，计时与训练出的数值和信道无关。
- 路径数据来自DeepMIMO v3数据集（ITA 2019），使用时请引用。

## 许可

代码：MIT（见`LICENSE`）。射线追踪路径：见`paths/README.md`。
