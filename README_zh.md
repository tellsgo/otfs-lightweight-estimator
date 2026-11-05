# Where the Cost of an Anchored MIMO-OTFS Channel Estimator Lies: Small Networks, Distillation and Structured Anchors

English: [README.md](README.md)

锚定式MIMO-OTFS信道估计器（线性LMMSE锚点加神经网络细化）的存储、计算量和时延分别花在哪里。结论：存储主要在锚点，时延主要在网络；知识蒸馏没有带来一致收益；每根接收天线一个锚点、统计量跨天线合并，权重少16倍且更准，配一个小网络后存储少54倍、CPU时延低3.6倍。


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

需要Linux和NVIDIA GPU（论文结果在RTX PRO 6000 96 GB上得到）。

```
conda create -n otfs python=3.10 -y && conda activate otfs
# 先按 https://pytorch.org 安装与你的CUDA匹配的torch 2.9.1，再：
pip install -r requirements.txt
```

## 一键运行

```
bash run_all.sh smoke    # 先做环境检查：GPU上几分钟；没有GPU时加 OTFS_DEV=cpu，约半小时
bash run_all.sh weights  # 下载论文训练好的网络（240 MB，GitHub release），之后 eval、check 不必训练
bash run_all.sh          # 完整复现：训练全部网络，跑全部评估，最后和论文数字对比
```

也可以分步：`bash run_all.sh train`、`bash run_all.sh eval`、`bash run_all.sh check`。用哪块GPU由`CUDA_VISIBLE_DEVICES`决定，python由`PY`指定，例如：

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

中断后重新运行同一条命令即可：训练好的网络（目录里有`DONE`）和已有的结果会自动跳过，训练到一半的网络从`last.pt`继续。长任务请放在`tmux`或`screen`里跑。

## 需要的算力

本文共训练16个网络，按每步约0.5秒估计，单卡训练约97 GPU小时，另加锚点构建和评估若干小时；用`run_all.sh weights`可免去训练，只需评估，但锚点构建和全部评估仍要若干GPU小时、占数十GB硬盘。LMMSE锚点按信噪比网格缓存在`lmmse_v21/`，可能占用数十GB硬盘，构建联合锚点时显存建议不少于48 GB。

## 结果与论文的对应

| 论文内容 | 结果文件（`results/v21/`，参考值在`reference_results/`） |
|---|---|
| 表I（小网络、蒸馏、三个种子） | p2_students.json，p2_seeds.json |
| 扩散步数扫描 | p1_steps.json，main_std.json |
| 表II（锚点结构、低秩、阈值与SOMP基线） | p2_struct.json，p2_rank.json，p2_r3.json |
| 表II的Kronecker锚点行（GPU，约1分钟） | p2_kron_tab4.json |
| 表III（训练帧数） | p2_ndraws.json |
| 表IV（逐接收天线锚点消融） | p2_factor.json，p2_ablation.json，p2_r3.json |
| 基线参数敏感性、窗口外能量下限 | p2_r4.json，p2_r5.json（CPU） |
| 表V、表VI（成本、时延、工作点） | p2_latency_gpu.json，p2_latency_cpu.json，p2_rx.json |
| 表VI的Kronecker行与时延列（所有行同一次运行测得） | p2_kron_op.json，p2_kron_e2e_cpu.json（参考：p2_kron_e2e_m5_run2.json），p2_weight_timing_check.json |
| 半精度锚点检查 | fp16_anchor_check.txt |

`bash run_all.sh check`会逐个文件比较你的结果和参考值，列出最大差值。重新训练的网络和不同的GPU会带来小差异，一般在百分之几到十分之一dB，论文的结论不应改变。

## 注意

- 每个结果对应的命令都在`pipeline/steps.sh`里，按论文顺序排列，可以单独复制出来运行。
- 带`(CPU)`的步骤按论文的做法在CPU上运行（`OTFS_DEV=cpu`）。CPU和GPU的随机数生成器不同，抽到的测试帧也不同，所以这些步骤要和CPU的参考值比。
- 论文中的CPU时延是在Apple M5笔记本上测的。你的机器测出的毫秒数会不同，要看的是各方案之间的比值。
- 路径数据来自DeepMIMO v3数据集（ITA 2019），使用时请引用。

## 许可

代码：MIT（见`LICENSE`）。射线追踪路径：见`paths/README.md`。
