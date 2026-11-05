# Where the Cost of an Anchored MIMO-OTFS Channel Estimator Lies: Small Networks, Distillation and Structured Anchors

Code for the paper of the same title (under review). The preprint link will be added here.

An anchored MIMO-OTFS channel estimator is a linear LMMSE anchor followed by a refinement network. The paper measures where its storage, computation and latency go: storage sits in the anchor and latency in the network. Knowledge distillation gives no consistent gain. One anchor per receive antenna, with statistics pooled across antennas, needs 16 times fewer weights and is more accurate; with a small network it needs 54 times less storage and runs 3.6 times faster on a CPU.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Simulator and models (`otfs5/` is the shared library, the other scripts are the experiments of this paper) |
| `paths/` | DeepMIMO v3 ray-tracing paths, nine cities, New York held out as the unseen city (see `paths/README.md` for terms) |
| `configs/runs/` | Training configuration of every network of the paper (the `config.json` saved at training time) |
| `pipeline/` | The one-command steps: `train_run.py` trains, `steps.sh` evaluates, `check_results.py` compares |
| `reference_results/` | The raw results behind the numbers in the paper, to compare your run against |
| `results/v21/`, `runs_v21/`, `lmmse_v21/` | Created by a run: results, networks, LMMSE anchors |

## Environment

Linux with an NVIDIA GPU. The results of the paper were obtained on an RTX PRO 6000 with 96 GB.

```
conda create -n otfs python=3.10 -y && conda activate otfs
# install torch 2.9.1 for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

## Reproduce

```
bash run_all.sh smoke                     # environment check: minutes on a GPU, about half an hour with OTFS_DEV=cpu
bash run_all.sh weights                   # download the trained networks of the paper (240 MB release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. Run long jobs inside `tmux` or `screen`.

## Compute

Training all 16 networks of the paper takes about 97 GPU hours on one GPU (about 0.5 s per step), plus a few hours for anchors and evaluation. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and tens of GB of disk. The LMMSE anchors are cached per SNR in `lmmse_v21/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory.

## Results and the paper

Table numbers refer to the submitted version.

| In the paper | Result file (`results/v21/`, reference in `reference_results/`) |
|---|---|
| Table I, small networks, distillation, three seeds | p2_students.json, p2_seeds.json |
| Diffusion step sweep | p1_steps.json, main_std.json |
| Table II, anchor structure, low rank, threshold and SOMP baselines | p2_struct.json, p2_rank.json, p2_r3.json |
| Table II, Kronecker anchor row (GPU, ~1 min) | p2_kron_tab4.json |
| Table III, number of training frames | p2_ndraws.json |
| Table IV, per-receive-antenna anchor ablation | p2_factor.json, p2_ablation.json, p2_r3.json |
| Baseline sensitivity and the out-of-window energy floor (CPU) | p2_r4.json, p2_r5.json |
| Tables V and VI, cost, latency, operating points | p2_latency_gpu.json, p2_latency_cpu.json, p2_rx.json |
| Table VI, Kronecker rows and the latency column, all rows timed in one run | p2_kron_op.json, p2_kron_e2e_cpu.json (reference: p2_kron_e2e_m5_run2.json), p2_weight_timing_check.json |
| Half-precision anchor check | fp16_anchor_check.txt |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.
- The CPU latencies in the paper were measured on an Apple M5 laptop. Your milliseconds will differ; compare the ratios between methods.

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
