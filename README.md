# Cost Analysis of Anchored MIMO-OTFS Channel Estimators: Residual Structure, Finite-Sample Anchors and Small Networks

Code for the paper of the same title (under review). The preprint link will be added here.

An anchored MIMO-OTFS channel estimator is a linear LMMSE anchor followed by a refinement network. The paper asks what the network can still learn and where the weights sit. The residual of the joint anchor is heavy-tailed and largely predictable by a network, a linear predictor and a small perceptron find almost nothing after the network, and a second network after a smaller one still gains up to 0.59 dB. One trailing diffusion step beats five default steps, a regression network beats both, and distillation gives no consistent gain. Storage sits in the anchor, a sample estimate, whose excess error follows an effective dimension that the heavy tails raise. A shared per-receive-antenna anchor and a separable Kronecker anchor cut it, and the Kronecker anchor with a 2.8 million parameter network stores 58 times fewer weight bytes than the joint anchor with an 8.3 million parameter network.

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

Linux with an NVIDIA GPU. Most results of the paper were obtained on an RTX PRO 6000 with 96 GB. The evaluation of the second networks of Section IV-B ran on an RTX 3080 (the `gpu` field of its reference file), and the steps marked CPU ran on the CPU.

```
conda create -n otfs python=3.10 -y && conda activate otfs
# install torch 2.9.1 for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

## Reproduce

```
bash run_all.sh smoke                     # environment check: minutes on a GPU, about half an hour with OTFS_DEV=cpu
bash run_all.sh weights                   # download the trained networks of the paper (397 MB release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. A failed evaluation step does not stop the others: `eval` reports it, runs the remaining steps and lists every failure at the end (its log is in `results/v21/`). Run long jobs inside `tmux` or `screen`.

## Compute

Training all 24 networks of the paper takes about 150 GPU hours on one GPU (about 0.5 s per step), plus a few hours for anchors and evaluation. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and tens of GB of disk. The LMMSE anchors are cached per SNR in `lmmse_v21/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory, and training `boost_c16_c32` holds the joint anchor and a C=32 network at once (about 10 GB). The CPU steps of Sections III and IV (residual structure and training-frame sweeps) take hours with 16 threads and up to about 30 GB of memory.

## Results and the paper

Table numbers refer to the submitted version.

| In the paper | Script (`code/`) | Result file (`results/v21/`, reference in `reference_results/`) |
|---|---|---|
| Table I, simulation parameters (collects values stated in the text) | — | — |
| Table II, residual structure after the anchor and after the network (CPU) | p2_residual.py, residual_test.py (print with summ_residual.py) | p2_residual.json |
| Section IV-B, where the structure sits: energy outside the pilot windows, heavy tail (CPU) | p2_resid_followup.py | p2_resid_followup.json |
| Section IV-B, second networks after the C=16 network: A = `series_c16_c32`, B = `boost_c16_c32` | p2_second_stage.py (training), p2_second_stage_eval.py | p2_second_stage.json (A and B under the keys `A`, `B`) |
| Section IV-C, diffusion teacher against the regression network | p2_r3.py | p2_r3.json |
| Section V, Fig. 2 and Table III, anchors against the number of training frames, effective dimensions (CPU) | p2_fs_sweep.py, fig_fs.py | p2_fs_snr20.json, p2_fs_snr10.json, p2_fs_snr20_262k.json, anchor_frames.pdf |
| Table IV, small networks and distillation, three seeds for C=16 and C=8 | otfs5.evaluate | p2_students.json, p2_seeds.json, p2_seeds_c8.json |
| Table IV diffusion rows and the step and spacing matrix over three diffusion seeds (Section VI-A) | otfs5.evaluate | main_std.json, p1_steps.json, p2_steps_seeds.json |
| Table V, anchor structure, low rank, threshold and SOMP baselines | p2_anchor_struct.py, p2_rank.py, p2_r3.py | p2_struct.json, p2_rank.json, p2_r3.json |
| Table V, Kronecker anchor row (GPU, ~1 min) | p2_tab4_kron.py | p2_kron_tab4.json |
| Table VI, number of training frames | p2_ndraws.py | p2_ndraws.json |
| Table VII, per-receive-antenna anchor ablation | p2_factor.py, p2_ablation.py, p2_r3.py | p2_factor.json, p2_ablation.json, p2_r3.json |
| Baseline sensitivity and the out-of-window energy floor (CPU) | p2_r4_cpu.py, p2_r5_cpu.py | p2_r4.json, p2_r5.json |
| Tables VIII and IX, cost, latency, operating points | p2_latency.py, p2_e2e.py, otfs5.evaluate | p2_latency_gpu.json, p2_latency_cpu.json, p2_rx.json |
| Table IX, Kronecker rows and the latency column, all rows timed in one run | p2_kron_op.py, p2_kron_e2e.py, p2_weight_timing_check.py | p2_kron_op.json, p2_kron_e2e_cpu.json (reference: p2_kron_e2e_m5_run2.json), p2_weight_timing_check.json |
| Table X, C=16 network on the masked Kronecker anchor against the shared per-receive-antenna anchor and the full design | p2_kron_net.py | p2_kron_net.json |
| Half-precision anchor check | fp16_check.py | fp16_anchor_check.txt |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.
- The CPU latencies in the paper were measured on an Apple M5 laptop. Your milliseconds will differ; compare the ratios between methods.
- In `reference_results/p2_kron_net.json` the values `joint_c32` (full design) come from a separate run of the same evaluation on the same GPU and frames. `p2_kron_net.py` computes all rows in one run.
- In the reference files, fields that named files on the original machines give the corresponding paths in this package. The numbers are unchanged.
- `series_c16_c32` was trained in two parts and `boost_c16_c32` in three, after interruptions of the computing server. For `boost_c16_c32` the last 5,000 of its 60,000 steps ran on a different GPU. The weights at 55,000 steps and the final weights differ by at most 0.004 dB on the frames of `p2_second_stage.json`.

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
