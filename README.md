# Structured Linear Anchors for Learned MIMO-OTFS Channel Estimation: A Finite-Sample Analysis

Code for the paper of the same title (under review). The preprint link will be added here.

An anchored MIMO-OTFS channel estimator is a linear LMMSE anchor followed by a refinement network. Almost all of its stored weights sit in the anchor, which is a sample estimate. Its excess error follows an effective dimension that heavy-tailed channels raise above the input dimension, and the prediction follows the simulated anchors over training-set sizes. Processing each receive antenna separately with one shared map lowers the effective dimension several times and the weights 16 times, without a loss of accuracy at the tested training-set sizes. The anchor residual still holds structure beyond second order that a regression network predicts. A masked Kronecker anchor with a 2.8 million parameter network stores 58 times fewer weight bytes than the joint anchor with an 8.3 million parameter network. The repository also holds the experiments of the longer arXiv version (distillation, diffusion samplers, second networks).

This is version v22 (release v1.2). It follows a fix of the path powers in `code/otfs5/sim.py`, which had read the linear path powers as dB and so gave every path the same amplitude. All networks were retrained and all results regenerated, except the latency files, which time random weights and do not depend on the channels.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Simulator and models (`otfs5/` is the shared library, the other scripts are the experiments of this paper) |
| `paths/` | DeepMIMO v3 ray-tracing paths, nine cities, New York held out as the unseen city (see `paths/README.md` for terms) |
| `configs/runs/` | Training configuration of every network of the paper (the `config.json` saved at training time) |
| `pipeline/` | The one-command steps: `train_run.py` trains, `steps.sh` evaluates, `check_results.py` compares |
| `reference_results/` | The raw results behind the numbers in the paper, to compare your run against |
| `results/v22/`, `runs_v22/`, `lmmse_v22/` | Created by a run: results, networks, LMMSE anchors |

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
bash run_all.sh weights                   # download the trained networks of the paper (469 MB release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. A failed evaluation step does not stop the others: `eval` reports it, runs the remaining steps and lists every failure at the end (its log is in `results/v22/`). Run long jobs inside `tmux` or `screen`.

## Compute

Training all 30 networks of the paper, 24 first runs and 6 retrains, takes about 190 GPU hours on one GPU (about 0.5 s per step), plus a few hours for anchors and evaluation. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and tens of GB of disk. The LMMSE anchors are cached per SNR in `lmmse_v22/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory, and training `boost_c16_c32` holds the joint anchor and a C=32 network at once (about 10 GB). The CPU steps of Sections III and IV (residual structure and training-frame sweeps) take hours with 16 threads and up to about 30 GB of memory.

## Results and the paper

Table numbers refer to the submitted version.

| In the paper | Script (`code/`) | Result file (`results/v22/`, reference in `reference_results/`) |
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
| Limitations, training criterion over all 30 runs | pipeline/judge_runs.py | judge_runs.json |
| Limitations, every regression network against its own input (CPU) | p2_survival.py | p2_survival.json |
| The comparisons above with the first runs instead of the retrains | as above | p2_rx_first.json, p2_kron_op_first.json, p2_kron_net_first.json, p2_r3_first.json, p2_second_stage_first.json, p2_seeds_first.json, p2_seeds_c8_first.json |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.
- The CPU latencies in the paper were measured on an Apple M5 laptop. Your milliseconds will differ; compare the ratios between methods.
- In the reference files, fields that named files on the original machines give the corresponding paths in this package. The numbers are unchanged.
- Ten of the 30 training runs did not leave the initial plateau of the loss by the training criterion of the paper (`pipeline/judge_runs.py`, fixed after the first failures had been seen and judged on the training loss alone). Each failed first run was repeated once with seed 3 (`configs/runs/*_s3.json`), and four repeats failed again. The tables of the paper use the passing runs and the retrains, and the `*_first.json` reference files give the same evaluations with the first runs. All 30 networks are in the weights release.
- The latency files (`p2_latency_gpu.json`, `p2_latency_cpu_m5.json`, `p2_e2e_cpu_m5.json`, `p2_kron_e2e_m5_run2.json`, `p2_weight_timing_check.json`) are those of the first version, since timing does not depend on the trained values or the channels.

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
