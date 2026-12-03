#!/bin/bash
# Evaluations behind the paper, in order.  A result that already exists is skipped (delete it to recompute).
# Run through run_all.sh (it sets ROOT and PY).  CPU-only steps use OTFS_THREADS threads (default 16).
# A failed step is reported and the next steps still run; the summary at the end lists the failures (exit 1 if any).
# Runs that failed the training criterion (pipeline/judge_runs.py) are replaced by their seed-3 retrains in the tables of
# the paper; the *_first files evaluate the same steps with the first runs, as in the comparison of the Limitations.
cd "$ROOT/code" || exit 1; R="$ROOT/runs_v22"; O="$ROOT/results/v22"
ev() { local out="$O/$1"; shift; if [ -f "$out" ]; then echo "[skip] $(basename "$out")"; return; fi
       echo "[eval] $(basename "$out")"; "$@" > "$out.log" 2>&1 && { DONE_N=$((DONE_N+1)); return; }
       echo "[FAILED] $(basename "$out"), see $out.log"; FAILED+=("$(basename "$out")"); }
DONE_N=0; FAILED=()
summary() { echo "== $DONE_N steps computed now, ${#FAILED[@]} failed${FAILED:+: ${FAILED[*]}}"; [ ${#FAILED[@]} -eq 0 ]; }
CPU="env CUDA_VISIBLE_DEVICES= OTFS_DEV=cpu OTFS_THREADS=${OTFS_THREADS:-16}"
EV="$PY -m otfs5.evaluate"
ev main_std.json $EV --out $O/main_std.json --methods ls,thr,gsomp,lmmse --nets crdmS=$R/diffS_std/best.pt,crdmA=$R/diffA_std/best.pt,regA=$R/regA_std/best.pt --steps 1t,5 --n 1024 --snrs 0,5,10,15,20 --speeds 60,120,250,375,500,650,800 --ber --splits test,unseen
ev p1_steps.json $EV --out $O/p1_steps.json --methods lmmse --nets crdmA=$R/diffA_std/best.pt,regA=$R/regA_std/best.pt --steps 1,2,3,5,10,20,50,1t,2t,3t,5t,10t,20t,50t,1t:4,1t:8,5t:8 --n 512 --snrs 0,5,10,15,20 --speeds 500 --splits test,unseen
# Table III: students, three seeds, students on the per-receive-antenna anchor
ev p2_students.json $EV --out $O/p2_students.json --methods lmmse --nets mc16=$R/reg_mc16/best.pt,kd16r=$R/kd_mc16_reg/best.pt,kd16d=$R/kd_mc16_diff/best.pt,mc8=$R/reg_mc8/best.pt,kd8r=$R/kd_mc8_reg/best.pt --n 1024 --snrs 0,5,10,15,20 --speeds 60,120,250,375,500 --ber --splits test,unseen
ev p2_seeds.json $EV --out $O/p2_seeds.json --methods lmmse --nets s1=$R/reg_mc16_s1/best.pt,r1=$R/kd_mc16_reg_s1/best.pt,d1=$R/kd_mc16_diff_s1/best.pt,s2=$R/reg_mc16_s2/best.pt,r2=$R/kd_mc16_reg_s3/best.pt,d2=$R/kd_mc16_diff_s2/best.pt --n 1024 --snrs 0,10,20 --speeds 500 --splits test,unseen
ev p2_seeds_first.json $EV --out $O/p2_seeds_first.json --methods lmmse --nets s1=$R/reg_mc16_s1/best.pt,r1=$R/kd_mc16_reg_s1/best.pt,d1=$R/kd_mc16_diff_s1/best.pt,s2=$R/reg_mc16_s2/best.pt,r2=$R/kd_mc16_reg_s2/best.pt,d2=$R/kd_mc16_diff_s2/best.pt --n 1024 --snrs 0,10,20 --speeds 500 --splits test,unseen
ev p2_rx.json $EV --out $O/p2_rx.json --methods lmmse,lmmse_rx0.25 --nets rx16=$R/rx_mc16_s3/best.pt,rx8=$R/rx_mc8_s3/best.pt --n 1024 --snrs 0,5,10,15,20 --speeds 500 --splits test,unseen
ev p2_rx_first.json $EV --out $O/p2_rx_first.json --methods lmmse,lmmse_rx0.25 --nets rx16=$R/rx_mc16/best.pt,rx8=$R/rx_mc8/best.pt --n 1024 --snrs 0,5,10,15,20 --speeds 500 --splits test,unseen
# Table VIII, Kronecker rows, paired with the per-receive-antenna rows on the same frames (GPU, ~5 min, needs kron_mc16)
ev p2_kron_op.json env P2_RX16=rx_mc16_s3 $PY p2_kron_op.py --out $O/p2_kron_op.json
ev p2_kron_op_first.json $PY p2_kron_op.py --out $O/p2_kron_op_first.json
# anchors: structure, rank, training frames, ablation, teacher and pooling checks, baselines
ev p2_struct.json $PY p2_anchor_struct.py --out $O/p2_struct.json --nets mc32=$R/regA_std/best.pt,mc16=$R/reg_mc16/best.pt
ev p2_kron_tab4.json $PY p2_tab4_kron.py --out $O/p2_kron_tab4.json   # Table IV, Kronecker anchor row (GPU, ~1 min)
ev p2_rank.json $PY p2_rank.py --out $O/p2_rank.json --nets mc32=$R/regA_std/best.pt,mc16=$R/reg_mc16/best.pt
ev p2_ndraws.json $PY p2_ndraws.py --out $O/p2_ndraws.json
ev p2_factor.json $PY p2_factor.py $O/p2_factor.json
ev p2_ablation.json $PY p2_ablation.py
ev p2_r3.json env P2_RX16=rx_mc16_s3 $PY p2_r3.py $O/p2_r3.json
ev p2_r3_first.json $PY p2_r3.py $O/p2_r3_first.json
ev p2_r4.json $CPU $PY p2_r4_cpu.py $O/p2_r4.json
ev p2_r5.json $CPU $PY p2_r5_cpu.py $O/p2_r5.json
[ -f $O/fp16_anchor_check.txt ] || { echo "[eval] fp16_anchor_check.txt"; $PY fp16_check.py > $O/fp16_anchor_check.txt 2>&1; }
# latency: GPU, and CPU on the machine you run on (the paper used an Apple M5 laptop, so CPU times differ)
ev p2_latency_gpu.json $PY p2_latency.py --out $O/p2_latency_gpu.json --nets mc32=$R/regA_std/best.pt,mc16=$R/reg_mc16/best.pt,mc8=$R/reg_mc8/best.pt --device cuda --batch 1,64 --reps 50
ev p2_latency_cpu.json $PY p2_latency.py --out $O/p2_latency_cpu.json --nets mc32=$R/regA_std/best.pt,mc16=$R/reg_mc16/best.pt,mc8=$R/reg_mc8/best.pt --device cpu --threads 1,4,10 --batch 1 --reps 30 --warm 5
# Table VIII latency column, all rows in one run (compare with reference_results/p2_kron_e2e_m5_run2.json, Apple M5); p2_e2e_cpu is the earlier run
# (reference_results/p2_e2e_cpu_m5.json, the first version of 11-03, superseded because Table VIII needs the Kronecker rows
# timed in the same session; most of its rows are slower than run2).
# The paper uses run2. run1 (reference_results/p2_kron_e2e_m5_run1.json) was taken right after heavy load on the laptop
# (15-minute load average 29, against 2.5 before run2), is slower in every row, and was discarded for that reason.
ev p2_e2e_cpu.json $PY p2_e2e.py $O/p2_e2e_cpu.json mc32=$R/regA_std/best.pt,mc16=$R/reg_mc16/best.pt,mc8=$R/reg_mc8/best.pt
ev p2_kron_e2e_cpu.json $PY p2_kron_e2e.py $O/p2_kron_e2e_cpu.json
# trained against random network weights for the same column, needs kron_mc16
ev p2_weight_timing_check.json $PY p2_weight_timing_check.py $R/kron_mc16/best.pt $O/p2_weight_timing_check.json
# Table III, C=8 students over three seeds, and the step and spacing matrix of three diffusion seeds (Section V-B)
ev p2_seeds_c8.json $EV --out $O/p2_seeds_c8.json --methods lmmse --nets s0=$R/reg_mc8/best.pt,r0=$R/kd_mc8_reg/best.pt,s1=$R/reg_mc8_s3/best.pt,r1=$R/kd_mc8_reg_s3/best.pt,s2=$R/reg_mc8_s2/best.pt,r2=$R/kd_mc8_reg_s2/best.pt --n 1024 --snrs 0,10,20 --speeds 500 --splits test,unseen
ev p2_seeds_c8_first.json $EV --out $O/p2_seeds_c8_first.json --methods lmmse --nets s0=$R/reg_mc8/best.pt,r0=$R/kd_mc8_reg/best.pt,s1=$R/reg_mc8_s1/best.pt,r1=$R/kd_mc8_reg_s1/best.pt,s2=$R/reg_mc8_s2/best.pt,r2=$R/kd_mc8_reg_s2/best.pt --n 1024 --snrs 0,10,20 --speeds 500 --splits test,unseen
ev p2_steps_seeds.json $EV --out $O/p2_steps_seeds.json --methods lmmse --nets d0=$R/diffA_std/best.pt,d1=$R/diffA_std_s1/best.pt,d2=$R/diffA_std_s2/best.pt,reg=$R/regA_std/best.pt --steps 1,2,5,10,1t,2t,5t,10t --n 512 --snrs 20 --speeds 500 --splits test
# Table IX, the C=16 network on the masked Kronecker anchor against the shared per-receive-antenna anchor and the full design (GPU)
ev p2_kron_net.json env P2_RX16=rx_mc16_s3 $PY p2_kron_net.py --out $O/p2_kron_net.json
ev p2_kron_net_first.json $PY p2_kron_net.py --out $O/p2_kron_net_first.json
# Section III-B, second networks after the C=16 network, paired with the single networks (GPU)
ev p2_second_stage.json $PY p2_second_stage_eval.py --b runs_v22/boost_c16_c32_s3/best.pt --out $O/p2_second_stage.json
ev p2_second_stage_first.json $PY p2_second_stage_eval.py --out $O/p2_second_stage_first.json
# Table I and Section III-B, residual structure (CPU; needs the joint anchors at 0, 10 and 20 dB built above)
ev p2_residual.json $CPU $PY p2_residual.py --out $O/p2_residual.json --threads ${OTFS_THREADS:-16}
ev p2_resid_followup.json $CPU $PY p2_resid_followup.py --out $O/p2_resid_followup.json --threads ${OTFS_THREADS:-16}
# Section IV, Fig. 2 and Table II, anchors against the number of training frames (CPU, hours; the statistics come from the frames)
ev p2_fs_snr20.json $CPU $PY p2_fs_sweep.py --snr 20 --ns 1024,2048,4096,8192,16384,32768,65536,131072 --nte 512 --ndeff 4096 --threads ${OTFS_THREADS:-16} --out $O/p2_fs_snr20.json
ev p2_fs_snr10.json $CPU $PY p2_fs_sweep.py --snr 10 --ns 1024,2048,4096,8192,16384,32768,65536 --nte 512 --ndeff 4096 --threads ${OTFS_THREADS:-16} --out $O/p2_fs_snr10.json
ev p2_fs_snr20_262k.json $CPU $PY p2_fs_sweep.py --snr 20 --ns 1024,2048,4096,8192,16384,32768,65536,131072,262144 --nte 512 --ndeff 4096 --threads ${OTFS_THREADS:-16} --out $O/p2_fs_snr20_262k.json
[ -f $O/anchor_frames.pdf ] || { echo "[fig] anchor_frames.pdf"; $PY fig_fs.py $O/p2_fs_snr20.json $O/anchor_frames.pdf; }
# Limitations: training criterion over every run, and the survival check of every regression network against its own input (CPU)
ev judge_runs.json $PY ../pipeline/judge_runs.py --runs $R --out $O/judge_runs.json
ev p2_survival.json env OUT=$O/p2_survival.json $CPU $PY p2_survival.py
# Section IV, split of the effective dimension (block structure and sharing) with bootstrap intervals, and the rank-one statistic of Section II-C (CPU)
ev p2_deff_split_snr20.json $CPU $PY p2_deff_split.py --snr 20 --n 131072 --ndeff 4096 --threads ${OTFS_THREADS:-16} --out $O/p2_deff_split_snr20.json
ev p2_svd_frac.json $CPU $PY p2_svd_frac.py --out $O/p2_svd_frac.json
echo P2 EVALUATIONS FINISHED; summary
