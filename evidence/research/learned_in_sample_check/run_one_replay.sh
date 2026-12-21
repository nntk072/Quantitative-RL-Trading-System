#!/bin/bash
# usage: one.sh <key>  -- deterministic replay of ppo_final.zip on full 2025 (training data; selects nothing)
L=/scratch/work/nguyenl37/Quantitative-RL-Trading-System/logs/agents/quantitative_trading_engineer/20261218_v103_validation_testing_stages/in_sample_check
cd /scratch/work/nguyenl37/Quantitative-RL-Trading-System/.worktrees/v103-day-risk || exit 1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
RUN=$(ls -d outputs/gpu_experiment_runs/thesis_v103_four_arm_q1_validation_apr_oct_testing/runs/attempts/$1/attempt1/*/*/ | head -1)
timeout 7200 /scratch/work/nguyenl37/Quantitative-RL-Trading-System/.venv-x86/bin/python -m evaluation.reanalysis.runner --run "$RUN" --output $L/out/$1 --train-only-screen --deterministic --allow-historical > $L/logs_$1.log 2>&1
echo "$1 rc=$?" >> $L/done.txt
