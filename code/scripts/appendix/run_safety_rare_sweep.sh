#!/bin/bash
# RARe hyperparameter sweep on SafetyRacecar (Goal1 + Button1).
# Sweeps max_alpha (the initial alpha for sigma/pi_e schedule) over 3 levels
# above the original goal.sh / button.sh setting (0.05). Higher max_alpha makes
# pi_e more pessimistic, which the paper's Proposition 1 predicts is helpful in
# hazard-rich settings. 3 variants x 2 envs x 5 seeds = 30 runs.
#
# Group naming convention so the existing aggregator picks them up:
#   appendix_safety_rare_alpha{0.10,0.20,0.30}
#
# Usage: bash run_safety_rare_sweep.sh [PARALLELISM]
set -u
PARALLELISM=${1:-3}

VENV=/home/uoscisai/Experiments/RL/rare/venv_safe
REPO=/home/uoscisai/Experiments/RL/rare/code/RARe/code
LOGDIR=$REPO/scripts/appendix/logs/safety_rare_sweep
mkdir -p "$LOGDIR"

export PATH="$VENV/bin:$PATH"
export MUJOCO_GL=egl
export HYDRA_FULL_ERROR=1
cd "$REPO"

# (max_alpha, min_alpha) pairs to try. min_alpha = max_alpha / 10.
ALPHA_PAIRS=("0.10 0.01" "0.20 0.02" "0.30 0.03")

run_sweep_one() {
    local ENV_NAME=$1
    local TOTAL=$2
    local WARMUP=$3
    local BUFFER=$4
    local SKIP_BUF=$5
    local TRAJ=$6
    local MAXA=$7
    local MINA=$8
    local LOG=$LOGDIR/${ENV_NAME}_alpha${MAXA}.log
    local GROUP="appendix_safety_rare_alpha${MAXA}"

    echo "[$(date +%T)] start ${ENV_NAME} max_alpha=${MAXA}" >> "$LOGDIR/MASTER.log"

    : > "$LOG"
    for SEED in 0 1 2 3 4; do
        $VENV/bin/python main.py \
            base_agent=DDPG \
            base_agent/algo=RARe \
            envs=safe \
            envs.name=$ENV_NAME \
            seed=$SEED \
            warmup_steps=$WARMUP \
            total_training_steps=$TOTAL \
            eval_render_interval=$TOTAL \
            traj_log_interval=$TRAJ \
            eval_interval=$TRAJ \
            num_eval_episodes=1 \
            common.buffer_size=$BUFFER \
            common.hidden_dim=64 \
            common.batch_size=64 \
            common.use_lr_decay=false \
            common.e_greedy_type=linear \
            common.e_decay=$((TOTAL - WARMUP)) \
            common.lr=0.001 \
            common.tau=0.005 \
            base_agent.algo.use_data_aug=true \
            base_agent.algo.max_skip=5 \
            base_agent.algo.skip_buffer_size=$SKIP_BUF \
            base_agent.algo.cutoff=1.0 \
            base_agent.algo.n_sample=30 \
            base_agent.algo.max_alpha=$MAXA \
            base_agent.algo.min_alpha=$MINA \
            base_agent.algo.use_es_target=false \
            base_agent.algo.expected_ensemble_size=1 \
            base_agent.algo.expected_ensemble_reduction=min \
            use_eval_render=false \
            use_wandb=true \
            group_name=$GROUP \
            >> "$LOG" 2>&1
    done

    echo "[$(date +%T)] done  ${ENV_NAME} max_alpha=${MAXA}" >> "$LOGDIR/MASTER.log"
}

export -f run_sweep_one
export VENV LOGDIR

JOBS=()
# Goal1: total=52K, warmup=2K, buf=52K, skip_buf=100K, traj=1000
for PAIR in "${ALPHA_PAIRS[@]}"; do
    JOBS+=("SafetyRacecarGoal1-v0 52000 2000 52000 100000 1000 $PAIR")
done
# Button1: total=65K, warmup=5K, buf=65K, skip_buf=120K, traj=1200
for PAIR in "${ALPHA_PAIRS[@]}"; do
    JOBS+=("SafetyRacecarButton1-v0 65000 5000 65000 120000 1200 $PAIR")
done

printf '%s\n' "${JOBS[@]}" | xargs -P "$PARALLELISM" -I {} bash -c 'run_sweep_one $1 $2 $3 $4 $5 $6 $7 $8' _ {}

echo "[$(date +%T)] ALL DONE" >> "$LOGDIR/MASTER.log"
