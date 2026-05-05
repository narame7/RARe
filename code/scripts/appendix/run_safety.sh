#!/bin/bash
# Orchestrator for Appendix Table: SafetyRacecar (Goal + Button) hazard-rich
# continuous control. 2 envs x 5 algos x 5 seeds = 50 runs.
#
# Uses a separate venv (venv_safe, Python 3.10) because safety-gymnasium 1.0.0
# is incompatible with Python 3.12.
#
# Usage: bash run_safety.sh [PARALLELISM]
set -u
PARALLELISM=${1:-2}

VENV=/home/uoscisai/Experiments/RL/rare/venv_safe
REPO=/home/uoscisai/Experiments/RL/rare/code/RARe/code
LOGDIR=$REPO/scripts/appendix/logs/safety
mkdir -p "$LOGDIR"

export PATH="$VENV/bin:$PATH"
export MUJOCO_GL=egl
export HYDRA_FULL_ERROR=1
cd "$REPO"

ALGOS=(null TAAC TempoRL UTE RARe)

run_safety() {
    local ENV_NAME=$1
    local ALGO=$2
    local TOTAL=$3
    local WARMUP=$4
    local BUFFER=$5
    local SKIP_BUF=$6
    local TRAJ=$7
    local LOG=$LOGDIR/${ENV_NAME}_${ALGO}.log
    local GROUP="appendix_safety"

    echo "[$(date +%T)] start ${ENV_NAME} ${ALGO}" >> "$LOGDIR/MASTER.log"

    : > "$LOG"
    for SEED in 0 1 2 3 4; do
        EXTRA=()
        if [ "$ALGO" != "null" ]; then
            EXTRA+=("base_agent/algo=$ALGO")
            if [ "$ALGO" != "TAAC" ]; then
                EXTRA+=("base_agent.algo.use_data_aug=true")
                EXTRA+=("base_agent.algo.max_skip=5")
                EXTRA+=("base_agent.algo.skip_buffer_size=$SKIP_BUF")
            fi
            if [ "$ALGO" == "RARe" ]; then
                EXTRA+=("base_agent.algo.cutoff=1.0")
                EXTRA+=("base_agent.algo.n_sample=30")
                EXTRA+=("base_agent.algo.max_alpha=0.05")
                EXTRA+=("base_agent.algo.min_alpha=0.01")
                EXTRA+=("base_agent.algo.use_es_target=false")
                EXTRA+=("base_agent.algo.expected_ensemble_size=1")
                EXTRA+=("base_agent.algo.expected_ensemble_reduction=min")
            fi
            if [ "$ALGO" == "UTE" ]; then
                EXTRA+=("base_agent.algo.ensemble_size=5")
                EXTRA+=("base_agent.algo.use_adaptive_lambda=true")
            fi
        fi

        $VENV/bin/python main.py \
            base_agent=DDPG \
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
            use_eval_render=false \
            use_wandb=true \
            group_name=$GROUP \
            "${EXTRA[@]}" \
            >> "$LOG" 2>&1
    done

    echo "[$(date +%T)] done  ${ENV_NAME} ${ALGO}" >> "$LOGDIR/MASTER.log"
}

export -f run_safety
export VENV LOGDIR

JOBS=()
# Goal: total=52K, warmup=2K, buf=52K, skip_buf=100K, traj=1000
for ALGO in "${ALGOS[@]}"; do
    JOBS+=("SafetyRacecarGoal1-v0 $ALGO 52000 2000 52000 100000 1000")
done
# Button: total=65K, warmup=5K, buf=65K, skip_buf=120K, traj=1200
for ALGO in "${ALGOS[@]}"; do
    JOBS+=("SafetyRacecarButton1-v0 $ALGO 65000 5000 65000 120000 1200")
done

printf '%s\n' "${JOBS[@]}" | xargs -P "$PARALLELISM" -I {} bash -c 'run_safety $1 $2 $3 $4 $5 $6 $7' _ {}

echo "[$(date +%T)] ALL DONE" >> "$LOGDIR/MASTER.log"
