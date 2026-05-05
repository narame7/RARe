#!/bin/bash
# Orchestrator for Appendix Table: MuJoCo locomotion (HalfCheetah/Hopper/Walker2d).
# 3 envs x 4 algos (DDPG/TempoRL/UTE/RARe) x 5 seeds = 60 runs.
# Each (env, algo) job loops over 5 seeds internally.
#
# Usage: bash run_mujoco.sh [PARALLELISM]
set -u
PARALLELISM=${1:-3}

VENV=/home/uoscisai/Experiments/RL/rare/venv_rare
REPO=/home/uoscisai/Experiments/RL/rare/code/RARe/code
LOGDIR=$REPO/scripts/appendix/logs/mujoco
mkdir -p "$LOGDIR"

export PATH="$VENV/bin:$PATH"
export MUJOCO_GL=egl
export HYDRA_FULL_ERROR=1
cd "$REPO"

ENVS=(HalfCheetah-v5 Hopper-v5 Walker2d-v5)
ALGOS=(null TempoRL UTE RARe)

# Common hyperparams (matching scripts/mujoco/*.sh)
WARMUP=5000
TOTAL=200000
BUFFER=200000
SKIP_BUF=600000
E_DECAY=195000
TRAJ_LOG=1000
EVAL=1000
EVAL_EPS=5
LR=0.001
TAU=0.005
HIDDEN=64
BATCH=64
MAX_SKIP=3
USE_DA=true
USE_LR_DECAY=true
E_GREEDY=linear

# RARe specific
CUTOFF=0.5
N_SAMPLE=20
MAX_ALPHA=0.1
MIN_ALPHA=0.0
USE_ES=true

# UTE specific
ENS_SIZE=10
ADAPTIVE_LAMBDA=true

run_one_combo() {
    local ENV_NAME=$1
    local ALGO=$2
    local LOG=$LOGDIR/${ENV_NAME}_${ALGO}.log
    local GROUP="appendix_mujoco"

    echo "[$(date +%T)] start ${ENV_NAME} algo=${ALGO}" >> "$LOGDIR/MASTER.log"

    for SEED in 0 1 2 3 4; do
        EXTRA=()
        if [ "$ALGO" != "null" ]; then
            EXTRA+=("base_agent/algo=$ALGO")
            EXTRA+=("base_agent.algo.use_data_aug=$USE_DA")
            EXTRA+=("base_agent.algo.max_skip=$MAX_SKIP")
            EXTRA+=("base_agent.algo.skip_buffer_size=$SKIP_BUF")
            if [ "$ALGO" == "RARe" ]; then
                EXTRA+=("base_agent.algo.cutoff=$CUTOFF")
                EXTRA+=("base_agent.algo.n_sample=$N_SAMPLE")
                EXTRA+=("base_agent.algo.max_alpha=$MAX_ALPHA")
                EXTRA+=("base_agent.algo.min_alpha=$MIN_ALPHA")
                EXTRA+=("base_agent.algo.use_es_target=$USE_ES")
            fi
            if [ "$ALGO" == "UTE" ]; then
                EXTRA+=("base_agent.algo.ensemble_size=$ENS_SIZE")
                EXTRA+=("base_agent.algo.use_adaptive_lambda=$ADAPTIVE_LAMBDA")
            fi
        fi

        $VENV/bin/python main.py \
            base_agent=DDPG \
            envs=mujoco \
            envs.name=$ENV_NAME \
            seed=$SEED \
            warmup_steps=$WARMUP \
            total_training_steps=$TOTAL \
            eval_render_interval=$TOTAL \
            traj_log_interval=$TRAJ_LOG \
            eval_interval=$EVAL \
            num_eval_episodes=$EVAL_EPS \
            common.buffer_size=$BUFFER \
            common.hidden_dim=$HIDDEN \
            common.batch_size=$BATCH \
            common.use_lr_decay=$USE_LR_DECAY \
            common.e_greedy_type=$E_GREEDY \
            common.e_decay=$E_DECAY \
            common.lr=$LR \
            common.tau=$TAU \
            use_wandb=true \
            group_name=$GROUP \
            "${EXTRA[@]}" \
            >> "$LOG" 2>&1
    done

    echo "[$(date +%T)] done  ${ENV_NAME} algo=${ALGO}" >> "$LOGDIR/MASTER.log"
}

export -f run_one_combo
export VENV LOGDIR WARMUP TOTAL BUFFER SKIP_BUF E_DECAY TRAJ_LOG EVAL EVAL_EPS \
    LR TAU HIDDEN BATCH MAX_SKIP USE_DA USE_LR_DECAY E_GREEDY \
    CUTOFF N_SAMPLE MAX_ALPHA MIN_ALPHA USE_ES ENS_SIZE ADAPTIVE_LAMBDA

JOBS=()
for ENV_NAME in "${ENVS[@]}"; do
    for ALGO in "${ALGOS[@]}"; do
        JOBS+=("$ENV_NAME $ALGO")
    done
done

printf '%s\n' "${JOBS[@]}" | xargs -P "$PARALLELISM" -I {} bash -c 'run_one_combo $1 $2' _ {}

echo "[$(date +%T)] ALL DONE" >> "$LOGDIR/MASTER.log"
