#!/bin/bash
# Orchestrator for Appendix Table: MC sample count N sensitivity (continuous).
# Sweeps N in {1, 2, 4, 8, 16} on MountainCarContinuous and PointMaze (RARe only,
# 20 seeds each). Replays the published RARe hyperparameters per environment.
#
# Usage: bash run_mc_samples.sh [PARALLELISM]
set -u
PARALLELISM=${1:-3}

VENV=/home/uoscisai/Experiments/RL/rare/venv_rare
REPO=/home/uoscisai/Experiments/RL/rare/code/RARe/code
LOGDIR=$REPO/scripts/appendix/logs/mc_samples
mkdir -p "$LOGDIR"

export PATH="$VENV/bin:$PATH"
export MUJOCO_GL=egl
export HYDRA_FULL_ERROR=1
cd "$REPO"

N_VALUES=(1 2 4 8 16)

run_mc() {
    local ENV_DOMAIN=$1
    local ENV_NAME=$2
    local N_SAMPLE=$3
    local TOTAL=$4
    local BUFFER=$5
    local SKIP_BUF=$6
    local EVAL=$7
    local TRAJ=$8
    local EVAL_EPS=$9
    local HIDDEN=${10}
    local CUTOFF=${11}
    local LR_DECAY=${12}
    local USE_ES=${13}
    local LOG=$LOGDIR/${ENV_NAME}_n${N_SAMPLE}.log
    local GROUP="appendix_mc_n${N_SAMPLE}"

    echo "[$(date +%T)] start ${ENV_NAME} N=${N_SAMPLE}" >> "$LOGDIR/MASTER.log"

    : > "$LOG"
    for SEED in {0..19}; do
        $VENV/bin/python main.py \
            base_agent=DDPG \
            base_agent/algo=RARe \
            envs=$ENV_DOMAIN \
            envs.name=$ENV_NAME \
            seed=$SEED \
            warmup_steps=5000 \
            total_training_steps=$TOTAL \
            eval_render_interval=$TOTAL \
            traj_log_interval=$TRAJ \
            eval_interval=$EVAL \
            num_eval_episodes=$EVAL_EPS \
            common.buffer_size=$BUFFER \
            common.hidden_dim=$HIDDEN \
            common.batch_size=64 \
            common.use_lr_decay=$LR_DECAY \
            common.e_greedy_type=linear \
            common.e_decay=$((TOTAL - 5000)) \
            common.lr=0.001 \
            common.tau=0.005 \
            base_agent.algo.max_skip=10 \
            base_agent.algo.skip_buffer_size=$SKIP_BUF \
            base_agent.algo.use_data_aug=true \
            base_agent.algo.cutoff=$CUTOFF \
            base_agent.algo.n_sample=$N_SAMPLE \
            base_agent.algo.max_alpha=0.1 \
            base_agent.algo.min_alpha=0.001 \
            base_agent.algo.use_es_target=$USE_ES \
            base_agent.algo.expected_ensemble_size=1 \
            base_agent.algo.expected_ensemble_reduction=min \
            use_wandb=true \
            group_name=$GROUP \
            >> "$LOG" 2>&1
    done

    echo "[$(date +%T)] done  ${ENV_NAME} N=${N_SAMPLE}" >> "$LOGDIR/MASTER.log"
}

export -f run_mc
export VENV LOGDIR

JOBS=()
# MountainCar: classic domain, 30K steps, see scripts/classic/mountaincar.sh
for N in "${N_VALUES[@]}"; do
    JOBS+=("classic MountainCarContinuous-v0 $N 30000 30000 120000 250 250 5 64 1.0 false false")
done
# PointMaze: robotics domain, 105K steps, see scripts/robotics/pointmaze_medium.sh
for N in "${N_VALUES[@]}"; do
    JOBS+=("robotics PointMaze_Medium_Diverse_GDense-v3 $N 105000 105000 305000 1000 1000 4 128 0.8 false false")
done

printf '%s\n' "${JOBS[@]}" | xargs -P "$PARALLELISM" -I {} bash -c 'run_mc $1 $2 $3 $4 $5 $6 $7 $8 $9 ${10} ${11} ${12} ${13}' _ {}

echo "[$(date +%T)] ALL DONE" >> "$LOGDIR/MASTER.log"
