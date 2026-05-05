#!/bin/bash
# Orchestrator for Appendix Table: choice of evaluation policy pi_e on grid envs.
# Runs RARe with three pi_e variants on the four grid envs (20 seeds each):
#   1) eps_greedy_matched: max_alpha=0.1, min_alpha=0.01 (paper default)
#   2) greedy:             max_alpha=0.0, min_alpha=0.0  (collapses to Max-Q)
#   3) uniform:            max_alpha=1.0, min_alpha=1.0  (action-uniform mean)
#
# (Boltzmann variant requires a code change to introduce a softmax weighted
# action mean; see TODO in algos/rare.py:compute_discrete_expected_value.)
#
# Usage: bash run_pi_e_ablation.sh [PARALLELISM]
set -u
PARALLELISM=${1:-6}

VENV=/home/uoscisai/Experiments/RL/rare/venv_rare
REPO=/home/uoscisai/Experiments/RL/rare/code/RARe/code
LOGDIR=$REPO/scripts/appendix/logs/pi_e_ablation
mkdir -p "$LOGDIR"

export PATH="$VENV/bin:$PATH"
cd "$REPO"

ENVS=(CliffWalking Bridge ZigZag RZigZag)
declare -A ALPHA_MAX=(
    [eps_matched]=0.1
    [greedy]=0.0
    [uniform]=1.0
)
declare -A ALPHA_MIN=(
    [eps_matched]=0.01
    [greedy]=0.0
    [uniform]=1.0
)
VARIANTS=(eps_matched greedy uniform)

run_one_combo() {
    local ENV_NAME=$1
    local VARIANT=$2
    local MAXA=$3
    local MINA=$4
    local LOG=$LOGDIR/${ENV_NAME}_${VARIANT}.log
    local GROUP="appendix_pi_e_${VARIANT}"

    echo "[$(date +%T)] start ${ENV_NAME} ${VARIANT}" >> "$LOGDIR/MASTER.log"

    : > "$LOG"
    for SEED in {0..19}; do
        $VENV/bin/python main.py \
            base_agent=MAXMINQ \
            base_agent/algo=RARe \
            envs=grid \
            envs.name=$ENV_NAME \
            seed=$SEED \
            warmup_steps=2000 \
            total_training_steps=12000 \
            eval_render_interval=12000 \
            traj_log_interval=100 \
            eval_interval=100 \
            num_eval_episodes=1 \
            common.buffer_size=12000 \
            common.hidden_dim=64 \
            common.batch_size=64 \
            common.use_lr_decay=true \
            common.e_greedy_type=linear \
            common.e_decay=10000 \
            common.lr=0.001 \
            common.tau=0.005 \
            base_agent.n_target=1 \
            base_agent.algo.max_skip=6 \
            base_agent.algo.skip_buffer_size=36000 \
            base_agent.algo.use_data_aug=true \
            base_agent.algo.cutoff=1.0 \
            base_agent.algo.max_alpha=$MAXA \
            base_agent.algo.min_alpha=$MINA \
            base_agent.algo.use_es_target=true \
            base_agent.algo.expected_ensemble_size=1 \
            base_agent.algo.expected_ensemble_reduction=min \
            use_wandb=true \
            group_name=$GROUP \
            >> "$LOG" 2>&1
    done

    echo "[$(date +%T)] done  ${ENV_NAME} ${VARIANT}" >> "$LOGDIR/MASTER.log"
}

export -f run_one_combo
export VENV LOGDIR

JOBS=()
for ENV_NAME in "${ENVS[@]}"; do
    for VARIANT in "${VARIANTS[@]}"; do
        JOBS+=("$ENV_NAME $VARIANT ${ALPHA_MAX[$VARIANT]} ${ALPHA_MIN[$VARIANT]}")
    done
done

printf '%s\n' "${JOBS[@]}" | xargs -P "$PARALLELISM" -I {} bash -c 'run_one_combo $1 $2 $3 $4' _ {}

echo "[$(date +%T)] ALL DONE" >> "$LOGDIR/MASTER.log"
