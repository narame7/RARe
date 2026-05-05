#!/bin/bash
# Orchestrator for Appendix Table: CVaR-DDQN baseline on grid envs.
# Launches one (env, alpha) combination at a time, with PARALLELISM concurrent
# (env, alpha) jobs. Each job sequentially loops over 20 seeds internally.
# Total: 4 envs x 3 alphas = 12 jobs.
#
# Usage: bash run_grid_cvar.sh [PARALLELISM]
set -u
PARALLELISM=${1:-6}

VENV=/home/uoscisai/Experiments/RL/rare/venv_rare
REPO=/home/uoscisai/Experiments/RL/rare/code/RARe/code
LOGDIR=$REPO/scripts/appendix/logs/grid_cvar
mkdir -p "$LOGDIR"

export PATH="$VENV/bin:$PATH"
cd "$REPO"

ENVS=(CliffWalking Bridge ZigZag RZigZag)
ALPHAS=(0.1 0.25 0.5)

run_one_combo() {
    local ENV_NAME=$1
    local ALPHA=$2
    local LOG=$LOGDIR/${ENV_NAME}_alpha${ALPHA}.log
    local GROUP="appendix_cvar_alpha${ALPHA}"

    echo "[$(date +%T)] start ${ENV_NAME} alpha=${ALPHA}" >> "$LOGDIR/MASTER.log"

    for SEED in {0..19}; do
        $VENV/bin/python main.py \
            base_agent=CVAR_DDQN \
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
            base_agent.n_target=5 \
            base_agent.cvar_alpha=$ALPHA \
            use_wandb=true \
            group_name=$GROUP \
            >> "$LOG" 2>&1
    done

    echo "[$(date +%T)] done  ${ENV_NAME} alpha=${ALPHA}" >> "$LOGDIR/MASTER.log"
}

export -f run_one_combo
export VENV LOGDIR

JOBS=()
for ENV_NAME in "${ENVS[@]}"; do
    for ALPHA in "${ALPHAS[@]}"; do
        JOBS+=("$ENV_NAME $ALPHA")
    done
done

printf '%s\n' "${JOBS[@]}" | xargs -P "$PARALLELISM" -I {} bash -c 'run_one_combo $1 $2' _ {}

echo "[$(date +%T)] ALL DONE" >> "$LOGDIR/MASTER.log"
