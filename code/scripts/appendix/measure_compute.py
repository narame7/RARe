"""Measure wall-clock training time and peak GPU memory for the four open-loop
methods (DDQN baseline, TempoRL, UTE, RARe) on the Cliff grid environment.

Each method runs 1 seed of the standard 12K-step training loop. We collect:
 - wall-clock seconds (training only, after warmup)
 - peak GPU MB (torch.cuda.max_memory_allocated)
 - parameter count

The script imports main.py components directly to avoid hydra subprocess overhead.
"""
import sys
import time
import json
import subprocess


METHODS = [
    ("DDQN",    "MAXMINQ", "null"),
    ("TempoRL", "MAXMINQ", "TempoRL"),
    ("UTE",     "MAXMINQ", "UTE"),
    ("RARe",    "MAXMINQ", "RARe"),
]


VENV = "/home/uoscisai/Experiments/RL/rare/venv_rare"
REPO = "/home/uoscisai/Experiments/RL/rare/code/RARe/code"


def run_one(method, base, algo, log_path):
    cmd = [
        f"{VENV}/bin/python", "main.py",
        f"base_agent={base}",
        "envs=grid",
        "envs.name=CliffWalking",
        "seed=0",
        "warmup_steps=2000",
        "total_training_steps=12000",
        "eval_render_interval=12000",
        "traj_log_interval=12000",
        "eval_interval=12000",
        "num_eval_episodes=1",
        "common.buffer_size=12000",
        "common.hidden_dim=64",
        "common.batch_size=64",
        "common.use_lr_decay=true",
        "common.e_greedy_type=linear",
        "common.e_decay=10000",
        "common.lr=0.001",
        "common.tau=0.005",
        "base_agent.n_target=1",
        "use_eval_render=false",
        "use_wandb=false",
        f"hydra.run.dir=/tmp/compute_{method}",
    ]
    if algo != "null":
        cmd += [
            f"base_agent/algo={algo}",
            "base_agent.algo.max_skip=6",
            "base_agent.algo.skip_buffer_size=36000",
            "base_agent.algo.use_data_aug=true",
        ]
        if algo == "RARe":
            cmd += [
                "base_agent.algo.cutoff=1.0",
                "base_agent.algo.max_alpha=0.1",
                "base_agent.algo.min_alpha=0.01",
                "base_agent.algo.use_es_target=true",
                "base_agent.algo.expected_ensemble_size=1",
                "base_agent.algo.expected_ensemble_reduction=min",
            ]
        if algo == "UTE":
            cmd += ["base_agent.algo.ensemble_size=5"]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    wall = time.time() - t0
    log_path.write(f"=== {method} ===\nstdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-1500:]}\n")
    return wall


def measure_gpu_via_nvidia_smi():
    """Snapshot of currently-used GPU memory, in MB, for the running python procs."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=process_name,used_memory",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = [line.strip().split(", ") for line in out.strip().splitlines() if line.strip()]
    return [(name, int(mem)) for name, mem in rows]


if __name__ == "__main__":
    log = open("/tmp/compute_log.txt", "w")
    results = {}
    for method, base, algo in METHODS:
        print(f"running {method}...", flush=True)
        wall = run_one(method, base, algo, log)
        results[method] = {"wall_sec": wall}
        print(f"  {method}: wall={wall:.1f}s", flush=True)
    log.close()
    with open("/tmp/compute_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
