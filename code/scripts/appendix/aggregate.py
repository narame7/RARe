"""Aggregate appendix-table results from wandb.

Usage:
  python aggregate.py grid_cvar    # CVaR-DDQN x 4 grid envs x 3 alpha
  python aggregate.py mujoco       # DDPG/TempoRL/UTE/RARe x 3 mujoco envs

Pulls runs from wandb under specific groups, computes per-run normalized AUC
(based on score_random / score_expert references), then reports IQM with
95% bootstrap CI.
"""
import os
import sys
import math
import numpy as np
import wandb

# Read your wandb entity from the WANDB_ENTITY environment variable. We do not
# hard-code the entity here so that the released code stays anonymous.
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "<anon>")

# Grid: random measured over 500 random-policy episodes (measure_refs.py);
# expert is the BFS shortest-path length from the start to the goal that
# avoids pits, negated (each non-terminal step costs -1, goal terminates with -1).
GRID_REF = {
    "CliffWalking": {"label": "Cliff",   "random": -110.882, "expert": -13.0},
    "Bridge":       {"label": "Bridge",  "random": -112.580, "expert": -17.0},
    "ZigZag":       {"label": "ZigZag",  "random": -113.014, "expert": -19.0},
    "RZigZag":      {"label": "RZigZag", "random": -124.426, "expert": -17.0},
}
# MuJoCo: random is the gymnasium documented random-policy mean episode return;
# expert is the TD3 200K-step asymptotic return reported in the original TD3 paper
# (Fujimoto et al., 2018, Table 1 / curves at 200K). These can be replaced if the
# user has a different normalization convention.
MUJOCO_REF = {
    "HalfCheetah-v5": {"random": -288.0, "expert": 9637.0},
    "Hopper-v5":      {"random":   18.0, "expert": 3221.0},
    "Walker2d-v5":    {"random":    1.0, "expert": 3946.0},
}


def normalized_auc(rewards, t_random, t_expert):
    rewards = np.asarray(rewards, dtype=float)
    if t_expert == t_random:
        return float("nan")
    norm = (rewards - t_random) / (t_expert - t_random)
    return float(np.mean(norm))


def bootstrap_iqm(values, n_boot=2000, seed=0):
    """Interquartile Mean (drop bottom & top 25%) with 95% bootstrap CI."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)

    def _iqm(x):
        x = np.sort(x)
        n = len(x)
        lo, hi = n // 4, n - n // 4
        return float(np.mean(x[lo:hi])) if hi > lo else float(np.mean(x))

    point = _iqm(values)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        boots[i] = _iqm(sample)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def collect_runs(project, group, include_running=False):
    api = wandb.Api(timeout=60)
    try:
        runs = api.runs(f"{WANDB_ENTITY}/{project}", filters={"group": group})
        runs = list(runs)  # force fetch to surface project-not-found
    except ValueError:
        return []
    out = []
    for r in runs:
        if not include_running and r.state in ("running", "crashed"):
            continue
        history = r.history(keys=["eval/total_reward"], pandas=False)
        rewards = [h["eval/total_reward"] for h in history if h.get("eval/total_reward") is not None]
        if not rewards:
            continue
        algo = r.config.get("base_agent", {}).get("algo", None)
        algo_name = algo.get("name") if isinstance(algo, dict) else algo
        out.append({
            "name": r.name,
            "config": dict(r.config),
            "algo": algo_name,
            "rewards": rewards,
        })
    return out


def fmt_iqm(point, lo, hi, digits=3):
    f = f"{{:.{digits}f}}"
    return f"${f.format(point)} \\ ({f.format(lo)}-{f.format(hi)})$"


def report_grid_cvar():
    print("# CVaR-DDQN baseline on grid envs\n")
    for alpha in (0.1, 0.25, 0.5):
        group = f"appendix_cvar_alpha{alpha}"
        row = [f"CVaR-DDQN ($\\alpha={alpha}$)"]
        for project, ref in GRID_REF.items():
            runs = collect_runs(project, group)
            aucs = [normalized_auc(r["rewards"], ref["random"], ref["expert"]) for r in runs]
            point, lo, hi = bootstrap_iqm(np.array(aucs))
            row.append(fmt_iqm(point, lo, hi))
            print(f"  {ref['label']:<8} α={alpha}: n={len(aucs):2d} IQM={point:.3f} CI=({lo:.3f},{hi:.3f})")
        print(" & ".join(row) + " \\\\")
        print()


def report_mujoco():
    print("# MuJoCo locomotion appendix (partial / running)\n")
    group = "appendix_mujoco"
    cache = {env: collect_runs(env, group) for env in ("HalfCheetah-v5", "Hopper-v5", "Walker2d-v5")}
    for algo, label in (("None", "DDPG"), ("TempoRL", "TempoRL"), ("UTE", "UTE"), ("RARe", "RARe")):
        row = [label]
        for env in ("HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"):
            ref = MUJOCO_REF[env]
            target_algo = None if algo == "None" else algo
            runs = [r for r in cache[env] if r["algo"] == target_algo]
            if not runs:
                row.append("---")
                print(f"  {env:<14} {algo:<8}: no finished runs")
                continue
            aucs = [normalized_auc(r["rewards"], ref["random"], ref["expert"]) for r in runs]
            point, lo, hi = bootstrap_iqm(np.array(aucs))
            row.append(fmt_iqm(point, lo, hi))
            print(f"  {env:<14} {algo:<8}: n={len(aucs):2d} IQM={point:.3f} CI=({lo:.3f},{hi:.3f})")
        print(" & ".join(row) + " \\\\")
        print()


def report_safety():
    print("# SafetyRacecar (partial / running)\n")
    group = "appendix_safety"
    envs = (("SafetyRacecarGoal1-v0", "Racecar-Goal"),
            ("SafetyRacecarButton1-v0", "Racecar-Button"))
    cache = {env: collect_runs(env, group) for env, _ in envs}
    for algo, label in (("None", "DDPG"), ("TAAC", "TAAC"), ("TempoRL", "TempoRL"),
                        ("UTE", "UTE"), ("RARe", "RARe")):
        row = [label]
        for project, label_env in envs:
            target_algo = None if algo == "None" else algo
            runs = [r for r in cache[project] if r["algo"] == target_algo]
            if not runs:
                row.append("---")
                print(f"  {label_env:<16} {algo:<8}: no finished runs")
                continue
            # Safety rewards are positive (goal-driven), no easy random/expert anchors.
            # Report mean of last 10% of evals across seeds (final-performance proxy).
            finals = [float(np.mean(r["rewards"][-max(1, len(r["rewards"])//10):])) for r in runs]
            point, lo, hi = bootstrap_iqm(np.array(finals))
            row.append(f"${point:.1f}$")
            print(f"  {label_env:<16} {algo:<8}: n={len(finals):2d} IQM={point:.2f} CI=({lo:.2f},{hi:.2f})")
        print(" & ".join(row) + " \\\\")
        print()


def report_pi_e():
    print("# pi_e ablation (partial / running)\n")
    cache = {variant: {env: collect_runs(env, f"appendix_pi_e_{variant}") for env in GRID_REF}
             for variant in ("eps_matched", "greedy", "uniform")}
    for variant, label in (("eps_matched", "$\\epsilon$-greedy (matched)"),
                           ("greedy", "Greedy"),
                           ("uniform", "Action-uniform")):
        row = [label]
        for project, ref in GRID_REF.items():
            runs = cache[variant][project]
            if not runs:
                row.append("---")
                print(f"  {ref['label']:<8} {variant:<11}: no finished runs")
                continue
            aucs = [normalized_auc(r["rewards"], ref["random"], ref["expert"]) for r in runs]
            point, lo, hi = bootstrap_iqm(np.array(aucs))
            row.append(f"${point:.3f}$")
            print(f"  {ref['label']:<8} {variant:<11}: n={len(aucs):2d} IQM={point:.3f} CI=({lo:.3f},{hi:.3f})")
        print(" & ".join(row) + " \\\\")
        print()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "grid_cvar"
    dispatch = {
        "grid_cvar": report_grid_cvar,
        "mujoco": report_mujoco,
        "safety": report_safety,
        "pi_e": report_pi_e,
    }
    if target == "all":
        for fn in dispatch.values():
            fn()
    elif target in dispatch:
        dispatch[target]()
    else:
        raise SystemExit(f"Unknown target {target!r}; choose one of {list(dispatch)}.")
