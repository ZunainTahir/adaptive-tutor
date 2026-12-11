"""Run a policy on a fresh simulated class and summarise. All policies see the SAME students (same seed)."""
import numpy as np

from tutor.simulator.env import TutorEnv


def run(policy, table, prereq, scenario, cfg, n, seed, policy_seed=0):
    env = TutorEnv(table, prereq, scenario, cfg, n, seed, getattr(policy, "teacher_forget", 0.0))
    rng = np.random.RandomState(policy_seed)
    K, H = env.K, env.H
    first80 = np.full(n, H + 1.0)
    for t in range(H):
        env.step(policy.act(env, rng))
        hit = (env.known_fraction() >= 0.8) & (first80 > H)
        first80[hit] = t + 1
    return {"mastery": env.known_fraction(), "steps_to_80": first80, "wasted": env.wasted / H,
            "accuracy": env.n_correct / H}


def boot_ci(x, n_boot=500, seed=0, alpha=0.05):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_ci(a, b, n_boot=500, seed=0, alpha=0.05):
    """Mean of (a - b) over the same students, with a bootstrap interval."""
    d = np.asarray(a) - np.asarray(b)
    lo, hi = boot_ci(d, n_boot, seed, alpha)
    return float(d.mean()), lo, hi


def summarise(res, horizon, n_boot=500):
    lo, hi = boot_ci(res["mastery"], n_boot)
    return {"mastery_mean": float(res["mastery"].mean()), "mastery_lo": lo, "mastery_hi": hi,
            "reach80_share": float((res["steps_to_80"] <= horizon).mean()),
            "steps_to_80_median": float(np.median(res["steps_to_80"])),
            "wasted_share": float(res["wasted"].mean()), "accuracy": float(res["accuracy"].mean())}
