"""Teaching policies that do not learn. Every selector returns one skill index per student."""
import numpy as np

BIG = 1e9
STRATEGIES = ["weakest", "curriculum", "uncertain", "spaced", "round_robin"]


def _pick_min(score, mask, rng):
    """argmin of score over allowed skills; if a student has none allowed, allow every skill."""
    allowed = np.where(mask.any(1, keepdims=True), mask, True)
    noise = rng.rand(*score.shape) * 1e-6
    return np.argmin(np.where(allowed, score + noise, BIG), axis=1)


def select(env, strategy, rng):
    unm = ~env.mastered_belief()
    B = env.belief
    if strategy == "random":
        return rng.randint(0, env.K, env.n)
    if strategy == "round_robin":
        return np.full(env.n, env.t % env.K)
    if strategy == "weakest":                          # lowest belief among skills not yet mastered
        return _pick_min(B, unm, rng)
    if strategy == "curriculum":                       # earliest skill, in prerequisite order, not yet mastered
        order = np.broadcast_to(np.arange(env.K), B.shape)
        return _pick_min(order.astype(float), unm & env.prereq_ready(), rng) if (unm & env.prereq_ready()).any() \
            else _pick_min(order.astype(float), unm, rng)
    if strategy == "uncertain":                        # belief closest to 0.5 (most informative question)
        return _pick_min(np.abs(B - 0.5), unm, rng)
    if strategy == "spaced":                           # longest time since last practice among unmastered
        return _pick_min(-env.since, unm, rng)
    raise ValueError(strategy)


class Heuristic:
    def __init__(self, strategy, teacher_forget=0.0):
        self.strategy, self.teacher_forget = strategy, teacher_forget
        self.name = f"Heuristic: {strategy}" + (" (forgetting-aware belief)" if teacher_forget > 0 else "")

    def act(self, env, rng):
        return select(env, self.strategy, rng)


class Oracle:
    """Cheats: reads the hidden state. Upper bound for any policy that only sees answers."""
    name = "Oracle (sees true state)"

    def act(self, env, rng):
        known = env.pop.known
        ready = env.pop.prereq_known()
        score = -env.pop.T                                       # prefer the skill that will be learned fastest
        mask = (~known) & ready
        mask = np.where(mask.any(1, keepdims=True), mask, ~known)
        return _pick_min(score, mask, rng)
