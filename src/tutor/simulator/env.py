"""Tutoring environment. One call to step() = one question for every simulated student at once.

The tutor sees a BKT belief per skill (updated from answers), not the hidden state. Reward is used only to TRAIN the
Q-learning policy inside the simulator: expected gain in truly known skills, minus a small cost for drilling a known skill."""
import numpy as np

from tutor.simulator.student_sim import StudentPopulation


class TutorEnv:
    def __init__(self, table, prereq, scenario, cfg, n, seed, teacher_forget=0.0):
        self.table, self.prereq, self.scenario, self.cfg = table, np.asarray(prereq), scenario, cfg
        self.n, self.K, self.H = n, len(table), cfg["horizon"]
        self.thr = cfg["mastery_threshold"]
        self.pop = StudentPopulation(n, table, prereq, scenario, cfg["ability_sd"], cfg["prereq_penalty"], seed)
        # the tutor's own model is the unperturbed BKT parameter set (it does not know the student is unusual)
        self.L0, self.T = table["L0"].to_numpy()[None, :], table["T"].to_numpy()[None, :]
        self.S, self.G = table["S"].to_numpy()[None, :], table["G"].to_numpy()[None, :]
        self.belief = np.repeat(self.L0, n, axis=0).astype(float)
        self.teacher_forget = teacher_forget                             # tutor assumes belief fades by this share per step
        self.t = 0
        self.since = np.zeros((n, self.K))
        self.last = np.zeros((n, 2), int)                                # last two answers (1 correct)
        self.practised = np.zeros(n, int)
        self.wasted = np.zeros(n)
        self.n_correct = np.zeros(n)

    def mastered_belief(self):
        return self.belief >= self.thr

    def prereq_ready(self):
        """Skills whose prerequisite the tutor believes is mastered (or that have none)."""
        ok = np.ones((self.n, self.K), bool)
        has = self.prereq >= 0
        ok[:, has] = self.belief[:, self.prereq[has]] >= self.thr
        return ok

    def step(self, skill):
        skill = np.asarray(skill, int)
        r = np.arange(self.n)
        correct, was = self.pop.answer_and_learn(skill)
        b = self.belief[r, skill]
        pc = b * (1 - self.S[0, skill]) + (1 - b) * self.G[0, skill]
        post = np.where(correct, b * (1 - self.S[0, skill]) / pc, b * self.S[0, skill] / (1 - pc))
        self.belief[r, skill] = post + (1 - post) * self.T[0, skill]
        if self.teacher_forget > 0:
            fade = np.full((self.n, self.K), 1.0 - self.teacher_forget)
            fade[r, skill] = 1.0
            self.belief *= fade
        self.since += 1
        self.since[r, skill] = 0
        self.last = np.c_[self.last[:, 1], correct.astype(int)]
        self.t += 1
        self.wasted += was
        self.n_correct += correct
        reward = self.pop.expected_gain - 0.05 * was                     # expected (not sampled) gain: less noisy
        return reward, correct

    def known_fraction(self):
        return self.pop.known.mean(1)
