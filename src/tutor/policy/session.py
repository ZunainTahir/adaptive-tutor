"""A single live tutoring session (one student, answers come from a person). Same interface as TutorEnv for the
heuristic policies, so the demo uses exactly the code that was evaluated in simulation."""
import numpy as np


class Session:
    def __init__(self, table, prereq, mastery_threshold=0.95, horizon=40, teacher_forget=0.0):
        self.table, self.prereq = table.reset_index(drop=True), np.asarray(prereq)
        self.n, self.K, self.H = 1, len(table), horizon
        self.thr, self.teacher_forget = mastery_threshold, teacher_forget
        self.L0, self.T = table["L0"].to_numpy()[None, :], table["T"].to_numpy()[None, :]
        self.S, self.G = table["S"].to_numpy()[None, :], table["G"].to_numpy()[None, :]
        self.belief = self.L0.astype(float).copy()
        self.since = np.zeros((1, self.K))
        self.last = np.zeros((1, 2), int)
        self.t = 0
        self.history = []

    def mastered_belief(self):
        return self.belief >= self.thr

    def prereq_ready(self):
        ok = np.ones((1, self.K), bool)
        has = self.prereq >= 0
        ok[:, has] = self.belief[:, self.prereq[has]] >= self.thr
        return ok

    def p_correct(self, skill):
        b = self.belief[0, skill]
        return float(b * (1 - self.S[0, skill]) + (1 - b) * self.G[0, skill])

    def update(self, skill, correct):
        """Bayesian update after the student answered a question on `skill` (correct: bool)."""
        skill = int(skill)
        b, s, g = self.belief[0, skill], self.S[0, skill], self.G[0, skill]
        pc = b * (1 - s) + (1 - b) * g
        post = b * (1 - s) / pc if correct else b * s / (1 - pc)
        self.belief[0, skill] = post + (1 - post) * self.T[0, skill]
        if self.teacher_forget > 0:
            fade = np.full((1, self.K), 1.0 - self.teacher_forget)
            fade[0, skill] = 1.0
            self.belief *= fade
        self.since += 1
        self.since[0, skill] = 0
        self.last = np.array([[self.last[0, 1], int(correct)]])
        self.t += 1
        self.history.append((self.t, skill, bool(correct)))
