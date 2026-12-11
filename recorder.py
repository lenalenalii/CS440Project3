import numpy as np

class Recorder:
    def __init__(self):
        self.pos, self.prob, self.step, self.scan, self.ping = [], [], [], [], []

    def record(self, loc, prob_matrix, steps):
        p = np.array(prob_matrix, dtype=np.float32)
        s = p.sum()
        if s > 0:
            p /= s
        self.pos.append(loc)
        self.prob.append(p.astype(np.float16))
        self.step.append(steps)

