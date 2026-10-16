"""Deterministic software fixture. Its outcomes are NOT robot evidence."""
import copy
import numpy as np


class FixtureBackend:
    name = "deterministic_fixture"
    evidence_kind = "software_fixture_only"
    action_horizon = 1
    action_dim = 7
    action_low = -np.ones(7)
    action_high = np.ones(7)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.x = float(self.rng.uniform(-0.8, -0.2))
        self.target = float(self.rng.uniform(0.3, 0.8))
        self.t = 0
        self.obs = np.array([self.x, self.target, self.t / 30])
        return self.obs.copy()

    def propose(self):
        a = np.zeros((1, 7))
        a[0, 0] = np.clip(0.4 * (self.target - self.x), -1, 1)
        return a

    def step(self, action):
        self.x += float(action[0]) * 0.2
        self.t += 1
        self.obs = np.array([self.x, self.target, self.t / 30])
        success = abs(self.x - self.target) < 0.035
        return self.obs.copy(), bool(success), False

    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snapshot):
        self.__dict__ = copy.deepcopy(snapshot)
        return self.obs.copy()

    def state_vector(self):
        return self.obs.copy()

    def provenance(self):
        return {"backend": self.name, "evidence_kind": self.evidence_kind,
                "action_horizon": 1, "numpy": np.__version__}

    def close(self):
        pass
