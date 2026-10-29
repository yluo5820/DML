"""Official frozen Can transformer policy on the validated native simulator.

Policy tensors use absolute xyz / 6D rotation / gripper (10D). Simulator actions
use absolute xyz / axis-angle / gripper (7D). Never apply delta-action clipping.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

from .robomimic_backend import RobomimicBackend

UPSTREAM_REVISION = "5ba07ac6661db573af695b419a7947ecb704690f"
CHECKPOINT_SHA256 = "23301e7774109a0017eee1df8b292b0f2efbff386e2a447536665d7c72d78044"
CHECKPOINT_URL = "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/can_ph/diffusion_policy_transformer/train_0/checkpoints/epoch=0800-test_mean_score=1.000.ckpt"


def rotation_6d_to_matrix(rot):
    """Row-vector Gram-Schmidt convention used by PyTorch3D / upstream DP."""
    rot = np.asarray(rot, dtype=np.float64)
    a, b = rot[..., :3], rot[..., 3:6]
    an = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(an < 1e-10):
        raise ValueError("Degenerate first rotation vector")
    a = a / an
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    bn = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(bn < 1e-10):
        raise ValueError("Collinear rotation vectors")
    b = b / bn
    return np.stack((a, b, np.cross(a, b)), axis=-2)


def to_sim_actions(action):
    from scipy.spatial.transform import Rotation
    action = np.asarray(action, dtype=np.float64)
    if action.shape[-1] != 10 or not np.isfinite(action).all():
        raise ValueError("Expected finite absolute 10D policy actions")
    matrix = rotation_6d_to_matrix(action[..., 3:9])
    axis_angle = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec()
    return np.concatenate((action[..., :3], axis_angle.reshape(*action.shape[:-1], 3),
                           action[..., -1:]), axis=-1)


def load_policy(checkpoint, upstream, device="cpu"):
    import torch
    import dill
    import hydra
    upstream = Path(upstream).resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError("Unexpected Diffusion Policy source revision")
    dirty = subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty:
        raise ValueError("Upstream Diffusion Policy source has local changes")
    checkpoint = Path(checkpoint).resolve()
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Expected the verified official Can transformer checkpoint")
    sys.path.insert(0, str(upstream))
    # The hash-verified official checkpoint contains OmegaConf objects. Do not
    # generalize this unrestricted loader to arbitrary user-supplied weights.
    payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill, weights_only=False)
    cfg = payload["cfg"]
    if cfg.policy._target_ != "diffusion_policy.policy.diffusion_transformer_lowdim_policy.DiffusionTransformerLowdimPolicy":
        raise ValueError("Unexpected checkpoint architecture")
    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(payload["state_dicts"]["ema_model"], strict=True)
    policy.to(device).eval().requires_grad_(False)
    return policy, cfg


class DiffusionBackend(RobomimicBackend):
    name = "robomimic_can_diffusion_transformer"
    snapshot_schema = "diffusion-can-snapshot-v1"
    action_horizon = 8
    prediction_horizon = 10
    execution_start = 1

    def __init__(self, checkpoint, upstream, env_metadata, device="cpu", difficulty=None):
        import torch
        import mujoco
        import robosuite
        self._torch, self._mujoco = torch, mujoco
        torch.set_num_threads(1)
        self.device = torch.device(device)
        self.difficulty = dict(difficulty or {})
        if set(self.difficulty) - {"grip_friction_scale"}:
            raise ValueError("Unknown difficulty parameter")
        scale = self.difficulty.get("grip_friction_scale", 1.0)
        if not np.isfinite(scale) or not 0 < scale <= 1:
            raise ValueError("grip_friction_scale must be in (0, 1]")
        if self.device.type != "cpu":
            raise ValueError("This first diffusion adapter is validated on CPU only")
        self._versions = {p: importlib.metadata.version(p) for p in
                          (*self.REQUIRED_VERSIONS, "torch", "diffusers", "hydra-core", "scipy", "einops")}
        for p, expected in self.REQUIRED_VERSIONS.items():
            if self._versions[p] != expected:
                raise ValueError(f"Expected {p}=={expected}")
        self.checkpoint = Path(checkpoint).resolve()
        self._checkpoint_sha256 = CHECKPOINT_SHA256
        self.policy, self.config = load_policy(checkpoint, upstream, device)
        if (self.policy.horizon, self.policy.n_action_steps, self.policy.n_obs_steps,
                self.policy.action_dim, self.policy.obs_dim) != (10, 8, 2, 10, 23):
            raise ValueError("Unexpected policy horizons or dimensions")
        self.env_metadata = json.loads(Path(env_metadata).read_text())
        meta = copy.deepcopy(self.env_metadata)
        if meta["env_name"] != "PickPlaceCan":
            raise ValueError("Expected Can metadata")
        # This exact override is also used by the released absolute-action runner.
        meta["env_kwargs"]["controller_configs"]["control_delta"] = False
        meta["env_kwargs"].update(has_renderer=False, has_offscreen_renderer=False,
                                  use_camera_obs=False, use_object_obs=True, ignore_done=True)
        self._raw = robosuite.make(meta["env_name"], **meta["env_kwargs"])
        if not self._raw.hard_reset:
            raise ValueError("Friction adaptation requires hard resets so multipliers do not accumulate")
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._seed = None
        self._episode_steps = 0
        self._model_digest = None
        self._deadline = 400
        self.obs = None
        self._proposal_pending = False
        self._history = deque(maxlen=2)
        self._full_prediction = None
        self._query_history = None
        # Absolute pose inputs are not bounded by robosuite's delta action_spec.
        self.action_low = np.array([-np.inf] * 6 + [-1.])
        self.action_high = np.array([np.inf] * 6 + [1.])

    def reset(self, seed):
        self._seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        self._torch.manual_seed(seed)
        self.policy.reset()
        self.obs = self._map_obs(self._raw.reset())
        # robosuite hard-reset rebuilds the model each episode. Scale both sides
        # of the contact: MuJoCo combines geom sliding friction by taking max.
        # These static parameters remain fixed for every branch in the episode.
        scale = self.difficulty.get("grip_friction_scale", 1.0)
        model = self._raw.sim.model
        names = self._raw.robots[0].gripper.contact_geoms
        ids = list(self._raw.obj_geom_id["Can"]) + [model.geom_name2id(n) for n in names]
        model.geom_friction[ids, 0] *= scale
        self._episode_steps = 0
        self._proposal_pending = False
        self._model_digest = hashlib.sha256(self._raw.sim.model.get_xml().encode()
            + model.geom_friction.tobytes() + json.dumps(self.difficulty, sort_keys=True).encode()).hexdigest()
        self._history = deque([self._flat_obs().copy()] * 2, maxlen=2)
        self._full_prediction = self._query_history = None
        return self._flat_obs()

    def _predict(self, history):
        x = self._torch.as_tensor(np.asarray(history), dtype=self._torch.float32, device=self.device)[None]
        with self._torch.inference_mode():
            result = self.policy.predict_action({"obs": x})
        full = result["action_pred"][0].cpu().numpy().copy()
        if full.shape != (10, 10) or not np.isfinite(full).all():
            raise RuntimeError("Invalid Diffusion Policy output")
        if not np.array_equal(full[1:9], result["action"][0].cpu().numpy()):
            raise RuntimeError("Execution slice differs from upstream convention")
        return full

    def propose(self):
        if self.obs is None or self._proposal_pending:
            raise RuntimeError("Reset and execute the pending chunk before querying again")
        self._query_history = np.asarray(self._history).copy()
        self._full_prediction = self._predict(self._query_history)
        self._proposal_pending = True
        return to_sim_actions(self._full_prediction[1:9])

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if self.obs is None or self._episode_steps >= self._deadline:
            raise RuntimeError("Reset required or episode deadline reached")
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected finite absolute 7D simulator action")
        raw_obs, _, done, _ = self._raw.step(action)
        self.obs = self._map_obs(raw_obs)
        self._episode_steps += 1
        self._proposal_pending = False
        self._history.append(self._flat_obs())
        return self._flat_obs(), bool(self._raw._check_success()), bool(done or self._episode_steps >= self._deadline)

    def _policy_state(self):
        return {"history": copy.deepcopy(self._history), "full_prediction": copy.deepcopy(self._full_prediction),
                "query_history": copy.deepcopy(self._query_history)}

    def _restore_policy_state(self, state):
        self._history = copy.deepcopy(state["history"])
        self._full_prediction = copy.deepcopy(state["full_prediction"])
        self._query_history = copy.deepcopy(state["query_history"])

    def source_context(self):
        return {"observation_history": self._query_history.tolist(),
                "nominal_full_prediction": self._full_prediction.tolist(),
                "prediction_horizon": 10, "executed_slice": [1, 9],
                "policy_action_representation": "absolute_xyz_rotation6d_gripper"}

    def candidate_bank(self, nominal, config):
        if not self._proposal_pending:
            raise RuntimeError("Candidate generation requires a pending chunk")
        bank_kind = config.get("candidate_bank", "original_v1")
        if bank_kind not in {"original_v1", "recovery_v1", "policy_only_v1"}:
            raise ValueError("Unknown candidate bank")
        full = self._full_prediction.copy()
        # An auxiliary draw must not advance the factual/continuation RNG.
        with self._torch.random.fork_rng(devices=[]):
            self._torch.manual_seed(self._seed * 1000003 + self._episode_steps + 7919)
            alternate = self._predict(self._query_history)
        bank = [("nominal", "nominal", full), ("policy_sample", "policy_sample", alternate)]
        if bank_kind != "policy_only_v1":
            translated, grip = full.copy(), full.copy()
            translated[1:9, 0] += config["translation_meters"]
            grip[1:9, -1] = np.where(grip[1:9, -1] >= 0, -1, 1)
            bank += [("translation_x_positive", "translation_x", translated),
                     ("gripper_flip", "gripper_flip", grip)]
        if bank_kind in {"recovery_v1", "policy_only_v1"}:
            with self._torch.random.fork_rng(devices=[]):
                self._torch.manual_seed(self._seed * 1000003 + self._episode_steps + 15838)
                alternate2 = self._predict(self._query_history)
            bank.append(("policy_sample_2", "policy_sample", alternate2))
        if bank_kind == "recovery_v1":
            negative = full.copy()
            negative[1:9, 0] -= config["translation_meters"]
            bank.append(("translation_x_negative", "translation_x", negative))
        scale = self.policy.normalizer['action'].params_dict['scale'].detach().cpu().numpy()
        rows = []
        for cid, family, pred in bank:
            action = to_sim_actions(pred[1:9])
            rows.append({"candidate_id": cid, "family": family, "action": action,
                         "clipped": False, "action_distance": float(np.linalg.norm((pred[1:9]-full[1:9])*scale)),
                         "full_prediction": pred.tolist(), "action_distance_units": "checkpoint_normalized_10d_l2"})
        if not np.array_equal(rows[0]["action"], nominal):
            raise RuntimeError("Candidate generation changed the nominal action")
        return rows

    def provenance(self):
        return {"backend": self.name, "evidence_kind": self.evidence_kind,
                "difficulty": self.difficulty,
                "difficulty_semantics": "Fixed episode-wide Can and gripper-contact sliding-friction multiplier; other physics unchanged",
                "versions": self._versions, "python": platform.python_version(), "platform": platform.platform(),
                "device": str(self.device), "checkpoint_sha256": CHECKPOINT_SHA256,
                "checkpoint_origin": CHECKPOINT_URL, "weight_selection": "ema_model",
                "upstream_revision": UPSTREAM_REVISION, "env_metadata": self.env_metadata,
                "env_override": "control_delta=false; rendering disabled", "action_dim": 7,
                "policy_action_dim": 10, "action_horizon": 8, "prediction_horizon": 10,
                "executed_slice": [1, 9], "observation_history_steps": 2,
                "observation_history_stride": "one simulator control step; reset repeats first observation",
                "action_semantics": "Absolute world xyz (meters), axis-angle (radians), gripper; 8 steps at 20Hz",
                "diffusion_sampler": "DDPM", "diffusion_inference_steps": self.policy.num_inference_steps,
                "torch_threads": self._torch.get_num_threads(), "episode_deadline": 400,
                "snapshot_schema": self.snapshot_schema}
