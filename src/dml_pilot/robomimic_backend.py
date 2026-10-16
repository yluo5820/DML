"""Pinned Can / BC-RNN backend with complete within-episode branch snapshots.

The published BC-RNN emits one action per observation. Its intervention horizon is
therefore one control step; this adapter never invents an open-loop action chunk.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np


class RobomimicBackend:
    name = "robomimic_can_bcrnn"
    evidence_kind = "robot_simulation"
    action_horizon = 1
    action_dim = 7
    snapshot_schema = "robomimic-can-snapshot-v1"
    OBS_KEYS = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
    REQUIRED_VERSIONS = {
        "robomimic": "0.3.0", "robosuite": "1.4.1", "mujoco": "2.3.7", "numpy": "1.26.4"
    }

    def __init__(self, checkpoint: str, device: str = "cpu") -> None:
        self._versions = {
            package: importlib.metadata.version(package)
            for package in (*self.REQUIRED_VERSIONS, "torch")
        }
        for package, expected in self.REQUIRED_VERSIONS.items():
            if self._versions[package] != expected:
                raise RuntimeError(
                    f"This snapshot adapter requires {package}=={expected}; found "
                    f"{self._versions[package]}. Validate a new adapter before changing versions."
                )

        import mujoco
        import robosuite
        import torch
        import robomimic.utils.file_utils as FileUtils

        self._mujoco = mujoco
        self._torch = torch
        torch.set_num_threads(1)
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("The validated backend supports CPU or CUDA, not MPS.")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self._checkpoint_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        self._config_migrations: list[str] = []
        config = json.loads(ckpt["config"])
        if "transformer" not in config["algo"]:
            # The v0.1 checkpoint predates this mutually exclusive architecture
            # switch. Explicitly disable it; all trained RNN settings are kept.
            config["algo"]["transformer"] = {"enabled": False}
            self._config_migrations.append("Added algo.transformer.enabled=false for legacy BC-RNN config.")
        if "frame_stack" not in config["train"]:
            config["train"]["frame_stack"] = 1
            self._config_migrations.append("Added train.frame_stack=1; legacy checkpoint consumes one observation per query.")
        if config["train"]["frame_stack"] != 1:
            raise ValueError("This backend requires one observation per BC-RNN query.")
        ckpt["config"] = json.dumps(config)
        meta = ckpt["env_metadata"]
        controller = meta["env_kwargs"].get("controller_configs", {})
        if (
            meta["env_name"] != "PickPlaceCan"
            or controller.get("type") != "OSC_POSE"
            or controller.get("control_delta", True) is not True
            or ckpt["shape_metadata"]["ac_dim"] != self.action_dim
            or meta["env_kwargs"].get("control_freq") != 20
        ):
            raise ValueError("Checkpoint must be a Can policy with 7D delta OSC_POSE actions.")
        self.policy, ckpt = FileUtils.policy_from_checkpoint(
            ckpt_dict=ckpt, device=self.device, verbose=False
        )
        # robomimic 0.3's environment wrapper unconditionally imports mujoco_py.
        # Construct the native MuJoCo environment directly from the checkpoint's
        # settings instead; low-dimensional observation mapping is explicit below.
        env_kwargs = copy.deepcopy(meta["env_kwargs"])
        env_kwargs.update(
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            ignore_done=True,
        )
        self._raw = robosuite.make(meta["env_name"], **env_kwargs)
        if self.policy.policy.__class__.__name__ not in {"BC_RNN", "BC_RNN_GMM"}:
            raise ValueError("This adapter snapshots BC-RNN state only.")
        if getattr(self.policy.policy, "_rnn_is_open_loop", False):
            raise ValueError("The pilot requires a closed-loop one-step BC-RNN policy.")
        self.action_low = np.asarray(self._raw.action_spec[0], dtype=np.float64).copy()
        self.action_high = np.asarray(self._raw.action_spec[1], dtype=np.float64).copy()
        if self.action_low.shape != (7,) or self.action_high.shape != (7,):
            raise ValueError("Unexpected simulator action shape.")
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._seed: int | None = None
        self._episode_steps = 0
        self._model_digest: str | None = None
        self._deadline = 400
        self.obs: dict[str, np.ndarray] | None = None
        self._proposal_pending = False

    def _flat_obs(self) -> np.ndarray:
        if self.obs is None:
            raise RuntimeError("Call reset before using the environment.")
        result = np.concatenate([np.asarray(self.obs[key]).reshape(-1) for key in self.OBS_KEYS])
        if result.shape != (23,) or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid Can observation: shape={result.shape}.")
        return result.astype(np.float64, copy=True)

    def _map_obs(self, raw_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        # Identical low-dimensional keys to robomimic's EnvRobosuite mapping.
        return {
            key: np.asarray(raw_obs["object-state" if key == "object" else key]).copy()
            for key in self.OBS_KEYS
        }

    def reset(self, seed: int) -> np.ndarray:
        self._seed = int(seed)
        random.seed(self._seed)
        np.random.seed(self._seed)
        self._torch.manual_seed(self._seed)
        if self.device.type == "cuda":
            self._torch.cuda.manual_seed_all(self._seed)
        self.policy.start_episode()
        self.obs = self._map_obs(self._raw.reset())
        self._episode_steps = 0
        self._proposal_pending = False
        self._model_digest = hashlib.sha256(
            self._raw.sim.model.get_xml().encode("utf-8")
        ).hexdigest()
        return self._flat_obs()

    def propose(self) -> np.ndarray:
        if self.obs is None:
            raise RuntimeError("Call reset before propose.")
        if self._proposal_pending:
            raise RuntimeError("A policy query already exists for this observation; step or restore first.")
        with self._torch.no_grad():
            action = np.asarray(self.policy(ob=self.obs), dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise RuntimeError("The checkpoint produced an invalid action.")
        self._proposal_pending = True
        return np.clip(action, self.action_low, self.action_high)[None, :].copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        if self.obs is None:
            raise RuntimeError("Call reset before step.")
        if self._episode_steps >= self._deadline:
            raise RuntimeError("The shared 400-step episode deadline has been reached.")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite 7D simulator action.")
        if np.any(action < self.action_low - 1e-8) or np.any(action > self.action_high + 1e-8):
            raise ValueError("Action is outside the simulator's declared bounds.")
        raw_obs, _, done, _ = self._raw.step(action)
        self.obs = self._map_obs(raw_obs)
        self._episode_steps += 1
        self._proposal_pending = False
        success = bool(self._raw._check_success())
        return self._flat_obs(), success, bool(done or self._episode_steps >= self._deadline)

    def _integration_state(self) -> np.ndarray:
        sim = self._raw.sim
        result = np.empty(self._mujoco.mj_stateSize(sim.model._model, self._state_spec))
        self._mujoco.mj_getState(sim.model._model, sim.data._data, result, self._state_spec)
        return result

    def _rng_state(self) -> dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": self._torch.get_rng_state().clone(),
            "cuda": self._torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }

    @staticmethod
    def _observable_state(observable: Any) -> dict[str, Any]:
        # Sensor / filter functions close over the live environment; retain those
        # references while copying their independent sampling and cache state.
        return {
            key: copy.deepcopy(value)
            for key, value in vars(observable).items()
            if not callable(value)
        }

    def snapshot(self) -> dict[str, Any]:
        if self.obs is None:
            raise RuntimeError("Call reset before snapshot.")
        robots = []
        for robot in self._raw.robots:
            robots.append({
                "controller": {
                    key: copy.deepcopy(value)
                    for key, value in vars(robot.controller).items()
                    if key != "sim"
                },
                "gripper_action": np.array(robot.gripper.current_action, copy=True),
                "buffers": {
                    key: copy.deepcopy(value)
                    for key, value in vars(robot).items()
                    if key.startswith("recent_")
                },
            })
        return {
            "schema": self.snapshot_schema,
            "checkpoint_sha256": self._checkpoint_sha256,
            "runtime_versions": self._versions.copy(),
            "device": str(self.device),
            "model_digest": self._model_digest,
            "seed": self._seed,
            "integration": self._integration_state(),
            "episode_steps": self._episode_steps,
            "proposal_pending": self._proposal_pending,
            "obs": copy.deepcopy(self.obs),
            "env": {
                key: copy.deepcopy(getattr(self._raw, key))
                for key in ("cur_time", "timestep", "done", "_obs_cache", "objects_in_bins")
                if hasattr(self._raw, key)
            },
            "observables": {
                key: self._observable_state(value) for key, value in self._raw._observables.items()
            },
            "robots": robots,
            "policy": self._policy_state(),
            "rng": self._rng_state(),
        }

    def restore(self, snapshot: dict[str, Any]) -> np.ndarray:
        if (
            snapshot.get("schema") != self.snapshot_schema
            or snapshot["checkpoint_sha256"] != self._checkpoint_sha256
            or snapshot["runtime_versions"] != self._versions
            or snapshot["device"] != str(self.device)
            or snapshot["model_digest"] != self._model_digest
            or snapshot["seed"] != self._seed
        ):
            raise ValueError("Snapshot requires the same runtime, checkpoint, and episode model; reset its seed first.")
        sim = self._raw.sim
        self._mujoco.mj_setState(
            sim.model._model, sim.data._data, snapshot["integration"], self._state_spec
        )
        self._mujoco.mj_forward(sim.model._model, sim.data._data)
        # mj_forward can update solver state. Restore integration inputs again
        # after derived quantities have been rebuilt, preserving warm-start data.
        self._mujoco.mj_setState(
            sim.model._model, sim.data._data, snapshot["integration"], self._state_spec
        )
        for key, value in snapshot["env"].items():
            setattr(self._raw, key, copy.deepcopy(value))
        for key, values in snapshot["observables"].items():
            for name, value in values.items():
                setattr(self._raw._observables[key], name, copy.deepcopy(value))
        for robot, values in zip(self._raw.robots, snapshot["robots"]):
            for name, value in values["controller"].items():
                setattr(robot.controller, name, copy.deepcopy(value))
            robot.gripper.current_action = values["gripper_action"].copy()
            for name, value in values["buffers"].items():
                setattr(robot, name, copy.deepcopy(value))
        self._restore_policy_state(snapshot["policy"])
        self.obs = copy.deepcopy(snapshot["obs"])
        self._episode_steps = snapshot["episode_steps"]
        self._proposal_pending = snapshot["proposal_pending"]
        random.setstate(snapshot["rng"]["python"])
        np.random.set_state(snapshot["rng"]["numpy"])
        self._torch.set_rng_state(snapshot["rng"]["torch"])
        if snapshot["rng"]["cuda"] is not None:
            self._torch.cuda.set_rng_state_all(snapshot["rng"]["cuda"])
        return self._flat_obs()

    def _policy_state(self):
        algo = self.policy.policy
        return {key: copy.deepcopy(getattr(algo, key))
                for key in ("_rnn_hidden_state", "_rnn_counter", "_open_loop_obs")
                if hasattr(algo, key)}

    def _restore_policy_state(self, state):
        for key, value in state.items():
            setattr(self.policy.policy, key, copy.deepcopy(value))

    def state_vector(self) -> np.ndarray:
        return np.concatenate([self._integration_state(), self._flat_obs()])

    def provenance(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "evidence_kind": self.evidence_kind,
            "versions": self._versions.copy(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(self.device),
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self._checkpoint_sha256,
            "checkpoint_origin": "https://downloads.cs.stanford.edu/downloads/rt_benchmark/model_zoo/can/bc_rnn/can_ph_low_dim_epoch_1150_succ_100.pth",
            "checkpoint_original_stack": "Published for robomimic v0.1 / robosuite offline_study; migration requires rollout validation.",
            "config_migrations": self._config_migrations.copy(),
            "environment_loader": "Native robosuite.make with checkpoint env_kwargs; avoids robomimic0.3 wrapper's unconditional mujoco_py import.",
            "rendering": "Disabled; optional egl_probe rendering dependency is not required.",
            "torch_threads": self._torch.get_num_threads(),
            "env_name": "PickPlaceCan",
            "observation_keys": list(self.OBS_KEYS),
            "observation_dim": 23,
            "action_dim": self.action_dim,
            "action_horizon": self.action_horizon,
            "action_semantics": "Normalized delta OSC_POSE: xyz, axis-angle rotation, gripper; one closed-loop control step.",
            "control_frequency_hz": self._raw.control_freq,
            "episode_deadline": self._deadline,
            "snapshot_schema": "robomimic-can-snapshot-v1",
        }

    def close(self) -> None:
        # This headless adapter never creates a renderer. Let the environment's
        # supported cleanup method run when available, without touching RNG state.
        close = getattr(self._raw, "close", None)
        if callable(close):
            close()
