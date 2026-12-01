"""Frozen, inference-only scoring of an 18-slot executable refinement bank.

The functions consume pre-action state/history and complete six-command chunks.
They never sample an actor, fit/calibrate a model, or accept task outcomes.
Foresight is the existing reconstruction; FIERCE is the existing adaptation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dml_pilot.paper_baselines.visual_features import (
    decision_prefix, past_risk_features, readout_features,
)

FROZEN_BUNDLE_SHA256 = "c105d8ac5b329cb9ea472e40e550acab48a71a610e85636a927a01f36e5c4c49"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value):
    a = np.asarray(value)
    header = json.dumps([a.dtype.str, list(a.shape)], separators=(",", ":")).encode()
    return hashlib.sha256(header + b"\0" + a.tobytes(order="C")).hexdigest()


def _exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype.str == b.dtype.str and a.shape == b.shape and a.tobytes() == b.tobytes()


def _bank(commands):
    a = np.asarray(commands)
    if a.shape != (18, 6, 7) or a.dtype != np.dtype("float32"):
        raise ValueError("Require the exact float32 executable bank [18,6,7]")
    if not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError("Commands must be finite and within native bounds; no clipping")
    return a.copy()


def _frozen(*models):
    if any(module.training for model in models for module in model.modules()):
        raise ValueError("Every model must already be frozen in eval mode")


def earliest_choices(native, foresight, fierce):
    arrays = [np.asarray(a) for a in (native, foresight, fierce)]
    if any(a.shape != (18,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Require all 18 finite scores for every method")
    return {"nominal": 0, "neutral_replan": 1, "native": int(arrays[0].argmax()),
            "foresight": int(arrays[1].argmin()), "fierce": int(arrays[2].argmin())}


@torch.inference_mode()
def score_native_commands(policy, observation, commands):
    """Apply original critic state/action normalization; never call the actor."""
    bank = _bank(commands)
    observation = np.asarray(observation)
    if observation.shape != (23,) or not np.isfinite(observation).all():
        raise ValueError("Require one finite pre-action native 23-vector")
    _frozen(policy.policy, *policy.policy.critics)
    obs = policy.normalized_obs(observation[None])
    state = policy.policy._build_flat_state(obs["observation.state"],
                                           obs["observation.environment_state"])
    if not torch.isfinite(state).all():
        raise ValueError("Native observation normalization is nonfinite")
    records = {}
    for order in (range(18), reversed(range(18))):
        for slot in order:
            raw = torch.from_numpy(bank[slot:slot+1].copy()).to(policy.device)
            normalized = policy.norm.normalize_action(raw)
            if normalized.shape != (1, 6, 7) or not torch.isfinite(normalized).all():
                raise ValueError("Native action normalization is invalid")
            expanded = policy.policy._expand_critic_state(state, 1)
            q = policy.policy._stack_critic_outputs(policy.policy.critics, expanded,
                                                    normalized.reshape(1, 42))
            if q.numel() != 2 or not torch.isfinite(q).all():
                raise ValueError("Require both finite native critic members")
            record = (q.detach().cpu().numpy().reshape(2).copy(),
                      normalized.detach().cpu().numpy()[0].copy())
            if slot in records:
                if not all(_exact(a, b) for a, b in zip(record, records[slot])):
                    raise ValueError("Native scoring depends on candidate order")
            else:
                records[slot] = record
    if not _exact(bank, commands):
        raise ValueError("Executable commands changed during scoring")
    members = np.stack([records[i][0] for i in range(18)])
    return {"scores_native": members.min(axis=1), "native_q_members": members,
            "native_normalized_commands": np.stack([records[i][1] for i in range(18)]),
            "native_normalized_state": state.detach().cpu().numpy().copy(),
            "native_reverse_order_exact": True}


@torch.inference_mode()
def score_visual_commands(predictor, foresight, fierce, observed, executed,
                          commands, device="cpu"):
    """Canonical batch-one imagination/readout using the existing frozen APIs."""
    bank = _bank(commands)
    _frozen(predictor, foresight, fierce)
    observed, executed = np.asarray(observed), np.asarray(executed)
    if (observed.ndim != 3 or len(observed) != 21 or executed.shape != (20, 7)
            or not np.isfinite(observed).all() or not np.isfinite(executed).all()):
        raise ValueError("Require aligned causal observations40..60 and commands40..59")
    z = torch.as_tensor(observed.copy(), dtype=torch.float32, device=device)
    past_commands = torch.as_tensor(executed.copy(), dtype=torch.float32, device=device)
    past = past_risk_features(predictor, z, past_commands)
    records = {}
    for order in (range(18), reversed(range(18))):
        for slot in order:
            candidate = torch.from_numpy(bank[slot:slot+1].copy()).to(device)
            f = readout_features(predictor, z, past_commands, candidate, past=past)
            valid = torch.ones(f["predicted"].shape[:2], dtype=torch.bool, device=device)
            fo = foresight(f["predicted"], valid)
            fi = fierce.predicted_risk(f["predicted"], f["remaining"], valid)
            if fo.shape != valid.shape or fi.shape != valid.shape:
                raise ValueError("Unexpected frozen readout output shape")
            record = {k: v.detach().cpu().numpy().copy() for k, v in f.items()}
            record.update(foresight_logits=fo.detach().cpu().numpy().copy(),
                          fierce_logits=fi.detach().cpu().numpy().copy())
            if not all(np.isfinite(v).all() for v in record.values()):
                raise ValueError("Nonfinite imagined feature or readout")
            if slot in records:
                if not all(_exact(v, records[slot][k]) for k, v in record.items()):
                    raise ValueError("Visual prediction/readout depends on candidate order")
            else:
                records[slot] = record
    if not _exact(bank, commands):
        raise ValueError("Executable commands changed during scoring")
    for slot in range(18):
        for name in ("observed", "remaining", "predicted_steps"):
            if not _exact(records[slot][name], records[0][name]):
                raise ValueError("Candidate-independent history/timing changed")
    predictions = np.concatenate([records[i]["predicted"] for i in range(18)])
    fo = np.concatenate([records[i]["foresight_logits"] for i in range(18)])
    fi = np.concatenate([records[i]["fierce_logits"] for i in range(18)])
    return {"scores_foresight": fo[:, -1], "scores_fierce": fi[:, -1],
            "foresight_logits": fo, "fierce_logits": fi,
            "predicted_features": predictions, "observed_features": records[0]["observed"],
            "remaining": records[0]["remaining"][0], "predicted_steps": records[0]["predicted_steps"],
            "visual_reverse_order_exact": True}


def score_encoded_bank(policy, predictor, foresight, fierce, observation,
                       encoded, encoded_steps, executed_commands, commands, device="cpu"):
    bank = _bank(commands)
    steps = np.asarray(encoded_steps)
    if steps.ndim != 1 or len(steps) != len(encoded) or np.any(np.diff(steps) <= 0):
        raise ValueError("Encoded history steps must be ordered and unique")
    # This existing selector discards any later tokens/actions; none reaches a model.
    observed, executed = decision_prefix(encoded, encoded_steps, executed_commands)
    result = score_native_commands(policy, observation, bank)
    result.update(score_visual_commands(predictor, foresight, fierce, observed, executed, bank, device))
    result["encoded_prefix"] = np.asarray(observed).copy()
    result["encoded_steps"] = np.arange(40, 61, dtype=np.int64)
    result["choices"] = earliest_choices(result["scores_native"], result["scores_foresight"], result["scores_fierce"])
    result["receipt"] = {
        "scope": "Frozen arbitrary-chunk inference; not a published end-to-end Foresight/FIERCE reproduction",
        "slots": list(range(18)), "command_shape": list(bank.shape), "command_dtype": bank.dtype.str,
        "command_sha256": [array_sha256(c) for c in bank],
        "observation_sha256": array_sha256(observation),
        "observed_context_sha256": array_sha256(observed), "executed_context_sha256": array_sha256(executed),
        "observed_steps": [40, 60], "executed_steps": [40, 59],
        "imagined_steps": [61, 66], "canonical_candidate_batch_size": 1,
        "native_reverse_order_exact": result["native_reverse_order_exact"],
        "visual_reverse_order_exact": result["visual_reverse_order_exact"],
        "ties": "earliest logical slot", "native_rule": "maximum of minimum of both critic members",
        "risk_rule": "minimum last-token raw failure logit",
        "training_performed": False, "calibration_fitted": False, "actor_sampling_performed": False,
        "continuation_outcomes_are_inputs": False, "executable_command_bytes_preserved": _exact(bank, commands),
    }
    return result


class FrozenRefinementScorer:
    """Lazy frozen asset loader; expose native_policy for identical continuation.

    Cached encodings require a receipt binding the cache bytes, original prefix,
    and encoder checkpoint. Actual model loading/inference occurs only on score().
    """
    def __init__(self, encoder_source, encoder_checkpoint, bundle, device="cpu", *,
                 expected_manifest_sha256=FROZEN_BUNDLE_SHA256):
        self.encoder_source, self.encoder_checkpoint = Path(encoder_source), Path(encoder_checkpoint)
        self.bundle, self.device = Path(bundle), device
        path = self.bundle/"manifest.json"
        if file_sha256(path) != expected_manifest_sha256:
            raise ValueError("Frozen input-bundle manifest changed")
        self.manifest = json.loads(path.read_text())
        self.manifest_sha256 = expected_manifest_sha256
        self._asset_hashes = {}
        self.predictor = self.foresight = self.fierce = self.encoder = self._native_policy = None

    def _asset(self, name):
        expected = self.manifest["files"][name]
        path = self.bundle/name
        if file_sha256(path) != expected:
            raise ValueError(f"Frozen asset changed: {name}")
        self._asset_hashes[name] = expected
        return path

    @property
    def native_policy(self):
        if self._native_policy is None:
            from mulligan_runtime import ReferencePolicy
            names = [n for n in self.manifest["files"] if n.startswith("inputs/divl/seed-1/")]
            if not names:
                raise ValueError("Frozen native policy assets are missing")
            for name in names:
                self._asset(name)
            self._native_policy = ReferencePolicy(self.bundle/"inputs/divl/seed-1", self.device)
        return self._native_policy

    def _load_visual(self):
        if self.predictor is not None:
            return
        from dml_pilot.paper_baselines.visual_world_model import build_predictor
        from dml_pilot.paper_baselines.foresight import CausalFailureTransformer
        from dml_pilot.paper_baselines.fierce_adaptation import ProgressRiskEvaluator
        model_specs = [
            ("predictor", "fit/predictor/predictor.pt", "fit/predictor/complete.json", lambda: build_predictor(self.encoder_source)),
            ("foresight", "fit/heads/foresight.pt", "fit/heads/foresight-complete.json", lambda: CausalFailureTransformer(activation="gelu")),
            ("fierce", "fit/heads/fierce_inspired.pt", "fit/heads/fierce_inspired-complete.json", ProgressRiskEvaluator),
        ]
        loaded = {}
        for name, filename, receiptname, constructor in model_specs:
            path = self._asset(filename)
            receipt = json.loads(self._asset(receiptname).read_text())
            if receipt["model_sha256"] != self._asset_hashes[filename]:
                raise ValueError("Model receipt does not match frozen checkpoint")
            model = constructor()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
            loaded[name] = model.to(self.device).requires_grad_(False).eval()
        # A failed checkpoint validation must not leave a partially usable loader.
        for name, model in loaded.items():
            setattr(self, name, model)

    def score(self, prefix_path, observation, commands, *, encoded_path=None, encoded_receipt=None):
        prefix_path = Path(prefix_path)
        prefix_hash = file_sha256(prefix_path)
        with np.load(prefix_path, allow_pickle=False) as prefix:
            executed = prefix["commands"].copy()
            if executed.shape != (60, 7):
                raise ValueError("The scorer requires a locked step60 prefix only")
            if "policy_inputs" not in prefix:
                raise ValueError("Prefix must bind the current native policy input")
            inputs = prefix["policy_inputs"]
            if (inputs.shape != (61, 23) or inputs.dtype != np.dtype("float32")
                    or not _exact(np.asarray(observation, dtype=np.float32), inputs[-1])):
                raise ValueError("Native observation differs from the locked step60 prefix")
            if encoded_path is None:
                steps = prefix["rgb_steps"].copy()
                rgb = prefix["rgb"].copy()
            else:
                steps = rgb = None
        encoder_manifest = json.loads(self._asset("encoded/manifest.json").read_text())
        encoder_hash = encoder_manifest["backbone_sha256"]
        if encoded_path is not None:
            receipt = dict(encoded_receipt or {})
            required = {"prefix_sha256": prefix_hash, "encoder_sha256": encoder_hash,
                        "cache_sha256": file_sha256(encoded_path)}
            if any(receipt.get(k) != v for k, v in required.items()):
                raise ValueError("Cached encoding is not bound to frozen prefix/encoder")
            with np.load(encoded_path, allow_pickle=False) as cache:
                encoded, steps = cache["encoded"].copy(), cache["steps"].copy()
        else:
            from dml_pilot.paper_baselines.visual_world_model import load_encoder
            if file_sha256(self.encoder_checkpoint) != encoder_hash:
                raise ValueError("Frozen visual encoder checkpoint changed")
            if (steps.ndim != 1 or len(steps) != len(rgb) or np.any(np.diff(steps) <= 0)
                    or np.any(steps > 60)):
                raise ValueError("Require ordered pre-action RGB only")
            take = np.searchsorted(steps, np.arange(40, 61))
            if np.any(take >= len(steps)) or not np.array_equal(steps[take], np.arange(40, 61)):
                raise ValueError("Missing step40..60 causal RGB")
            if self.encoder is None:
                self.encoder = load_encoder(self.encoder_source, self.encoder_checkpoint, microbatch=1).to(self.device).eval()
            with torch.inference_mode():
                encoded = self.encoder(torch.from_numpy(rgb[take])[None].to(self.device))[0].cpu().numpy()
            steps = steps[take]
        if np.any(np.asarray(steps) > 60):
            raise ValueError("Cached prefix includes post-decision frames")
        self._load_visual()
        result = score_encoded_bank(self.native_policy, self.predictor, self.foresight, self.fierce,
                                    observation, encoded, steps, executed, commands, self.device)
        result["receipt"].update(prefix_sha256=prefix_hash, encoder_sha256=encoder_hash,
                                  native_observation_bound_to_prefix=True,
                                  frozen_manifest_sha256=self.manifest_sha256,
                                  verified_frozen_assets=dict(self._asset_hashes),
                                  scorer_source_sha256=file_sha256(__file__))
        if file_sha256(prefix_path) != prefix_hash:
            raise ValueError("Prefix changed during scoring")
        return result
