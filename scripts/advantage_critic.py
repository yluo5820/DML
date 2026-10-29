"""Outcome-trained critics and conservative, nominal-relative action choices.

Ensemble spread is a heuristic penalty, not a calibrated confidence bound.
The modules consume only pre-action features; outcomes enter training/evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

FEATURE_DIM = 126
METHODS = ("bce", "pairwise")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_features(x, *, candidates=None):
    values = np.asarray(x, dtype=np.float32)
    if values.ndim != 3 or values.shape[-1] != FEATURE_DIM:
        raise ValueError("Expected features [states,candidates,126]")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("Empty state or candidate axis")
    if candidates is not None and values.shape[1] != candidates:
        raise ValueError(f"Expected exactly {candidates} candidates")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite input features")
    return values


def validate_outcomes(y, shape):
    values = np.asarray(y, dtype=np.float32)
    if values.shape != tuple(shape) or not np.isfinite(values).all():
        raise ValueError("Outcomes do not match state/candidate shape")
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("Outcomes must be binary")
    return values


class ActionCritic(nn.Module):
    def __init__(self, hidden, mean, scale):
        super().__init__()
        mean, scale = torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(scale, dtype=torch.float32)
        if mean.shape != (FEATURE_DIM,) or scale.shape != (FEATURE_DIM,):
            raise ValueError("Invalid normalizer dimensions")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or torch.any(scale <= 0):
            raise ValueError("Invalid normalizer values")
        if not hidden or any(not isinstance(v, int) or v < 1 for v in hidden):
            raise ValueError("Hidden widths must be positive integers")
        self.hidden = list(hidden)
        self.register_buffer("feature_mean", mean.clone())
        self.register_buffer("feature_scale", scale.clone())
        widths = [FEATURE_DIM, *hidden, 1]
        layers = []
        for i, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(widths) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        if x.shape[-1] != FEATURE_DIM:
            raise ValueError("Wrong feature dimension")
        return self.network((x - self.feature_mean) / self.feature_scale).squeeze(-1)


def pointwise_loss(logits, outcomes):
    if logits.ndim != 2 or logits.shape != outcomes.shape:
        raise ValueError("Expected matched [states,candidates] logits and outcomes")
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, outcomes, reduction="none").mean(dim=1).mean()


def pairwise_loss(logits, outcomes):
    """Mean softplus(failure-success), equally weighting mixed-outcome states.

    Each state's positive/negative pairs receive equal total weight. States with
    no discordant pair contribute no ranking loss; their BCE loss remains.
    """
    if logits.ndim != 2 or logits.shape != outcomes.shape:
        raise ValueError("Expected matched [states,candidates] logits and outcomes")
    mask = (outcomes[:, :, None] == 0) & (outcomes[:, None, :] == 1)
    counts = mask.sum(dim=(1, 2))
    mixed = counts > 0
    if not bool(mixed.any()):
        return logits.sum() * 0.0
    differences = logits[:, :, None] - logits[:, None, :]
    losses = torch.nn.functional.softplus(differences)
    per_state = (losses * mask).sum(dim=(1, 2)) / counts.clamp_min(1)
    return per_state[mixed].mean()


def _scores(scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 3 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite scores [members,states,candidates]")
    return values


def relative_advantages(scores):
    values = _scores(scores)
    return values - values[:, :, :1]


def conservative_advantages(scores, penalty=1.0):
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Ensemble penalty must be finite and nonnegative")
    advantages = relative_advantages(scores)
    return advantages.mean(axis=0) - float(penalty) * advantages.std(axis=0, ddof=0)


def validate_threshold(threshold):
    if threshold == "never":
        return threshold
    if isinstance(threshold, (bool, str)):
        raise ValueError("Threshold must be nonnegative numeric or 'never'")
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid gate threshold") from exc
    if not np.isfinite(value) or value < 0:
        raise ValueError("Gate threshold must be finite and nonnegative")
    return value


def choose_actions(scores, threshold, penalty=1.0):
    """Nominal is index zero; require strict advantage to replace it.

    Alternatives are ranked by mean relative logit minus population-standard-
    deviation penalty. Ties prefer the lowest candidate index. This spread
    penalty is a heuristic, not a probabilistic safety guarantee.
    """
    values = _scores(scores)
    threshold = validate_threshold(threshold)
    conservative = conservative_advantages(values, penalty)
    choices = np.zeros(values.shape[1], dtype=np.int64)
    if threshold == "never" or values.shape[2] == 1:
        return choices
    alternative = np.argmax(conservative[:, 1:], axis=1) + 1
    improvement = conservative[np.arange(len(choices)), alternative]
    replace = improvement > threshold
    choices[replace] = alternative[replace]
    return choices


def ungated_actions(scores):
    return _scores(scores).mean(axis=0).argmax(axis=1).astype(np.int64)


def failure_auc(outcomes, scores):
    y = np.asarray(outcomes, dtype=bool)
    risk = np.asarray(scores, dtype=float)
    positive, negative = risk[y], risk[~y]
    if not len(positive) or not len(negative):
        return None
    delta = positive[:, None] - negative[None, :]
    return float(((delta > 0) + 0.5 * (delta == 0)).mean())


def decision_metrics(outcomes, choices):
    y = np.asarray(outcomes, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError("Expected outcomes [states,candidates]")
    y = validate_outcomes(y, y.shape)
    choices = np.asarray(choices)
    if (choices.shape != (len(y),) or not np.issubdtype(choices.dtype, np.integer)
            or np.any(choices < 0) or np.any(choices >= y.shape[1])):
        raise ValueError("Invalid action indices")
    selected = y[np.arange(len(y)), choices]
    return {"states": len(y), "successes": int(selected.sum()),
            "success_rate": float(selected.mean()), "interventions": int(np.sum(choices != 0)),
            "rescued_nominal_failures": int(np.sum((y[:, 0] == 0) & (selected == 1))),
            "lost_nominal_successes": int(np.sum((y[:, 0] == 1) & (selected == 0))),
            "choices": choices.tolist(), "episode_success": selected.tolist()}


def validation_diagnostics(scores, outcomes):
    values = _scores(scores)
    y = validate_outcomes(outcomes, values.shape[1:])
    mean = values.mean(axis=0)
    pair_values = []
    for labels, logits in zip(y, mean):
        if labels.min() == labels.max():
            continue
        delta = logits[labels == 1][:, None] - logits[labels == 0][None, :]
        pair_values.append(float(((delta > 0) + .5 * (delta == 0)).mean()))
    return {"natural_failure_AUROC": failure_auc(1 - y[:, 0], -mean[:, 0]),
            "informative_states": len(pair_values),
            "informative_pair_accuracy": float(np.mean(pair_values)) if pair_values else None,
            "ungated": decision_metrics(y, ungated_actions(values)),
            "nominal": decision_metrics(y, np.zeros(len(y), dtype=np.int64)),
            "uniform_random_expected_success": float(y.mean()),
            "hindsight_observed_success": float(y.max(axis=1).mean())}


def select_gate(scores, outcomes, thresholds, penalty=1.0):
    values = _scores(scores)
    y = validate_outcomes(outcomes, values.shape[1:])
    thresholds = [validate_threshold(t) for t in thresholds]
    if "never" not in thresholds or len(thresholds) != len(set(thresholds)):
        raise ValueError("Unique gate grid must include the always-nominal 'never' option")
    candidates = []
    for threshold in thresholds:
        result = decision_metrics(y, choose_actions(values, threshold, penalty))
        candidates.append({"threshold": threshold, "penalty": float(penalty), **result})
    chosen = max(candidates, key=lambda row: (row["successes"], -row["interventions"],
        float("inf") if row["threshold"] == "never" else row["threshold"]))
    return {"threshold": chosen["threshold"], "penalty": float(penalty),
            "chosen_validation": chosen, "grid_validation": candidates,
            "tie_rule": "Higher validation successes, then fewer interventions, then larger threshold; never ranks above numeric thresholds",
            "spread_interpretation": "Heuristic ensemble disagreement penalty, not calibrated confidence",
            **validation_diagnostics(values, y)}


def predict_ensemble(models, x):
    values = validate_features(x)
    if not models:
        raise ValueError("Cannot predict with an empty ensemble")
    tensor = torch.from_numpy(values)
    results = []
    with torch.inference_mode():
        for model in models:
            model.eval()
            logits = model(tensor).detach().cpu().numpy()
            if logits.shape != values.shape[:2] or not np.isfinite(logits).all():
                raise ValueError("Invalid model predictions")
            results.append(logits)
    return np.stack(results)


def load_ensemble(folder, method):
    folder = Path(folder)
    if method not in METHODS:
        raise ValueError(f"Unknown critic method: {method}")
    summary = json.loads((folder / "fit_summary.json").read_text())
    if summary.get("status") != "complete":
        raise ValueError("Incomplete training result")
    checkpoints = summary["methods"][method]["checkpoints"]
    if [row["seed"] for row in checkpoints] != summary["model"]["seeds"]:
        raise ValueError("Ensemble membership differs from frozen configuration")
    models = []
    for row in checkpoints:
        if Path(row["path"]).name != row["path"]:
            raise ValueError("Checkpoint must be within the model folder")
        path = folder / row["path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["method"] != method or payload["seed"] != row["seed"]
                or payload["input_hashes"] != summary["input_hashes"]):
            raise ValueError("Checkpoint identity mismatch")
        state = payload["state_dict"]
        model = ActionCritic(payload["hidden"], state["feature_mean"], state["feature_scale"])
        model.load_state_dict(state, strict=True)
        model.eval()
        models.append(model)
    return models
