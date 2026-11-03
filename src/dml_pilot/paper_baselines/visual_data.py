"""Auditable frame/command alignment. No inference access to outcome labels."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AlignedTrajectory:
    source_id: int
    rgb: np.ndarray                 # [T+1,H,W,3], RGB before/after each command
    commands: np.ndarray            # [T,A], ACTUALLY executed, in simulator units
    steps: np.ndarray               # [T+1], control-step timestamps
    success: bool
    command_semantics: str
    continuation_sha256: str

    def validate(self):
        n = len(self.commands)
        if self.rgb.ndim != 4 or self.rgb.shape[-1] != 3 or self.rgb.dtype != np.uint8 or len(self.rgb) != n + 1:
            raise ValueError("Need T+1 RGB uint8 frames for T commands")
        if self.commands.ndim != 2 or not np.isfinite(self.commands).all() or n < 1:
            raise ValueError("Empty or invalid executable command array")
        if self.steps.shape != (n + 1,) or not np.issubdtype(self.steps.dtype, np.integer) or not np.all(np.diff(self.steps) == 1):
            raise ValueError("Per-command alignment requires consecutive control steps")
        if not isinstance(self.success, (bool, np.bool_)) or not self.command_semantics:
            raise ValueError("Verified outcome and explicit command semantics required")
        if len(self.continuation_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.continuation_sha256):
            raise ValueError("Frozen continuation identity required")
        return self

    def causal_query(self, index: int, proposed: np.ndarray, *, context: int = 8):
        """Images through index; known executed history plus proposed current action.

        This deliberately never returns rgb[index+1], final outcome, or commands
        after index. A multi-command candidate must be processed explicitly by
        an action-chunk adapter; it is not silently reduced to its first command.
        """
        self.validate()
        if context < 1 or not 0 <= index < len(self.commands):
            raise ValueError("Invalid causal query")
        proposed = np.asarray(proposed)
        if proposed.shape != self.commands.shape[1:] or not np.isfinite(proposed).all():
            raise ValueError("Expected one known candidate control command")
        start = max(0, index - context + 1)
        return {"rgb": self.rgb[start:index + 1].copy(),
                "commands": np.concatenate([self.commands[start:index], proposed[None]]).copy(),
                "steps": self.steps[start:index + 1].copy()}

    def training_window(self, start: int, *, context: int = 8):
        self.validate()
        stop = min(start + context, len(self.commands))
        if start < 0 or stop - start < 2:
            raise ValueError("Need at least two fully executed transitions")
        return {"rgb": self.rgb[start:stop + 1].copy(),
                "commands": self.commands[start:stop].copy()}


def assert_disjoint_sources(**splits):
    seen = set()
    for name, values in splits.items():
        ids = list(map(int, values))
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Repeated source identity in/between splits: {name}")
        seen.update(ids)
