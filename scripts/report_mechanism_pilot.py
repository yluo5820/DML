"""Independently audit the bounded mechanism pilot; never execute a simulator.

The collector's assertions and summaries are evidence, not the audit algorithm.
This module does not import the collector or its correction/verification helpers.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from datetime import datetime, timezone

import numpy as np


ORDER = ["nominal", "minus_full", "minus_half", "plus_half", "plus_full"]
AMPLITUDES = [0.0, -1.0, -0.5, 0.5, 1.0]
LIMITATIONS = [
    "Four allocated development source episodes at most; repeated future streams are nested within sources.",
    "All outcome comparisons are descriptive. No population gain, statistical significance, or population 95% interval is claimed.",
    "The empirical discovery winner is a privileged diagnostic, not a deployable selector. Frozen temporal scores do not select it.",
    "Choice-before-evaluation evidence is the hashed collector control flow and the saved choice receipt; no independent append-only event log exists. Filesystem modification times are not used as proof.",
    "Success and termination labels are checked against saved receipts and lengths; no simulator is rerun to independently adjudicate task success.",
    "Future policy seeds are recomputed from query receipts. Environment Python/NumPy seed schedules are recomputed from frozen code/protocol; individual environment draws were not logged.",
    "Full future policy predictions and per-step controller goals were not saved. Their prediction-digest and maximum-goal-error receipts cannot be reconstructed from trajectory arrays alone.",
    "Source-prefix control steps are accounted separately. Restarted prefixes and unfinished attempts may have unrecorded time or steps.",
]


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def same_bits(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def independent_seed(config, namespace, source, stream, step):
    phase = "discovery" if stream < 100 else "evaluation" if stream < 200 else "preflight"
    payload = json.dumps([config["rng_root"], namespace, phase, int(source), int(stream), int(step)])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "little")


def expected_bank(full, config):
    require(full.shape == (10, 10) and full.dtype == np.float32, "Nominal prediction must be float32 [10,10]")
    require(np.isfinite(full).all(), "Nonfinite nominal prediction")
    axis = config["probe_axis"]
    require(type(axis) is int and axis in (0, 1, 2), "Invalid probe axis")
    limits = np.asarray(config["correction_limits_m"], dtype=np.float64)
    require(limits.shape == (3,) and np.isfinite(limits).all() and (limits > 0).all(), "Invalid correction limits")
    rows, zs = [], []
    # Independent direct formula, with one rounding after adding to absolute xyz.
    envelope = np.array([np.sin(np.pi * j / 9.0) ** 2 for j in range(1, 9)])
    for amplitude in AMPLITUDES:
        z = np.zeros(3, np.float32)
        z[axis] = amplitude
        candidate = full.copy()
        if amplitude:
            candidate[1:9, :3] = (full[1:9, :3].astype(np.float64)
                                  + envelope[:, None] * limits * z).astype(np.float32)
        rows.append(candidate)
        zs.append(z)
    return np.asarray(rows), np.asarray(zs)


def nominal_actions(full):
    """Reconstruct the documented row-vector 6D rotation independently."""
    from scipy.spatial.transform import Rotation
    raw = full[1:9].astype(np.float64)
    first, second = raw[:, 3:6].copy(), raw[:, 6:9].copy()
    n = np.linalg.norm(first, axis=1, keepdims=True)
    require((n > 1e-10).all(), "Degenerate first rotation vector")
    first /= n
    second -= (first * second).sum(axis=1, keepdims=True) * first
    n = np.linalg.norm(second, axis=1, keepdims=True)
    require((n > 1e-10).all(), "Degenerate second rotation vector")
    second /= n
    matrix = np.stack([first, second, np.cross(first, second)], axis=1)
    return np.concatenate([raw[:, :3], Rotation.from_matrix(matrix).as_rotvec(), raw[:, 9:10]], axis=1)


def independent_choice(counts):
    require(len(counts) == 5, "Expected all five discovery counts")
    # Python max retains the first index on ties: nominal is index zero.
    return max(range(5), key=lambda index: counts[index])


def paired_summary(nominal, chosen):
    require(len(nominal) == len(chosen), "Unpaired evaluation")
    n, c = np.asarray(nominal, dtype=bool), np.asarray(chosen, dtype=bool)
    return {"pairs": len(n), "nominal_successes": int(n.sum()), "chosen_successes": int(c.sum()),
            "rescues": int((~n & c).sum()), "lost_successes": int((n & ~c).sum()),
            "both_success": int((n & c).sum()), "both_failure": int((~n & ~c).sum()),
            "nominal_rate": float(n.mean()) if len(n) else None,
            "chosen_rate": float(c.mean()) if len(c) else None,
            "paired_difference": float(c.mean() - n.mean()) if len(n) else None}


class Auditor:
    def __init__(self, run, launch, recompute_scores=True):
        self.run, self.launch_path = Path(run).resolve(), Path(launch).resolve()
        self.recompute_scores = recompute_scores
        self.hashes, self.checks, self.missing, self.warnings = {}, [], [], []
        self.models = None
        self.config = None
        self.input_manifest = None
        self.source_root = self.run / "collector-source"

    def hashed(self, path):
        path = Path(path)
        require(path.is_file(), f"Missing required file: {path}")
        value = sha(path)
        self.hashes[str(path.resolve())] = value
        return value

    def read(self, path):
        self.hashed(path)
        return json.loads(Path(path).read_text())

    def arrays(self, path):
        self.hashed(path)
        with np.load(path, allow_pickle=False) as archive:
            result = {key: archive[key].copy() for key in archive.files}
        require(all(a.dtype.kind in "biuf" and np.isfinite(a).all() for a in result.values()),
                f"Nonfinite or nonnumeric NPZ data: {path}")
        return result

    def checked(self, name, **details):
        self.checks.append({"check": name, "passed": True, **details})

    def resolve_input(self, name):
        path = Path(name)
        return path.resolve() if path.is_absolute() else (self.source_root / path).resolve()

    def audit_archive(self, archive, root, expected_hash):
        require(self.hashed(archive) == expected_hash, f"Source archive hash mismatch: {archive}")
        members = {}
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                relative = Path(member.name)
                require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe source archive member")
                target = root / relative
                if member.isfile():
                    with bundle.extractfile(member) as handle:
                        digest = digest_bytes(handle.read())
                    require(self.hashed(target) == digest, f"Extracted source differs: {target}")
                    members[member.name] = digest
                elif member.issym():
                    require(target.is_symlink() and target.readlink().as_posix() == member.linkname,
                            f"Source symlink differs: {target}")
                else:
                    require(member.isdir(), f"Unsupported archive member: {member.name}")
        return members

    def audit_inputs(self):
        launch = self.read(self.launch_path)
        self.config = self.read(self.run / "protocol.json")
        config = self.config
        require(config["schema"] == "dml-mechanism-pilot-v1", "Unexpected protocol schema")
        require(config["source_step"] == 40 and config["deadline"] == 400, "Pilot time contract changed")
        require(config["candidate_order"] == ORDER, "Candidate order changed")
        require(config["preflight_seeds"] == [27000, 27001], "Preflight allocation changed")
        require(config["pilot_seeds"] == [27010, 27011, 27012, 27013], "Pilot allocation changed")
        require(config["discovery_streams"] == list(range(8)), "Discovery streams changed")
        require(config["evaluation_streams"] == list(range(100, 108)), "Evaluation streams changed")
        require(config["preflight_future_streams"] == [200, 201], "Preflight streams changed")
        require(config["max_terminal_executions"] == {"preflight": 8, "pilot": 224}, "Execution cap changed")
        self.source_root = Path(launch["source_path"])
        require(Path(launch["run_path"]).resolve() == self.run, "Launch identifies another run")
        manifest = self.read(self.run / "inputs.json")
        self.input_manifest = manifest
        require(manifest["git_revision"] == launch["source_revision"], "Source revision mismatch")
        require(self.hashed(self.run / "protocol.json") == manifest["protocol_sha256"], "Protocol hash mismatch")
        require(json.loads((self.source_root / "configs/mechanism_pilot_2026-10-29.json").read_text()) == config,
                "Archived protocol differs from executed protocol")
        for path, digest in manifest["files"].items():
            require(self.hashed(path) == digest, f"Frozen input changed: {path}")
        required = [config["collection"]["checkpoint"], config["collection"]["env_metadata"], *config["score_models"]]
        require(all(str(self.resolve_input(p)) in manifest["files"] for p in required), "Unfrozen required input")
        members = self.audit_archive(self.run / "source.tar", self.source_root, launch["source_archive_sha256"])
        self.original_source_members = members
        self.checked("original_input_and_source_bundle_hashes", source_revision=manifest["git_revision"],
                     input_files=len(manifest["files"]), source_members=members)
        # Recovery manifests are explicitly checked below once a recovery is present.
        recovery = self.run / "recovery_inputs.json"
        if recovery.exists():
            self.audit_recovery(launch, recovery)
        self.audit_model_provenance()
        self.audit_selection_control_flow()

    def audit_model_provenance(self):
        path = self.launch_path.with_name("model-provenance.json")
        require(path.is_file(), "Missing diagnostic model provenance receipt")
        record = self.read(path)
        original = Path(record["original_freeze_receipt"])
        require(self.hashed(original) == record["original_freeze_receipt_sha256"], "Original model freeze receipt changed")
        frozen = self.read(original)
        require(frozen["complete"] is True and frozen["test_seen"] is False and record["test_seen_at_freeze"] is False,
                "Diagnostic models were not frozen before test use")
        require(record["frozen_unix"] == frozen["frozen_unix"] < self.input_manifest["created_unix"], "Model freeze is not prior to pilot input freeze")
        for path in self.config["score_models"]:
            resolved = self.resolve_input(path)
            digest = self.hashed(resolved)
            entries = {str(Path(key).resolve()): value for key, value in frozen["files_sha256"].items()}
            require(entries.get(str(resolved)) == digest == record["models"][resolved.name], "Model differs from original frozen ensemble")
        self.checked("original_model_freeze_provenance", original_receipt_sha256=record["original_freeze_receipt_sha256"],
                     frozen_unix=frozen["frozen_unix"], test_seen_at_freeze=False)

    def audit_recovery(self, launch, manifest_path):
        """Fail closed if a recovery format has not been explicitly understood."""
        record = self.read(manifest_path)
        files = record.get("files", record.get("files_sha256"))
        require(isinstance(files, dict) and bool(files), "Recovery has no frozen-file manifest")
        for path, digest in files.items():
            require(self.hashed(path) == digest, f"Recovery input changed: {path}")
        require(record.get("protocol_sha256", self.input_manifest["protocol_sha256"])
                == self.input_manifest["protocol_sha256"], "Recovery changed protocol")
        # The launch owner supplies archive/root pointers; refusing an unknown schema
        # prevents a changed collector from silently inheriting the original audit.
        recovery_launch = self.read(self.launch_path.with_name("recovery-001.json"))
        require(record["revision"] == recovery_launch["recovery_revision"], "Recovery revision mismatch")
        require(Path(recovery_launch["manifest"]).resolve() == manifest_path.resolve(), "Recovery manifest pointer mismatch")
        require(recovery_launch["original_launch"] == self.launch_path.name, "Recovery original launch mismatch")
        root = Path(recovery_launch["recovery_source"])
        archive = Path(recovery_launch["source_archive"])
        require(Path(record["archive"]).resolve() == archive.resolve() and record["archive_sha256"] == recovery_launch["source_archive_sha256"], "Recovery archive pointers mismatch")
        members = self.audit_archive(archive, root, recovery_launch["source_archive_sha256"])
        changed = []
        for relative in members:
            original = self.source_root / relative
            if not original.is_file() or sha(original) != members[relative]:
                changed.append(relative)
        allowed = {"scripts/run_mechanism_pilot.py", "tests/test_mechanism_runtime.py",
                   "reports/mechanism-pilot-2026-10-29/launch.json", "RESEARCH_PROGRESS.md"}
        require(set(changed) <= allowed, f"Unexpected recovery edits: {changed}")
        require(set(self.original_source_members) <= set(members), "Recovery removed archived source files")
        old = (self.source_root / "scripts/run_mechanism_pilot.py").read_text()
        new = (root / "scripts/run_mechanism_pilot.py").read_text()
        buffer_patch = "    elif hasattr(a,'__dict__'):\n        assert type(a) is type(b), path\n        assert_same_tree(vars(a),vars(b),path)\n"
        manifest_patch = "    recovery = output/'recovery_inputs.json'\n    if recovery.exists():\n        for path,digest in read(recovery)['files'].items():\n            assert sha(path) == digest, f'Recovery input changed: {path}'\n"
        require(new.count(buffer_patch) == new.count(manifest_patch) == 1
                and new.replace(buffer_patch, "").replace(manifest_patch, "") == old,
                "Recovery differs from the two declared additive fixes")
        before = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(old).body if isinstance(n, ast.FunctionDef)}
        after = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(new).body if isinstance(n, ast.FunctionDef)}
        changed_functions = [name for name in set(before) | set(after) if before.get(name) != after.get(name)]
        require(set(changed_functions) <= {"assert_same_tree", "verify_inputs"},
                f"Recovery changed execution/selection logic: {changed_functions}")
        self.checked("recovery_hashes_and_scoped_source_diff", changed_files=changed,
                     changed_functions=sorted(changed_functions), source_members=members,
                     diff="".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True))))
        self.execution_source_root = root

    def audit_selection_control_flow(self):
        root = getattr(self, "execution_source_root", self.source_root)
        path = root / "scripts/run_mechanism_pilot.py"
        source = path.read_text()
        tree = ast.parse(source)
        worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "worker")
        nodes = list(ast.walk(worker))
        choices = [n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "atomic_json" and n.args and "choice.json" in ast.unparse(n.args[0])]
        eval_loops = [n for n in nodes if isinstance(n, ast.For) and ast.unparse(n.iter) == "config['evaluation_streams']"]
        selections = [n for n in nodes if isinstance(n, ast.Assign) and ast.unparse(n.value) == "int(np.argmax(rates))"]
        require(len(choices) == len(eval_loops) == len(selections) == 1, "Unrecognized selection control flow")
        require(selections[0].lineno < choices[0].lineno < eval_loops[0].lineno,
                "Choice is not written before evaluation in frozen code")
        guards = [n for n in nodes if isinstance(n, ast.Assert) and "Frozen choice changed" in ast.unparse(n)]
        require(len(guards) == 1 and guards[0].lineno < eval_loops[0].lineno, "Existing choice is not verified before evaluation")
        self.checked("selection_control_flow", runner_sha256=self.hashed(path),
                     empirical_argmax_line=selections[0].lineno, choice_write_line=choices[0].lineno,
                     evaluation_loop_line=eval_loops[0].lineno, independent_chronology_log=False)

    def seed_schedule(self, source, phase):
        config = self.config
        streams = config["preflight_future_streams"] if phase == "preflight" else config["discovery_streams"] + config["evaluation_streams"]
        schedules = []
        for namespace in ("policy-torch", "environment-python", "environment-numpy"):
            steps = list(range(48, 400, 8)) if namespace == "policy-torch" else list(range(40, 400))
            matrix = np.asarray([[independent_seed(config, namespace, source, stream, step)
                                  for step in steps] for stream in streams], dtype=np.uint32)
            require(len({row.tobytes() for row in matrix}) == len(streams), "Identical future seed schedules")
            require(all(len(set(column.tolist())) == len(streams) for column in matrix.T),
                    "Future seed collision at a shared time")
            schedules.append({"namespace": namespace, "streams": streams, "absolute_steps": steps,
                              "seed_matrix": matrix.tolist(), "matrix_sha256": digest_bytes(matrix.tobytes())})
        return schedules

    def audit_source(self, folder, source, phase):
        receipt = self.read(folder / "source.json")
        require(receipt["seed"] == source and type(receipt["eligible"]) is bool, "Source identity/eligibility mismatch")
        if not receipt["eligible"]:
            require(receipt["reason"] == "early_terminal" and 0 <= receipt["steps"] <= 40,
                    "Ineligibility is not an explicit early-terminal receipt")
            return receipt, None, None, None
        require(receipt["source_step"] == receipt["source_prefix_steps"] == 40, "Source is not at step 40")
        require(set(receipt["files"]) == {"snapshot.pkl", "source_inputs.npz", "controller_set_goal.py.txt"}, "Source artifact set changed")
        for name, digest in receipt["files"].items():
            require(Path(name).name == name and self.hashed(folder / name) == digest, f"Source file changed: {name}")
        controller = receipt["controller"]
        require(controller["use_delta"] is False and controller["position_limits"] is None,
                "Absolute position controller contract changed")
        require(receipt["owned_rng_probe"]["found"] == [], "Unhandled owned RNG reported")
        provenance = receipt["provenance"]
        require(provenance["checkpoint_sha256"] == self.hashed(self.resolve_input(self.config["collection"]["checkpoint"])), "Source checkpoint mismatch")
        require(provenance["difficulty"] == self.config["collection"]["difficulty"], "Source difficulty mismatch")
        require(provenance["device"] == "cpu" and provenance["executed_slice"] == [1, 9], "Source execution contract mismatch")
        require(provenance["env_metadata"] == self.read(self.resolve_input(self.config["collection"]["env_metadata"])), "Environment metadata mismatch")
        arrays = self.arrays(folder / "source_inputs.npz")
        require(set(arrays) == {"x", "full", "nominal", "query_history"}, "Source NPZ fields changed")
        x, full, nominal, history = [arrays[k] for k in ("x", "full", "nominal", "query_history")]
        require(x.shape == (6, 127) and x.dtype == np.float32 and history.shape == (2, 23), "Source feature shape changed")
        require(np.array_equal(x[:, -1], (np.arange(0, 41, 8) / 400).astype(np.float32)), "Feature time axis changed")
        require(np.array_equal(x[-1, :46], history.ravel().astype(np.float32)), "Last causal history mismatch")
        require(np.array_equal(x[-1, 46:126], full[1:9].ravel()), "Last causal chunk mismatch")
        bank, zs = expected_bank(full, self.config)
        require(nominal.shape == (8, 7) and np.array_equal(nominal, nominal_actions(full)), "Nominal action conversion mismatch")
        self.checked("source_inputs", phase=phase, seed=source, source_step=40,
                     causal_feature_shape=list(x.shape), snapshot_hash_only=True)
        return receipt, arrays, bank, zs

    def audit_scores(self, score, features, bank):
        require(score["used_for_discovery_selection"] is False, "Score used as selector")
        model_hashes = {p: self.hashed(self.resolve_input(p)) for p in self.config["score_models"]}
        require(score["model_hashes"] == model_hashes, "Score model hashes differ")
        x = np.broadcast_to(features, (5, *features.shape)).copy()
        x[:, -1, 46:126] = bank[:, 1:9].reshape(5, 80)
        require(digest_bytes(x.tobytes()) == score["causal_inputs_sha256"], "Score causal input hash mismatch")
        logits = np.asarray(score["member_failure_logits"], dtype=np.float32)
        values = np.asarray(score["negative_mean_failure_logit"], dtype=np.float32)
        require(logits.shape == (3, 5) and values.shape == (5,) and np.isfinite(logits).all(), "Invalid score arrays")
        require(np.array_equal(-logits.mean(axis=0), values), "Score ensemble reduction differs")
        if self.recompute_scores:
            import torch
            torch.set_num_threads(1)
            if self.models is None:
                # Read the frozen model architecture only; no fitting code runs.
                path = self.source_root / "scripts/presentation_detector.py"
                architecture = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "Detector")
                namespace = {"torch": torch, "nn": torch.nn}
                exec(compile(ast.Module(body=[architecture], type_ignores=[]), str(path), "exec"), namespace)
                self.models = []
                for name in self.config["score_models"]:
                    saved = torch.load(self.resolve_input(name), map_location="cpu", weights_only=False)
                    require(saved["method"] == "action_gru", "Unexpected score architecture")
                    model = namespace["Detector"](saved["method"], saved["hidden"], *saved["norm"])
                    model.load_state_dict(saved["state"])
                    self.models.append(model.eval())
            with torch.inference_mode():
                actual = np.asarray([model(torch.from_numpy(x))[0][:, -1].numpy() for model in self.models])
            require(np.array_equal(actual, logits), "Independent frozen temporal score recomputation differs")
        return {"values": values.tolist(), "member_failure_logits": logits.tolist(),
                "descending_order": [ORDER[i] for i in np.argsort(-values, kind="stable")],
                "inference_recomputed": self.recompute_scores, "used_for_selection": False}

    def audit_outcome(self, folder, name, stream, source, action):
        metadata = self.read(folder / f"{name}.json")
        require(metadata["stream"] == stream and metadata["trace_file"] == f"{name}.npz", "Outcome identity mismatch")
        require(self.hashed(folder / metadata["trace_file"]) == metadata["trace_sha256"], "Outcome NPZ hash mismatch")
        arrays = self.arrays(folder / metadata["trace_file"])
        require(set(arrays) == {"observations", "actions", "trace"}, "Outcome fields changed")
        count = metadata["elapsed_steps"]
        require(type(count) is int and 1 <= count <= 360 and type(metadata["success"]) is bool, "Invalid outcome length/label")
        require(arrays["actions"].shape == (count, 7) and arrays["observations"].shape == (count, 23), "Outcome shape mismatch")
        require(arrays["trace"].ndim == 2 and arrays["trace"].shape[0] == count and arrays["trace"].shape[1] > 0, "State trace shape mismatch")
        require(np.array_equal(arrays["actions"][:8], action[:min(count, 8)]), "Executed first chunk differs from corrected xyz / nominal orientation / gripper")
        reason = metadata["termination_reason"]
        require(reason in {"success", "deadline", "environment_done"}, "Unknown termination reason")
        require(metadata["success"] == (reason == "success"), "Success and termination disagree")
        require(reason != "deadline" or count == 360, "Deadline outcome has incorrect length")
        require(metadata["success"] or count != 360 or reason == "deadline", "Full-length failure must report deadline")
        require(np.isfinite(metadata["seconds"]) and metadata["seconds"] >= 0, "Invalid measured rollout seconds")
        require(np.isfinite(metadata["maximum_controller_position_error"]) and 0 <= metadata["maximum_controller_position_error"] <= 1e-12, "Controller changed absolute xyz")
        queries = metadata["queries"]
        expected_steps = [] if stream is None else list(range(48, 40 + count, 8))
        require([q["step"] for q in queries] == expected_steps, "Future query schedule incomplete or changed")
        for query in queries:
            require(query["seed"] == independent_seed(self.config, "policy-torch", source, stream, query["step"]), "Future policy seed mismatch")
            h = query["prediction_sha256"]
            require(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h), "Invalid future prediction digest")
        return metadata, arrays

    def audit_attempts(self, folder, expected, records):
        attempts, unfinished = [], []
        for path in sorted(folder.glob("attempt-*.json")):
            row = self.read(path)
            require(row["name"] in expected and row["stream"] == expected[row["name"]][0], "Unknown execution attempt")
            require(row["state"] in {"started", "complete"}, "Unknown attempt state")
            if row["state"] == "complete":
                require(row["name"] in records, "Completed attempt has no trajectory")
                require(type(row["elapsed_steps"]) is int and 1 <= row["elapsed_steps"] <= 360,
                        "Invalid attempt length")
                require(np.isfinite(row["seconds"]) and row["seconds"] >= 0, "Invalid attempt seconds")
            else:
                unfinished.append(str(path.resolve().relative_to(self.run)))
            attempts.append(row)
        for name, metadata in records.items():
            matching = [r for r in attempts if r["name"] == name and r["state"] == "complete"]
            require(matching, f"Missing completed attempt receipt: {name}")
            require(any(r["elapsed_steps"] == metadata["elapsed_steps"] and r["seconds"] == metadata["seconds"] for r in matching), "Attempt / trajectory cost mismatch")
        done = [r for r in attempts if r["state"] == "complete"]
        return {"saved_terminal_trajectories": len(records), "completed_terminal_attempts": len(done),
                "all_attempt_receipts": len(attempts), "unfinished_attempts": unfinished,
                "completed_terminal_control_steps": sum(r["elapsed_steps"] for r in done),
                "completed_terminal_seconds": sum(r["seconds"] for r in done),
                "unfinished_attempt_cost_unknown": bool(unfinished)}

    def episode(self, phase, source):
        folder = self.run / phase / f"episode-{source}"
        result = {"seed": source, "phase": phase, "status": "missing", "eligible": None}
        if not (folder / "source.json").exists():
            self.missing.append(f"{phase}/episode-{source}/source.json")
            return result
        receipt, arrays, bank, zs = self.audit_source(folder, source, phase)
        result["eligible"] = receipt["eligible"]
        complete = self.read(folder / "complete.json") if (folder / "complete.json").exists() else None
        if complete:
            require(complete["seed"] == source and complete["phase"] == phase and complete["eligible"] == receipt["eligible"], "Completion source identity mismatch")
        else:
            self.missing.append(f"{phase}/episode-{source}/complete.json")
        if not receipt["eligible"]:
            require(not list(folder.glob("*.npz")) and not list(folder.glob("attempt-*.json")), "Ineligible source has executions")
            result.update(status="ineligible" if complete else "incomplete", reason=receipt["reason"],
                          source_prefix_control_steps=receipt["steps"])
            return result
        result["source_prefix_control_steps"] = 40
        expected, score, choice = {}, None, None
        if phase == "preflight":
            expected = {"natural": (None, 0), "replay": (None, 0), **{f"future-{s}": (s, 0) for s in [200, 201]}}
            if complete:
                score = complete["score_audit"]
        else:
            if (folder / "candidate_manifest.json").exists():
                manifest = self.read(folder / "candidate_manifest.json")
                require(manifest["ids"] == ORDER and manifest["sha256"] == self.hashed(folder / "candidate_inputs.npz"), "Candidate manifest mismatch")
                candidates = self.arrays(folder / "candidate_inputs.npz")
                require(set(candidates) == {"full", "z"}, "Candidate NPZ fields changed")
                require(same_bits(candidates["full"], bank) and same_bits(candidates["z"], zs), "Candidates differ from independent sine correction")
                require(all(same_bits(candidate[:, 3:], arrays["full"][:, 3:]) and same_bits(candidate[[0, 9]], arrays["full"][[0, 9]]) for candidate in candidates["full"]), "Rotation, gripper or unexecuted rows changed")
                score = manifest["scores"]
            else:
                self.missing.append(f"{phase}/episode-{source}/candidate_manifest.json")
            expected = {f"discovery-{s}-{c}": (s, i) for s in range(8) for i, c in enumerate(ORDER)}
            if (folder / "choice.json").exists():
                choice = self.read(folder / "choice.json")
                require(choice["selected_index"] in range(5) and choice["selected_id"] == ORDER[choice["selected_index"]], "Invalid saved choice")
                for s in range(100, 108):
                    for i in sorted({0, choice["selected_index"]}):
                        expected[f"evaluation-{s}-{ORDER[i]}"] = (s, i)
            else:
                self.missing.append(f"{phase}/episode-{source}/choice.json")
        metadata_names = {p.stem for p in folder.glob("*.json") if not p.name.startswith("attempt-")}
        known = {"source", "complete", "status", "candidate_manifest", "choice"} | set(expected)
        require(not (metadata_names - known), f"Unknown extra run/receipt: {sorted(metadata_names - known)}")
        actual_npz = {p.stem for p in folder.glob("*.npz")} - {"source_inputs", "candidate_inputs"}
        require(actual_npz <= set(expected), f"Unknown extra trajectory: {sorted(actual_npz - set(expected))}")
        records, data = {}, {}
        for name, (stream, index) in expected.items():
            if not (folder / f"{name}.json").exists():
                self.missing.append(f"{phase}/episode-{source}/{name}.json")
                continue
            action = arrays["nominal"].copy()
            action[:, :3] = bank[index, 1:9, :3]
            records[name], data[name] = self.audit_outcome(folder, name, stream, source, action)
        result["cost"] = self.audit_attempts(folder, expected, records)
        result["expected_trajectory_matrix"] = [{"name": name, "stream": s, "candidate_id": ORDER[i], "present": name in records} for name, (s, i) in expected.items()]
        result["seed_schedule"] = self.seed_schedule(source, phase)
        result["status"] = "complete" if complete else "incomplete"
        if complete:
            require(set(records) == set(expected), "Complete source lacks expected trajectory matrix")
        if score is not None:
            result["score_diagnostic"] = self.audit_scores(score, arrays["x"], bank)
        if phase == "preflight":
            if {"natural", "replay"} <= records.keys():
                require(all(same_bits(data["natural"][k], data["replay"][k]) for k in ["actions", "observations", "trace"]), "Natural/replay arrays are not bitwise identical")
                require(all(records["natural"][k] == records["replay"][k] for k in ["success", "elapsed_steps", "termination_reason"]), "Natural/replay outcome differs")
                result["exact_replay"] = True
            if complete:
                require(complete["replay"]["passed"] is True and complete["same_seed_policy_draw_equal"] is True and complete["different_seed_policy_draw_differs"] is True, "Preflight collector checks failed")
            result["outcomes"] = {name: {k: row[k] for k in ["success", "elapsed_steps", "stream"]} for name, row in records.items()}
        else:
            counts = [sum(records[f"discovery-{s}-{c}"]["success"] for s in range(8) if f"discovery-{s}-{c}" in records) for c in ORDER]
            observed = [sum(f"discovery-{s}-{c}" in records for s in range(8)) for c in ORDER]
            result["discovery_successes"] = dict(zip(ORDER, counts))
            result["discovery_completed"] = dict(zip(ORDER, observed))
            result["discovery_outcomes"] = {c: [records.get(f"discovery-{s}-{c}", {}).get("success") for s in range(8)] for c in ORDER}
            if choice:
                require(observed == [8] * 5, "Choice saved before complete discovery matrix")
                index = independent_choice(counts)
                expected_choice = {"selected_index": index, "selected_id": ORDER[index], "discovery_rates": [n / 8 for n in counts],
                                   "nominal_first_ties": True, "locked_before_evaluation": True, "evaluation_streams": list(range(100, 108))}
                require(choice == expected_choice, "Saved choice differs from independent empirical argmax")
                result["selected_id"] = ORDER[index]
                pairs = [{"stream": s, "nominal": records[f"evaluation-{s}-nominal"]["success"],
                          "chosen": records[f"evaluation-{s}-{ORDER[index]}"]["success"]} for s in range(100, 108)
                         if f"evaluation-{s}-nominal" in records and f"evaluation-{s}-{ORDER[index]}" in records]
                result["paired_outcomes"] = pairs
                result["evaluation"] = paired_summary([p["nominal"] for p in pairs], [p["chosen"] for p in pairs])
                if complete:
                    require(complete["choice"] == choice and complete["score_diagnostic"] == score, "Completion summary differs from locked receipts")
                    discovery = [{"candidate_id": c, "stream": s, "success": records[f"discovery-{s}-{c}"]["success"]} for s in range(8) for c in ORDER]
                    evaluation = [{"candidate_id": ORDER[i], "stream": s, "success": records[f"evaluation-{s}-{ORDER[i]}"]["success"]} for s in range(100, 108) for i in sorted({0, index})]
                    require(complete["discovery"] == discovery and complete["evaluation"] == evaluation, "Completion outcome summary differs from raw receipts")
        self.checked("episode_raw_artifacts", phase=phase, seed=source, status=result["status"], trajectories=len(records))
        return result

    def run_audit(self):
        self.audit_inputs()
        states = []
        for phase, ids in [("preflight", self.config["preflight_seeds"]), ("pilot", self.config["pilot_seeds"])]:
            folders = {p.name for p in (self.run / phase).glob("episode-*") if p.is_dir()}
            require(folders <= {f"episode-{s}" for s in ids}, f"Unallocated {phase} source folders")
            allowed_folders = {self.run / phase / f"episode-{s}" for s in ids}
            for pattern in ("*.npz", "complete.json", "attempt-*.json"):
                require(all(p.parent in allowed_folders for p in (self.run / phase).rglob(pattern)),
                        f"Unknown extra {phase} trajectory or completion outside allocated source folders")
            for seed in ids:
                states.append(self.episode(phase, seed))
        workflow = self.read(self.run / "workflow_status.json")
        if workflow.get("state") != "complete":
            self.missing.append("workflow_status:complete")
        preflight = self.run / "preflight_passed.json"
        if preflight.exists():
            passed = self.read(preflight)
            require(passed["passed"] is True and passed["sources"] == self.config["preflight_seeds"], "Preflight gate receipt differs")
            require(all(s["status"] == "complete" and s.get("exact_replay") for s in states if s["phase"] == "preflight"), "Preflight gate lacks completed replay checks")
        else:
            self.missing.append("preflight_passed.json")
        require(not any(s["phase"] == "pilot" and s["eligible"] is not None for s in states) or preflight.exists(), "Pilot started without preflight gate")
        costs = {}
        for phase, limit in self.config["max_terminal_executions"].items():
            rows = [s for s in states if s["phase"] == phase]
            fields = ["saved_terminal_trajectories", "completed_terminal_attempts", "all_attempt_receipts", "completed_terminal_control_steps", "completed_terminal_seconds"]
            value = {k: sum(s.get("cost", {}).get(k, 0) for s in rows) for k in fields}
            value["unfinished_attempts"] = [p for s in rows for p in s.get("cost", {}).get("unfinished_attempts", [])]
            value["allocated_terminal_execution_cap"] = limit
            require(value["all_attempt_receipts"] <= limit, f"{phase} execution attempt count exceeds cap")
            value["terminal_execution_cap_verified_from_attempt_receipts"] = True
            value["source_prefix_control_steps_recorded_minimum"] = sum(s.get("source_prefix_control_steps", 0) for s in rows)
            value["source_prefix_repetition_cost_not_fully_logged"] = True
            costs[phase] = value
        completed = [s for s in states if s["phase"] == "pilot" and s["status"] == "complete" and s["eligible"]]
        aggregate = None
        if completed:
            pairs = [p for s in completed for p in s["paired_outcomes"]]
            aggregate = paired_summary([p["nominal"] for p in pairs], [p["chosen"] for p in pairs])
            aggregate["independent_source_states"] = len(completed)
            aggregate["source_equal_weight_means"] = {k: float(np.mean([s["evaluation"][k] for s in completed])) for k in ["nominal_rate", "chosen_rate", "paired_difference"]}
            aggregate["descriptive_source_ranges"] = {k: [min(s["evaluation"][k] for s in completed), max(s["evaluation"][k] for s in completed)] for k in ["nominal_rate", "chosen_rate", "paired_difference", "rescues", "lost_successes"]}
        self.checked("allocated_source_ids_and_execution_caps", costs=costs)
        return {"schema": "dml-mechanism-report-v1", "status": "incomplete" if self.missing else "complete",
                "run": str(self.run), "protocol": self.config, "states": states, "aggregate": aggregate,
                "costs": costs, "limitations": LIMITATIONS, "workflow_status": workflow}


def markdown(result):
    lines = ["# First mechanism pilot — independent audit", "", f"Status: **{result['status'].upper()}**.", "",
             "This is a bounded execution-contract and geometric diagnostic on four allocated development states. Counts below are descriptive; future streams within a state are paired and nested.", "",
             "## Source coverage", "", "| Phase | Source | Status | Eligible |", "|---|---:|---|---|"]
    for state in result["states"]:
        lines.append(f"| {state['phase']} | {state['seed']} | {state['status']} | {state['eligible']} |")
    lines += ["", "## Discovery and fresh evaluation", "", "Candidate order: " + ", ".join(ORDER) + ". Each complete discovery count has denominator 8.", "",
              "| Source | Five discovery successes | Selected | Fresh nominal | Fresh chosen | Rescues | Lost successes |", "|---:|---|---|---:|---:|---:|---:|"]
    for s in result["states"]:
        if s["phase"] != "pilot" or not s.get("eligible"):
            continue
        counts = ", ".join(f"{s['discovery_successes'][c]}/{s['discovery_completed'][c]}" for c in ORDER)
        e = s.get("evaluation")
        have_pairs = bool(e and e["pairs"])
        values = [f"{e[k]}/{e['pairs']}" for k in ["nominal_successes", "chosen_successes"]] if have_pairs else ["pending", "pending"]
        lines.append(f"| {s['seed']} | {counts} | {s.get('selected_id', 'pending')} | {values[0]} | {values[1]} | {e['rescues'] if have_pairs else 'pending'} | {e['lost_successes'] if have_pairs else 'pending'} |")
    aggregate = result["aggregate"]
    if aggregate:
        means = aggregate["source_equal_weight_means"]
        interval = aggregate["descriptive_source_ranges"]["paired_difference"]
        lines += ["", f"Across {aggregate['independent_source_states']} completed eligible source states: {aggregate['rescues']} rescues and {aggregate['lost_successes']} lost successes. Equal-source mean nominal success fraction {means['nominal_rate']:.3f}; chosen {means['chosen_rate']:.3f}; paired difference {means['paired_difference']:+.3f}. Observed source differences range from {interval[0]:+.3f} to {interval[1]:+.3f}. This range is descriptive, not a confidence interval."]
    lines += ["", "## Every fresh paired outcome", "", "1 = success, 0 = failure. If nominal was selected, the same nominal execution supplies both columns.", "", "| Source | Stream | Nominal | Chosen |", "|---:|---:|---:|---:|"]
    for s in result["states"]:
        for pair in s.get("paired_outcomes", []):
            lines.append(f"| {s['seed']} | {pair['stream']} | {int(pair['nominal'])} | {int(pair['chosen'])} |")
    lines += ["", "## Frozen temporal score diagnostic", "", "Scores are negative mean failure logits. Higher is ordered first; ordering is descriptive and was not used for selection.", ""]
    for s in result["states"]:
        score = s.get("score_diagnostic")
        if score:
            ordering = ", ".join(f"{c} ({score['values'][ORDER.index(c)]:.6f})" for c in score["descending_order"])
            lines.append(f"- {s['phase']} {s['seed']}: {ordering}. Inference independently recomputed: {score['inference_recomputed']}.")
    lines += ["", "## Cost accounting", "", "| Phase | Saved trajectories | Completed attempts | All attempt receipts / cap | Terminal control steps | Terminal seconds | Recorded source-prefix steps (minimum) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for phase, c in result["costs"].items():
        lines.append(f"| {phase} | {c['saved_terminal_trajectories']} | {c['completed_terminal_attempts']} | {c['all_attempt_receipts']} / {c['allocated_terminal_execution_cap']} | {c['completed_terminal_control_steps']} | {c['completed_terminal_seconds']:.2f} | {c['source_prefix_control_steps_recorded_minimum']} |")
        if c["unfinished_attempts"]:
            lines += ["", "Unfinished attempts with unknown extra cost: " + ", ".join(c["unfinished_attempts"]) + ".", ""]
    lines += ["", "These seconds sum recorded rollout wall times across workers; they are not job elapsed time. Source preparation, scoring, startup, resets, restart prefixes and unfinished work are additional costs.", "", "## Evidence limits", ""]
    lines += [f"- {item}" for item in result["limitations"]]
    lines += ["", "Raw artifact hashes, seed matrices, matrix coverage, recovery diffs and individual audit checks are in `verification.json` and `results.json`.", ""]
    return "\n".join(lines)


def plot_results(result, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dml-mechanism-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [s for s in result["states"] if s["phase"] == "pilot" and s.get("paired_outcomes")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    if rows:
        x = np.arange(len(rows))
        axes[0].bar(x - .18, [s["evaluation"]["nominal_successes"] for s in rows], .34, color="#65758b", label="Nominal")
        axes[0].bar(x + .18, [s["evaluation"]["chosen_successes"] for s in rows], .34, color="#16827e", label="Chosen")
        axes[0].set_xticks(x, [str(s["seed"]) for s in rows])
        axes[0].set_ylim(0, 8.6)
        axes[0].set_ylabel("Fresh-stream successes (of 8 when complete)")
        axes[0].legend(frameon=False)
        matrix = np.full((len(rows), 8), np.nan)
        for i, s in enumerate(rows):
            for pair in s["paired_outcomes"]:
                matrix[i, pair["stream"] - 100] = int(pair["chosen"]) - int(pair["nominal"])
        from matplotlib.colors import ListedColormap, BoundaryNorm
        axes[1].imshow(matrix, cmap=ListedColormap(["#b94b50", "#e8e9ec", "#16827e"]), norm=BoundaryNorm([-1.5, -.5, .5, 1.5], 3), aspect="auto")
        axes[1].set_xticks(range(8), range(100, 108))
        axes[1].set_yticks(range(len(rows)), [str(s["seed"]) for s in rows])
        for i, s in enumerate(rows):
            for p in s["paired_outcomes"]:
                axes[1].text(p["stream"] - 100, i, f"{int(p['nominal'])}/{int(p['chosen'])}", ha="center", va="center", fontsize=9)
        axes[1].set_xlabel("Fresh stream; cell = nominal/chosen")
        axes[1].set_title("Teal: rescue · red: lost success · gray: tie", fontsize=10)
    else:
        for ax in axes:
            ax.text(.5, .5, "No completed fresh paired outcomes", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    axes[0].set_title("Source-level descriptive outcomes")
    fig.suptitle(f"Mechanism pilot — {result['status']} — no population inference", fontsize=12)
    path = output / "mechanism_pilot.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--launch", type=Path, help="Defaults to reports/<run-directory-name>/launch.json")
    parser.add_argument("--allow-incomplete", action="store_true", help="Write clearly labeled diagnostic output; never relax integrity checks")
    parser.add_argument("--skip-score-recompute", action="store_true", help="Still verify score hashes/causal inputs/reduction; skip optional Torch inference")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    launch = args.launch or project / "reports" / args.run.name / "launch.json"
    auditor = Auditor(args.run, launch, not args.skip_score_recompute)
    verification = {"schema": "dml-mechanism-verification-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "reporter_sha256": sha(__file__), "run": str(args.run.resolve()), "passed": False}
    try:
        result = auditor.run_audit()
        verification.update(status=result["status"], passed=not auditor.missing, checks=auditor.checks,
                            missing=auditor.missing, raw_artifact_sha256=auditor.hashes, warnings=auditor.warnings)
        write_json(output / "verification.json", verification)
        if auditor.missing and not args.allow_incomplete:
            print(f"Refusing results: run is incomplete ({len(auditor.missing)} missing items). See {output / 'verification.json'}.", file=sys.stderr)
            return 2
        result["verification_passed"] = verification["passed"]
        write_json(output / "results.json", result)
        (output / "RESULTS.md").write_text(markdown(result))
        try:
            figure = plot_results(result, output)
        except ImportError as error:
            verification["warnings"].append(f"Plot unavailable: {error}")
        else:
            require(figure.stat().st_size > 1000, "Empty figure")
        verification["report_artifact_sha256"] = {p.name: sha(p) for p in [output / "results.json", output / "RESULTS.md", output / "mechanism_pilot.png"] if p.exists()}
        write_json(output / "verification.json", verification)
        require(json.loads((output / "results.json").read_text()) == result, "Results round-trip failed")
        print(json.dumps({"status": result["status"], "verification_passed": verification["passed"], "output": str(output)}))
        return 0
    except (AuditError, KeyError, ValueError, OSError, StopIteration) as error:
        verification.update(status="failed", error=str(error), checks=auditor.checks,
                            missing=auditor.missing, raw_artifact_sha256=auditor.hashes)
        write_json(output / "verification.json", verification)
        print(f"Audit failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
