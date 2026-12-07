#!/usr/bin/env python3
"""Three standalone scientific figures for a presentation outline; no new trials.

Only extract existing committed results and verify arithmetic. No uncertainty is
re-estimated. Published intervals are retained in chart-data.json and notes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

OUTPUT = Path(__file__).resolve().parent
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLCONFIGDIR"] = str(OUTPUT / ".matplotlib-cache")
os.environ["XDG_CACHE_HOME"] = str(OUTPUT / ".cache")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE_ROOT = Path("/Users/yluo/.codex/worktrees/dml-main-integration-20261206/DML")
SOURCE_COMMIT = "fbfa1d60f33f60fc74cd366d70365b5919ea9622"
FILES = {
    "h3": "reports/h3-held-out-bend-replication-2026-12-07/results.json",
    "h3_mapping_source": "reports/h3-held-out-bend-replication-2026-12-07/verify_results.py",
    "actor": "reports/visual-fullbank-2026-11-27/verified/results.json",
    "actor_interpretation": "reports/visual-fullbank-2026-11-27/INTERPRETATION.md",
    "relative": "reports/relative-refinement-2026-12-06/results.json",
}
C = {"ink": "#26394c", "muted": "#637181", "grid": "#e1e8ee", "nominal": "#53677c", "absolute": "#4474b4", "centered": "#00857e", "privileged": "#ad6c27", "failure": "#aeb9c5", "light": "#f1f5f8"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def compact_interval(row):
    result = {k: v for k, v in row.items() if k != "source_values"}
    result["unit"] = "probability or difference in probability; multiply by 100 for percent or percentage points"
    return result


def extract(source_root):
    source_files, loaded, checks = {}, {}, []

    def check(name, actual, expected):
        equal = bool(np.allclose(actual, expected, atol=1e-12, rtol=0)) if isinstance(actual, (int, float, np.ndarray, list)) else actual == expected
        if not equal:
            raise ValueError(f"{name}: {actual!r} != {expected!r}")
        checks.append(name)

    for key, relative in FILES.items():
        data = (source_root / relative).read_bytes()
        committed = subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{relative}"], cwd=source_root)
        check(f"{key}: working file is byte-identical to source commit", data == committed, True)
        source_files[relative] = {"sha256": digest(data), "bytes": len(data), "commit": SOURCE_COMMIT}
        loaded[key] = json.loads(data) if relative.endswith(".json") else data.decode()

    h = loaded["h3"]
    check("H3 allocated sources", h["test_sources"], 128)
    check("H3 raw source records", len(h["sources"]), 128)
    check("H3 distinct source IDs", len({s["seed"] for s in h["sources"]}), 128)
    check("H3 zero early successes", h["early_successes"], 0)
    source_outcomes = np.asarray([s["outcomes"] for s in h["sources"]], dtype=int)
    check("H3 outcome tensor shape", list(source_outcomes.shape), [128, 9, 4])
    h3 = {"task": "Can", "source_states": 128, "paired_futures_per_candidate": 4, "source_future_positions_per_selector": 512,
          "source_ids": [s["seed"] for s in h["sources"]], "families": {},
          "paired_change_in_centered_minus_absolute": h["held_out_minus_seen_advantage"],
          "privileged_split_half_opportunity": h["split_half_simulator_opportunity"],
          "uncertainty_scope": "Existing source/episode bootstrap contrast intervals only. Marginal success intervals are absent from this input report and are not estimated here.",
          "notes": ["Same Can sources and paired futures across the two intervention families; not a comparison across tasks.", "Candidate opportunity also changed: privileged split-half gains over nominal are +8.333333333333334 pp for familiar pulse and +3.515625 pp for held-out bend.", "Privileged finite-label selection is unavailable at deployment and is not a true oracle.", "The transfer contrast does not isolate scorer generalization from changes in the candidate opportunity."]}
    h3_source_advantages = {}
    for family, label in (("seen", "Familiar pulse"), ("held_out", "Held-out bend")):
        published = h["families"][family]
        slots = np.array([0, 1, 2, 3, 4] if family == "seen" else [0, 5, 6, 7, 8])
        methods = {}
        for method in ("nominal", "absolute", "object_centered"):
            local_choices = np.zeros(128, dtype=int) if method == "nominal" else np.array([s["choices"][family][method] for s in h["sources"]])
            check(f"H3 {family}/{method}: family-local choice indices", bool(((local_choices >= 0) & (local_choices < 5)).all()), True)
            selected = slots[local_choices]
            y = source_outcomes[np.arange(128), selected]
            p = published["native_success"] if method == "nominal" else published["success"][method]
            check(f"H3 {family}/{method}: rate from source outcomes", float(y.mean()), p)
            methods[method] = {"success_probability": p, "success_percent": 100 * p, "success_count": int(y.sum()), "paired_positions": 512, "source_mean_success": y.mean(1).tolist(), "marginal_interval_95": None}
        d = np.array(methods["object_centered"]["source_mean_success"]) - np.array(methods["absolute"]["source_mean_success"])
        check(f"H3 {family}: centered-minus-absolute arithmetic", float(d.mean()), published["object_centered_minus_absolute"]["difference"])
        h3_source_advantages[family] = d
        h3["families"][family] = {"label": label, "family_local_to_global_slot_mapping": slots.tolist(), "methods": methods, "centered_minus_absolute": published["object_centered_minus_absolute"], "centered_minus_nominal": published["object_centered_minus_native"], "uniform_expected": published["uniform_expected"], "mixed_outcome_sources": published["mixed_outcome_sources"], "sources_with_empirically_better_candidate": published["sources_with_empirically_better_candidate"]}
    check("H3 paired change from source advantages", float((h3_source_advantages["held_out"] - h3_source_advantages["seen"]).mean()), h["primary"]["difference"])
    check("H3 paired change exact expected", h["primary"]["difference"], -0.08203125)

    a = loaded["actor"]
    check("Actor-bank source count", a["sources"], 128)
    check("Actor-bank proposals", a["candidates"], 32)
    check("Actor-bank nested futures", a["futures"], 16)
    composition = {"all_success": [], "all_failure": [], "variable": []}
    for row in a["diagnostics"]["per_source"]:
        if row["all_candidate_futures_succeed"]:
            category = "all_success"
            check(f"Actor source {row['source']} all-success min/max", [row["action_mean_min"], row["action_mean_max"]], [1, 1])
        elif row["all_candidate_futures_fail"]:
            category = "all_failure"
            check(f"Actor source {row['source']} all-failure min/max", [row["action_mean_min"], row["action_mean_max"]], [0, 0])
        else:
            category = "variable"
            check(f"Actor source {row['source']} variable candidate means", row["action_mean_min"] < row["action_mean_max"], True)
        composition[category].append(row["source"])
    counts = {name: len(ids) for name, ids in composition.items()}
    check("Actor composition 89/12/27 from per-source diagnostics", list(counts.values()), [89, 12, 27])
    check("Actor composition sums to allocated sources", sum(counts.values()), a["sources"])
    actor = {"task": "Square-Narrow", "source_states": 128, "actor_proposals_per_state": 32, "paired_futures_per_candidate": 16,
             "sampled_continuations": 128 * 32 * 16, "source_future_positions_per_selector": 2048,
             "cohort_role": a["scope"], "composition": {k: {"count": counts[k], "fraction": counts[k] / 128, "percent": counts[k] / 128 * 100, "source_ids": composition[k]} for k in counts},
             "methods": {}, "paired_comparisons": {}, "bootstrap_seed": a["bootstrap_seed"], "bootstrap_draws": a["bootstrap_draws"],
             "notes": ["Composition is observed across every candidate/future in this finite bank, not proof of zero true action effects.", "The same 128 previously inspected states form a post-result mechanism diagnostic, not fresh confirmation.", "Privileged opposite-half selection chooses with eight futures and evaluates on the other eight, then swaps; it is unavailable at deployment and not a true oracle.", "Intervals resample sources, keeping futures nested; conditional on frozen models, candidates and observed outcomes."]}
    selected_methods = {"native": "mulligan_min_q32", "foresight": "foresight_full_prefix_min_risk", "fierce": "fierce_inspired_full_prefix_min_risk", "privileged": "cross_evaluated_selector"}
    for short, key in selected_methods.items():
        row = a["methods"][key]
        n = int(round(row["success"]["mean"] * 2048))
        check(f"Actor {short}: exact success-position arithmetic", n / 2048, row["success"]["mean"])
        check(f"Actor {short}: paired difference arithmetic", row["success"]["mean"] - a["methods"]["mulligan_min_q32"]["success"]["mean"], row["versus_native"]["mean"])
        actor["methods"][short] = {"source_method_key": key, **row["success"], "success_percent": 100 * row["success"]["mean"], "success_count": n, "paired_positions": 2048, "privileged": short == "privileged"}
        actor["paired_comparisons"][f"{short}_minus_native"] = row["versus_native"]

    r = loaded["relative"]
    s = r["statistics"]
    check("Relative full audit passed", r["verification"]["full_parent_audit_passed"], True)
    check("Relative separate statistical recomputation passed", r["verification"]["separate_independent_statistical_crosscheck_passed"], True)
    check("Relative fresh sources", s["allocated_sources"], 64)
    check("Relative nested futures", s["futures_per_candidate"], 8)
    check("Relative logical slots", s["banks"]["union"]["logical_candidate_count"], 18)
    relative = {"task": "Square-Narrow", "cohort_role": "64 fresh states only; no pooling with 40 development states or old32", "source_states": 64, "paired_futures_per_candidate": 8, "logical_candidate_slots": 18, "source_future_positions_per_selector": 512, "main_figure_methods": ["nominal", "relative", "absolute"], "methods": {}, "primary_relative_minus_nominal": compact_interval(s["primary"]), "key_secondary_relative_minus_absolute": compact_interval(s["secondary_paired_selectors"]["relative_minus_absolute"]), "bootstrap_seed": s["bootstrap_seed"], "bootstrap_draws": s["bootstrap_draws"], "notes": ["No positive learned advantage is established over nominal or the matched absolute head.", "Only three methods appear in the main figure. Native, Foresight reconstruction and FIERCE-inspired values are retained here for backup.", "Rescues/losses count paired source–future outcomes, not independent sources.", "All intervals resample the 64 sources with futures nested; secondary comparisons are unadjusted."]}
    for method in ("nominal", "relative", "absolute", "native", "foresight", "fierce"):
        row = s["banks"]["union"]["methods"][method]
        values = np.asarray(row["success"]["source_values"])
        check(f"Relative {method}: source-average success", float(values.mean()), row["success"]["mean"])
        check(f"Relative {method}: integer paired-success count", int(round(values.sum() * 8)) / 512, row["success"]["mean"])
        relative["methods"][method] = {**row["success"], "success_percent": 100 * row["success"]["mean"], "success_count": int(round(values.sum() * 8)), "paired_positions": 512, "versus_nominal": compact_interval(row["versus_nominal"])}
    check("Relative rescues-minus-losses divided by 512", (s["primary"]["rescues"] - s["primary"]["lost_successes"]) / 512, s["primary"]["mean"])
    check("Relative exact rescues/losses", [s["primary"]["rescues"], s["primary"]["lost_successes"]], [14, 20])
    check("Relative minus matched absolute arithmetic", relative["methods"]["relative"]["mean"] - relative["methods"]["absolute"]["mean"], s["secondary_paired_selectors"]["relative_minus_absolute"]["mean"])
    data = {"schema": "dml-final-presentation-figure-data-v1", "source_commit": SOURCE_COMMIT, "source_root": str(source_root), "source_files": source_files, "uncertainty_display": "No visible confidence intervals in figures. Exact published intervals retained here and in speaker-notes.md; no new intervals estimated.", "cross_task_comparison": "These figures describe distinct experiments and cohorts; do not read their success rates as a cross-task leaderboard.", "figures": {"h3-transfer": h3, "actor-bank": actor, "relative64": relative}}
    return data, checks


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.labelcolor": C["ink"], "text.color": C["ink"], "xtick.color": C["muted"], "ytick.color": C["ink"], "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "dml-final-outline-figures-v1"})


def axis_style(ax, xlim, ticks, ylim):
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(*ylim)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#b5c2ce")
    ax.tick_params(axis="y", length=0, pad=15)
    ax.tick_params(axis="x", labelsize=13, pad=7)
    ax.grid(axis="x", color=C["grid"], lw=.8)
    ax.set_axisbelow(True)


def frame(subject, cohort):
    fig = plt.figure(figsize=(13.6, 7.2), facecolor="white")
    fig.text(.055, .94, subject, fontsize=22, fontweight="bold", ha="left")
    fig.text(.055, .888, cohort, fontsize=14, color=C["muted"])
    return fig


def save(fig, name, output):
    fig.savefig(output / f"{name}.png", dpi=190, facecolor="white", metadata={"Software": "dml-final-presentation-figures"})
    fig.savefig(output / f"{name}.svg", facecolor="white", metadata={"Date": None, "Creator": "dml-final-presentation-figures"})
    plt.close(fig)


def h3_plot(data, output):
    fig = frame("Can · transfer across intervention families", "128 source states · 4 paired futures per candidate · same sources across families")
    methods = ["nominal", "absolute", "object_centered"]
    labels = ["Nominal policy", "Absolute representation", "Object-centered representation"]
    for j, key in enumerate(("seen", "held_out")):
        bank = data["families"][key]
        ax = fig.add_axes([.355 + j * .325, .345, .285, .38])
        axis_style(ax, (60, 81), [60, 65, 70, 75, 80], (2.45, -.45))
        ax.set_yticks(range(3), labels if j == 0 else ["", "", ""])
        ax.tick_params(axis="y", labelsize=14)
        ax.set_title(bank["label"], fontsize=18, loc="left", pad=18, fontweight="bold")
        nominal = bank["methods"]["nominal"]["success_percent"]
        ax.axvline(nominal, color="#b3bfca", ls=(0, (3, 4)), lw=1)
        for i, method in enumerate(methods):
            p = bank["methods"][method]["success_percent"]
            color = C["nominal" if method == "nominal" else "absolute" if method == "absolute" else "centered"]
            ax.scatter(p, i, s=105 if method == "object_centered" else 80, color=color, zorder=3)
            ax.text(p + .5, i, f"{p:.2f}%", va="center", color=color, fontsize=14, fontweight="bold" if method == "object_centered" else "normal")
        ax.set_xlabel("Terminal success (%)", fontsize=14, labelpad=12)
        diff = bank["centered_minus_absolute"]["difference"] * 100
        fig.text(.355 + j * .325, .215, f"Centered − absolute: {diff:+.2f} pp", fontsize=16, fontweight="bold", color=C["centered"])
    change = data["paired_change_in_centered_minus_absolute"]["difference"] * 100
    fig.text(.055, .135, f"Paired change in centered advantage: {change:+.2f} pp", fontsize=19, fontweight="bold", color=C["ink"])
    fig.text(.055, .073, "Candidate opportunity also changed; this comparison does not isolate scorer transfer.", fontsize=13, color=C["muted"])
    fig.text(.055, .035, "Point estimates shown. Source-bootstrap uncertainty and privileged opportunity diagnostics are retained in the notes/data.", fontsize=12, color=C["muted"])
    save(fig, "h3-motion-transfer", output)


def actor_plot(data, output):
    fig = frame("Square-Narrow · actor-generated candidate bank", "128 inspected source states · 32 actor proposals · 16 paired futures per candidate")
    left = fig.add_axes([.17, .31, .275, .42])
    axis_style(left, (0, 128), [0, 64, 128], (2.55, -.55))
    left.set_title("Source composition", loc="left", fontsize=18, fontweight="bold", pad=20)
    counts = [data["composition"][k]["count"] for k in ("all_success", "all_failure", "variable")]
    left.barh([0, 1, 2], counts, height=.43, color=[C["nominal"], C["failure"], C["centered"]])
    left.set_yticks([0, 1, 2], ["All succeed", "All fail", "Variable"])
    left.set_xlabel("Source states (of 128)", fontsize=14, labelpad=12)
    for i, n in enumerate(counts):
        left.text(n + 4, i, str(n), va="center", fontsize=19, fontweight="bold", color=C["centered"] if i == 2 else C["ink"])
    right = fig.add_axes([.745, .31, .225, .42])
    axis_style(right, (77.5, 85), [78, 80, 82, 84], (3.55, -.55))
    right.set_title("Selector success", loc="left", fontsize=18, fontweight="bold", pad=20)
    right.set_yticks(range(4), ["Native critic", "Foresight\nreconstruction", "FIERCE-inspired", "Privileged\nopposite-half*"])
    right.tick_params(axis="y", labelsize=13.5)
    for i, method in enumerate(("native", "foresight", "fierce", "privileged")):
        p = data["methods"][method]["success_percent"]
        color = C["privileged"] if method == "privileged" else C["nominal"]
        right.scatter(p, i, s=90, color=color, marker="D" if method == "privileged" else "o", zorder=3)
        right.text(p + .23, i, f"{p:.2f}%", va="center", fontsize=14, color=color)
    right.set_xlabel("Terminal success (%)", fontsize=14, labelpad=12)
    fig.text(.055, .185, "101 / 128 states have identical observed outcomes across every candidate and future.", fontsize=17, fontweight="bold")
    fig.text(.055, .118, "Composition describes this sampled bank; it does not establish zero true action effects.", fontsize=13, color=C["muted"])
    fig.text(.055, .073, "* Privileged finite-label selection is unavailable at deployment. This inspected cohort is a mechanism diagnostic.", fontsize=12.5, color=C["muted"])
    fig.text(.055, .035, "Point estimates shown; source-bootstrap intervals remain in chart-data.json and speaker-notes.md.", fontsize=12, color=C["muted"])
    save(fig, "actor-bank-diagnostic", output)


def relative_plot(data, output):
    fig = frame("Square-Narrow · relative-improvement selection", "64 fresh source states · 8 paired futures · 18 logical slots around the frozen nominal action")
    ax = fig.add_axes([.34, .37, .56, .37])
    axis_style(ax, (82, 88), [82, 84, 86, 88], (2.55, -.55))
    ax.set_yticks(range(3), ["Nominal policy", "New relative head", "Matched absolute head"])
    nominal = data["methods"]["nominal"]["success_percent"]
    ax.axvline(nominal, color="#aab8c6", ls=(0, (3, 4)), lw=1.2)
    for i, method in enumerate(("nominal", "relative", "absolute")):
        p = data["methods"][method]["success_percent"]
        color = C["nominal" if method == "nominal" else "centered" if method == "relative" else "absolute"]
        ax.scatter(p, i, s=140 if method == "relative" else 100, color=color, zorder=3)
        ax.text(p + .14, i, f"{p:.2f}%", va="center", fontsize=20, color=color, fontweight="bold" if method == "relative" else "normal")
    ax.set_xlabel("Terminal success (%)", fontsize=15, labelpad=14)
    p = data["primary_relative_minus_nominal"]
    fig.text(.055, .238, f"Relative vs nominal:  {p['rescues']} rescues  /  {p['lost_successes']} lost successes", fontsize=21, fontweight="bold", color=C["ink"])
    fig.text(.055, .165, f"Net difference: {100 * p['mean']:+.2f} pp · no positive advantage established", fontsize=18, color=C["centered"], fontweight="bold")
    fig.text(.055, .093, "Rescues and losses are paired outcomes out of 512 source–future positions; the independent unit is the source.", fontsize=12.8, color=C["muted"])
    fig.text(.055, .045, "Dashed line: nominal reference. Point estimates shown; exact source-bootstrap intervals remain in the notes/data.", fontsize=12.8, color=C["muted"])
    save(fig, "fresh64-relative-comparison", output)


def notes(data):
    h, a, r = (data["figures"][k] for k in ("h3-transfer", "actor-bank", "relative64"))
    def ci(row, field="mean", interval="interval_95"):
        low, high = row[interval]
        return f"{row[field] * 100:+.6f} pp [{low * 100:+.6f}, {high * 100:+.6f}]"
    lines = ["# Scientific figure notes", "", "These are standalone figure exports for an outline, not a slide deck. Values are from the committed reports at `" + SOURCE_COMMIT + "`. Confidence intervals are intentionally absent from figure graphics; exact source values and intervals are retained in `chart-data.json`. No new experiments, training, bootstrap run or statistical audit was performed.", "", "## H3 transfer: Can", "", "Both families use the same 128 Can sources and four paired futures. Marginal point rates are nominal 66.40625% in both families; absolute 69.140625% / 65.4296875%; object-centered 75.5859375% / 63.671875% for familiar pulse / held-out bend.", ""]
    for key in ("seen", "held_out"):
        row = h["families"][key]
        lines.append(f"- {row['label']}, centered − absolute: {ci(row['centered_minus_absolute'], 'difference', 'episode_bootstrap_95pct')}.")
    lines += [f"- Paired change in advantage, held-out − familiar: {ci(h['paired_change_in_centered_minus_absolute'], 'difference', 'episode_bootstrap_95pct')}.", "", "Candidate opportunity also changed. Privileged split-half selection gains over nominal:", ""]
    for key in ("seen", "held_out"):
        row = h["privileged_split_half_opportunity"][key]
        lines.append(f"- {h['families'][key]['label']}: {ci(row, 'gain_over_native', 'episode_bootstrap_95pct')}.")
    lines += ["", "The paired advantage drop supports failure to retain the familiar-family advantage in this setting; it does not isolate scorer generalization from candidate opportunity. The split-half procedure has finite labels and is unavailable at deployment. The source report supplies paired-contrast intervals, not marginal success-rate intervals; none were fabricated or newly estimated for this figure.", "", "## Actor bank: Square-Narrow", "", "The 128 states are previously inspected sources, so this is a mechanism diagnostic rather than fresh confirmation. Each has 32 original actor proposals and 16 paired futures, yielding 65,536 bank continuations and 2,048 source–future positions per realized selector. Futures and candidates are not independent source units.", "", "Composition is derived from `diagnostics.per_source`: 89 all-success sources, 12 all-failure sources and 27 with unequal candidate means. Thus 101/128 (78.90625%) have no observed outcome difference across the sampled candidate/future bank; finite observations do not prove zero true action effects.", "", "| Selector | Success, % [95% source interval] | Difference vs native |", "|---|---:|---:|"]
    names = {"native": "Native critic", "foresight": "Foresight reconstruction", "fierce": "FIERCE-inspired", "privileged": "Privileged opposite-half"}
    for key, row in a["methods"].items():
        lo, hi = row["interval_95"]
        lines.append(f"| {names[key]} | {row['mean']*100:.6f} [{lo*100:.6f}, {hi*100:.6f}] | {ci(a['paired_comparisons'][key+'_minus_native'])} |")
    lines += ["", "The privileged selector chooses using eight futures and evaluates on the other eight, then swaps. Its +0.87890625 pp advantage over native has an interval spanning zero; it is neither deployable nor a true oracle. Foresight is a reconstruction and FIERCE an adaptation; this is not a ranking of the published systems. Source bootstrap: 10,000 draws, seed 2026112201; secondary intervals are unadjusted and conditional on the frozen models and observed bank.", "", "## Relative-improvement selector: fresh64", "", "These are 64 fresh Square-Narrow states with eight nested futures and 18 logical intervention slots. Neither the 40 development states nor the earlier 32-state cohort is pooled into the result.", "", "| Selector | Success, % [95% source interval] |", "|---|---:|"]
    for key in ("nominal", "relative", "absolute"):
        row = r["methods"][key]
        lo, hi = row["interval_95"]
        lines.append(f"| {key} | {row['mean']*100:.6f} [{lo*100:.6f}, {hi*100:.6f}] |")
    lines += ["", f"Primary relative − nominal: **{ci(r['primary_relative_minus_nominal'])}**. Key secondary relative − matched absolute: **{ci(r['key_secondary_relative_minus_absolute'])}**.", "", "The relative head rescues 14 nominal failures and loses 20 nominal successes: net −6/512 = −1.171875 pp. Six sources improve, five worsen, and 53 tie. Neither primary nor matched-control interval establishes a positive learned advantage. The same fixed policy resumes after the chosen six-command chunk; only the small ridge head was trained. Full audit and independent local recomputation passed; their exact bindings remain in the source report.", "", "Old native/Foresight/FIERCE selector rates and their source intervals remain in `chart-data.json` for backup. They are deliberately omitted from the three-row main figure. Source bootstrap: 10,000 draws, seed 2026120604, futures nested; secondary intervals unadjusted.", "", "## Reading across figures", "", "These are distinct experiments, source cohorts, intervention banks and tasks. Their absolute success rates must not be interpreted as a cross-task or cross-study leaderboard. The intended through-line is whether pre-action scoring selects a beneficial replacement for the policy's nominal behavior within each matched experiment.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    args = parser.parse_args()
    data, checks = extract(args.source_root)
    write_json(OUTPUT / "chart-data.json", data)
    (OUTPUT / "speaker-notes.md").write_text(notes(data))
    style()
    h3_plot(data["figures"]["h3-transfer"], OUTPUT)
    actor_plot(data["figures"]["actor-bank"], OUTPUT)
    relative_plot(data["figures"]["relative64"], OUTPUT)
    files = ["build_figures.py", "chart-data.json", "speaker-notes.md"] + [f"{stem}.{ext}" for stem in ("h3-motion-transfer", "actor-bank-diagnostic", "fresh64-relative-comparison") for ext in ("png", "svg")]
    verification = {"schema": "dml-final-presentation-figure-verification-v1", "passed": True, "scope": "Committed-source identity, aggregate arithmetic, source-level H3 and relative means, actor-bank composition and paired-count consistency only; no new scientific audit or uncertainty estimation.", "source_commit": SOURCE_COMMIT, "source_files": data["source_files"], "check_count": len(checks), "checks_passed": checks, "artifacts": {f: {"sha256": digest((OUTPUT/f).read_bytes()), "bytes": (OUTPUT/f).stat().st_size} for f in files}, "runtime": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "blas_threads": 1}, "visible_confidence_intervals": False, "displayed_and_discussed_published_intervals_retained_in_chart_data": True, "no_new_experiments": True, "no_tracked_repository_files_changed": True, "visual_inspection": "Performed separately after rendering; see parent handoff."}
    write_json(OUTPUT / "verification.json", verification)
    print(json.dumps({"output": str(OUTPUT), "checks_passed": len(checks), "artifacts": files + ["verification.json"]}, indent=2))


if __name__ == "__main__":
    main()
