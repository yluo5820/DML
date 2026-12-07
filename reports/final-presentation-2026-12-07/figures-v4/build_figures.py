#!/usr/bin/env python3
"""Render four live-presentation charts from committed scientific values, unchanged."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DML_SOURCE_ROOT", str(OUT.parents[2]))).resolve()
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLCONFIGDIR"] = str(OUT / ".matplotlib-cache")
os.environ["XDG_CACHE_HOME"] = str(OUT / ".cache")
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager

PATHS = {
    "prepared_data": "reports/final-presentation-2026-12-07/figures/chart-data.json",
    "prepared_builder": "reports/final-presentation-2026-12-07/figures/build_figures.py",
    "candidate_size": "reports/candidate-set-size-fresh64-2026-12-07/results.json",
    "h3_family_description": "reports/h3-held-out-bend-2026-12-06/README.md",
    "h3_family_constructor": "scripts/run_h3_held_out_bend.py",
    "h3_representation_definition": "scripts/geometry_aware_pilot.py",
}
COLOR = {"navy": "#26394c", "nominal": "#53677c", "native": "#4474b4", "foresight": "#b88243", "fierce": "#8b729e", "uniform_expected": "#9ba7b2", "opposite_half_selector": "#00857e", "relative": "#00857e", "absolute": "#4474b4", "grid": "#e3e9ee", "muted": "#657487"}
METHODS = ["nominal", "native", "foresight", "fierce", "uniform_expected", "opposite_half_selector"]
checks = []


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(name, actual, expected):
    assert np.allclose(actual, expected, atol=1e-12, rtol=0), (name, actual, expected)
    checks.append(name)


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_inputs():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    loaded, provenance = {}, {}
    for key, path in PATHS.items():
        blob = (ROOT / path).read_bytes()
        committed = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
        check(key + " matches committed bytes", blob == committed, True)
        provenance[path] = {"sha256": sha(blob), "bytes": len(blob), "commit": commit}
        if path.endswith(".json"):
            loaded[key] = json.loads(blob)
    figures = loaded["prepared_data"]["figures"]
    h3, actor, relative = (figures[k] for k in ("h3-transfer", "actor-bank", "relative64"))
    for family in ("seen", "held_out"):
        for method, row in h3["families"][family]["methods"].items():
            check(f"H3 {family}/{method}: source means", np.mean(row["source_mean_success"]), row["success_probability"])
            check(f"H3 {family}/{method}: success counts", row["success_count"] / row["paired_positions"], row["success_probability"])
    check("Actor composition from retained source IDs", [len(actor["composition"][k]["source_ids"]) for k in ("all_success", "all_failure", "variable")], [89, 12, 27])
    check("Actor source total", sum(actor["composition"][k]["count"] for k in actor["composition"]), 128)
    for method, row in actor["methods"].items():
        check(f"Actor {method}: exact success count", row["success_count"] / row["paired_positions"], row["mean"])
    for method in ("nominal", "absolute", "relative"):
        row = relative["methods"][method]
        check(f"Fresh64 {method}: source means", np.mean(row["source_values"]), row["mean"])
        check(f"Fresh64 {method}: paired success count", row["success_count"] / row["paired_positions"], row["mean"])
    candidate = loaded["candidate_size"]
    check("Candidate-size sources and futures", [candidate["sources"], candidate["futures"]], [64, 8])
    check("Candidate-size original primary unchanged", candidate["original_primary_unchanged"], True)
    check("Candidate-size no new trials or training", [candidate["new_simulator_trials"], candidate["training"]], [0, False])
    sizes = [2, 6, 10, 14, 18]
    for k in sizes:
        rows = candidate["sizes"][str(k)]["methods"]
        assert set(rows) == set(METHODS)
        for method in METHODS:
            success = rows[method]["success"]
            check(f"Candidate-size K={k} {method}: aggregate numerator arithmetic", np.mean(success["source_numerators"]) / success["source_denominator"], success["mean"])
            check(f"Candidate-size K={k} {method}: probability-to-percentage", 100 * success["mean"] / 100, success["mean"])
    for method in METHODS:
        check(f"Candidate-size K=2 {method}: duplicate baseline", candidate["sizes"]["2"]["methods"][method]["success"]["mean"], relative["methods"]["nominal"]["mean"])
    check("K=2 is one distinct executable", candidate["sizes"]["2"]["unique_executables"]["mean"], 1)
    for method in ("nominal", "native", "foresight", "fierce"):
        check(f"K=18 {method}: matches fresh64 union", candidate["sizes"]["18"]["methods"][method]["success"]["mean"], relative["methods"][method]["mean"])
    data = {"schema": "dml-final-presentation-v4-figure-data-v1", "source_commit": commit, "source_files": provenance,
            "figures": figures, "candidate_size": {"sizes": candidate["sizes"], "contrasts": candidate["contrasts"], "bootstrap": candidate["bootstrap"], "sources": 64, "paired_futures_per_source": 8, "source_ids": candidate["source_ids"], "analysis_role": candidate["analysis_role"]},
            "display": {"canvas_pixels": [1152, 420], "font": "Arial", "visible_confidence_intervals": False, "percentage_decimal_places": 1, "titles_setup_subtitles_sources_and_outer_footnotes": False},
            "notes_for_parent": ["H3 and Square-Narrow are different experiments; do not compare absolute success rates across them.", "H3 familiar family: signed world-x lateral pulses using a sin-squared envelope over eight executed commands. Held-out family: signed world-x S-bends reversing direction, zero correction at first and last executed commands, normalized to match command RMS. Each family includes nominal and four signed amplitudes; the nominal is shared across the nine unique candidates.", "H3 world-frame scorer means the frozen absolute-coordinate evaluator; object-centered scorer means its matched object-centered evaluator. Object-centered features subtract object translation from end-effector and nominal planned positions, retain world-aligned axes and object-position information, and do not rotate into an object-attached frame.", "The H3 nominal action chunk is modified for eight commands at step 40, then the same frozen Diffusion Policy resumes. Rotation and gripper commands are unchanged. Zero endpoint command correction does not guarantee physical return to the nominal path; original engineering endpoint residuals were 0.4–1.5 mm.", "Candidate opportunity also changed across H3 families; the transfer contrast does not isolate scoring generalization from bank opportunity. The 128-state replication is separate from the original 64-state study.", "Fresh64 'Absolute success scorer' is the matched absolute head; 'Relative improvement scorer' is the relative head. Both use the frozen predicted visual features; only the ridge heads were fitted on 40 development sources, with 64 disjoint fresh evaluation sources.", "Actor-bank outcomes are across all 32 proposals and 16 paired futures at each of 128 inspected states. They are observed finite-bank outcomes, not proof of zero true action effects.", "Outcome-informed* uses privileged opposite-half outcome labels, is unavailable at deployment, and is not a true oracle.", "Candidate bank size counts logical slots, not distinct executable commands or independent trials. K=2 contains nominal plus neutral; they execute identical commands, so these two logical slots represent one unique executable.", "Candidate subsets and eight futures remain nested within 64 fresh sources; all 24 balanced expansion orders are averaged within each source. Only the original Native/Foresight/FIERCE scorers appear in this prespecified secondary curve; the new relative/absolute heads do not.", "Uniform average is the exact uniform expectation over logical slots, not one realized random selection. Logical multiplicity is retained.", "Published source-bootstrap intervals are retained verbatim in this data; none are drawn and none are re-estimated."]}
    data["display_labels"] = {
        "h3_families": {"seen": "Lateral pulses (seen in training)", "held_out": "S-bends (held out)"},
        "h3_scorers": {"absolute": "World coordinates", "object_centered": "Object-centered coordinates"},
        "actor_categories": {"all_success": "Always succeeded", "all_failure": "Always failed", "variable": "Varied by candidate"},
        "relative_methods": {"nominal": "Original policy", "absolute": "Predict success", "relative": "Predict gain over policy"},
        "candidate_size_axis": "Number of candidates",
        "uniform_expected": "Random choice (expected)",
        "privileged_outcome_selector": "Selected using outcomes*",
    }
    data["notes_for_parent"].extend([
        "The chart label 'Number of candidates' counts logical slots. At K=2, nominal and neutral repeat the same executable commands; include this clarification in the slide body.",
        "'Random choice (expected)' is the expected success of a uniformly random candidate from the current logical bank. It is not a claim that correction magnitudes are uniformly spaced; spacing of a correction grid is a separate construction choice.",
        "'Always succeeded', 'Always failed' and 'Varied by candidate' describe only the recorded finite proposal/future bank, not universal or population behavior.",
        "The world-coordinate and object-centered labels refer to information-matched scorer inputs. Object-centered coordinates translate positions relative to the object while retaining world-aligned axes; no rotation into an object-attached frame is implied.",
        "The plain labels 'Predict success' and 'Predict gain over policy' denote the unchanged matched absolute-success and relative-improvement ridge heads, respectively.",
    ])
    return data


def setup():
    font_path = font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 18, "text.color": COLOR["navy"], "axes.labelcolor": COLOR["navy"], "xtick.color": COLOR["muted"], "ytick.color": COLOR["navy"], "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "dml-simple-four-charts-v4"})
    return font_path


def canvas():
    return plt.figure(figsize=(11.52, 4.20), facecolor="white", dpi=100)


def dot_axes(ax, xlim, ticks, n):
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(n - .45, -.55)
    ax.grid(axis="x", color=COLOR["grid"], lw=.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#b7c2cc")
    ax.tick_params(axis="y", length=0, pad=12)
    ax.tick_params(axis="x", labelsize=16, pad=6)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=100, facecolor="white", metadata={"Software": "DML chart-only figure builder"})
    fig.savefig(OUT / f"{name}.svg", facecolor="white", metadata={"Date": None, "Creator": "DML chart-only figure builder"})
    plt.close(fig)


def plot_h3(data):
    fig = canvas()
    for i, family in enumerate(("seen", "held_out")):
        ax = fig.add_axes([.34 + i * .34, .18, .27, .55])
        dot_axes(ax, (60, 81.5), [60, 65, 70, 75, 80], 3)
        ax.set_title("Lateral pulses\n(seen in training)" if i == 0 else "S-bends\n(held out)", fontsize=19, loc="left", pad=16, fontweight="bold")
        ax.set_yticks(range(3), ["Original policy", "World coordinates", "Object-centered coordinates"] if i == 0 else ["", "", ""])
        ax.tick_params(axis="y", labelsize=18)
        ax.set_xlabel("Success (%)", fontsize=16, labelpad=10)
        methods = data["families"][family]["methods"]
        ax.axvline(methods["nominal"]["success_percent"], color="#b7c2cc", lw=1, ls=(0, (3, 4)))
        for j, method in enumerate(("nominal", "absolute", "object_centered")):
            color = COLOR["nominal" if method == "nominal" else "absolute" if method == "absolute" else "relative"]
            value = methods[method]["success_percent"]
            ax.scatter(value, j, color=color, s=82 if j == 2 else 69, zorder=3)
            ax.text(value + .55, j, f"{value:.1f}%", color=color, fontsize=18, va="center", fontweight="bold" if j == 2 else "normal")
    save(fig, "h3-motion-transfer")


def plot_actor(data):
    fig = canvas()
    left = fig.add_axes([.235, .18, .24, .60])
    dot_axes(left, (0, 128), [0, 64, 128], 3)
    left.set_title("Observed outcomes\nacross 32 candidates", fontsize=18, fontweight="bold", loc="left", pad=16)
    left.set_yticks(range(3), ["Always succeeded", "Always failed", "Varied by candidate"])
    left.tick_params(axis="y", labelsize=17)
    left.set_xlabel("Starting states", fontsize=16, labelpad=10)
    counts = [data["composition"][k]["count"] for k in ("all_success", "all_failure", "variable")]
    left.barh(range(3), counts, height=.40, color=[COLOR["nominal"], "#b2bdc8", COLOR["relative"]], zorder=3)
    for j, n in enumerate(counts):
        left.text(n + 4, j, str(n), fontsize=21, va="center", fontweight="bold", color=COLOR["relative"] if j == 2 else COLOR["navy"])
    right = fig.add_axes([.79, .18, .185, .60])
    dot_axes(right, (77.5, 85), [78, 80, 82, 84], 4)
    right.set_title("Success after\nselection", fontsize=18, fontweight="bold", loc="left", pad=16)
    right.set_yticks(range(4), ["Native critic", "Foresight\nreconstruction", "FIERCE-inspired", "Selected using\noutcomes*"])
    right.tick_params(axis="y", labelsize=17)
    right.set_xlabel("Success (%)", fontsize=16, labelpad=10)
    for j, method in enumerate(("native", "foresight", "fierce", "privileged")):
        value = data["methods"][method]["success_percent"]
        color = COLOR["relative"] if method == "privileged" else COLOR["nominal"]
        right.scatter(value, j, color=color, s=75, marker="D" if method == "privileged" else "o", zorder=3)
        right.text(value + .23, j, f"{value:.1f}%", color=color, fontsize=17, va="center")
    save(fig, "actor-bank-diagnostic")


def plot_relative(data):
    fig = canvas()
    ax = fig.add_axes([.33, .20, .59, .70])
    dot_axes(ax, (82, 88), [82, 84, 86, 88], 3)
    ax.set_yticks(range(3), ["Original policy", "Predict success", "Predict gain over policy"])
    ax.tick_params(axis="y", labelsize=19)
    ax.set_xlabel("Success (%)", fontsize=16, labelpad=10)
    ax.axvline(data["methods"]["nominal"]["success_percent"], color="#aebbc6", lw=1.2, ls=(0, (3, 4)))
    for j, method in enumerate(("nominal", "absolute", "relative")):
        value = data["methods"][method]["success_percent"]
        color = COLOR[method]
        ax.scatter(value, j, color=color, s=100 if method == "relative" else 80, zorder=3)
        ax.text(value + .15, j, f"{value:.1f}%", color=color, fontsize=21, va="center", fontweight="bold" if method == "relative" else "normal")
    save(fig, "fresh64-relative-comparison")


def plot_size(data):
    fig = canvas()
    ax = fig.add_axes([.09, .18, .56, .76])
    sizes = [2, 6, 10, 14, 18]
    labels = {"nominal": "Original policy", "native": "Native critic", "foresight": "Foresight reconstruction", "fierce": "FIERCE-inspired", "uniform_expected": "Random choice (expected)", "opposite_half_selector": "Selected using outcomes*"}
    markers = {"nominal": "s", "native": "o", "foresight": "s", "fierce": "^", "uniform_expected": "D", "opposite_half_selector": "o"}
    for method in METHODS:
        y = [data["sizes"][str(k)]["methods"][method]["success"]["mean"] * 100 for k in sizes]
        style = "--" if method in ("nominal", "opposite_half_selector", "uniform_expected") else "-"
        ax.plot(sizes, y, label=labels[method], color=COLOR[method], linestyle=style, marker=markers[method], markersize=6.7, linewidth=2.3)
    ax.set_xlim(1.3, 18.7)
    ax.set_xticks(sizes)
    ax.set_ylim(80.9, 88.5)
    ax.set_yticks(range(81, 89))
    ax.set_xlabel("Number of candidates", fontsize=18, labelpad=8)
    ax.set_ylabel("Success (%)", fontsize=18, labelpad=9)
    ax.tick_params(labelsize=16)
    ax.spines["left"].set_color("#b7c2cc")
    ax.spines["bottom"].set_color("#b7c2cc")
    ax.grid(axis="y", color=COLOR["grid"], linewidth=.75)
    ax.legend(loc="upper left", bbox_to_anchor=(1.025, 1.0), borderaxespad=0, frameon=False, fontsize=17, labelspacing=.72, handlelength=2.1)
    save(fig, "candidate-set-size")


def main():
    data = read_inputs()
    font_path = setup()
    write_json("chart-data.json", data)
    plot_h3(data["figures"]["h3-transfer"])
    plot_actor(data["figures"]["actor-bank"])
    plot_relative(data["figures"]["relative64"])
    plot_size(data["candidate_size"])
    names = ["build_figures.py", "chart-data.json"] + [f"{name}.{ext}" for name in ("h3-motion-transfer", "actor-bank-diagnostic", "fresh64-relative-comparison", "candidate-set-size") for ext in ("png", "svg")]
    receipt = {"schema": "dml-chart-only-v4-value-check-v1", "passed": True, "scope": "Source byte identity and exact arithmetic of plotted means; no new statistics, models or experiment.", "source_files": data["source_files"], "checks_passed": checks, "check_count": len(checks), "artifacts": {name: {"sha256": sha((OUT/name).read_bytes()), "bytes": (OUT/name).stat().st_size} for name in names}, "canvas_pixels": [1152, 420], "font": {"family": "Arial", "resolved_file": font_path}, "runtime": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "blas_threads": 1}, "visible_confidence_intervals": False, "intervals_retained_in_data": True}
    write_json("value-check.json", receipt)
    print(json.dumps({"output": str(OUT), "checks": len(checks), "font": font_path, "artifacts": names + ["value-check.json"]}, indent=2))


if __name__ == "__main__":
    main()
