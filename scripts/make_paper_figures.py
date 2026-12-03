# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.7", "jsonschema==4.26.0"]
# ///
"""Paper figures for RQ1-RQ3, drawn only from retained results.

    uv run scripts/make_paper_figures.py --output <new-dir> \
        --correctness experiments/cpu/results/20261130-correctness \
        --gpu-results <dir of C6 1.3.0 result.json files> \
        --gpu-raw experiments/gpu/results/20261122-rtx5090

Figures (PDF + PNG, one paper column wide unless noted):
  rq1-correctness-matrix   every fault case x method, with counts (RQ1)
  rq2-completion-boxes     task time under one inference fault at 90% progress, per prefix (RQ2)
  rq2-normalized-time      task time vs fault position, normalized to the fault-free run (RQ2/RQ3)
  rq2-recovery-trace       one real 16K/90% pair: GPU memory and recovery phases around the fault (RQ2)
The trace pair is the seed whose fault->verified difference is closest to the cell median,
so it is representative by rule, not chosen by eye. The output directory must be new.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from analysis.pipeline import select_attempts  # noqa: E402

# Validated reference palette (dataviz skill): categorical slots 1-3, status colors with glyphs.
OURS, RESTART, CLEAN = "#257de0", "#f47230", "#00b894"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e4e3df", "#b5b4af"
COLUMN, FULL = 3.4, 7.0
plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "hatch.linewidth": 0.6,
    "svg.hashsalt": "outcomeserve", "pdf.compression": 9})
PREFIXES, PROGRESS = (2048, 8192, 16384), (0.1, 0.5, 0.9)


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}, bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, metadata={"Software": None}, bbox_inches="tight")
    plt.close(fig)


def bootstrap_ci(values, samples=2000, seed=33):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]


# ---------------------------------------------------------------- RQ1

TOOLS = (("decrement", "Decrement\n(C2, non-idemp.)"), ("idempotent", "Reorder level\n(C2, idempotent)"),
         ("external", "Notify supplier\n(unqueryable)"))
CASES = (("runner", "DURING_GENERATION", "Crash: generating"), ("runner", "PRE_DISPATCH", "Crash: before dispatch"),
         ("runner", "POST_TOOL_COMMIT_PRE_RESULT_LOG", "Crash: committed, unlogged"),
         ("runner", "POST_CONTEXT_COMMIT", "Crash: context committed"),
         ("tool_response", "POST_TOOL_COMMIT_PRE_RESULT_LOG", "Acknowledgment lost"),
         ("runner", "DURING_RECOVERY", "Second crash in recovery"))
METHODS = (("outcomeserve", "OutcomeServe"), ("restart", "Full\nrestart"), ("naive_retry", "Naive\nretry"),
           ("transcript_checkpoint", "Transcript\ncheckpoint"))


def correctness_matrix(runs_csv, output):
    rows = list(csv.DictReader(open(runs_csv, encoding="utf-8")))
    cells = {}
    for r in rows:
        cells.setdefault((r["fault_tool"], r["fault_domain"], r["boundary"], r["method"]), []).append(r)
    lines = [(tool, label, case) for tool, label in TOOLS for case in CASES
             if not (tool == "external" and case[1] == "DURING_RECOVERY")]
    fig, ax = plt.subplots(figsize=(COLUMN, 5.0))
    data = []
    for y, (tool, _, (domain, boundary, case_label)) in enumerate(lines):
        expected = None
        for x, (method, _) in enumerate(METHODS):
            group = cells.get((tool, domain, boundary, method))
            if not group:
                ax.add_patch(plt.Rectangle((x + .06, y + .08), .88, .84, facecolor="#f4f3f0", edgecolor="none"))
                ax.text(x + .5, y + .5, "n/a", ha="center", va="center", color=MUTED, fontsize=5.5)
                continue
            expected = group[0]["expected_behavior"]
            correct = sum(r["correct"] == "True" for r in group)
            dups = sum(int(r["duplicate_effects"] or 0) for r in group)
            missed = sum(int(r["missed_abstain"] or 0) for r in group)
            if correct == len(group):
                color, glyph = GOOD, "✓"
            elif dups:
                color, glyph = CRIT, "×"
            else:
                color, glyph = WARN, "∅"
            alpha = 0.18 + 0.82 * (1 - correct / len(group)) if color != GOOD else 0.9
            ax.add_patch(plt.Rectangle((x + .06, y + .08), .88, .84, facecolor=color, alpha=alpha, edgecolor="none"))
            text = f"{glyph} {correct}/{len(group)}" + (f"\n{dups} dup" if dups else "\nmissed" if missed else "")
            ax.text(x + .5, y + .5, text, ha="center", va="center", fontsize=5.2, linespacing=1.0,
                    color="white" if color != WARN and alpha > .55 else INK)
            data.append({"tool": tool, "case": boundary, "domain": domain, "method": method, "correct": correct,
                         "runs": len(group), "duplicate_effects": dups, "missed_abstain": missed})
        ax.text(-0.12, y + .5, case_label, ha="right", va="center", fontsize=6)
        ax.text(len(METHODS) + .1, y + .5, "abstain" if expected == "abstain" else "resume", ha="left",
                va="center", fontsize=5.5, color=INK2, style="italic")
    starts = {}
    for y, (tool, label, _) in enumerate(lines):
        starts.setdefault(tool, [y, y, label])[1] = y
    for tool, (first, last, label) in starts.items():
        ax.text(-2.45, (first + last + 1) / 2, label, ha="center", va="center", fontsize=6.3, rotation=90,
                color=INK, fontweight="bold")
        if first:
            ax.axhline(first, color=INK2, linewidth=0.6, xmin=-0.9, clip_on=False)
    ax.set_xlim(0, len(METHODS))
    ax.set_ylim(len(lines), 0)
    ax.set_xticks([x + .5 for x in range(len(METHODS))], [label for _, label in METHODS], fontsize=6.3)
    ax.xaxis.tick_top()
    ax.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.text(len(METHODS) + .1, -0.25, "required", fontsize=5.5, color=INK2, style="italic", va="bottom")
    ax.legend(handles=[Patch(color=GOOD, label="✓ all correct"), Patch(color=CRIT, label="× duplicate effect"),
                       Patch(color=WARN, label="∅ missed abstention")],
              loc="upper center", bbox_to_anchor=(0.45, -0.01), ncol=3, frameon=False, handlelength=1, fontsize=6)
    save(fig, output, "rq1-correctness-matrix")
    return data


# ---------------------------------------------------------------- RQ2 / RQ3 from C6 results

def load_results(root):
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(root).rglob("*.json"))]
    records = [r for r in records if r.get("schema_version") == "1.3.0" and r.get("gpu_matrix", {}).get("tier") != "pilot"]
    return [r for r in select_attempts(records)[0].values() if r.get("passed")]


def by_cell(records):
    out = {}
    for r in records:
        key = (r["gpu_matrix"]["prefix_target_tokens"], None if r["no_fault"] else r["requested_progress"], r["method"])
        out.setdefault(key, []).append(r)
    return out


def completion_boxes(records, output, progress=0.9):
    """Task time with one fault at the given progress: each run as a point over its box."""
    cells = by_cell(records)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.0))
    data = []
    jitter = random.Random(7)
    for ax, prefix in zip(axes, PREFIXES):
        groups = (("Full restart", RESTART, cells[(prefix, progress, "restart")], "////"),
                  ("OutcomeServe", OURS, cells[(prefix, progress, "outcomeserve")], None))
        values = [[r["task_to_verified_seconds"] for r in rows] for _, _, rows, _ in groups]
        box = ax.boxplot(values, widths=0.5, patch_artist=True, showfliers=False,
                         medianprops={"color": INK, "linewidth": 0.9},
                         whiskerprops={"color": INK2, "linewidth": 0.6}, capprops={"color": INK2, "linewidth": 0.6})
        for patch, (_, color, _, hatch) in zip(box["boxes"], groups):
            patch.set(facecolor=color, alpha=0.75, edgecolor=INK2, linewidth=0.6)
            if hatch:
                patch.set_hatch(hatch)
        low, high = min(map(min, values)), max(map(max, values))
        span = high - low
        for i, vals in enumerate(values, 1):
            ax.scatter([i + jitter.uniform(-0.16, 0.16) for _ in vals], vals, s=6, color=INK, alpha=0.6,
                       linewidths=0, zorder=3)
            ax.scatter([i], [mean(vals)], marker="D", s=16, color="white", edgecolors=INK, linewidths=0.7, zorder=4)
            ax.text(i + 0.33, mean(vals), f"{mean(vals):.1f} s", ha="left", va="center", fontsize=6.2, color=INK)
        saving = mean(values[0]) - mean(values[1])
        ax.annotate("", xy=(1.5, mean(values[1])), xytext=(1.5, mean(values[0])),
                    arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 0.8})
        ax.text(1.56, (mean(values[0]) + mean(values[1])) / 2, f"\u2212{saving:.1f} s\n({saving / mean(values[0]):.0%})",
                ha="left", va="center", fontsize=6.2, color=INK)
        clean = [r["task_to_verified_seconds"] for r in cells[(prefix, None, "restart")]]
        ax.text(0.98, 0.04, f"no fault: {mean(clean):.1f} s", transform=ax.transAxes, ha="right", fontsize=5.8,
                color=INK2, style="italic")
        ax.set_ylim(low - span * 0.18, high + span * 0.12)
        ax.set_xlim(0.5, 2.9)
        ax.set_xticks([1, 2], [g[0] for g in groups])
        ax.set_title(f"{prefix // 1024}K prefix, fault at {int(progress * 100)}%", color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
        data.append({"prefix": prefix, "progress": progress, "fault_free_restart_mean": mean(clean),
                     **{g[0]: {"n": len(v), "mean": mean(v), "median": median(v)} for g, v in zip(groups, values)}})
    axes[0].set_ylabel("Task time to verified (s)")
    save(fig, output, "rq2-completion-boxes")
    return data


def normalized_time(records, output):
    cells = by_cell(records)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.0), sharey=True)
    data = []
    series = (("Restart", "restart", RESTART, "--", "s"), ("OutcomeServe", "outcomeserve", OURS, "-", "o"))
    for ax, prefix in zip(axes, PREFIXES):
        base = mean(r["task_to_verified_seconds"] for r in cells[(prefix, None, "restart")])
        clean_ours = [r["task_to_verified_seconds"] / base for r in cells[(prefix, None, "outcomeserve")]]
        ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":", label="No fault (restart)")
        ax.axhline(mean(clean_ours), color=CLEAN, linewidth=0.8, linestyle="-.", label="No fault (OutcomeServe)")
        for label, method, color, style, marker in series:
            means, lows, highs = [], [], []
            for progress in PROGRESS:
                values = [r["task_to_verified_seconds"] / base for r in cells[(prefix, progress, method)]]
                low, high = bootstrap_ci(values)
                means.append(mean(values)), lows.append(low), highs.append(high)
                data.append({"prefix": prefix, "progress": progress, "method": method, "normalized_mean": mean(values),
                             "ci95": [low, high], "n": len(values), "fault_free_restart_seconds": base})
            xs = [int(p * 100) for p in PROGRESS]
            ax.fill_between(xs, lows, highs, color=color, alpha=0.18, linewidth=0)
            ax.plot(xs, means, color=color, linestyle=style, marker=marker, markersize=3.5, linewidth=1.4, label=label)
        ax.set_xticks([10, 50, 90], ["10%", "50%", "90%"])
        ax.set_title(f"{prefix // 1024}K prefix", color=INK)
        ax.set_xlabel("Completed fraction at fault")
        ax.grid(color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Normalized task time")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, output, "rq2-normalized-time")
    return data


# ---------------------------------------------------------------- recovery trace from raw run directories

def _events(run_dir):
    events = []
    for name in ("measurements.jsonl", "runner-events.jsonl"):
        path = run_dir / name
        if path.exists():
            events += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return events


def _first(events, name, after=None):
    stamps = sorted(e["monotonic_ns"] for e in events if e["event_type"] == name and (after is None or e["monotonic_ns"] >= after))
    return stamps[0] if stamps else None


def _attempt_dir(cell_dir, record):
    """Directory of the attempt the analysis selected: rejected/<name>-N for attempt N, else the kept run."""
    name = f"s{record['seed']:03d}-{record['method']}"
    rejected = cell_dir / "rejected" / f"{name}-{record['attempt']}"
    run_dir = rejected if rejected.exists() else cell_dir / name
    identity = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
    if identity.get("attempt") != record["attempt"] or identity["run_id"] != record["run_id"]:
        raise ValueError(f"{run_dir}: not the selected attempt {record['attempt']} of {record['run_id']}")
    return run_dir


def recovery_trace(records, raw_root, output, prefix=16384, progress=0.9):
    cell = by_cell(records)
    pairs = {}
    for method in ("restart", "outcomeserve"):
        for r in cell[(prefix, progress, method)]:
            pairs.setdefault(r["seed"], {})[method] = r
    diffs = {seed: p["restart"]["fault_to_verified_seconds"] - p["outcomeserve"]["fault_to_verified_seconds"]
             for seed, p in pairs.items() if len(p) == 2}
    target = median(diffs.values())
    seed = min(diffs, key=lambda s: (abs(diffs[s] - target), s))
    cell_dir = Path(raw_root) / "tier-2" / f"p{prefix // 1024}k-f{int(progress * 100)}"
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.9), sharex=True)
    data = {"prefix": prefix, "progress": progress, "seed": seed, "median_difference_seconds": target, "runs": {}}
    finish = {}
    ours_dir = _attempt_dir(cell_dir, pairs[seed]["outcomeserve"])
    ours_events = _events(ours_dir)
    ours_fault = _first(ours_events, "FAULT_APPLIED")
    finish_ours = (_first(ours_events, "VERIFIED_COMPLETE", ours_fault) - ours_fault) / 1e9
    for ax, (method, label, color) in zip(axes, (("restart", "Full restart", RESTART), ("outcomeserve", "OutcomeServe", OURS))):
        run_dir = _attempt_dir(cell_dir, pairs[seed][method])
        events = _events(run_dir)
        fault = _first(events, "FAULT_APPLIED")
        marks = {"task start": _first(events, "TASK_STARTED"), "kill": fault,
                 "worker ready": _first(events, "INFERENCE_READY", fault),
                 "first new token": _first(events, "FIRST_NEW_TOKEN", fault),
                 "verified": _first(events, "VERIFIED_COMPLETE", fault)}
        t = {k: (v - fault) / 1e9 for k, v in marks.items() if v is not None}
        samples = [json.loads(line) for line in gzip.open(run_dir / "resource-samples.jsonl.gz", "rt", encoding="utf-8")]
        xs = [(s["monotonic_ns"] - fault) / 1e9 for s in samples]
        ys = [sum(g.get("memory_used_bytes") or 0 for g in s.get("gpus", [])) / 2**30 for s in samples]
        # Phases from the run's own events: worker startup, prefill of the replayed prompt, then decoding.
        phases = (("kill", "worker ready", "worker start", "#ececea"),
                  ("worker ready", "first new token", None, "#c9c6bf"),
                  ("first new token", "verified", None, "#f4f3f0"))
        for start, end, name, shade in phases:
            if start in t and end in t:
                ax.axvspan(t[start], t[end], color=shade, linewidth=0, zorder=0)
                if name:  # left-aligned inside the band, clear of the kill line
                    ax.text(t[start] + 0.8, 33.5, name, ha="left", va="top", fontsize=5.4, color=INK2)
        # Label the remaining work beside its band, never across a vertical line.
        if method == "outcomeserve":
            ax.text(t["verified"] + 0.8, 4, "\u2190 remaining steps", ha="left", va="bottom", fontsize=5.4, color=INK)
        else:
            ax.text(finish_ours + 0.8, 4, "redo 20 steps", ha="left", va="bottom", fontsize=5.4, color=INK)
        if "worker ready" in t:
            ax.annotate("prefill", xy=(t["worker ready"], 22), xytext=(t["worker ready"] - 9, 22), fontsize=5.4,
                        color=INK2, va="center", ha="right",
                        arrowprops={"arrowstyle": "->", "color": INK2, "linewidth": 0.6})
        ax.fill_between(xs, ys, color=color, alpha=0.25, linewidth=0, step="post")
        ax.step(xs, ys, where="post", color=color, linewidth=1.0)
        for name in ("kill", "verified"):
            ax.axvline(t[name], color=INK if name == "kill" else color, linewidth=0.8,
                       linestyle="-" if name == "kill" else "--")
        ax.set_ylim(0, 35)
        ax.set_ylabel("GPU mem (GiB)")
        ax.text(0.01, 0.96, label, transform=ax.transAxes, va="top", fontsize=6.5, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, linewidth=0.4)
        finish[method] = t["verified"]
        data["runs"][method] = {"run_dir": run_dir.relative_to(raw_root).as_posix(), "seconds_from_fault": t}
    axes[0].annotate("", xy=(finish["outcomeserve"], 14), xytext=(finish["restart"], 14),
                     arrowprops={"arrowstyle": "<->", "color": INK, "linewidth": 0.8})
    axes[0].text((finish["outcomeserve"] + finish["restart"]) / 2, 15, f"{finish['restart'] - finish['outcomeserve']:.1f} s saved",
                 ha="center", va="bottom", fontsize=6.3, color=INK,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    axes[0].axvline(finish["outcomeserve"], color=OURS, linewidth=0.8, linestyle="--")
    axes[1].set_xlabel("Seconds since the inference process was killed")
    axes[1].set_xlim(left=min(-12, axes[1].get_xlim()[0]))
    save(fig, output, "rq2-recovery-trace")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, help="CPU matrix directory with runs.csv")
    parser.add_argument("--gpu-results", type=Path, help="directory of C6 1.3.0 result JSON files")
    parser.add_argument("--gpu-raw", type=Path, help="raw 5090 results root, for the recovery trace")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output exists; figures are regenerated into a new directory")
    if args.gpu_raw and not args.gpu_results:
        parser.error("--gpu-raw needs --gpu-results")
    args.output.mkdir(parents=True)
    data = {}
    if args.correctness:
        data["rq1_matrix"] = correctness_matrix(args.correctness / "runs.csv", args.output)
    if args.gpu_results:
        records = load_results(args.gpu_results)
        data["rq2_boxes"] = completion_boxes(records, args.output)
        data["rq2_normalized"] = normalized_time(records, args.output)
        if args.gpu_raw:
            data["rq2_trace"] = recovery_trace(records, args.gpu_raw, args.output)
    (args.output / "paper-figures-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                                        encoding="utf-8")
    print(json.dumps({"output": str(args.output), "files": sorted(p.name for p in args.output.iterdir())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
