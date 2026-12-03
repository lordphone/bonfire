#!/usr/bin/env python3
"""Compact report figures, drawn only from already generated data files.

    python scripts/make_report_figures.py \
        --paper-data experiments/gpu/analysis/20261122-rtx5090/paper-figures/paper-figures-data.json \
        --gpu-matrix experiments/gpu/analysis/20261122-rtx5090/gpu-matrix.json \
        --selected-runs experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv \
        --gpu-raw experiments/gpu/results/20261122-rtx5090 \
        --output docs/final/figures

Writes four PDFs (and PNG previews):
- report-rq1-strip: RQ1 correct runs per method x fault case, as one short full-width strip;
- report-break-even: expected saving against an assumed fault probability, one small panel per prefix;
- report-protocol: one step on a time line with the four fault points and what recovery does at each;
- report-recovery-trace: GPU memory around the kill for the 16K/90% pair closest to the median saving.
Uses the palette and type sizes of make_paper_figures.py so all figures read as one set.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as mpf  # noqa: E402  (sets matplotlib style)
from make_paper_figures import CASES, COLUMN, CRIT, FULL, GOOD, GRID, INK, INK2, METHODS, MUTED, TOOLS, WARN  # noqa: E402

plt = mpf.plt
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

SHORT = {"DURING_GENERATION": "during\ngen.", "PRE_DISPATCH": "before\ndispatch",
         "POST_TOOL_COMMIT_PRE_RESULT_LOG": "after\ncommit", "POST_CONTEXT_COMMIT": "after\ncontext",
         "ack": "ack\nlost", "DURING_RECOVERY": "crash in\nrecovery"}
TOOL_LABEL = {"decrement": "Decrement (non-idempotent)", "idempotent": "Reorder level (idempotent)",
              "external": "Supplier API (unqueryable)"}
METHOD_LABEL = {"outcomeserve": "OutcomeServe", "restart": "Full restart", "naive_retry": "Naive retry",
                "transcript_checkpoint": "Transcript ckpt."}
ABSTAIN = {("external", "runner", "PRE_DISPATCH"), ("external", "runner", "POST_TOOL_COMMIT_PRE_RESULT_LOG"),
           ("external", "tool_response", "POST_TOOL_COMMIT_PRE_RESULT_LOG")}


def rq1_strip(cells, output):
    index = {(c["tool"], c["domain"], c["case"], c["method"]): c for c in cells}
    columns = [(tool, domain, case) for tool, _ in TOOLS for domain, case, _ in CASES
               if any((tool, domain, case, m) in index for m, _ in METHODS)]
    fig, ax = plt.subplots(figsize=(FULL, 1.55))
    gap, x, xs = 0.45, 0.0, []
    previous = None
    for tool, domain, case in columns:
        if previous is not None and tool != previous:
            x += gap
        xs.append(x)
        x += 1
        previous = tool
    data = []
    for col, (tool, domain, case) in zip(xs, columns):
        for row, (method, _) in enumerate(METHODS):
            cell = index.get((tool, domain, case, method))
            if cell is None:
                ax.add_patch(plt.Rectangle((col + .05, row + .07), .9, .86, facecolor="#f4f3f0", edgecolor="none"))
                ax.text(col + .5, row + .5, "–", ha="center", va="center", color=MUTED, fontsize=6)
                continue
            ok = cell["correct"] == cell["runs"]
            color = GOOD if ok else CRIT if cell["duplicate_effects"] else WARN
            alpha = 0.9 if ok else 0.25 + 0.7 * (1 - cell["correct"] / cell["runs"])
            ax.add_patch(plt.Rectangle((col + .05, row + .07), .9, .86, facecolor=color, alpha=alpha, edgecolor="none"))
            ax.text(col + .5, row + .5, str(cell["correct"]), ha="center", va="center", fontsize=6.3,
                    color="white" if (ok or alpha > .6) and color != WARN else INK)
            data.append(cell)
        label = SHORT["ack"] if domain == "tool_response" else SHORT[case]
        ax.text(col + .5, -0.18, label, ha="center", va="bottom", fontsize=5.2, linespacing=0.95, color=INK2)
        if (tool, domain, case) in ABSTAIN:
            ax.plot([col + .1, col + .9], [len(METHODS) + .12] * 2, color=INK, linewidth=1.4, solid_capstyle="butt")
    for tool, _ in TOOLS:
        tool_x = [c for c, (t, _, _) in zip(xs, columns) if t == tool]
        ax.text((tool_x[0] + tool_x[-1] + 1) / 2, -1.25, TOOL_LABEL[tool], ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color=INK)
    for row, (method, _) in enumerate(METHODS):
        ax.text(-0.15, row + .5, METHOD_LABEL[method], ha="right", va="center", fontsize=6.5, color=INK)
    ax.set_xlim(0, x)
    ax.set_ylim(len(METHODS) + .55, -1.3)
    ax.axis("off")
    handles = [Patch(color=GOOD, label="all 9 correct"), Patch(color=CRIT, label="duplicate effect"),
               Patch(color=WARN, label="missed abstention"),
               plt.Line2D([], [], color=INK, linewidth=1.4, label="abstention required")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False,
              handlelength=1.2, fontsize=6)
    mpf.save(fig, output, "report-rq1-strip")
    return data


def break_even_panels(matrix, output):
    cells = {(c["prefix_target_tokens"], c["requested_progress"]): c["break_even"] for c in matrix["cells"]}
    colors = {0.1: MUTED, 0.5: mpf.RESTART, 0.9: mpf.OURS}
    styles = {0.1: ":", 0.5: "--", 0.9: "-"}
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.45), sharey=True)
    data = []
    for ax, prefix in zip(axes, mpf.PREFIXES):
        ax.axhline(0, color=INK2, linewidth=0.5)
        for progress in mpf.PROGRESS:
            be = cells[(prefix, progress)]
            H, S = be["H"], be["S"]
            ax.plot([0, 1], [-H, S], color=colors[progress], linestyle=styles[progress], linewidth=1.1,
                    label=f"fault at {round(progress * 100)}%")
            if be["break_even_q"] is not None:
                ax.plot([be["break_even_q"]], [0], "o", color=colors[progress], markersize=3)
            data.append({"prefix": prefix, "progress": progress, "H": H, "S": S, "q_star": be["break_even_q"]})
        ax.set_title(f"{prefix // 1024}K prefix", pad=2)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    axes[0].set_ylabel("expected saving\nper task (s)")
    axes[1].set_xlabel("assumed probability $q$ of one fault per task", labelpad=1)
    axes[0].legend(loc="upper left", frameon=False, fontsize=5.3, handlelength=1.6, borderaxespad=0.1)
    fig.subplots_adjust(wspace=0.12)
    mpf.save(fig, output, "report-break-even")
    return data


def protocol_timeline(output):
    """One step and its recovery decisions; F2 and F3 share the UNKNOWN -> abstain row."""
    fig, ax = plt.subplots(figsize=(COLUMN, 2.05))
    centers, half, y = [1.0, 3.45, 5.9, 8.35], 1.14, 3.425
    labels = ["generate\ncall", "PREPARE\nID + tokens", "tool\ncommits", "COMMIT\nresult + context"]
    for i, (x, label) in enumerate(zip(centers, labels)):
        ax.add_patch(FancyBboxPatch((x - half, y - .375), 2 * half, .75, boxstyle="round,pad=.02,rounding_size=.08",
                                    facecolor="#e8f1fc" if i in (1, 3) else "white", edgecolor=INK2, linewidth=.6))
        ax.text(x, y, label, ha="center", va="center", fontsize=5.0, linespacing=.95, color=INK)
        if i < 3:
            ax.annotate("", xy=(centers[i + 1] - half - .02, y), xytext=(x + half + .02, y),
                        arrowprops={"arrowstyle": "-|>", "color": INK2, "linewidth": .6, "shrinkA": 0, "shrinkB": 0})
    # F1 crosses the generation phase (inside its box, clear of the label); F2-F4 sit in the gaps after each box.
    marks = [(centers[0] + .85, "F1"), ((centers[1] + centers[2]) / 2, "F2"),
             ((centers[2] + centers[3]) / 2, "F3"), (centers[3] + half + .2, "F4")]
    for x, tag in marks:
        ax.plot([x, x], [y - .5, y + .5], color=CRIT, linewidth=.8, linestyle=(0, (2, 1.4)))
        ax.text(x, y + .6, tag, ha="center", va="bottom", fontsize=6, color=CRIT, fontweight="bold")
    rows = [("F1", "no prepare", "discard; regenerate from committed prefix"),
            ("F2", "prepared, unsent", "NOT_COMMITTED: submit under the same ID"),
            ("F3", "tool committed", "COMMITTED: reuse stored result"),
            ("F2/F3", "outcome unknown", "UNKNOWN: halt durably; do not resubmit"),
            ("F4", "context committed", "continue with the next step")]
    for i, (tag, state, action) in enumerate(rows):
        yy = 2.4 - i * .47
        ax.text(-.05, yy, tag, fontsize=5.5, color=CRIT, fontweight="bold", va="center")
        ax.text(1.0, yy, state, fontsize=5.3, color=INK2, va="center")
        ax.text(3.9, yy, action, fontsize=5.25, color=INK, va="center")
    ax.set_xlim(-.15, 9.85)
    ax.set_ylim(.2, 4.5)
    ax.axis("off")
    mpf.save(fig, output, "report-protocol")


def recovery_trace(selected_runs, gpu_raw, output):
    """Example 16K/90% pair from the same selected first attempts as the paired analysis."""
    import csv
    import shutil
    import tempfile
    records = []
    with open(selected_runs, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["cell"] != "p16k-f90":
                continue
            name = f"s{int(row['seed']):03d}-{row['method']}"
            cell = gpu_raw / "tier-2" / "p16k-f90"
            rejected = cell / "rejected" / f"{name}-1"
            identity = json.loads(((rejected if rejected.exists() else cell / name) / "identity.json")
                                  .read_text(encoding="utf-8"))
            records.append({"method": row["method"], "seed": int(row["seed"]), "no_fault": False,
                            "requested_progress": .9, "gpu_matrix": {"prefix_target_tokens": 16384},
                            "fault_to_verified_seconds": float(row["fault_to_verified_seconds"]),
                            "attempt": identity["attempt"], "run_id": identity["run_id"]})
    with tempfile.TemporaryDirectory() as scratch:
        trace = mpf.recovery_trace(records, gpu_raw, Path(scratch))
        for ext in ("pdf", "png"):
            shutil.copyfile(Path(scratch) / f"rq2-recovery-trace.{ext}", output / f"report-recovery-trace.{ext}")
    return trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper-data", type=Path, required=True)
    parser.add_argument("--gpu-matrix", type=Path, required=True)
    parser.add_argument("--selected-runs", type=Path, required=True)
    parser.add_argument("--gpu-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    paper = json.loads(args.paper_data.read_text(encoding="utf-8"))
    matrix = json.loads(args.gpu_matrix.read_text(encoding="utf-8"))
    data = {"rq1_strip": rq1_strip(paper["rq1_matrix"], args.output),
            "break_even": break_even_panels(matrix, args.output),
            "rq2_trace": recovery_trace(args.selected_runs, args.gpu_raw, args.output),
            "source": "Final selected first attempts; no new experiments."}
    protocol_timeline(args.output)
    (args.output / "report-figures-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                                          encoding="utf-8")
    print(json.dumps({"output": str(args.output), "files": sorted(p.name for p in args.output.iterdir())}))


if __name__ == "__main__":
    main()
