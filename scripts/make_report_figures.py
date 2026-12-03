#!/usr/bin/env python3
"""Compact report figures, drawn only from already generated data files.

    python scripts/make_report_figures.py \
        --paper-data experiments/gpu/analysis/20261122-rtx5090/paper-figures/paper-figures-data.json \
        --gpu-matrix experiments/gpu/analysis/20261122-rtx5090/gpu-matrix.json \
        --output docs/final/figures

Writes three PDFs (and PNG previews):
- report-rq1-strip: RQ1 correct runs per method x fault case, as one short full-width strip;
- report-break-even: expected saving against an assumed fault probability, one small panel per prefix;
- report-protocol: one step on a time line with the four fault points and what recovery does at each.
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

SHORT = {"DURING_GENERATION": "during\ngen.", "PRE_DISPATCH": "before\nsend",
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
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95))
    steps = [(1.0, "generate\ncall", False), (3.7, "PREPARE\nop ID + tokens", True),
             (6.4, "tool\ncommits", False), (9.1, "COMMIT\nresult + context", True)]
    y = 3.0
    ax.plot([0.0, 10.6], [y, y], color=GRID, linewidth=0.8, zorder=0)
    for x, label, durable in steps:
        ax.add_patch(FancyBboxPatch((x - 1.12, y - 0.42), 2.24, 0.84, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor="#e8f1fc" if durable else "white", edgecolor=INK2, linewidth=0.6,
                                    zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=5.2, linespacing=0.95, zorder=3, color=INK)
    for (x0, _, _), (x1, _, _) in zip(steps, steps[1:]):
        ax.annotate("", xy=(x1 - 1.14, y), xytext=(x0 + 1.14, y),
                    arrowprops={"arrowstyle": "-|>", "color": INK2, "linewidth": 0.6, "shrinkA": 0, "shrinkB": 0})
    marks = [(2.35, "F1"), (5.05, "F2"), (7.75, "F3"), (10.35, "F4")]
    for x, tag in marks:
        ax.plot([x, x], [y - 0.55, y + 0.55], color=CRIT, linewidth=0.9, linestyle=(0, (2, 1.4)), zorder=1)
        ax.text(x, y + 0.62, tag, ha="center", va="bottom", fontsize=6.2, color=CRIT, fontweight="bold")
    actions = [("F1", "during generation", "discard; regenerate from committed prefix"),
               ("F2", "after prepare", "query: NOT_COMMITTED \u2192 submit once"),
               ("F3", "after commit, ack lost", "query: COMMITTED \u2192 reuse stored result"),
               ("", "", "unqueryable tool: UNKNOWN \u2192 abstain durably"),
               ("F4", "after context commit", "continue with the next step")]
    for i, (tag, when, action) in enumerate(actions):
        yy = 1.75 - i * 0.42
        ax.text(0.0, yy, tag, ha="left", va="center", fontsize=5.8, color=CRIT, fontweight="bold")
        ax.text(0.65, yy, when, ha="left", va="center", fontsize=5.4, color=INK2)
        ax.text(4.3, yy, action, ha="left", va="center", fontsize=5.4, color=INK)
    ax.set_xlim(-0.25, 10.75)
    ax.set_ylim(-0.05, 3.95)
    ax.axis("off")
    mpf.save(fig, output, "report-protocol")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper-data", type=Path, required=True)
    parser.add_argument("--gpu-matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    paper = json.loads(args.paper_data.read_text(encoding="utf-8"))
    matrix = json.loads(args.gpu_matrix.read_text(encoding="utf-8"))
    data = {"rq1_strip": rq1_strip(paper["rq1_matrix"], args.output),
            "break_even": break_even_panels(matrix, args.output)}
    protocol_timeline(args.output)
    (args.output / "report-figures-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                                          encoding="utf-8")
    print(json.dumps({"output": str(args.output), "files": sorted(p.name for p in args.output.iterdir())}))


if __name__ == "__main__":
    main()
