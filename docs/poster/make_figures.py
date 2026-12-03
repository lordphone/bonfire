"""Publication-style figures (Times New Roman, vector SVG) from data.json into figs/."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import segno
HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"; OUT.mkdir(exist_ok=True)
d = json.loads((HERE / "data.json").read_text())
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 25, "axes.titlesize": 27,
    "axes.labelsize": 26, "xtick.labelsize": 24, "ytick.labelsize": 24, "legend.fontsize": 23, "axes.linewidth": 1.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 7, "ytick.major.size": 7, "svg.fonttype": "path",
    "axes.grid": True, "grid.color": "#dcdcdc", "grid.linewidth": 1.0, "axes.axisbelow": True, "legend.frameon": True,
    "legend.edgecolor": "#999999", "legend.fancybox": False, "svg.hashsalt": "poster"})
PFX = {2048: "#6da7ec", 8192: "#2a78d6", 16384: "#0d366b"}
MK = {2048: "o", 8192: "s", 16384: "^"}
OURS, REST, BAD = "#1c5cab", "#eb6834", "#c0392b"
K = lambda L: f"{int(L) // 1024}K"
def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None}); plt.close(fig)
cell = lambda L, f: next(c for c in d["cells"] if c["L"] == L and c["f"] == f)

CELL = {"ok": ("#e4eef8", "#2f7fb8"), "miss": ("#fdf1d2", "#c98a00"), "bad": ("#fbe1df", "#c9403a")}
def mark(ax, v, x, y, k=1.0):
    """Check, exclamation or cross, drawn as vectors; k rescales x so the marks keep their shape in non-square data units."""
    c = CELL[v][1]
    if v == "ok": ax.plot([x - .17 * k, x - .05 * k, x + .19 * k], [y, y - .15, y + .17], color=c, lw=4, solid_capstyle="round", solid_joinstyle="round")
    elif v == "miss": ax.text(x, y - .02, "!", ha="center", va="center", color=c, fontsize=30, fontweight="bold")
    else:
        for s_ in (1, -1): ax.plot([x - .15 * k, x + .15 * k], [y - .15 * s_, y + .15 * s_], color=c, lw=4, solid_capstyle="round")

def rq1():
    """Same encoding as the report's RQ1 figure: all 9 correct, duplicate effect, missed abstention; a bar marks cells that require abstention."""
    meth = [("outcomeserve", "OutcomeServe"), ("restart", "Full restart"), ("naive_retry", "Naive retry"), ("transcript_checkpoint", "Transcript ckpt.")]
    tools = [("decrement", "Decrement (non-idempotent)"), ("idempotent", "Reorder level (idempotent)"), ("external", "Supplier API (unqueryable)")]
    fl = [("DURING_GENERATION", "during gen."), ("PRE_DISPATCH", "before dispatch"), ("POST_TOOL_COMMIT_PRE_RESULT_LOG", "after commit"),
          ("POST_CONTEXT_COMMIT", "after context"), ("ACK_LOST", "ack lost"), ("DURING_RECOVERY", "crash in recovery")]
    FW, FH, L_, R_, T_, B_ = 15.6, 5.2, .165, .995, .995, 1.93 / 5.2
    fig, ax = plt.subplots(figsize=(FW, FH)); ax.grid(False)
    x, ticks, lab, spans, cells, bars = 0.0, [], [], [], [], []
    for tk, tn in tools:
        s = x
        for fk, fn in fl:
            if f"outcomeserve|{tk}|{fk}" not in d["matrix"]: continue
            for i, (mk, _) in enumerate(meth):
                m = d["matrix"].get(f"{mk}|{tk}|{fk}")
                v = None if m is None else "ok" if m[0] == m[1] else "bad" if m[2] > 0 else "miss"
                cells.append((x, i, v))
            if d["verdict"].get(f"outcomeserve|{tk}|{fk}") == "stop": bars.append(x)
            ticks.append(x + .48); lab.append(fn); x += 1
        spans.append((s, x, tn)); x += .28
    # Square cells: convert the cell height (.82 y units) to x units from the axes' size in inches.
    ux = FW * (R_ - L_) / (x - .2); uy = FH * (T_ - B_) / 5.05; k = uy / ux; w = .82 * k
    for cx, i, v in cells:
        ax.add_patch(plt.Rectangle((cx + .48 - w / 2, 3 - i + .05), w, .82, color=CELL[v][0] if v else "#f6f6f6", lw=0))
        if v is None: ax.text(cx + .48, 3 - i + .46, "–", ha="center", va="center", color="#999999", fontsize=22)
        else: mark(ax, v, cx + .48, 3 - i + .46, k)
    ax.set_xlim(-.05, x - .25); ax.set_ylim(-.3, 4.75); ax.set_xticks(ticks, lab, rotation=40, ha="right", rotation_mode="anchor", fontsize=22)
    ax.set_yticks([3.46, 2.46, 1.46, .46], [n for _, n in meth], fontsize=25); ax.get_yticklabels()[0].set_fontweight("bold")
    for s, e, n in spans: ax.text((s + e) / 2, 4.18, n, ha="center", fontsize=22, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=16); ax.tick_params(axis="y", length=0, pad=8)
    for s in ax.spines.values(): s.set_visible(False)
    for bx in bars: ax.plot([bx + .48 - w / 2, bx + .48 + w / 2], [-.12, -.12], color="#111", lw=6, solid_capstyle="butt")
    fig.subplots_adjust(left=L_, right=R_, top=T_, bottom=B_); save(fig, "rq1")

def rq2():
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 4.8), gridspec_kw={"width_ratios": [1, 1.45]})
    ax = axes[0]; xs = [10, 50, 90]
    ax.axhline(0, color="black", lw=1.6)
    for L in PFX:
        c = [cell(L, f / 100) for f in xs]; y = [v["dt"] for v in c]
        ax.errorbar(xs, y, yerr=[[v["dt"] - v["ci"][0] for v in c], [v["ci"][1] - v["dt"] for v in c]], color=PFX[L], marker=MK[L], ms=13, lw=2.6, ls="--", capsize=7, capthick=2.2, elinewidth=2.2, label=f"$L$ = {K(L)}")
    ax.axhspan(0, 26, color="#eaf3fb", zorder=0); ax.axhspan(-8, 0, color="#fdeeee", zorder=0)
    ax.text(50, 21, "resume faster", color=OURS, style="italic", fontsize=24); ax.text(44, -6.6, "restart faster", color=BAD, style="italic", fontsize=24)
    ax.set(xticks=xs, xlim=(2, 98), ylim=(-8, 26), xlabel="Progress (%); lines connect measured means", ylabel=r"$\Delta T$ saved (s)"); ax.legend(loc="upper left"); ax.set_title("(a) Time saved vs. restart")
    ax = axes[1]; pos, tick = 0, []
    for L in PFX:
        for f in (10, 50, 90):
            for j, (m, c) in enumerate((("restart", REST), ("outcomeserve", OURS))):
                v = d["box"][f"p{K(L)[:-1]}k-f{f}|{m}"]
                ax.bar(pos + j * .42, np.mean(v), .4, color=c, yerr=np.std(v, ddof=1), capsize=4, error_kw={"lw": 2, "capthick": 2})
            tick.append((pos + .21, f"{f}%")); pos += 1.1
        pos += .55
    ax.set_xticks([a for a, _ in tick], [b for _, b in tick]); ax.set_ylim(0, 84); ax.set_xlim(-.6, pos - .9); ax.grid(axis="x", visible=False)
    for k, L in enumerate(PFX): ax.text(k * 3.85 + 1.3, 61, f"$L$ = {K(L)}", ha="center", fontsize=25)
    h = [plt.Rectangle((0, 0), 1, 1, color=REST), plt.Rectangle((0, 0), 1, 1, color=OURS)]
    ax.legend(h, ["Full restart", "OutcomeServe"], loc="upper center", ncol=2); ax.set(xlabel="Progress at fault (descriptive; paired test is ΔT in (a))", ylabel="Fault to verified (s)"); ax.set_title("(b) Absolute recovery time (mean ± s.d., 20 runs)")
    fig.tight_layout(pad=.4, w_pad=1.2); save(fig, "rq2")

def anatomy():
    fig, ax = plt.subplots(figsize=(15.6, 2.75)); ax.grid(axis="y", visible=False)
    for y, (k, n) in enumerate((("outcomeserve", "OutcomeServe"), ("restart", "Full restart"))):
        a, f, z = d["anatomy"][k]
        for lo, hi, c in ((0, a, "#bdbdbd"), (a, f, "#e0a030"), (f, z, OURS if y == 0 else REST)): ax.barh(y, hi - lo, left=lo, color=c, height=.62, edgecolor="white", lw=2)
        ax.text(a / 2, y, "cold worker start", ha="center", va="center", fontsize=25); ax.text(z + .5, y, f"{z:.1f} s", va="center", fontsize=28, fontweight="bold")
        ax.text((f + z) / 2, y, f"repeat all 20 steps: {z - f:.1f} s" if y else f"{z - f:.1f} s", ha="center", va="center", color="white", fontsize=25 if y else 23)
    ax.barh(0, 1.4, left=33, color="#e0a030", height=.42); ax.text(34.9, 0, "= prefill + first token", fontsize=24, va="center")
    ax.set(yticks=[0, 1], yticklabels=["OutcomeServe", "Full restart"], xlim=(0, 54), ylim=(-.5, 1.5), xlabel="Seconds after the kill (16K, 90%, seed 6: the pair closest to the median)"); ax.set_title("(c) Where the time goes: one example pair")
    fig.tight_layout(pad=.4); save(fig, "anatomy")

def rq3():
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 4.35), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    for i, (L, h) in enumerate(sorted(d["H"].items(), key=lambda kv: int(kv[0]))):
        r = h["restart"]
        ax.bar(i, h["pct"], .62, color=PFX[int(L)], yerr=[[(h["H"] - h["ci"][0]) / r * 100], [(h["ci"][1] - h["H"]) / r * 100]], capsize=9, error_kw={"lw": 2.4, "capthick": 2.4})
        ax.text(i, h["pct"] + 3.0, f'{h["pct"]:.0f}%\n+{h["H"]:.1f} s', ha="center", fontsize=24, linespacing=1)
    ax.axhline(5, color=BAD, ls="--", lw=2.6); ax.text(2.36, 6.5, "5%\ntarget", color=BAD, fontsize=23, ha="left", va="bottom", linespacing=.95)
    ax.set(xticks=range(3), xticklabels=[K(L) for L in PFX], xlim=(-.5, 2.95), ylim=(0, 52), xlabel="Prefix length $L$", ylabel="Overhead vs. restart (%)"); ax.grid(axis="x", visible=False); ax.set_title("(a) Failure-free overhead $H$")
    ax = axes[1]; q = np.linspace(0, 1, 50); ax.axhline(0, color="black", lw=1.6)
    for L in PFX:
        for f, ls in ((.5, "--"), (.9, "-")):
            c, H = cell(L, f), d["H"][str(L)]["H"]
            ax.plot(q, q * c["S"] - (1 - q) * H, color=PFX[L], ls=ls, lw=3)
            ax.plot([c["q"]], [0], marker=MK[L], color=PFX[L], ms=13, mec="white", mew=1.6, zorder=5)
            yl = {2048: 8.5, 16384: 13, 8192: 17.5}[L]
            ax.plot([c["q"], c["q"]], [.6, yl - .9], color=PFX[L], lw=1.2, zorder=4)
            ax.text(c["q"], yl, f'{c["q"]:.2f}', ha="center", va="center", fontsize=20, color=PFX[L], fontweight="bold", zorder=6, bbox={"fc": "white", "ec": "none", "pad": 1.2})
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=PFX[L], lw=3, marker=MK[L], ms=11) for L in PFX] + [Line2D([], [], color="k", ls=s, lw=3) for s in ("--", "-")], [f"$L$ = {K(L)}" for L in PFX] + ["crash at 50%", "crash at 90%"], loc="upper right", ncol=2, columnspacing=1.0, fontsize=20, framealpha=1)
    ax.set(xlim=(0, 1), ylim=(-10, 38), xlabel="Assumed probability $q$ of one fault per task", ylabel="Expected saving (s)"); ax.set_title("(b) Break-even $q^*$ (markers)")
    fig.tight_layout(pad=.4, w_pad=1.2); save(fig, "rq3")

def model():
    fig, ax = plt.subplots(figsize=(8.6, 5.0)); lim = (-8, 26)
    ax.plot(lim, lim, color="black", ls="--", lw=1.8)
    m = d["model"]
    ax.scatter([c["measured_delta_t"] for c in m], [c["v1_delta_t"] for c in m], s=190, marker="X", color="#9a9a9a", label=f'v1: MAE {d["mae"]["v1_delta_t"]:.2f} s')
    ax.scatter([c["measured_delta_t"] for c in m], [c["v2_delta_t"] for c in m], s=190, marker="o", color=OURS, edgecolor="white", label=f'v2: MAE {d["mae"]["v2_delta_t"]:.2f} s')
    ax.set(xlim=lim, ylim=lim, xlabel=r"Measured $\Delta T$ (s)", ylabel=r"Predicted $\Delta T$ (s)"); ax.legend(loc="upper left"); ax.set_title("Cost model: predicted vs. measured, 9 cells")
    fig.tight_layout(pad=.4); save(fig, "model")

for f in (rq1, rq2, anatomy, rq3, model): f()
segno.make("https://github.com/lordphone/bonfire", error="m").save(str(OUT / "qr.svg"), scale=8, border=1, dark="#0b1f4b")
print(sorted(x.name for x in OUT.iterdir()))
