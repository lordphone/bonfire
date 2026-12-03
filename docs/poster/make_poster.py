"""Build poster.html (36 x 42 in, conference style, Times New Roman) from data.json and figs/. See build.sh."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "data.json").read_text())
NAVY, INK, G2 = "#001f5f", "#111", "#444"
def T(x, y, s, size=30, a="middle", w=400, fill=INK, st="normal"):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{a}" font-weight="{w}" fill="{fill}" font-style="{st}">{s}</text>'
def B(x, y, w, h, fill="#fff", stroke=G2, sw=2.5, r=10, dash=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {"stroke-dasharray=%r" % dash if dash else ""}/>'
def L(p, c=G2, sw=4, m="a", dash=""):
    return f'<path d="{p}" fill="none" stroke="{c}" stroke-width="{sw}" {"marker-end=%r" % f"url(#{m})" if m else ""} {"stroke-dasharray=%r" % dash if dash else ""}/>'
DEFS = "<defs>" + "".join(f'<marker id="{i}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>' for i, c in (("a", G2), ("r", "#c0392b"), ("b", "#1c5cab"))) + "</defs>"
svg = lambda w, h, *b: f'<svg viewBox="0 0 {w} {h}" width="100%">{DEFS}{"".join(b)}</svg>'

def motivation():
    b = []
    for x in (505, 1010): b.append(L(f"M{x} 10V440", "#999", 2, "", "7 6"))
    # (A)
    b += [T(245, 34, "(A) The ambiguous crash", 31, w=700), B(30, 60, 430, 62, "#eef4fb"), T(245, 101, "agent: decrement(item-a, 2)"),
          L("M245 122V168"), B(30, 170, 430, 62, "#e7f4e4"), T(245, 211, "tool service commits"), L("M245 232V290", "#c0392b", 4, "r", "10 7"),
          T(268, 272, "✕ crash", 32, "start", 700, "#c0392b"), B(30, 292, 430, 62, "#fdeeee", "#c0392b", 2.5, 10, "9 6"), T(245, 333, "result never recorded", fill="#c0392b"),
          T(245, 404, "Did it happen?", 36, w=700)]
    # (B)
    b += [T(757, 34, "(B) Existing recovery", 31, w=700)]
    for i, (n, e) in enumerate((("Restart", "repeats earlier effects"), ("Retry", "may apply it twice"), ("Checkpoint", "pending call unresolved"))):
        y = 60 + i * 112
        b += [B(530, y, 455, 94, "#f6f6f6"), T(552, y + 40, n, 32, "start", 700), T(552, y + 76, e, 29, "start"), T(962, y + 62, "✕", 46, "end", 700, "#c0392b")]
    b += [T(757, 430, "and the KV cache may be lost", 30, st="italic")]
    # (C)
    b += [T(1262, 34, "(C) OutcomeServe", 31, w=700), B(1060, 60, 405, 62, "#dbe9f9", "#1c5cab"), T(1262, 101, "query the same op ID", w=700), L("M1262 122V150")]
    for i, (n, e, f) in enumerate((("COMMITTED", "reuse result", "#e7f4e4"), ("NOT_COMMITTED", "submit once", "#e7f4e4"), ("UNKNOWN", "abstain", "#fff3d6"))):
        y = 152 + i * 80
        b += [B(1030, y, 465, 68, f), T(1044, y + 44, n, 25, "start", 700), T(1446, y + 44, e, 27, "end"), T(1484, y + 47, "✓", 34, "end", 700, "#2e7d32")]
    b += [T(1262, 430, "then replay committed tokens", 30, st="italic")]
    return svg(1500, 445, *b)

def flow():
    b = [T(0, 30, "(A) One step and its fault points", 31, "start", 700)]
    bx = (("Generate", "real tokens", "#f5f5f5"), ("PREPARE", "op ID + call + tokens", "#dbe9f9"), ("Execute", "effect + ID, atomic", "#f5f5f5"), ("COMMIT", "result + full context", "#dbe9f9"))
    for i, (n, e, f) in enumerate(bx):
        x = 4 + i * 384
        b += [B(x, 92, 300, 112, f), T(x + 150, 142, n, 35, w=700), T(x + 150, 182, e, 28)]
        if i < 3: b += [L(f"M{x+302} 148H{x+380}")]
    for k, fx in enumerate((276, 730, 1114, 1476)):
        b += [L(f"M{fx} 72V224", "#c0392b", 4, "", "10 7"), T(fx, 62, f"F{k+1}", 32, w=700, fill="#c0392b")]
    b += [T(276, 256, "no prepare", 28, st="italic", fill="#444"), T(730, 256, "prepared, unsent", 28, st="italic", fill="#444"), T(1114, 256, "tool committed", 28, st="italic", fill="#444"), T(1498, 256, "context committed", 28, "end", st="italic", fill="#444")]
    return svg(1500, 266, *b)

def arch():
    b = [T(0, 30, "(B) System: tools, log and runner survive the loss of the worker", 31, "start", 700)]
    b += [B(0, 60, 1500, 92, "#fbf3e6"), T(750, 100, "Supervisor", 34, w=700), T(750, 136, "SIGKILL fault injection · cold worker replacement · owner-epoch fencing · telemetry", 28)]
    for x, n, e1, e2, f in ((0, "vLLM worker", "Qwen3-4B, RTX 5090", "disposable KV cache", "#f5f5f5"), (520, "Recovering runner", "reconcile · replay · abstain", "fault barriers", "#dbe9f9"), (1060, "Tool service", "dedup · fingerprint · query", "fences old epochs", "#e7f4e4")):
        b += [B(x, 206, 440, 138, f), T(x + 220, 250, n, 34, w=700), T(x + 220, 290, e1, 28), T(x + 220, 326, e2, 28)]
    b += [L("M220 154V200"), L("M740 154V200"), L("M1280 154V200"), '<path d="M446 275H514" stroke="#444" stroke-width="4" marker-start="url(#a)" marker-end="url(#a)"/>', '<path d="M966 275H1054" stroke="#444" stroke-width="4" marker-start="url(#a)" marker-end="url(#a)"/>',
          T(480, 262, "tokens", 24), T(1010, 262, "op ID", 24), L("M740 346V396"), B(330, 400, 820, 96, "#eef4fb", "#1c5cab"), T(740, 440, "Durable log (append-only)", 34, w=700), T(740, 478, "committed prefix = exact token IDs, never re-tokenized", 28),
          L("M1150 448H1230V350", "#777", 3, "", "8 6"), T(1490, 440, "independent oracles", 26, "end", st="italic", fill="#444"), T(1490, 474, "read both", 26, "end", st="italic", fill="#444")]
    return svg(1500, 505, *b)

def gpu_table():
    out = ""
    for Lx in (2048, 8192, 16384):
        for j, f in enumerate((.1, .5, .9)):
            c = next(c for c in d["cells"] if c["L"] == Lx and c["f"] == f); h = d["H"][str(Lx)]
            n = lambda v: f"{v:+.1f}".replace("-", "−")
            q = "–" if c["q"] is None else f'{c["q"]:.2f}'
            first = f'<td rowspan="3" class="g">{Lx // 1024}K</td>' if j == 0 else ""
            last = f'<td rowspan="3">{h["H"]:.1f} [{h["ci"][0]:.1f}, {h["ci"][1]:.1f}]</td>' if j == 0 else ""
            bold = ' class="b"' if c["dt"] > 0 else ""
            out += f'<tr{" class=t" if j == 0 else ""}>{first}<td>{f:.0%}</td><td{bold}>{n(c["dt"])} [{n(c["ci"][0])}, {n(c["ci"][1])}]</td><td{bold}>{n(c["S"])}</td>{last}<td>{q}</td></tr>'
    return f'<table class="bt gp"><tr><th>Prefix</th><th>Progress</th><th>Δ<i>T</i> (s) [95% CI]</th><th><i>S</i> mean (s)</th><th><i>H</i> (s) [95% CI]</th><th><i>q</i>*</th></tr>{out}</table>'

def outcome_table():
    """Columns and row order of the report's RQ1 table; unsafe retries equal duplicate effects (two-oracle check)."""
    rows = ""
    for k, n in (("outcomeserve", "OutcomeServe"), ("restart", "Full restart"), ("naive_retry", "Naive retry"), ("transcript_checkpoint", "Transcript checkpoint")):
        r = d["rq1"][k]; cls = ' class="b"' if k == "outcomeserve" else ""
        rows += f'<tr{cls}><td>{n}</td><td>{r["completed"]}</td><td>{r.get("abstained", 0)}</td><td>{r.get("unsafe", 0)}</td><td>{r["dup"]}</td><td>{r["dup"]}</td></tr>'
    return f'<table class="bt"><tr><th>Method</th><th>Completed</th><th>Abstained</th><th>Unsafe</th><th>Dup. effects</th><th>Unsafe retries</th></tr>{rows}</table>'

panel = lambda title, body, cls="": f'<section class="{cls}"><h2>{title}</h2><div class="in">{body}</div></section>'
li = lambda s: f'<p class="li"><span>➢</span>{s}</p>'
fig = lambda n: f'<img src="figs/{n}.svg">'
rq1_key = '<div class="kk"><span><i style="background:#e4eef8;color:#2f7fb8">✓</i>all 9 correct</span><span><i style="background:#fbe1df;color:#c9403a">✕</i>duplicate effect</span><span><i style="background:#fdf1d2;color:#c98a00;font-weight:700">!</i>missed abstention</span><span><i style="background:none;border-bottom:7px solid #111;height:22px;width:46px;vertical-align:middle"></i>abstention required</span></div>'
left = [
 panel("Motivation", li("LLM agents call tools that <b>change the real world</b>. After a crash, a call whose result was never recorded is a hazard: retrying may apply it twice, and skipping may lose it.") + motivation()
   + li("<b>OutcomeServe recovers both halves together</b>: the <b>outcome</b> of every tool call, and the <b>model context</b> lost with the KV cache.")),
 panel("Guarantees and Measurements", li("<b>Invariant.</b> Each completed step appears once in the committed context and matches one tool outcome; no non-idempotent effect twice; nothing after a halt.")
   + li("<b>Abstain</b> = halt durably, by fixed rule and not by model judgment, when a pending call’s outcome is unknown: safe, but the task is left unfinished.")
   + li("<b>When does recovery pay?</b> Primary saving, whole-task saving and failure-free overhead, at prefix <i>L</i> and progress <i>f</i>:")
   + '<div class="eq">Δ<i>T</i>(<i>L</i>, <i>f</i>) = <i>T</i><sub>restart</sub> − <i>T</i><sub>resume</sub> &nbsp;(fault → verified) <br> <i>S</i> = whole-task Δ with one crash, &nbsp; <i>H</i> = whole-task overhead with none<br>E[saving] = <i>qS</i> − (1 − <i>q</i>)<i>H</i> &nbsp; ⇒ &nbsp; <i>q</i>* = <i>H</i> / (<i>H</i> + <i>S</i>)</div>'
   + '<table class="bt sm"><tr><th></th><th>Correctness (RQ1)</th><th>Performance (RQ2, RQ3)</th></tr><tr><td><b>Runs</b></td><td>558: 62 fault cells × 3 lengths × 3 seeds</td><td>480 runs: 180 pairs with a kill, 60 fault-free</td></tr><tr><td><b>Platform</b></td><td>CPU, scripted traces</td><td>RTX 5090, vLLM 0.32.0, Qwen3-4B, APC off</td></tr><tr><td><b>Judged by</b></td><td>business, protocol, decision oracles</td><td>verified completion; paired bootstrap CIs for Δ<i>T</i>, <i>H</i></td></tr></table>'),
 panel("RQ2: Recovery Cost on a Real GPU <span class=hint>(after RQ1 →)</span>", li("<b>The later the fault, the bigger the win</b>: resume finished <b>1.7–22.9 s sooner</b> than restart after a kill at 50% or 90% progress, but <b>0.9–5.1 s later</b> at 10%, with little work to save.") + fig("rq2") + fig("anatomy") + gpu_table()
   + li("Both methods first wait <b>19.5–19.9 s</b> for a cold worker; re-prefill plus one decode takes <b>0.4–1.5 s</b>. In the spike, a runner crash with a live worker resumed in <b>81 ms</b> with APC (633 ms without).")),
]
right = [
 panel("OutcomeServe: Prepare, Reconcile, Commit or Abstain", li("A call is <b>prepared under a stable operation ID</b> before dispatch, <b>reconciled by query</b> after a crash, and <b>committed atomically</b> with the exact model tokens.") + flow()
   + '<table class="bt sm f"><tr><td><b>F1</b></td><td>discard partial output; regenerate from the committed prefix</td></tr><tr><td><b>F2, F3</b></td><td>query the op ID: not committed → submit once · committed → reuse · unknown → abstain</td></tr><tr><td><b>F4</b></td><td>continue with the next step</td></tr></table>' + arch()),
 panel("RQ1: Correctness Across Fault Boundaries", li("<b>153 of 153</b> runs correct: <b>126 completed, 27 safely abstained</b>, zero duplicate effects. The baselines were unsafe in 126, 63 and 45 of 135 runs, and none abstained when required.") + rq1_key + fig("rq1") + '<p class="cap">62 fault cells × 3 lengths × 3 seeds; all 9 runs per cell agree. A test of mechanisms, not a failure rate.</p>' + outcome_table()
   + li("<b>Mechanisms, not an ablation:</b> only <b>reconciliation</b> under a stable ID closed the window between a tool commit and its acknowledgment, and only <b>abstention</b> handled the unqueryable tool. In 9 of 27 abstentions the call was never sent, which durable state cannot reveal.")),
 panel("RQ3: The Price of Durability", li("Durability slows fault-free tasks by <b>25–32%</b>, above our 5% target, so resuming pays off on average only if <b>29–37%</b> of tasks fail late or <b>55–65%</b> midway (at most one fault per task).") + fig("rq3") + li("<b>Correctness first:</b> today OutcomeServe buys safe outcomes at every tested fault boundary, and time only when crashes are frequent. Resume never pays off at 10% progress, where <i>S</i> &lt; 0.")),
]
bottom = panel("Analysis and Takeaways", f'<div class="b3"><div>{fig("model")}</div><div>'
   + li("<b>A post-hoc cost model.</b> Logging costs about <b>19 ms + 22 µs per committed token</b> per step, fit to fault-free runs only and revised after v1 missed (MAE 2.38 s). v2 predicts Δ<i>T</i> within <b>0.40 s on average</b> (max 0.78 s), including the losses at 10%; whole-task <i>S</i> error 0.56 s.")
   + li("<b>Likely sources</b> (not timed): each commit writes the full prefix; each append reloads stored records. Logging only new tokens: <i>H</i> at 16K <b>7.9 → ~0.4 s</b> (model).")
   + li("<b>Two oracles agree:</b> duplicates in tool state equal unsafe retries in the trace (270, 54, 36). All 497 retained GPU directories rechecked; 480 selected runs entered the paired analysis. Run plan fixed in advance.")
   + "</div><div>" + li("<b>Takeaway:</b> reconciling or abstaining left zero duplicates in every fault we tested. Next: incremental logging, component timing, a warm standby.")
   + li("<b>Limits:</b> one GPU and 4B model; on GPU, worker kills only, timed against restart only; one task at a time, no parallel tool calls; scripted, constrained requests; simple baselines; <i>H</i> at 8K less precise than planned. Not a general guarantee.")
   + li("<b>Related:</b> Temporal, AWS durable functions, Stripe (durable execution, idempotency); NVIDIA Dynamo (token replay); DéjàVu (KV-cache replication). Abstention by the <i>agent</i>: Luo et al.; Liu et al. (2026). No direct comparison.") + "</div></div>", "wide")
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>OutcomeServe poster</title><style>
@page{{size:36in 42in;margin:0}}*{{box-sizing:border-box}}html,body{{margin:0;background:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
body{{width:36in;height:42in;font-family:"Times New Roman",Times,serif;color:{INK};font-size:38px;line-height:1.17;display:flex;flex-direction:column;overflow:hidden;padding:34px 70px 30px}}
svg text{{font-family:"Times New Roman",Times,serif}}svg,img{{display:block;width:100%}}
header{{display:grid;grid-template-columns:470px 1fr 470px;align-items:center;border-bottom:6px solid {NAVY};padding-bottom:14px;margin-bottom:6px}}
.qr{{width:210px;text-align:center;font-size:30px;color:{NAVY};font-weight:700}}.qr div{{margin-top:4px}}header img{{width:210px;border:4px solid {NAVY};border-radius:22px;padding:8px}}h1{{font-size:104px;line-height:1.04;margin:0;text-align:center;font-weight:700}}
.sub{{font-size:60px;text-align:center;font-weight:700;margin-top:4px}}.by{{font-size:50px;text-align:center;margin-top:8px}}.by b{{margin:0 26px}}.course{{display:flex;justify-content:flex-end;align-items:center}}header .course img{{width:200px;border:none;border-radius:0;padding:0}}
.cols{{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:54px;min-height:0}}.col{{display:flex;flex-direction:column;justify-content:space-between}}
section{{border:5px solid {NAVY};border-radius:18px;margin-top:32px;padding:0 26px 9px}}h2{{width:max-content;max-width:94%;margin:-32px auto 8px;background:{NAVY};color:#fff;font-size:50px;line-height:1;padding:9px 44px 11px;font-weight:700;text-align:center}}
.kk{{display:flex;justify-content:center;gap:44px;font-size:33px;margin:4px 0}}.kk i{{display:inline-block;width:42px;height:42px;line-height:42px;text-align:center;font-style:normal;margin-right:12px;font-size:32px}}.cap{{font-size:32px;line-height:1.15;text-align:center;font-style:italic;margin:2px 0 6px}}.li{{margin:5px 0;padding-left:50px;position:relative}}.li span{{position:absolute;left:0;top:0}}
.eq{{text-align:center;font-size:40px;line-height:1.36;margin:6px 0 10px}}sub{{font-size:.7em}}
.bt{{border-collapse:collapse;width:100%;font-size:34px;line-height:1.14;border-top:4px solid #111;border-bottom:4px solid #111;margin:8px 0}}.bt th{{border-bottom:2.5px solid #111;padding:5px 8px;font-weight:700}}.bt td{{padding:3px 8px;text-align:center}}.bt td:first-child{{text-align:left}}.bt tr.t td{{border-top:1.5px solid #888}}.b,.b td{{font-weight:700}}.gp td,.gp td:first-child{{text-align:center}}.sm td{{text-align:left;padding:5px 8px}}.f td:first-child{{white-space:nowrap}}.g{{font-weight:700;text-align:center!important}}
.hint{{font-size:32px;font-weight:400;font-style:italic}}.b3{{display:grid;grid-template-columns:900px 1fr 1fr;gap:34px;align-items:center}}.wide{{margin-top:38px}}
</style></head><body><header><div class="qr"><img src="figs/qr.svg"><div>Paper &amp; code</div></div><div><h1>OutcomeServe</h1><div class="sub">Crash-Consistent Recovery for Long-Horizon Agentic LLM Serving</div><div class="by"><b>Mingye Shirley Li</b><b>Lordphone Wen</b><b>Victoria Zhu</b></div></div><div class="course"><img src="figs/cmu-logo.png" alt="Carnegie Mellon University"></div></header>
<div class="cols"><div class="col">{"".join(left)}</div><div class="col">{"".join(right)}</div></div>{bottom}</body></html>'''
(HERE / "poster.html").write_text(html, encoding="utf-8")
