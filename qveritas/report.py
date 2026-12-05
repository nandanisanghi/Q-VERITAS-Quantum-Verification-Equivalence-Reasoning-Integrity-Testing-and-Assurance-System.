"""Self-contained HTML and Markdown rendering of verification and benchmark reports."""
from __future__ import annotations

import html
import json

CSS = """
:root{--bg:#0f1419;--panel:#161d25;--ink:#e6edf3;--mute:#8b98a5;--line:#26313d;--ok:#3fb950;--bad:#f85149;
--warn:#d29922;--acc:#58a6ff;--font:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
@media (prefers-color-scheme:light){:root{--bg:#f6f8fa;--panel:#fff;--ink:#1f2328;--mute:#59636e;--line:#d1d9e0;
--ok:#1a7f37;--bad:#cf222e;--warn:#9a6700;--acc:#0969da}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--font)}
main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:28px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
.mute{color:var(--mute)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:10px 0}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-weight:600;font-size:12px;border:1px solid}
.pass,.VERIFIED,.equivalent{color:var(--ok);border-color:var(--ok)}.fail,.FAILED,.not_equivalent,.SPEC_INVALID{color:var(--bad);border-color:var(--bad)}
.inconclusive,.INCONCLUSIVE,.error,.unknown,.probably_equivalent,.skipped{color:var(--warn);border-color:var(--warn)}
.big{font-size:16px;padding:4px 14px}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}code,pre{font:12px/1.45 ui-monospace,Consolas,monospace}
pre{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:10px;overflow:auto;max-height:340px}
.levels{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.lv{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px}
.lv b{display:block;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em;margin-bottom:6px}
details summary{cursor:pointer;color:var(--acc)}svg text{fill:var(--mute);font:11px var(--font)}
@media(max-width:760px){.levels{grid-template-columns:1fr 1fr}}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _badge(s, big=False) -> str:
    return f'<span class="badge {_e(s)}{" big" if big else ""}">{_e(s)}</span>'


def _bars(dist: dict, title: str, width=460) -> str:
    items = sorted(dist.items(), key=lambda t: -float(t[1]))[:16]
    if not items:
        return ""
    h = 22 * len(items) + 24
    rows = []
    for i, (k, v) in enumerate(items):
        w = max(1, float(v) * (width - 150))
        y = 18 + i * 22
        rows.append(f'<text x="0" y="{y + 12}">|{_e(k)}&gt;</text><rect x="90" y="{y}" width="{w:.1f}" height="15" '
                    f'rx="2" fill="var(--acc)"/><text x="{96 + w:.1f}" y="{y + 12}">{float(v):.4f}</text>')
    return (f'<svg width="{width}" height="{h}" role="img" aria-label="{_e(title)}"><text x="0" y="11">{_e(title)}</text>'
            + "".join(rows) + "</svg>")


def verification_html(report: dict) -> str:
    c = report["circuit"]
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Q-VERITAS report: {_e(c['name'])}</title><style>{CSS}</style></head><body><main>",
             f"<h1>Q-VERITAS verification report {_badge(report['verdict'], True)}</h1>",
             f"<div class='mute'>{_e(c['name'])} &middot; {c['num_qubits']} qubits &middot; {c['num_gates']} gates &middot; "
             f"depth {c['depth']} &middot; {_e(report['timestamp'])} &middot; {report['time']:.3f}s</div>"]
    s = report["summary"]
    parts.append(f"<div class='panel'>{s['passed']}/{s['checks']} checks passed &middot; {s['counterexamples']} counterexample(s)"
                 f" &middot; {s['certificates_valid']}/{s['certificates']} certificates independently validated</div>")
    parts.append("<div class='levels'>")
    names = {"specification": "1 Specification", "state": "2 State", "transformation": "3 Transformation",
             "measurement": "4 Measurement", "counterexamples": "5 Counterexamples"}
    for lv, label in names.items():
        st = report["level_status"].get(lv, "skipped")
        cls = "fail" if "found" in str(st) else ("pass" if st == "none" else st)
        parts.append(f"<div class='lv'><b>{label}</b><span class='badge {_e(cls)}'>{_e(st)}</span></div>")
    parts.append("</div>")
    for lv, label in names.items():
        fs = report["levels"].get(lv, [])
        if not fs:
            continue
        parts.append(f"<h2>{label}</h2><table><tr><th>Status</th><th>Property</th><th>Finding</th><th>Method</th>"
                     f"<th>Evidence</th><th class='num'>Time</th></tr>")
        charts = []
        for f in fs:
            prop = f"#{f['property_index']} {f['property_type']}" if f["property_index"] is not None else (f["property_type"] or "")
            parts.append(f"<tr><td>{_badge(f['status'])}</td><td>{_e(prop)}</td><td>{_e(f['message'])}"
                         + _details(f.get("data")) + f"</td><td><code>{_e(f['method'])}</code></td><td>{_e(f['evidence'])}</td>"
                         f"<td class='num'>{f['time'] * 1000:.1f} ms</td></tr>")
            d = f.get("data") or {}
            if lv == "measurement" and isinstance(d.get("actual"), dict):
                charts.append(_bars(d["actual"], f"measured distribution (input {d.get('input', '')})"))
            if lv == "counterexamples":
                w = d.get("witness") or {}
                if isinstance(w.get("expected_distribution"), dict):
                    charts.append(_bars(w["expected_distribution"], "reference output"))
                    charts.append(_bars(w["actual_distribution"], "implementation output"))
        parts.append("</table>")
        if charts:
            parts.append("<div class='panel'>" + "".join(charts) + "</div>")
    if report.get("certificates"):
        parts.append("<h2>Proof certificates</h2><table><tr><th>Subject</th><th>Claim</th><th>Kind</th><th>Formal</th><th>Check</th></tr>")
        for cc in report["certificates"]:
            cert = cc["certificate"]
            parts.append(f"<tr><td>{_e(cc['subject'])}</td><td>{_badge(cert['claim'])}</td><td><code>{_e(cert['evidence']['kind'])}</code></td>"
                         f"<td>{'yes' if cert['evidence'].get('formal') else 'no'}</td><td>{_badge('pass' if cc['check'].get('valid') else 'fail')} "
                         f"<span class='mute'>{_e(cc['check'].get('reason', ''))}</span></td></tr>")
        parts.append("</table>")
    if report.get("specification"):
        parts.append("<h2>Specification</h2><pre>" + _e(json.dumps(report["specification"], indent=2)) + "</pre>")
    parts.append("</main></body></html>")
    return "".join(parts)


def _details(data) -> str:
    if not data:
        return ""
    slim = {k: v for k, v in data.items() if k not in ("attempts",)} if isinstance(data, dict) else data
    txt = json.dumps(slim, indent=1, default=str)
    if len(txt) > 6000:
        txt = txt[:6000] + "\n..."
    return f"<details><summary>details</summary><pre>{_e(txt)}</pre></details>"


def verification_markdown(report: dict) -> str:
    c = report["circuit"]
    lines = [f"# Q-VERITAS report: {c['name']} — **{report['verdict']}**", "",
             f"{c['num_qubits']} qubits, {c['num_gates']} gates, depth {c['depth']}; {report['time']:.3f}s", "",
             "| Level | Status |", "|---|---|"]
    for lv, st in report["level_status"].items():
        lines.append(f"| {lv} | {st} |")
    for lv, fs in report["levels"].items():
        if fs:
            lines += ["", f"## {lv}", ""]
            for f in fs:
                lines.append(f"- **{f['status']}** {f['message']} _(method: {f['method'] or '-'}, evidence: {f['evidence'] or '-'})_")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ benchmark
def _fmt(v, pct=False):
    if v is None:
        return "–"
    if pct:
        return f"{100 * v:.1f}%"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _line_chart(rows, xkey, methods, title, width=520, height=240, log=True):
    import math
    pts = {m: [(r[xkey], r["results"][m]["time"]) for r in rows if r["results"].get(m)] for m in methods}
    allv = [t for v in pts.values() for _, t in v]
    if not allv:
        return ""
    xs = [r[xkey] for r in rows]
    x0, x1 = min(xs), max(xs)
    lo, hi = max(min(allv), 1e-4), max(allv)
    f = (lambda v: math.log10(max(v, 1e-4))) if log else (lambda v: v)
    y0, y1 = f(lo), f(hi) + 1e-9
    L, R, T, B = 50, 120, 20, 30
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (width - L - R)  # noqa: E731
    sy = lambda v: T + (1 - (f(v) - y0) / ((y1 - y0) or 1)) * (height - T - B)  # noqa: E731
    colors = ["#2f81f7", "#3fb950", "#d29922", "#a371f7", "#f85149", "#39c5cf", "#db61a2", "#8b98a5"]
    out = [f'<svg width="{width}" height="{height}" role="img" aria-label="{_e(title)}"><text x="{L}" y="12">{_e(title)}</text>',
           f'<line x1="{L}" y1="{height - B}" x2="{width - R}" y2="{height - B}" stroke="var(--line)"/>',
           f'<line x1="{L}" y1="{T}" x2="{L}" y2="{height - B}" stroke="var(--line)"/>',
           f'<text x="{L - 4}" y="{T + 8}" text-anchor="end">{hi:.3g}s</text><text x="{L - 4}" y="{height - B}" text-anchor="end">{lo:.2g}s</text>']
    for x in xs:
        out.append(f'<text x="{sx(x):.1f}" y="{height - B + 14}" text-anchor="middle">{x}</text>')
    for i, (m, p) in enumerate(pts.items()):
        if not p:
            continue
        col = colors[i % len(colors)]
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(t):.1f}" for j, (x, t) in enumerate(p))
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
        for x, t in p:
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(t):.1f}" r="2.5" fill="{col}"><title>{_e(m)}: {t:.4f}s</title></circle>')
        lx, lt = p[-1]
        out.append(f'<text x="{sx(lx) + 6:.1f}" y="{sy(lt) + 4:.1f}" style="fill:{col}">{_e(m)}</text>')
    out.append("</svg>")
    return "".join(out)


def benchmark_html(result: dict, scal: dict | None = None, meta: dict | None = None) -> str:
    met = result["metrics"]
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Q-VERITAS benchmark</title><style>{CSS}</style></head><body><main>",
             "<h1>Q-VERITAS evaluation</h1>"]
    if meta:
        parts.append(f"<div class='mute'>{_e(meta)}</div>")
    rows = result["rows"]
    parts.append(f"<div class='panel'>{len(rows)} circuit pairs &middot; {sum(r['truth'] for r in rows)} equivalent, "
                 f"{sum(not r['truth'] for r in rows)} inequivalent (ground truth from dense unitaries). Positive = reported bug.</div>")
    parts.append("<h2>Per-method metrics</h2><table><tr><th>Method</th><th class='num'>Applicable</th><th class='num'>Decided</th>"
                 "<th class='num'>Accuracy</th><th class='num'>FPR</th><th class='num'>FNR</th><th class='num'>Inconclusive</th>"
                 "<th class='num'>Mean time</th><th class='num'>p95</th><th class='num'>Cex success</th><th class='num'>Cert valid</th>"
                 "<th class='num'>Max qubits</th><th class='num'>Max gates</th></tr>")
    for m, v in met.items():
        parts.append(f"<tr><td><code>{_e(m)}</code></td><td class='num'>{v['applicable']}</td><td class='num'>{v['decided']}</td>"
                     f"<td class='num'>{_fmt(v['accuracy'], True)}</td><td class='num'>{_fmt(v['false_positive_rate'], True)}</td>"
                     f"<td class='num'>{_fmt(v['false_negative_rate'], True)}</td><td class='num'>{v['inconclusive']}</td>"
                     f"<td class='num'>{_fmt(v['mean_time'])}s</td><td class='num'>{_fmt(v['p95_time'])}s</td>"
                     f"<td class='num'>{_fmt(v['counterexample_success'], True)}</td><td class='num'>{_fmt(v['certificate_validation_rate'], True)}</td>"
                     f"<td class='num'>{v['max_verified_qubits']}</td><td class='num'>{v['max_verified_gates']}</td></tr>")
    parts.append("</table>")
    if scal:
        parts.append("<h2>Scalability</h2><div class='panel'>"
                     + _line_chart(scal["width"], "num_qubits", scal["methods"], "verification time vs qubits (log scale)")
                     + _line_chart(scal["depth"], "layers", scal["methods"], "verification time vs depth layers, 8 qubits (log)")
                     + "</div>")
        for key, label, xk in (("width", "Width sweep", "num_qubits"), ("depth", "Depth sweep", "layers")):
            parts.append(f"<table><tr><th>{label}</th><th class='num'>gates</th>" + "".join(f"<th class='num'>{_e(m)}</th>" for m in scal["methods"]) + "</tr>")
            for r in scal[key]:
                cells = []
                for m in scal["methods"]:
                    x = r["results"].get(m)
                    cells.append("<td class='num'>–</td>" if not x else
                                 f"<td class='num'>{x['time']:.3f}s {'✓' if x['correct'] else ('?' if x['verdict'] in ('unknown',) else '✗')}</td>")
                parts.append(f"<tr><td>{r[xk]}</td><td class='num'>{r['gates_a']}</td>{''.join(cells)}</tr>")
            parts.append("</table>")
    by_kind: dict = {}
    for r in rows:
        k = (r["construction"], r["kind"])
        res = r["results"].get("portfolio")
        if not res:
            continue
        ok = (res["verdict"] == "not_equivalent") != r["truth"] and res["verdict"] != "unknown"
        a = by_kind.setdefault(k, [0, 0])
        a[0] += ok
        a[1] += 1
    if by_kind:
        parts.append("<h2>Portfolio accuracy by construction</h2><table><tr><th>Construction</th><th>Kind</th><th class='num'>Correct</th></tr>")
        for (c, k), (ok, tot) in sorted(by_kind.items()):
            parts.append(f"<tr><td>{_e(c)}</td><td>{_e(k)}</td><td class='num'>{ok}/{tot}</td></tr>")
        parts.append("</table>")
    parts.append("</main></body></html>")
    return "".join(parts)
