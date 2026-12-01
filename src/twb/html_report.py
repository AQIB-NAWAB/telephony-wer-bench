"""Self-contained interactive dark lab-report HTML generator (zero external CDN dependencies)."""

from __future__ import annotations

import html
import json


def _safe_json_for_script(data: object) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` tag."""
    return json.dumps(data, separators=(",", ":")).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _ms(stat: dict | None, key: str = "p50_ms") -> str:
    if not stat or stat.get(key) is None:
        return "n/a"
    return f"{stat[key]:.0f} ms"


_PALETTE = ["#2fbfa0", "#61afef", "#e5c07b", "#e06c75", "#c678dd", "#56b6c2"]


def _render_pareto_svg_inner(report: dict) -> str:
    """Pre-render the initial inline SVG WER-vs-latency Pareto scatter plot server-side."""
    providers = list((report.get("providers") or {}).keys())
    cond_order = report.get("condition_order") or []
    prov_color = {p: _PALETTE[i % len(_PALETTE)] for i, p in enumerate(providers)}
    pts: list[dict] = []
    for pname in providers:
        p = report["providers"][pname]
        for cname in cond_order:
            c = p.get("conditions", {}).get(cname)
            if not c:
                continue
            stat = c.get("final_latency_after_speech_end") or c.get("time_to_first_partial")
            if not stat or stat.get("p50_ms") is None:
                continue
            pts.append(
                {
                    "provider": pname,
                    "condition": cname,
                    "wer": c["wer"] * 100.0,
                    "lat": float(stat["p50_ms"]),
                }
            )
    w, h, ml, mr, mt, mb = 860, 360, 64, 30, 28, 50
    pw, ph = w - ml - mr, h - mt - mb
    if not pts:
        return (
            f'<text x="{w / 2:.0f}" y="{h / 2:.0f}" text-anchor="middle" '
            'fill="#8b9691" font-size="13">No latency measurements available.</text>'
        )

    for p in pts:
        p["opt"] = not any(
            q["wer"] <= p["wer"] and q["lat"] <= p["lat"] and (q["wer"] < p["wer"] or q["lat"] < p["lat"])
            for q in pts
        )
    lats = [p["lat"] for p in pts]
    wers = [p["wer"] for p in pts]
    min_x = max(0.0, min(lats) * 0.85)
    max_x = max(lats) * 1.12 or 100.0
    min_y = 0.0
    max_y = max(max(wers), 5.0) * 1.15

    def sx(x: float) -> float:
        return ml + ((x - min_x) / max(max_x - min_x, 1e-6)) * pw

    def sy(y: float) -> float:
        return mt + ph - ((y - min_y) / max(max_y - min_y, 1e-6)) * ph

    parts: list[str] = []
    for i in range(5):
        yv = min_y + (max_y - min_y) * (i / 4)
        yy = sy(yv)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#243038" stroke-width="1"/>')
        parts.append(
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#8b9691" font-size="11" class="mono">{yv:.1f}%</text>'
        )
        xv = min_x + (max_x - min_x) * (i / 4)
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h - mb}" stroke="#1c262d" stroke-width="1"/>')
        parts.append(
            f'<text x="{xx:.1f}" y="{h - mb + 18}" text-anchor="middle" fill="#8b9691" font-size="11" class="mono">{round(xv)} ms</text>'
        )
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" stroke="#3b4a54" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{h - mb}" x2="{w - mr}" y2="{h - mb}" stroke="#3b4a54" stroke-width="1.2"/>')
    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 12}" text-anchor="middle" fill="#8b9691" font-size="12">'
        "Final latency after speech end p50 (ms) ← faster</text>"
    )
    parts.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#8b9691" font-size="12" '
        f'transform="rotate(-90 18 {mt + ph / 2:.1f})">WER (%) ← more accurate</text>'
    )
    frontier = sorted((p for p in pts if p["opt"]), key=lambda p: (p["lat"], p["wer"]))
    if len(frontier) >= 2:
        poly = " ".join(f"{sx(p['lat']):.1f},{sy(p['wer']):.1f}" for p in frontier)
        parts.append(
            f'<polyline points="{poly}" fill="none" stroke="#2fbfa0" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.85"/>'
        )
    for p in pts:
        cx, cy = sx(p["lat"]), sy(p["wer"])
        col = prov_color[p["provider"]]
        r = 6.5 if p["opt"] else 5.0
        stroke = "#e7ece8" if p["opt"] else col
        sw = 1.8 if p["opt"] else 1.0
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" fill-opacity="{0.95 if p["opt"] else 0.65}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )
    lx = float(ml + 12)
    for pname in providers:
        parts.append(f'<circle cx="{lx:.1f}" cy="14" r="4.5" fill="{prov_color[pname]}"/>')
        parts.append(f'<text x="{lx + 9:.1f}" y="18" fill="#e7ece8" font-size="11.5" class="mono">{_esc(pname)}</text>')
        lx += max(110.0, len(pname) * 7.6 + 26.0)
    return "".join(parts)


_CSS = """
:root {
  --page: #10161c;
  --panel: #171e26;
  --panel-alt: #131a21;
  --ink: #e7ece8;
  --muted: #8b9691;
  --line: #2a353c;
  --accent: #2fbfa0;
  --accent-dim: #1a7a68;
  --code-bg: #0c1116;
  --err: #e06c75;
  --warn: #e5c07b;
  --ins: #61afef;
  --sub-bg: rgba(229, 192, 123, 0.16);
  --del-bg: rgba(224, 108, 117, 0.18);
  --ins-bg: rgba(97, 175, 239, 0.18);
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  font-size: 15px;
  line-height: 1.55;
  border-top: 3px solid var(--accent);
}
.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  font-variant-numeric: tabular-nums;
}
.wrap { max-width: 1180px; margin: 0 auto; padding: 0 22px; }
header.top {
  background: var(--code-bg);
  border-bottom: 1px solid var(--line);
  padding: 18px 0;
}
.head-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 14px;
}
.kicker {
  font-size: 11px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  margin: 0 0 6px;
}
h1 { font-size: 26px; font-weight: 600; margin: 0; letter-spacing: -0.02em; }
h2 { font-size: 18px; font-weight: 600; margin: 0 0 12px; letter-spacing: -0.01em; }
.meta-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
  background: var(--panel);
  border: 1px solid var(--line);
  padding: 4px 10px;
  font-size: 12px;
  color: var(--muted);
  border-radius: 3px;
}
.pill strong { color: var(--ink); font-weight: 600; }
main { padding: 28px 0 56px; }
section { margin: 0 0 34px; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}
.kpi {
  background: var(--panel);
  border: 1px solid var(--line);
  border-top: 2px solid var(--accent);
  padding: 14px 16px;
}
.kpi .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
.kpi .val { font-size: 22px; font-weight: 600; margin: 4px 0 2px; color: var(--ink); }
.kpi .sub { font-size: 12px; color: var(--muted); }
.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  padding: 18px 20px;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin-bottom: 14px;
}
.controls label { font-size: 12px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; }
select, input[type="search"] {
  background: var(--code-bg);
  color: var(--ink);
  border: 1px solid var(--line);
  padding: 6px 10px;
  font-size: 13px;
  border-radius: 3px;
}
select:focus, input[type="search"]:focus { outline: 1px solid var(--accent); border-color: var(--accent); }
.table-wrap { overflow-x: auto; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
th, td {
  padding: 9px 10px;
  border-bottom: 1px solid var(--line);
  text-align: left;
  white-space: nowrap;
}
thead th {
  color: var(--accent);
  font-size: 11px;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  border-bottom: 1px solid var(--accent-dim);
  cursor: pointer;
  user-select: none;
}
tbody tr:hover { background: rgba(47, 191, 160, 0.05); }
.num { text-align: right; }
.badge {
  display: inline-block;
  padding: 1px 6px;
  font-size: 11px;
  border-radius: 2px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.badge-opt { background: rgba(47, 191, 160, 0.16); color: var(--accent); border: 1px solid var(--accent-dim); }
.badge-dom { background: rgba(139, 150, 145, 0.14); color: var(--muted); border: 1px solid var(--line); }
.badge-sub { background: var(--sub-bg); color: var(--warn); }
.badge-del { background: var(--del-bg); color: var(--err); }
.badge-ins { background: var(--ins-bg); color: var(--ins); }
.badge-untested { background: rgba(229, 192, 123, 0.15); color: var(--warn); border: 1px solid rgba(229, 192, 123, 0.35); margin-left: 8px; }
.scatter-wrap { position: relative; }
.scatter-svg { width: 100%; height: auto; display: block; background: var(--code-bg); border: 1px solid var(--line); }
.tooltip {
  position: fixed;
  pointer-events: none;
  background: #0b1015;
  border: 1px solid var(--accent-dim);
  color: var(--ink);
  padding: 8px 10px;
  font-size: 12px;
  border-radius: 3px;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
  z-index: 50;
  display: none;
  max-width: 280px;
}
.bar-cell { min-width: 110px; }
.bar-bg { background: var(--code-bg); height: 8px; width: 100%; border-radius: 2px; overflow: hidden; }
.bar-fill { background: var(--accent); height: 100%; }
.utt-list { display: flex; flex-direction: column; gap: 10px; }
.utt-card {
  background: var(--code-bg);
  border: 1px solid var(--line);
  padding: 12px 14px;
}
.utt-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
  font-size: 12px;
  color: var(--muted);
}
.utt-head strong { color: var(--ink); }
.utt-metrics { display: flex; flex-wrap: wrap; gap: 10px; }
.utt-diff { font-size: 13.5px; line-height: 1.7; word-break: break-word; }
.tok { display: inline-block; padding: 0 3px; margin: 1px 2px 1px 0; border-radius: 2px; }
.tok-sub { background: var(--sub-bg); color: var(--warn); }
.tok-del { background: var(--del-bg); color: var(--err); text-decoration: line-through; }
.tok-ins { background: var(--ins-bg); color: var(--ins); }
.utt-raw { font-size: 12px; color: var(--muted); margin-top: 6px; }
.empty-msg { color: var(--muted); font-size: 13px; padding: 14px 0; }
footer {
  border-top: 1px solid var(--line);
  padding: 18px 0 36px;
  font-size: 12px;
  color: var(--muted);
}
"""

_JS = r"""
(function () {
  const DATA = JSON.parse(document.getElementById("twb-report-data").textContent);
  const PALETTE = ["#2fbfa0", "#61afef", "#e5c07b", "#e06c75", "#c678dd", "#56b6c2"];
  const providers = Object.keys(DATA.providers || {});
  const conditions = DATA.condition_order || [];
  const provColor = {};
  providers.forEach((p, i) => { provColor[p] = PALETTE[i % PALETTE.length]; });

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function pct(v) { return v === null || v === undefined ? "n/a" : (v * 100).toFixed(1) + "%"; }

  // ---- 1. Sortable condition tables ----
  document.querySelectorAll("table.sortable").forEach((tbl) => {
    const tbody = tbl.querySelector("tbody");
    tbl.querySelectorAll("thead th").forEach((th, colIdx) => {
      let asc = true;
      th.addEventListener("click", () => {
        const rows = Array.from(tbody.querySelectorAll("tr"));
        rows.sort((a, b) => {
          const av = a.children[colIdx].dataset.sort ?? a.children[colIdx].textContent.trim();
          const bv = b.children[colIdx].dataset.sort ?? b.children[colIdx].textContent.trim();
          const an = parseFloat(av), bn = parseFloat(bv);
          if (!Number.isNaN(an) && !Number.isNaN(bn)) return asc ? an - bn : bn - an;
          return asc ? av.localeCompare(bv) : bv.localeCompare(av);
        });
        asc = !asc;
        rows.forEach((r) => tbody.appendChild(r));
      });
    });
  });

  // ---- 2. Interactive SVG WER vs Latency Pareto Scatter Plot ----
  const svgEl = document.getElementById("pareto-svg");
  const metricSel = document.getElementById("pareto-metric");
  const condSel = document.getElementById("pareto-cond");
  const tooltip = document.getElementById("twb-tooltip");

  function computePareto(pts) {
    return pts.map((p) => {
      const dominated = pts.some(
        (q) => q.wer <= p.wer && q.lat <= p.lat && (q.wer < p.wer || q.lat < p.lat)
      );
      return Object.assign({}, p, { opt: !dominated });
    });
  }

  function renderPareto() {
    if (!svgEl) return;
    const metric = metricSel.value; // "final" or "ttfp"
    const condFilter = condSel.value;
    const rawPts = [];
    providers.forEach((pname) => {
      const p = DATA.providers[pname];
      const condList = condFilter === "__all__" ? conditions : [condFilter];
      condList.forEach((cname) => {
        const c = p.conditions[cname];
        if (!c) return;
        const stat = metric === "final" ? c.final_latency_after_speech_end : c.time_to_first_partial;
        if (!stat || stat.p50_ms === null || stat.p50_ms === undefined) return;
        rawPts.push({
          provider: pname,
          condition: cname,
          wer: c.wer * 100,
          lat: stat.p50_ms,
          flicker: c.flicker_rate * 100,
          ci: c.wer_ci95,
        });
      });
    });

    const W = 860, H = 360, ML = 64, MR = 30, MT = 28, MB = 50;
    const pw = W - ML - MR, ph = H - MT - MB;
    if (!rawPts.length) {
      svgEl.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8b9691" font-size="13">No latency measurements available for this selection.</text>`;
      return;
    }

    const pts = computePareto(rawPts);
    const lats = pts.map((p) => p.lat);
    const wers = pts.map((p) => p.wer);
    const minX = Math.max(0, Math.min(...lats) * 0.85);
    const maxX = Math.max(...lats) * 1.12 || 100;
    const minY = 0;
    const maxY = Math.max(...wers, 5) * 1.15;
    const sx = (x) => ML + ((x - minX) / Math.max(maxX - minX, 1e-6)) * pw;
    const sy = (y) => MT + ph - ((y - minY) / Math.max(maxY - minY, 1e-6)) * ph;

    let parts = [];
    // gridlines
    for (let i = 0; i <= 4; i++) {
      const yv = minY + (maxY - minY) * (i / 4);
      const yy = sy(yv);
      parts.push(`<line x1="${ML}" y1="${yy.toFixed(1)}" x2="${W - MR}" y2="${yy.toFixed(1)}" stroke="#243038" stroke-width="1"/>`);
      parts.push(`<text x="${ML - 10}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#8b9691" font-size="11" class="mono">${yv.toFixed(1)}%</text>`);
      const xv = minX + (maxX - minX) * (i / 4);
      const xx = sx(xv);
      parts.push(`<line x1="${xx.toFixed(1)}" y1="${MT}" x2="${xx.toFixed(1)}" y2="${H - MB}" stroke="#1c262d" stroke-width="1"/>`);
      parts.push(`<text x="${xx.toFixed(1)}" y="${H - MB + 18}" text-anchor="middle" fill="#8b9691" font-size="11" class="mono">${Math.round(xv)} ms</text>`);
    }
    // axes
    parts.push(`<line x1="${ML}" y1="${MT}" x2="${ML}" y2="${H - MB}" stroke="#3b4a54" stroke-width="1.2"/>`);
    parts.push(`<line x1="${ML}" y1="${H - MB}" x2="${W - MR}" y2="${H - MB}" stroke="#3b4a54" stroke-width="1.2"/>`);
    const xLabel = metric === "final" ? "Final latency after speech end p50 (ms)  ← faster" : "Time to first partial p50 (ms)  ← faster";
    parts.push(`<text x="${ML + pw / 2}" y="${H - 12}" text-anchor="middle" fill="#8b9691" font-size="12">${xLabel}</text>`);
    parts.push(`<text x="18" y="${MT + ph / 2}" text-anchor="middle" fill="#8b9691" font-size="12" transform="rotate(-90 18 ${MT + ph / 2})">WER (%) ← more accurate</text>`);

    // Pareto frontier polyline
    const frontier = pts.filter((p) => p.opt).sort((a, b) => a.lat - b.lat || a.wer - b.wer);
    if (frontier.length >= 2) {
      const poly = frontier.map((p) => `${sx(p.lat).toFixed(1)},${sy(p.wer).toFixed(1)}`).join(" ");
      parts.push(`<polyline points="${poly}" fill="none" stroke="#2fbfa0" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.85"/>`);
    }

    // Points
    pts.forEach((p, idx) => {
      const cx = sx(p.lat), cy = sy(p.wer);
      const col = provColor[p.provider];
      const r = p.opt ? 6.5 : 5;
      const stroke = p.opt ? "#e7ece8" : col;
      const sw = p.opt ? 1.8 : 1;
      parts.push(
        `<circle class="pt" data-idx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${col}" fill-opacity="${p.opt ? 0.95 : 0.65}" stroke="${stroke}" stroke-width="${sw}" style="cursor:pointer"/>`
      );
      if (condFilter !== "__all__" || pts.length <= 12) {
        const lbl = condFilter === "__all__" ? `${p.condition}` : p.provider;
        parts.push(`<text x="${(cx + 9).toFixed(1)}" y="${(cy + 4).toFixed(1)}" fill="#b7c2bc" font-size="10.5" class="mono">${esc(lbl)}</text>`);
      }
    });

    // Legend top-right
    let lx = ML + 12;
    providers.forEach((pname) => {
      parts.push(`<circle cx="${lx}" cy="14" r="4.5" fill="${provColor[pname]}"/>`);
      parts.push(`<text x="${lx + 9}" y="18" fill="#e7ece8" font-size="11.5" class="mono">${esc(pname)}</text>`);
      lx += Math.max(110, pname.length * 7.6 + 26);
    });

    svgEl.innerHTML = parts.join("");
    svgEl.querySelectorAll(".pt").forEach((el) => {
      const p = pts[Number(el.dataset.idx)];
      el.addEventListener("mousemove", (ev) => {
        const ciTxt = p.ci ? ` (95% CI ${(p.ci[0] * 100).toFixed(1)}–${(p.ci[1] * 100).toFixed(1)}%)` : "";
        tooltip.innerHTML =
          `<strong>${esc(p.provider)}</strong> · <span class="mono">${esc(p.condition)}</span><br>` +
          `WER: <span class="mono">${p.wer.toFixed(1)}%</span>${ciTxt}<br>` +
          `${metric === "final" ? "Final p50" : "1st partial p50"}: <span class="mono">${p.lat.toFixed(0)} ms</span><br>` +
          `Flicker: <span class="mono">${p.flicker.toFixed(1)}%</span> · ${p.opt ? "Pareto optimal" : "Dominated"}`;
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(window.innerWidth - 290, ev.clientX + 14) + "px";
        tooltip.style.top = Math.max(8, ev.clientY - 24) + "px";
      });
      el.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
    });
  }
  if (metricSel && condSel) {
    metricSel.addEventListener("change", renderPareto);
    condSel.addEventListener("change", renderPareto);
    renderPareto();
  }

  // ---- 3. Confusion Pairs Filter ----
  const confProvSel = document.getElementById("conf-prov");
  const confOpSel = document.getElementById("conf-op");
  const confBody = document.getElementById("conf-tbody");
  function renderConfusions() {
    if (!confBody) return;
    const pFilter = confProvSel.value;
    const opFilter = confOpSel.value;
    const rows = [];
    providers.forEach((pname) => {
      if (pFilter !== "__all__" && pname !== pFilter) return;
      (DATA.providers[pname].top_confusions || []).forEach((c) => {
        if (opFilter !== "__all__" && c.op !== opFilter) return;
        rows.push(Object.assign({ provider: pname }, c));
      });
    });
    rows.sort((a, b) => b.count - a.count);
    const maxC = rows.length ? rows[0].count : 1;
    if (!rows.length) {
      confBody.innerHTML = `<tr><td colspan="6" class="empty-msg">No confusions for this filter.</td></tr>`;
      return;
    }
    confBody.innerHTML = rows.slice(0, 40).map((r) => {
      const w = Math.max(4, Math.round((r.count / maxC) * 100));
      return `<tr>
        <td class="mono">${esc(r.provider)}</td>
        <td><span class="badge badge-${esc(r.op)}">${esc(r.op)}</span></td>
        <td class="mono">${r.ref === null ? "—" : esc(r.ref)}</td>
        <td class="mono">${r.hyp === null ? "—" : esc(r.hyp)}</td>
        <td class="num mono">${r.count}</td>
        <td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:${w}%"></div></div></td>
        <td class="mono" style="color:var(--muted)">${esc((r.conditions || []).join(", "))}</td>
      </tr>`;
    }).join("");
  }
  if (confProvSel && confOpSel) {
    confProvSel.addEventListener("change", renderConfusions);
    confOpSel.addEventListener("change", renderConfusions);
    renderConfusions();
  }

  // ---- 4. Filterable Utterance Error Inspector with word-level diff ----
  const uProv = document.getElementById("utt-prov");
  const uCond = document.getElementById("utt-cond");
  const uSort = document.getElementById("utt-sort");
  const uQuery = document.getElementById("utt-query");
  const uErrOnly = document.getElementById("utt-errors-only");
  const uList = document.getElementById("utt-list");
  const uCount = document.getElementById("utt-count");

  function normWords(s) {
    return (s || "").toLowerCase().replace(/[^a-z0-9\s]/g, " ").trim().split(/\s+/).filter(Boolean);
  }
  function alignWords(ref, hyp) {
    const n = ref.length, m = hyp.length;
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = 1; i <= n; i++) dp[i][0] = i;
    for (let j = 1; j <= m; j++) dp[0][j] = j;
    for (let i = 1; i <= n; i++) {
      for (let j = 1; j <= m; j++) {
        if (ref[i - 1] === hyp[j - 1]) dp[i][j] = dp[i - 1][j - 1];
        else dp[i][j] = 1 + Math.min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1]);
      }
    }
    const ops = [];
    let i = n, j = m;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && ref[i - 1] === hyp[j - 1]) { ops.push(["eq", ref[i - 1], hyp[j - 1]]); i--; j--; }
      else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) { ops.push(["sub", ref[i - 1], hyp[j - 1]]); i--; j--; }
      else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) { ops.push(["del", ref[i - 1], ""]); i--; }
      else { ops.push(["ins", "", hyp[j - 1]]); j--; }
    }
    return ops.reverse();
  }
  function renderDiffHtml(ref, hyp) {
    const ops = alignWords(normWords(ref), normWords(hyp));
    return ops.map(([op, r, h]) => {
      if (op === "eq") return `<span class="tok">${esc(r)}</span>`;
      if (op === "sub") return `<span class="tok tok-sub" title="ref: ${esc(r)} → hyp: ${esc(h)}">${esc(r)}→${esc(h)}</span>`;
      if (op === "del") return `<span class="tok tok-del" title="deleted">${esc(r)}</span>`;
      return `<span class="tok tok-ins" title="inserted">+${esc(h)}</span>`;
    }).join("");
  }

  function renderUtterances() {
    if (!uList) return;
    const pf = uProv.value, cf = uCond.value, q = (uQuery.value || "").toLowerCase().trim();
    const errOnly = uErrOnly.checked;
    const items = [];
    providers.forEach((pname) => {
      if (pf !== "__all__" && pname !== pf) return;
      (DATA.providers[pname].utterances || []).forEach((u) => {
        if (cf !== "__all__" && u.condition !== cf) return;
        const hasErr = (u.wer_sub + u.wer_del + u.wer_ins) > 0 || !!u.error;
        if (errOnly && !hasErr) return;
        if (q && !(u.id.toLowerCase().includes(q) || (u.ref || "").toLowerCase().includes(q) || (u.hyp || "").toLowerCase().includes(q))) return;
        items.push(Object.assign({ provider: pname }, u));
      });
    });

    const mode = uSort.value;
    items.sort((a, b) => {
      if (mode === "wer_desc") return (b.wer ?? -1) - (a.wer ?? -1) || a.id.localeCompare(b.id);
      if (mode === "lat_desc") return (b.final_lat_ms ?? -1) - (a.final_lat_ms ?? -1);
      if (mode === "flicker_desc") return (b.flicker_rate ?? -1) - (a.flicker_rate ?? -1);
      return a.id.localeCompare(b.id);
    });

    const MAX_SHOW = 120;
    uCount.textContent = `Showing ${Math.min(items.length, MAX_SHOW)} of ${items.length} matching utterances`;
    if (!items.length) {
      uList.innerHTML = `<div class="empty-msg">No utterances match the current filter.</div>`;
      return;
    }
    uList.innerHTML = items.slice(0, MAX_SHOW).map((u) => {
      const errs = u.wer_sub + u.wer_del + u.wer_ins;
      const numBadge = u.numeric_tokens > 0 ? `<span>NumER: <strong>${pct(u.numeric_errors / u.numeric_tokens)}</strong></span>` : "";
      const fin = u.final_lat_ms === null || u.final_lat_ms === undefined ? "n/a" : `${Math.round(u.final_lat_ms)} ms`;
      const tt = u.ttfp_ms === null || u.ttfp_ms === undefined ? "n/a" : `${Math.round(u.ttfp_ms)} ms`;
      const errBlock = u.error
        ? `<div class="utt-diff" style="color:var(--err)">Error: ${esc(u.error)}</div>`
        : `<div class="utt-diff mono">${renderDiffHtml(u.ref, u.hyp)}</div>`;
      return `<article class="utt-card">
        <div class="utt-head mono">
          <div><strong>${esc(u.provider)}</strong> · ${esc(u.id)}</div>
          <div class="utt-metrics">
            <span>WER: <strong>${pct(u.wer)}</strong> (${errs}/${u.ref_words})</span>
            ${numBadge}
            <span>1st: <strong>${tt}</strong></span>
            <span>Final: <strong>${fin}</strong></span>
            <span>Flicker: <strong>${pct(u.flicker_rate)}</strong></span>
          </div>
        </div>
        ${errBlock}
        <div class="utt-raw"><strong>REF:</strong> ${esc(u.ref)} &nbsp;|&nbsp; <strong>HYP:</strong> ${esc(u.hyp || "(empty)")}</div>
      </article>`;
    }).join("");
  }
  if (uProv && uCond && uSort && uQuery && uErrOnly) {
    [uProv, uCond, uSort, uErrOnly].forEach((el) => el.addEventListener("change", renderUtterances));
    uQuery.addEventListener("input", renderUtterances);
    renderUtterances();
  }
})();
"""


def render_html(report: dict) -> str:
    """Render a self-contained interactive HTML lab report from a ``build_report`` dict."""
    providers = report.get("providers") or {}
    cond_order = report.get("condition_order") or []
    has_kw = bool(report.get("keywords"))
    pareto = report.get("pareto_frontier") or {}
    overall_pf = pareto.get("overall") or []

    # Executive KPI computations
    best_wer = None
    best_wer_label = ""
    best_lat = None
    best_lat_label = ""
    total_utts = 0
    for pname, p in providers.items():
        total_utts = max(total_utts, int(p.get("run", {}).get("utterances") or 0))
        for cname in cond_order:
            c = p.get("conditions", {}).get(cname)
            if not c:
                continue
            if best_wer is None or c["wer"] < best_wer:
                best_wer = c["wer"]
                best_wer_label = f"{pname} @ {cname}"
            fl = c.get("final_latency_after_speech_end")
            if fl and (best_lat is None or fl["p50_ms"] < best_lat):
                best_lat = fl["p50_ms"]
                best_lat_label = f"{pname} @ {cname}"

    opt_names = [pt["provider"] for pt in overall_pf if pt.get("pareto_optimal")]

    # Provider tables HTML
    provider_sections: list[str] = []
    for pname, p in providers.items():
        info = p.get("info") or {}
        run = p.get("run") or {}
        untested = "" if info.get("tested", True) else '<span class="badge badge-untested">untested adapter</span>'
        kw_th = '<th class="num">Key ER</th>' if has_kw else ""
        rows_html: list[str] = []
        for cname in cond_order:
            c = p.get("conditions", {}).get(cname)
            if not c:
                continue
            ci = c.get("wer_ci95")
            ci_s = "n/a" if not ci else f"{ci[0] * 100:.1f}–{ci[1] * 100:.1f}%"
            ner = c.get("numeric_error_rate")
            kw_td = ""
            if has_kw:
                ker = c.get("keyword_error_rate")
                kw_td = f'<td class="num mono" data-sort="{-1 if ker is None else ker}">{_pct(ker)}</td>'
            tt = c.get("time_to_first_partial")
            fl = c.get("final_latency_after_speech_end")
            tt_sort = -1 if not tt else tt["p50_ms"]
            fl_sort = -1 if not fl else fl["p50_ms"]
            rtf = c.get("real_time_factor")
            rtf_s = "n/a" if rtf is None else f"{rtf:.2f}x"
            rows_html.append(
                "<tr>"
                f'<td class="mono">{_esc(cname)}</td>'
                f'<td class="num mono" data-sort="{c["utterances"]}">{c["utterances"]}</td>'
                f'<td class="num mono" data-sort="{c["wer"]}"><strong>{_pct(c["wer"])}</strong></td>'
                f'<td class="mono" style="color:var(--muted)">{ci_s}</td>'
                f'<td class="num mono" data-sort="{c["cer"]}">{_pct(c["cer"])}</td>'
                f'<td class="num mono" data-sort="{-1 if ner is None else ner}">{_pct(ner)}</td>'
                f"{kw_td}"
                f'<td class="num mono" data-sort="{tt_sort}">{_ms(tt)}</td>'
                f'<td class="num mono" data-sort="{fl_sort}">{_ms(fl)}</td>'
                f'<td class="num mono" data-sort="{c["retraction_rate"]}">{_pct(c["retraction_rate"])}</td>'
                f'<td class="num mono" data-sort="{c["flicker_rate"]}">{_pct(c["flicker_rate"])}</td>'
                f'<td class="num mono" data-sort="{-1 if rtf is None else rtf}">{rtf_s}</td>'
                f'<td class="num mono" data-sort="{c["empty_transcripts"]}">{c["empty_transcripts"]}</td>'
                "</tr>"
            )

        pacing = "real-time paced" if run.get("paced_real_time") else "unpaced (debug)"
        sub_meta = (
            f"{_esc(info.get('description', ''))} · "
            f"{run.get('utterances', '?')} utterances/cond · "
            f"{run.get('workers', '?')} worker(s) · {pacing}"
        )
        provider_sections.append(
            f"""<section class="panel">
  <h2>{_esc(pname)}{untested}</h2>
  <p class="mono" style="font-size:12px;color:var(--muted);margin:0 0 12px">{sub_meta}</p>
  <div class="table-wrap">
    <table class="sortable">
      <thead>
        <tr>
          <th>Condition</th>
          <th class="num">Utts</th>
          <th class="num">WER</th>
          <th>95% CI</th>
          <th class="num">CER</th>
          <th class="num">Num ER</th>
          {kw_th}
          <th class="num">1st Partial p50</th>
          <th class="num">Final p50</th>
          <th class="num">Retraction</th>
          <th class="num">Flicker</th>
          <th class="num">RTF</th>
          <th class="num">Empty</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
</section>"""
        )

    # Pareto summary table rows
    pareto_rows = []
    for pt in overall_pf:
        badge = '<span class="badge badge-opt">optimal</span>' if pt.get("pareto_optimal") else '<span class="badge badge-dom">dominated</span>'
        f_ms = "n/a" if pt.get("final_ms") is None else f"{pt['final_ms']:.0f} ms"
        t_ms = "n/a" if pt.get("ttfp_ms") is None else f"{pt['ttfp_ms']:.0f} ms"
        pareto_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(pt["provider"])}</td>'
            f'<td class="num mono">{_pct(pt["wer"])}</td>'
            f'<td class="num mono">{f_ms}</td>'
            f'<td class="num mono">{t_ms}</td>'
            f'<td class="num mono">{_pct(pt.get("flicker_rate"))}</td>'
            f"<td>{badge}</td>"
            "</tr>"
        )

    prov_options = '<option value="__all__">All providers</option>' + "".join(
        f'<option value="{_esc(p)}">{_esc(p)}</option>' for p in providers
    )
    cond_options = '<option value="__all__">All conditions</option>' + "".join(
        f'<option value="{_esc(c)}">{_esc(c)}</option>' for c in cond_order
    )
    kw_pill = (
        f'<span class="pill mono">keywords <strong>{len(report["keywords"])}</strong></span>'
        if has_kw
        else ""
    )

    # Compact JSON embedded for client-side charts, confusions, and utterance inspector
    payload = _safe_json_for_script(report)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>telephony-wer-bench · lab report</title>
  <style>{_CSS}</style>
</head>
<body>
  <header class="top">
    <div class="wrap head-row">
      <div>
        <p class="kicker mono">twb v{_esc(report.get("twb_version", "0.1.0"))} / telephony stt lab report</p>
        <h1>Telephony WER &amp; Streaming Latency Report</h1>
      </div>
      <div class="meta-pills">
        <span class="pill mono">baseline <strong>{_esc(report.get("baseline_condition", ""))}</strong></span>
        <span class="pill mono">providers <strong>{len(providers)}</strong></span>
        <span class="pill mono">conditions <strong>{len(cond_order)}</strong></span>
        {kw_pill}
      </div>
    </div>
  </header>

  <main class="wrap">
    <section class="kpi-grid">
      <div class="kpi">
        <div class="label mono">Best WER</div>
        <div class="val mono">{_pct(best_wer)}</div>
        <div class="sub mono">{_esc(best_wer_label or "n/a")}</div>
      </div>
      <div class="kpi">
        <div class="label mono">Lowest Final p50</div>
        <div class="val mono">{"n/a" if best_lat is None else f"{best_lat:.0f} ms"}</div>
        <div class="sub mono">{_esc(best_lat_label or "n/a")}</div>
      </div>
      <div class="kpi">
        <div class="label mono">Pareto Optimal</div>
        <div class="val mono">{len(opt_names)}</div>
        <div class="sub mono">{_esc(", ".join(opt_names) if opt_names else "n/a")}</div>
      </div>
      <div class="kpi">
        <div class="label mono">Sample Size</div>
        <div class="val mono">{total_utts}</div>
        <div class="sub mono">utterances per condition</div>
      </div>
    </section>

    {"".join(provider_sections)}

    <section class="panel">
      <h2>WER vs. Latency Pareto Frontier</h2>
      <div class="controls">
        <label>Latency axis
          <select id="pareto-metric">
            <option value="final">Final latency after speech end (p50 ms)</option>
            <option value="ttfp">Time to first partial (p50 ms)</option>
          </select>
        </label>
        <label>Condition
          <select id="pareto-cond">{cond_options}</select>
        </label>
      </div>
      <div class="scatter-wrap">
        <svg id="pareto-svg" class="scatter-svg" viewBox="0 0 860 360" role="img" aria-label="WER vs Latency Pareto scatter plot">{_render_pareto_svg_inner(report)}</svg>
      </div>
      <div class="table-wrap" style="margin-top:16px">
        <table>
          <thead>
            <tr>
              <th>Provider (Overall Mean)</th>
              <th class="num">Mean WER</th>
              <th class="num">Final p50</th>
              <th class="num">1st Partial p50</th>
              <th class="num">Mean Flicker</th>
              <th>Pareto Status</th>
            </tr>
          </thead>
          <tbody>{"".join(pareto_rows)}</tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <h2>Top Word Confusion Pairs</h2>
      <div class="controls">
        <label>Provider <select id="conf-prov">{prov_options}</select></label>
        <label>Operation
          <select id="conf-op">
            <option value="__all__">All (sub / del / ins)</option>
            <option value="sub">Substitutions</option>
            <option value="del">Deletions</option>
            <option value="ins">Insertions</option>
          </select>
        </label>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Provider</th>
              <th>Op</th>
              <th>Reference</th>
              <th>Hypothesis</th>
              <th class="num">Count</th>
              <th>Relative</th>
              <th>Conditions</th>
            </tr>
          </thead>
          <tbody id="conf-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <h2>Utterance Error Inspector</h2>
      <div class="controls">
        <label>Provider <select id="utt-prov">{prov_options}</select></label>
        <label>Condition <select id="utt-cond">{cond_options}</select></label>
        <label>Sort
          <select id="utt-sort">
            <option value="wer_desc">Highest WER first</option>
            <option value="lat_desc">Highest final latency</option>
            <option value="flicker_desc">Highest flicker</option>
            <option value="id_asc">Utterance ID</option>
          </select>
        </label>
        <label>Search <input id="utt-query" type="search" placeholder="filter id, ref, hyp…"></label>
        <label><input id="utt-errors-only" type="checkbox" checked> Errors only (WER &gt; 0)</label>
      </div>
      <p id="utt-count" class="mono" style="font-size:12px;color:var(--muted);margin:0 0 12px"></p>
      <div id="utt-list" class="utt-list"></div>
    </section>
  </main>

  <footer>
    <div class="wrap mono">
      Generated by telephony-wer-bench {_esc(report.get("twb_version", "0.1.0"))}. Self-contained HTML — zero external requests.
    </div>
  </footer>

  <div id="twb-tooltip" class="tooltip"></div>
  <script id="twb-report-data" type="application/json">{payload}</script>
  <script>{_JS}</script>
</body>
</html>
"""
