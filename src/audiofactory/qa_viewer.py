"""Self-contained interactive HTML viewer for the 8-Gate Blind Audio Bible QA Battery.

Modeled directly on multi-gate blind visual QA viewers (PASS/WARN/FAIL breakdown
tables, model provenance, expandable deterministic JSON findings, interactive
playable audio with highlighted flagged [t0, t1] defect spans, and adversarial
corruption gauntlet AUROC scorecards).
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def encode_audio_data_uri(path: str | Path) -> str:
    """Encode a local WAV/MP3/OGG file as a base64 data URI for self-contained HTML."""
    p = Path(path)
    if not p.exists():
        return ""
    ext = p.suffix.lower().lstrip(".")
    mime = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "ogg": "audio/ogg",
        "opus": "audio/ogg",
        "flac": "audio/flac",
        "m4a": "audio/mp4",
    }.get(ext, "audio/wav")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_audio_qa_viewer_html(
    title: str,
    subtitle: str,
    items: list[dict[str, Any]],
    gauntlet_summary: dict[str, Any] | None = None,
    track_summary: list[dict[str, Any]] | None = None,
    passage_audits: list[dict[str, Any]] | None = None,
) -> str:
    """Render a zero-dependency interactive HTML Blind Audio QA Audit Viewer."""
    payload = {
        "title": title,
        "subtitle": subtitle,
        "items": items,
        "gauntlet": gauntlet_summary or {},
        "tracks": track_summary or [],
        "passages": passage_audits or [],
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #121826;
    --panel2: #182133;
    --border: #263248;
    --text: #e6edf7;
    --muted: #93a4bd;
    --pass-bg: #0f2f24; --pass-fg: #34d399; --pass-bd: #1e6b4f;
    --warn-bg: #33260d; --warn-fg: #fbbf24; --warn-bd: #7c5816;
    --fail-bg: #38141c; --fail-fg: #f87171; --fail-bd: #882638;
    --skip-bg: #1e2636; --skip-fg: #94a3b8; --skip-bd: #334155;
    --accent: #60a5fa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 14px; margin-bottom: 20px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 18px;
  }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; font-weight: 600; color: #f8fafc; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  .kpi {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; background: var(--panel2); }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.04em; border: 1px solid transparent;
  }}
  .PASS {{ background: var(--pass-bg); color: var(--pass-fg); border-color: var(--pass-bd); }}
  .WARN {{ background: var(--warn-bg); color: var(--warn-fg); border-color: var(--warn-bd); }}
  .FAIL {{ background: var(--fail-bg); color: var(--fail-fg); border-color: var(--fail-bd); }}
  .SKIP {{ background: var(--skip-bg); color: var(--skip-fg); border-color: var(--skip-bd); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }}
  .findings {{ color: #fca5a5; margin-bottom: 4px; font-size: 12.5px; }}
  .metrics-box {{
    background: #0d1320; border: 1px solid #1e2a40; border-radius: 6px;
    padding: 6px 8px; color: #cbd5e1; word-break: break-word; white-space: pre-wrap;
    font-size: 11.5px; max-height: 120px; overflow-y: auto;
  }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }}
  select, input {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 13px;
  }}
  .item-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; margin-bottom: 10px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
  }}
  .item-title {{ font-weight: 700; font-size: 15px; }}
  .audio-bar {{ display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }}
  audio {{ width: 100%; height: 34px; }}
  .timeline {{
    position: relative; height: 26px; background: #0d1320; border: 1px solid var(--border);
    border-radius: 6px; overflow: hidden; cursor: pointer;
  }}
  .span-hl {{
    position: absolute; top: 0; bottom: 0; background: rgba(248, 113, 113, 0.38);
    border-left: 2px solid #f87171; border-right: 2px solid #f87171;
  }}
  .span-chip {{
    display: inline-block; background: var(--fail-bg); color: var(--fail-fg);
    border: 1px solid var(--fail-bd); border-radius: 6px; padding: 2px 7px;
    font-size: 11px; margin: 2px 4px 2px 0; cursor: pointer;
  }}
  .auroc-hi {{ color: #34d399; font-weight: 700; }}
  .auroc-mid {{ color: #fbbf24; font-weight: 700; }}
  .auroc-lo {{ color: #94a3b8; }}
</style>
</head>
<body>
<div class="wrap">
  <h1 id="pageTitle"></h1>
  <div class="sub" id="pageSub"></div>

  <div id="trackSection" class="card" style="display:none;">
    <h2>Model &amp; Track Blind QA Scorecard (8-Gate Open Battery)</h2>
    <div id="trackTable"></div>
  </div>

  <div id="gauntletSection" class="card" style="display:none;">
    <h2>Adversarial Corruption Calibration Gauntlet (AUROC &amp; Clean Human FPR)</h2>
    <div id="gauntletTable"></div>
  </div>

  <div id="passageSection" class="card" style="display:none;">
    <h2>Gate A08 — Passage / Chapter Macro Drift Audits</h2>
    <div id="passageTable"></div>
  </div>

  <div class="card">
    <h2>Verse-Level 7-Gate Blind Audit Breakdown (A01–A07)</h2>
    <div class="controls">
      <select id="filterLang"><option value="">All languages</option></select>
      <select id="filterTrack"><option value="">All tracks</option></select>
      <select id="filterVerdict">
        <option value="">All verdicts</option>
        <option value="FAIL">FAIL only</option>
        <option value="WARN">WARN only</option>
        <option value="PASS">PASS only</option>
      </select>
      <input id="filterSearch" type="text" placeholder="Search vref / gate / finding..." style="min-width:220px;" />
      <span id="matchCount" class="sub" style="margin:0;"></span>
    </div>
    <div id="itemsContainer"></div>
  </div>
</div>

<script>
const DATA = {payload_json};

document.getElementById("pageTitle").textContent = DATA.title;
document.getElementById("pageSub").textContent = DATA.subtitle;

function esc(s) {{
  return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
}}

function badge(v) {{
  return `<span class="badge ${{esc(v)}}">${{esc(v)}}</span>`;
}}

function fmtAuroc(v) {{
  if (v === null || v === undefined) return '<span class="auroc-lo">—</span>';
  const cls = v >= 0.85 ? "auroc-hi" : (v >= 0.68 ? "auroc-mid" : "auroc-lo");
  return `<span class="${{cls}}">${{Number(v).toFixed(3)}}</span>`;
}}

// 1. Track Summary
if (DATA.tracks && DATA.tracks.length) {{
  document.getElementById("trackSection").style.display = "block";
  const rows = DATA.tracks.map(t => `
    <tr>
      <td><strong>${{esc(t.track)}}</strong></td>
      <td class="mono">${{esc(t.language)}}</td>
      <td>${{t.n_verses}}</td>
      <td>${{Number(t.pass_rate * 100).toFixed(1)}}%</td>
      <td>${{Number(t.mean_gates_passed).toFixed(2)}} / 7</td>
      <td>${{t.mean_narrator_sim != null ? Number(t.mean_narrator_sim).toFixed(3) : "—"}}</td>
      <td>${{t.mean_nativeness_z != null ? Number(t.mean_nativeness_z).toFixed(2) : "—"}}</td>
      <td>${{t.mean_iso_spearman != null ? Number(t.mean_iso_spearman).toFixed(3) : "—"}}</td>
      <td>${{t.mean_lufs != null ? Number(t.mean_lufs).toFixed(1) + " LUFS" : "—"}}</td>
    </tr>`).join("");
  document.getElementById("trackTable").innerHTML = `
    <table>
      <thead><tr>
        <th>Track</th><th>Lang</th><th>N</th><th>All-Pass %</th><th>Gates Passed</th>
        <th>A03 Narrator Sim</th><th>A05 Nativeness z↓</th><th>A06 FastIso ρ↑</th><th>A02 LUFS</th>
      </tr></thead>
      <tbody>${{rows}}</tbody>
    </table>`;
}}

// 2. Corruption Gauntlet
if (DATA.gauntlet && DATA.gauntlet.corruptions && DATA.gauntlet.corruptions.length) {{
  document.getElementById("gauntletSection").style.display = "block";
  const g = DATA.gauntlet;
  const rows = g.corruptions.map(c => `
    <tr>
      <td class="mono"><strong>${{esc(c.kind)}}</strong></td>
      <td>${{esc(c.primary_gate)}}</td>
      <td>${{fmtAuroc(c.primary_auroc)}}</td>
      <td>${{fmtAuroc(c.battery_auroc)}}</td>
      <td>${{Number(c.detect_rate_fail_or_warn * 100).toFixed(1)}}%</td>
      <td class="mono">${{esc(c.notes || "")}}</td>
    </tr>`).join("");
  const fprNote = g.clean_human_fail_rate != null
    ? `<div class="sub" style="margin-bottom:8px;">Clean Human Studio Baseline: <strong>${{Number(g.clean_human_fail_rate*100).toFixed(1)}}%</strong> FAIL rate · <strong>${{Number(g.clean_human_pass_rate*100).toFixed(1)}}%</strong> PASS rate (n=${{g.n_clean}} verses across ${{esc((g.languages||[]).join(", "))}})</div>`
    : "";
  document.getElementById("gauntletTable").innerHTML = fprNote + `
    <table>
      <thead><tr>
        <th>Corruption</th><th>Primary Gate</th><th>Primary Gate AUROC</th>
        <th>Full Battery AUROC</th><th>Flagged (WARN/FAIL)</th><th>Target Defect</th>
      </tr></thead>
      <tbody>${{rows}}</tbody>
    </table>`;
}}

// 3. Passage Audits (A08)
if (DATA.passages && DATA.passages.length) {{
  document.getElementById("passageSection").style.display = "block";
  const rows = DATA.passages.map(p => `
    <tr>
      <td>${{badge(p.verdict)}}</td>
      <td><strong>${{esc(p.track)}}</strong> (${{esc(p.language)}})</td>
      <td class="mono">${{esc(p.model)}}</td>
      <td>${{p.findings && p.findings.length ? `<div class="findings">${{esc(p.findings.join(" · "))}}</div>` : ""}}<div class="metrics-box mono">${{esc(JSON.stringify(p.metrics))}}</div></td>
    </tr>`).join("");
  document.getElementById("passageTable").innerHTML = `
    <table><thead><tr><th>Verdict</th><th>Track</th><th>Model</th><th>Findings / Metrics</th></tr></thead><tbody>${{rows}}</tbody></table>`;
}}

// 4. Verse Filters & Render
const langs = [...new Set(DATA.items.map(x => x.language))].sort();
const tracks = [...new Set(DATA.items.map(x => x.track))].sort();
const selLang = document.getElementById("filterLang");
const selTrack = document.getElementById("filterTrack");
const selVerdict = document.getElementById("filterVerdict");
const inpSearch = document.getElementById("filterSearch");
langs.forEach(l => {{ const o = document.createElement("option"); o.value = l; o.textContent = l; selLang.appendChild(o); }});
tracks.forEach(t => {{ const o = document.createElement("option"); o.value = t; o.textContent = t; selTrack.appendChild(o); }});

function seekAudio(id, sec) {{
  const a = document.getElementById("aud_" + id);
  if (a) {{ a.currentTime = Math.max(0, sec - 0.15); a.play(); }}
}}
window.seekAudio = seekAudio;

function renderItems() {{
  const fl = selLang.value, ft = selTrack.value, fv = selVerdict.value, fq = inpSearch.value.toLowerCase().trim();
  const filtered = DATA.items.filter(it => {{
    if (fl && it.language !== fl) return false;
    if (ft && it.track !== ft) return false;
    if (fv && it.overall_verdict !== fv) return false;
    if (fq && !JSON.stringify(it).toLowerCase().includes(fq)) return false;
    return true;
  }});
  document.getElementById("matchCount").textContent = `${{filtered.length}} / ${{DATA.items.length}} audited items`;

  const htmlBlocks = filtered.map((it, idx) => {{
    const aid = "item_" + idx;
    const dur = Math.max(0.1, Number(it.duration_s || 1));
    const spanBars = (it.flagged_spans || []).map(sp => {{
      const left = Math.max(0, Math.min(100, (sp.t0 / dur) * 100));
      const width = Math.max(1.5, Math.min(100 - left, ((sp.t1 - sp.t0) / dur) * 100));
      return `<div class="span-hl" style="left:${{left}}%;width:${{width}}%;" title="${{esc(sp.gate)}}: ${{esc(sp.reason)}} (${{sp.t0}}s-${{sp.t1}}s)"></div>`;
    }}).join("");
    const spanChips = (it.flagged_spans || []).map(sp =>
      `<span class="span-chip mono" onclick="seekAudio('${{aid}}', ${{sp.t0}})">▶ ${{sp.t0.toFixed(2)}}s–${{sp.t1.toFixed(2)}}s · ${{esc(sp.reason)}}</span>`
    ).join("");
    const audioBlock = it.audio_uri ? `
      <div class="audio-bar">
        <audio id="aud_${{aid}}" controls preload="none" src="${{it.audio_uri}}"></audio>
        <div class="timeline" title="Red regions mark flagged spans">${{spanBars}}</div>
        ${{spanChips ? `<div>${{spanChips}}</div>` : ""}}
      </div>` : "";
    const gateRows = (it.gates || []).map(g => `
      <tr>
        <td>${{badge(g.verdict)}}</td>
        <td class="mono"><strong>${{esc(g.gate)}}</strong></td>
        <td class="mono" style="color:var(--muted);">${{esc(g.model)}}</td>
        <td>
          ${{g.findings && g.findings.length ? `<div class="findings">${{esc(g.findings.join(" · "))}}</div>` : ""}}
          <div class="metrics-box mono">${{esc(JSON.stringify(g.metrics))}}</div>
        </td>
      </tr>`).join("");
    return `
      <div class="card" style="background:var(--panel2);">
        <div class="item-head">
          <div>
            <span class="item-title">${{esc(it.vref)}}</span>
            <span class="mono" style="color:var(--accent);margin-left:8px;">${{esc(it.track)}}</span>
            <span class="mono" style="color:var(--muted);margin-left:8px;">[${{esc(it.language)}} · ${{dur.toFixed(2)}}s]</span>
          </div>
          <div>${{badge(it.overall_verdict)}} <span class="mono" style="margin-left:6px;">(${{it.pass_count}}/${{it.total_gates}})</span></div>
        </div>
        ${{it.note ? `<div class="sub" style="margin-bottom:8px;">${{esc(it.note)}}</div>` : ""}}
        ${{audioBlock}}
        <table>
          <thead><tr><th style="width:74px;">Verdict</th><th style="width:270px;">Gate</th><th style="width:230px;">Model</th><th>Findings / Metrics</th></tr></thead>
          <tbody>${{gateRows}}</tbody>
        </table>
      </div>`;
  }}).join("");
  document.getElementById("itemsContainer").innerHTML = htmlBlocks || '<div class="sub">No matching items.</div>';
}}

[selLang, selTrack, selVerdict, inpSearch].forEach(el => el.addEventListener("input", renderItems));
renderItems();
</script>
</body>
</html>
"""


__all__ = ["build_audio_qa_viewer_html", "encode_audio_data_uri"]
