"""Build interactive Side-by-Side S2ST Audio Quality & OOV Showdown HTML Inspector.

Compares on the exact same held-out verses (btt Public Domain Bete-Bendi & abi Abidji):
  1. Real Ground Truth Bible Audio
  2. Run 1 Baseline (51M from-scratch Mimi RVQ[0] S2UT)
  3. Direction 1 (Universal IPA -> Qwen3-4B QLoRA -> IMS-Toucan 24 kHz Voice Clone) with ms-exact OOV bands
  4. Direction 2 (SeamlessM4T-v2 UnitY2 LoRA -> Studio CodeHiFiGAN Vocoder)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def encode_wav_and_envelope(wav_path: Path | str | None, n_bins: int = 200) -> dict[str, Any] | None:
    if not wav_path:
        return None
    p = Path(wav_path)
    if not p.is_file():
        return None
    samples, sr = sf.read(str(p))
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    dur_s = round(len(samples) / float(sr), 3)
    bin_sz = max(1, len(samples) // n_bins)
    env = [
        round(float(np.max(np.abs(samples[i * bin_sz : (i + 1) * bin_sz]))), 4)
        for i in range(min(n_bins, max(1, len(samples) // bin_sz)))
    ]
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return {"b64": b64, "sr": int(sr), "duration_s": dur_s, "envelope": env}


def build_inspector(
    d1_dir: Path,
    d2_dir: Path | None,
    out_html: Path,
) -> dict[str, Any]:
    d1_summary = json.loads((d1_dir / "d1_mms_summary.json").read_text(encoding="utf-8"))
    d2_summary = (
        json.loads((d2_dir / "d2_mms_summary.json").read_text(encoding="utf-8"))
        if d2_dir and (d2_dir / "d2_mms_summary.json").is_file()
        else {}
    )

    showcase_cards: list[dict[str, Any]] = []
    for iso in ("btt", "abi"):
        d1_path = d1_dir / f"d1_predictions_{iso}.json"
        if not d1_path.is_file():
            continue
        d1_data = json.loads(d1_path.read_text(encoding="utf-8"))
        d2_by_vref: dict[str, dict[str, Any]] = {}
        if d2_dir and (d2_dir / f"d2_predictions_{iso}.json").is_file():
            d2_data = json.loads((d2_dir / f"d2_predictions_{iso}.json").read_text(encoding="utf-8"))
            d2_by_vref = {r["vref"]: r for r in d2_data.get("verses", [])}

        # Pick the 4 showcase verses (same exact verses as Run 1 inspector!)
        show = [r for r in d1_data["verses"] if r.get("is_showcase")][:4]
        if not show:
            show = d1_data["verses"][:4]

        for r in show:
            vr = r["vref"]
            d2_r = d2_by_vref.get(vr, {})
            tracks = {
                "gt": encode_wav_and_envelope(r.get("run1_gt_wav")),
                "run1": encode_wav_and_envelope(r.get("run1_gen_wav")),
                "d1": encode_wav_and_envelope(r.get("d1_wav")),
                "d1_oracle": encode_wav_and_envelope(r.get("d1_oracle_ipa_wav")),
                "d2": encode_wav_and_envelope(d2_r.get("d2_wav")),
            }
            showcase_cards.append(
                {
                    "iso3": iso,
                    "language": d1_data["summary"]["language"],
                    "vref": vr,
                    "book": r["book"],
                    "english_text": r["english_text"],
                    "gold_target_text": r.get("gold_target_text", ""),
                    "mms_gt_text": r.get("mms_gt_target_text", ""),
                    "unseen_source_words": r.get("unseen_source_words", []),
                    "run1_chrf": r.get("run1_chrf_vs_gt_audio"),
                    "run1_mms_text": r.get("run1_mms_text") or r.get("run1_mms_gen_text", ""),
                    "d1_chrf": r.get("d1_chrf_vs_gt_audio"),
                    "d1_cer": r.get("d1_cer_vs_gt_audio"),
                    "d1_mms_text": r.get("d1_mms_text", ""),
                    "d1_pred_ipa": r.get("pred_ipa", ""),
                    "d1_oracle_chrf": r.get("d1_oracle_chrf_vs_gt_audio"),
                    "d1_flagged_spans": r.get("flagged_spans", []),
                    "d2_chrf": d2_r.get("d2_chrf_vs_gt_audio"),
                    "d2_cer": d2_r.get("d2_cer_vs_gt_audio"),
                    "d2_mms_text": d2_r.get("d2_mms_text", ""),
                    "d2_flagged_spans": d2_r.get("flagged_spans", []),
                    "tracks": tracks,
                }
            )

    payload = {
        "d1_summary": d1_summary,
        "d2_summary": d2_summary,
        "cards": showcase_cards,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Audio Bible S2ST v2 Showdown — Run 1 vs D1 (IPA+Qwen3+Toucan) vs D2 (SeamlessM4T-v2)</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #121926; --card2: #182235; --border: #24324a;
    --text: #e6edf7; --muted: #8fa3bf; --accent: #38bdf8;
    --green: #34d399; --amber: #fbbf24; --red: #f87171; --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  h1 {{ font-size: 26px; margin: 0 0 6px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 14px; margin-bottom: 22px; }}
  .scoregrid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .scorecard {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  .scorecard h3 {{ margin: 0 0 10px; font-size: 16px; display: flex; justify-content: space-between; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #1e2a3f; text-align: left; }}
  th {{ color: var(--muted); font-weight: 500; }}
  .num {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: #1e293b; color: var(--accent); margin-right: 4px; margin-bottom: 4px;
  }}
  .pill.oov {{ background: rgba(248, 113, 113, 0.16); color: var(--red); border: 1px solid rgba(248, 113, 113, 0.35); }}
  .pill.win {{ background: rgba(52, 211, 153, 0.16); color: var(--green); }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }}
  .tab {{
    background: var(--card); color: var(--muted); border: 1px solid var(--border);
    padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .tab.active {{ background: var(--accent); color: #07131f; border-color: var(--accent); }}
  .verse-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px; margin-bottom: 18px;
  }}
  .vhead {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }}
  .vref {{ font-size: 17px; font-weight: 700; color: var(--accent); }}
  .eng {{ font-size: 14px; color: #dbe7f5; background: #0f1623; padding: 10px 12px; border-radius: 8px; border-left: 3px solid var(--accent); margin-bottom: 12px; }}
  .tracks {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(265px, 1fr)); gap: 12px; }}
  .track {{
    background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }}
  .track.d1 {{ border-color: rgba(52, 211, 153, 0.45); }}
  .track.d2 {{ border-color: rgba(167, 139, 250, 0.45); }}
  .track-hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 13px; font-weight: 700; }}
  canvas.wave {{ width: 100%; height: 56px; display: block; border-radius: 6px; background: #0b111d; margin-bottom: 6px; cursor: pointer; }}
  audio {{ width: 100%; height: 32px; }}
  .asr {{ font-size: 12px; color: var(--muted); margin-top: 6px; word-break: break-word; }}
  .asr b {{ color: var(--text); }}
  .span-btn {{
    display: inline-block; margin: 3px 4px 0 0; padding: 2px 7px; border-radius: 6px;
    font-size: 11px; background: rgba(248, 113, 113, 0.16); color: #fca5a5;
    border: 1px solid rgba(248, 113, 113, 0.4); cursor: pointer;
  }}
  .span-btn:hover {{ background: rgba(248, 113, 113, 0.32); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Audio Bible S2ST v2 Showdown — Playable Side-by-Side Inspector</h1>
  <div class="sub">
    Strict Luke-only adaptation on unseen target languages (zero target text ever shown during training).
    Compare <b>Run 1 (51M Mimi S2UT)</b> vs <b>Direction 1 (Universal IPA + Qwen3-4B QLoRA + IMS-Toucan 24 kHz Voice Clone)</b> vs <b>Direction 2 (SeamlessM4T-v2 UnitY2 LoRA + Studio CodeHiFiGAN)</b>.
  </div>

  <div id="scoreboard" class="scoregrid"></div>
  <div id="tabs" class="tabs"></div>
  <div id="cards"></div>
</div>

<script>
const DATA = {payload_json};

function renderScoreboard() {{
  const el = document.getElementById("scoreboard");
  el.innerHTML = "";
  for (const iso of Object.keys(DATA.d1_summary)) {{
    const d1 = DATA.d1_summary[iso];
    const d2 = DATA.d2_summary[iso];
    const nn = (d1.discovered_ipa_neighbors || []).slice(0, 3).map(x => `${{x[0]}} (${{x[1]}})`).join(", ");
    let rows = `
      <tr>
        <td>Run 1 (51M Mimi S2UT)</td>
        <td class="num">${{d1.run1_mimi_chrf.mean.toFixed(2)}} <span style="color:var(--muted);font-weight:400">[${{d1.run1_mimi_chrf.ci_low.toFixed(1)}}–${{d1.run1_mimi_chrf.ci_high.toFixed(1)}}]</span></td>
        <td class="num">—</td>
        <td class="num">—</td>
      </tr>
      <tr>
        <td><b style="color:var(--green)">D1: IPA + Qwen3-4B + Toucan</b></td>
        <td class="num" style="color:var(--green)">${{d1.d1_ipa_qwen_toucan_chrf.mean.toFixed(2)}} (${{d1.delta_chrf_d1_vs_run1 >= 0 ? "+" : ""}}${{d1.delta_chrf_d1_vs_run1.toFixed(2)}})</td>
        <td class="num">${{d1.d1_oov_presence_auroc.toFixed(3)}}</td>
        <td class="num">${{d1.d1_poor_quality_auroc_nll.toFixed(3)}}</td>
      </tr>
    `;
    if (d2) {{
      rows += `
        <tr>
          <td><b style="color:var(--purple)">D2: SeamlessM4T-v2 + CodeHiFiGAN</b></td>
          <td class="num" style="color:var(--purple)">${{d2.d2_seamless_chrf.mean.toFixed(2)}} (${{d2.delta_chrf_d2_vs_run1 >= 0 ? "+" : ""}}${{d2.delta_chrf_d2_vs_run1.toFixed(2)}})</td>
          <td class="num">${{(d2.d2_oov_presence_auroc || 0).toFixed(3)}}</td>
          <td class="num">${{(d2.d2_poor_quality_auroc_nll || 0).toFixed(3)}}</td>
        </tr>
      `;
    }}
    const card = document.createElement("div");
    card.className = "scorecard";
    card.innerHTML = `
      <h3><span>${{d1.language}} (<code>${{iso}}</code>)</span><span class="pill">n=${{d1.n_verses}} held-out</span></h3>
      <table>
        <thead><tr><th>System</th><th>MMS chrF++ (↑)</th><th>OOV AUROC</th><th>Err AUROC</th></tr></thead>
        <tbody>${{rows}}</tbody>
      </table>
      <div style="margin-top:8px;font-size:12px;color:var(--muted)">
        Speaker-free IPA Luke nearest neighbors: <b style="color:var(--text)">${{nn}}</b>
      </div>
    `;
    el.appendChild(card);
  }}
}}

function drawWave(canvas, env, spans, durS, color) {{
  const ctx = canvas.getContext("2d");
  const W = canvas.width = canvas.clientWidth * 2;
  const H = canvas.height = 112;
  ctx.clearRect(0, 0, W, H);
  // Draw OOV highlight bands first
  if (spans && durS > 0) {{
    ctx.fillStyle = "rgba(248, 113, 113, 0.28)";
    for (const sp of spans) {{
      const s = sp.start_s != null ? sp.start_s / durS : (sp.start_frac || 0);
      const e = sp.end_s != null ? sp.end_s / durS : (sp.end_frac || 0);
      ctx.fillRect(s * W, 0, Math.max(4, (e - s) * W), H);
    }}
  }}
  if (!env || !env.length) return;
  const maxV = Math.max(0.05, ...env);
  const bw = W / env.length;
  ctx.fillStyle = color;
  for (let i = 0; i < env.length; i++) {{
    const bh = Math.max(2, (env[i] / maxV) * (H * 0.85));
    ctx.fillRect(i * bw, (H - bh) / 2, Math.max(1.5, bw - 1), bh);
  }}
}}

let activeLang = "all";
function renderTabs() {{
  const el = document.getElementById("tabs");
  const langs = ["all", ...new Set(DATA.cards.map(c => c.iso3))];
  el.innerHTML = "";
  for (const l of langs) {{
    const b = document.createElement("button");
    b.className = "tab" + (activeLang === l ? " active" : "");
    b.textContent = l === "all" ? "All Showcase Verses" : l.toUpperCase();
    b.onclick = () => {{ activeLang = l; renderTabs(); renderCards(); }};
    el.appendChild(b);
  }}
}}

function makeTrackBox(title, cls, track, color, chrf, asrText, spans, audioId) {{
  if (!track) return "";
  const scoreBadge = chrf != null ? `<span class="pill win">${{Number(chrf).toFixed(1)}} chrF++</span>` : "";
  let spanHtml = "";
  if (spans && spans.length) {{
    spanHtml = `<div style="margin-top:6px">` + spans.slice(0, 5).map(sp => {{
      const t0 = sp.start_s != null ? sp.start_s : (sp.start_frac * track.duration_s);
      const t1 = sp.end_s != null ? sp.end_s : (sp.end_frac * track.duration_s);
      const label = sp.ipa_segment ? `${{sp.ipa_segment.slice(0, 14)}}` : `OOV`;
      return `<button class="span-btn" onclick="jumpAudio('${{audioId}}', ${{t0.toFixed(2)}})">${{t0.toFixed(1)}}–${{t1.toFixed(1)}}s · ${{label}} (${{sp.leaked_train_lang || '?'}})</button>`;
    }}).join("") + `</div>`;
  }}
  return `
    <div class="track ${{cls}}">
      <div class="track-hdr"><span>${{title}}</span>${{scoreBadge}}</div>
      <canvas class="wave" id="cv_${{audioId}}"></canvas>
      <audio id="${{audioId}}" controls preload="none" src="data:audio/wav;base64,${{track.b64}}"></audio>
      ${{spanHtml}}
      ${{asrText ? `<div class="asr"><b>MMS ASR:</b> ${{asrText}}</div>` : ""}}
    </div>
  `;
}}

window.jumpAudio = function(id, sec) {{
  const a = document.getElementById(id);
  if (!a) return;
  a.currentTime = Math.max(0, sec - 0.15);
  a.play();
}};

function renderCards() {{
  const el = document.getElementById("cards");
  el.innerHTML = "";
  const list = activeLang === "all" ? DATA.cards : DATA.cards.filter(c => c.iso3 === activeLang);
  list.forEach((c, idx) => {{
    const div = document.createElement("div");
    div.className = "verse-card";
    const oovPills = (c.unseen_source_words || []).slice(0, 10).map(w => `<span class="pill oov">OOV: ${{w}}</span>`).join("");
    const idPrefix = `a_${{c.iso3}}_${{idx}}`;
    div.innerHTML = `
      <div class="vhead">
        <div class="vref">${{c.language}} (${{c.iso3}}) · ${{c.vref}}</div>
        <div>${{oovPills}}</div>
      </div>
      <div class="eng"><b>English Anchor:</b> ${{c.english_text}}</div>
      <div class="tracks">
        ${{makeTrackBox("Real Ground Truth Audio", "", c.tracks.gt, "#38bdf8", null, c.mms_gt_text, null, idPrefix + "_gt")}}
        ${{makeTrackBox("Run 1 Baseline (51M Mimi)", "", c.tracks.run1, "#fbbf24", c.run1_chrf, c.run1_mms_text, null, idPrefix + "_r1")}}
        ${{makeTrackBox("D1: IPA + Qwen3-4B + Toucan 24k", "d1", c.tracks.d1, "#34d399", c.d1_chrf, c.d1_mms_text, c.d1_flagged_spans, idPrefix + "_d1")}}
        ${{makeTrackBox("D2: SeamlessM4T-v2 + CodeHiFiGAN", "d2", c.tracks.d2, "#a78bfa", c.d2_chrf, c.d2_mms_text, c.d2_flagged_spans, idPrefix + "_d2")}}
        ${{makeTrackBox("D1 Oracle Ceiling (GT IPA -> Toucan)", "", c.tracks.d1_oracle, "#64748b", c.d1_oracle_chrf, "", null, idPrefix + "_or")}}
      </div>
    `;
    el.appendChild(div);
    requestAnimationFrame(() => {{
      const drawPairs = [
        [idPrefix + "_gt", c.tracks.gt, null, "#38bdf8"],
        [idPrefix + "_r1", c.tracks.run1, null, "#fbbf24"],
        [idPrefix + "_d1", c.tracks.d1, c.d1_flagged_spans, "#34d399"],
        [idPrefix + "_d2", c.tracks.d2, c.d2_flagged_spans, "#a78bfa"],
        [idPrefix + "_or", c.tracks.d1_oracle, null, "#64748b"],
      ];
      for (const [aid, tr, sp, col] of drawPairs) {{
        const cv = document.getElementById("cv_" + aid);
        if (cv && tr) drawWave(cv, tr.envelope, sp, tr.duration_s, col);
      }}
    }});
  }});
}}

renderScoreboard();
renderTabs();
renderCards();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return {"html": str(out_html), "n_cards": len(showcase_cards), "size_mb": round(out_html.stat().st_size / 1e6, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--d1-dir", type=Path, default=data_dir / "s2ut_v2_d1_results")
    ap.add_argument("--d2-dir", type=Path, default=data_dir / "s2ut_v2_d2_results")
    ap.add_argument("--out-html", type=Path, default=data_dir / "s2ut_v2_showdown_inspector.html")
    args = ap.parse_args()
    res = build_inspector(args.d1_dir, args.d2_dir, args.out_html)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
