"""Build a self-contained interactive HTML Audio Inspector for Mega-S2ST v4 (all 5 sources)."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any


def _wav_data_uri(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def build_v4_inspector_html(out_dir: Path, *, max_verses_per_lang: int = 12) -> str:
    summary = json.loads((out_dir / "mega_v4_summary.json").read_text(encoding="utf-8"))
    per_lang: dict[str, Any] = summary.get("per_language", {})

    rows_html = []
    cards_html = []
    for iso, stats in per_lang.items():
        ep = out_dir / f"v4_eval_{iso}.json"
        if not ep.is_file():
            continue
        blob = json.loads(ep.read_text(encoding="utf-8"))
        v4_score = stats["chrf_vs_gt_audio"]["mean"]
        v3_ref = stats.get("v3_87lang_chrf_vs_gt_audio")
        delta = stats.get("delta_vs_v3")
        delta_badge = (
            f"<span class='badge {'pos' if delta >= 0 else 'neg'}'>{delta:+.2f} vs v3</span>"
            if delta is not None
            else "<span class='badge new'>NEW HOLDOUT</span>"
        )
        nns = ", ".join(f"{k} ({s:.3f})" for k, s in stats.get("discovered_neighbors_top5", [])[:4])
        rows_html.append(
            f"<tr><td><strong>{html.escape(iso)}</strong></td>"
            f"<td>{v4_score:.2f}</td>"
            f"<td>{f'{v3_ref:.2f}' if v3_ref is not None else '—'}</td>"
            f"<td>{delta_badge}</td>"
            f"<td>{stats.get('oov_auroc_leak', 0):.3f}</td>"
            f"<td>{stats.get('err_auroc_nll', 0):.3f}</td>"
            f"<td class='small'>{html.escape(nns)}</td></tr>"
        )

        verses = blob.get("verses", [])
        # Show mix of highest-scoring and OOV-flagged verses
        verses_sorted = sorted(verses, key=lambda r: -r.get("chrf_vs_gt_audio", 0.0))
        pick = verses_sorted[: max_verses_per_lang // 2] + [v for v in verses if v.get("has_unseen_oov")][: max_verses_per_lang // 2]
        seen = set()
        for v in pick:
            vr = v["vref"]
            if vr in seen:
                continue
            seen.add(vr)
            pred_uri = _wav_data_uri(v["pred_wav"])
            gt_uri = _wav_data_uri(v["gt_recon_wav"])
            oov_tags = " ".join(f"<span class='oov'>{html.escape(w)}</span>" for w in v.get("unseen_oov_words", []))
            cards_html.append(
                f"""
                <div class="card" data-lang="{html.escape(iso)}">
                  <div class="card-head">
                    <span><strong>{html.escape(iso.upper())} · {html.escape(vr)}</strong></span>
                    <span class="pill">chrF++ vs GT Audio: <b>{v.get('chrf_vs_gt_audio', 0):.2f}</b></span>
                    <span class="pill">OOV Leak Δ: <b>{v.get('mean_leak_delta', 0):+.2f}</b></span>
                    <span class="pill">NLL: <b>{v.get('mean_nll', 0):.2f}</b></span>
                  </div>
                  <p class="eng"><b>English:</b> {html.escape(v.get('eng_text', ''))}</p>
                  {f'<p class="oov-row"><b>Unseen-in-Luke terms:</b> {oov_tags}</p>' if oov_tags else ''}
                  <div class="audio-grid">
                    <div>
                      <div class="lbl">Mega-S2ST v4 Predicted Speech</div>
                      <audio controls preload="none" src="{pred_uri}"></audio>
                      <div class="asr"><b>MMS ASR:</b> {html.escape(v.get('mms_pred_text', ''))}</div>
                    </div>
                    <div>
                      <div class="lbl">Ground-Truth Speech-BPE Vocoder Reference</div>
                      <audio controls preload="none" src="{gt_uri}"></audio>
                      <div class="asr"><b>MMS ASR:</b> {html.escape(v.get('mms_gt_recon_text', ''))}</div>
                    </div>
                  </div>
                </div>
                """
            )

    src_badges = " ".join(
        f"<span class='pill'>{html.escape(k)}: <b>{v}</b> langs ({summary['train_pairs_by_source'].get(k, 0):,} pairs)</span>"
        for k, v in summary.get("train_languages_by_source", {}).items()
    )
    lang_buttons = "".join(
        f"<button onclick=\"filterLang('{html.escape(iso)}')\">{html.escape(iso.upper())}</button>"
        for iso in per_lang
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mega-S2ST v4 — All 5 Sources Audio Inspector</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  .sub {{ color: #94a3b8; margin-bottom: 16px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }}
  .pill {{ background: #1e293b; border: 1px solid #334155; padding: 4px 10px; border-radius: 999px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; background: #1e293b; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }}
  th {{ background: #0b1220; color: #94a3b8; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.pos {{ background: #064e3b; color: #6ee7b7; }}
  .badge.neg {{ background: #7f1d1d; color: #fca5a5; }}
  .badge.new {{ background: #1e3a8a; color: #93c5fd; }}
  .small {{ font-size: 12px; color: #94a3b8; }}
  .filters {{ margin-bottom: 16px; display: flex; gap: 8px; flex-wrap: wrap; }}
  button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #475569; padding: 6px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; }}
  button:hover {{ background: #334155; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin-bottom: 14px; }}
  .card-head {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 8px; }}
  .eng {{ margin: 6px 0; color: #cbd5e1; }}
  .oov-row {{ margin: 4px 0 10px; }}
  .oov {{ background: #78350f; color: #fde68a; padding: 2px 7px; border-radius: 6px; font-size: 12px; margin-right: 4px; }}
  .audio-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-top: 10px; }}
  .lbl {{ font-size: 12px; color: #94a3b8; margin-bottom: 4px; }}
  audio {{ width: 100%; height: 36px; }}
  .asr {{ font-size: 13px; color: #93c5fd; margin-top: 4px; }}
</style></head><body>
  <h1>Mega-S2ST v4 — Unified 5-Source Audio Bible Model ({summary.get('train_languages_total', 0)} Languages)</h1>
  <div class="sub">{summary.get('train_pairs_total', 0):,} parallel Speech-BPE training pairs · Trained on Google Colab GPU · Zero-leakage 1-Book Luke evaluation</div>
  <div class="pills">{src_badges}</div>
  <table>
    <thead><tr><th>Held-Out ISO</th><th>v4 chrF++ (vs GT Audio)</th><th>v3 87-Lang</th><th>Delta</th><th>OOV AUROC</th><th>Err AUROC</th><th>Discovered Nearest Acoustic Neighbors</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <div class="filters"><button onclick="filterLang('all')">ALL</button>{lang_buttons}</div>
  {''.join(cards_html)}
  <script>
    function filterLang(iso) {{
      document.querySelectorAll('.card').forEach(c => {{
        c.style.display = (iso === 'all' || c.dataset.lang === iso) ? '' : 'none';
      }});
    }}
  </script>
</body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v4_out"))
    ap.add_argument("--out-html", type=Path, default=Path("/content/v4_out/mega_v4_inspector.html"))
    args = ap.parse_args()
    html_text = build_v4_inspector_html(args.out_dir)
    args.out_html.write_text(html_text, encoding="utf-8")
    print(f"Wrote {args.out_html} ({args.out_html.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
