"""Merge Colab VM factory_status.json files and render a live, self-contained HTML dashboard."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ot_text import BATCH_C_AWAITING_ZIP, LANGUAGE_SPECS


def build_dashboard_html(vm_statuses: list[dict[str, Any]]) -> str:
    merged_langs: dict[str, dict[str, Any]] = {}
    for st in vm_statuses:
        vm_name = st.get("vm", "colab")
        for iso, ldata in st.get("languages", {}).items():
            entry = dict(ldata)
            entry["vm"] = vm_name
            merged_langs[iso] = entry

    rows_html: list[str] = []
    preview_cards: list[str] = []
    tot_books_done = 0
    tot_verses_done = 0
    tot_hours_done = 0.0

    for iso, spec in LANGUAGE_SPECS.items():
        ld = merged_langs.get(iso, {"iso": iso, "name": spec["name"], "state": "QUEUED", "vm": "—"})
        state = ld.get("state", "QUEUED")
        attempts = ld.get("attempts", [])
        last_att = attempts[-1] if attempts else {}
        ch_done = int(ld.get("ot_done_chapters", 0))
        ch_tot = int(ld.get("ot_total_chapters", 0))
        vs_done = int(ld.get("ot_done_verses", 0))
        vs_tot = int(ld.get("ot_total_verses", 0))
        hrs = float(ld.get("ot_audio_hours", 0.0))
        tot_verses_done += vs_done
        tot_hours_done += hrs
        if state == "DONE_OT":
            tot_books_done += ch_done

        pct = (100.0 * vs_done / max(1, vs_tot)) if vs_tot > 0 else (100.0 if state == "DONE_OT" else 0.0)
        sim_str = f"{last_att['mean_speaker_sim']:.3f}" if "mean_speaker_sim" in last_att else "—"
        qa_str = f"{last_att['mean_gates_passed']:.2f}/7" if "mean_gates_passed" in last_att else "—"
        mms_str = f"{last_att['mean_mms_chrf']:.1f}" if last_att.get("mean_mms_chrf") is not None else "—"
        att_str = f"{len(attempts)} ({'PASS' if last_att.get('passed') else state})" if attempts else state

        badge_cls = "ok" if state == "DONE_OT" else ("warn" if "ATTEMPT" in state or "SYNTH" in state else ("fail" if "SKIP" in state or "FAIL" in state else "muted"))
        rows_html.append(
            f"<tr>"
            f"<td><b>{html.escape(iso)}</b><div class='sub'>{html.escape(spec['name'])} ({html.escape(spec['script'])})</div></td>"
            f"<td>{html.escape(str(ld.get('vm', '—')))}</td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(state)}</span></td>"
            f"<td>{html.escape(att_str)}</td>"
            f"<td>{sim_str}</td>"
            f"<td>{qa_str}</td>"
            f"<td>{mms_str}</td>"
            f"<td><div>{vs_done:,} / {vs_tot:,} v ({ch_done}/{ch_tot} ch) · {hrs:.2f}h</div>"
            f"<div class='bar'><div class='fill' style='width:{pct:.1f}%'></div></div></td>"
            f"</tr>"
        )

        nt_p = ld.get("nt_previews")
        ot_ps = ld.get("ot_previews", [])
        if nt_p or ot_ps:
            card_parts = [f"<div class='card'><h3>{html.escape(iso)} — {html.escape(spec['name'])} <span class='sub'>({html.escape(spec['license'])})</span></h3>"]
            if nt_p:
                card_parts.append(
                    f"<div class='clip'><b>NT Holdout ({html.escape(nt_p['holdout_vref'])}):</b> {html.escape(nt_p['holdout_text'][:180])}"
                    f"<div class='pair'><div><span class='sub'>Human Studio GT</span><audio controls preload='none' src='{nt_p['human_gt_uri']}'></audio></div>"
                    f"<div><span class='sub'>OmniVoice LoRA Clone (AI Draft)</span><audio controls preload='none' src='{nt_p['ai_clone_uri']}'></audio></div></div></div>"
                )
            for op in ot_ps:
                card_parts.append(
                    f"<div class='clip'><b>New OT Audio ({html.escape(op['vref'])}, {op['duration_s']}s) — AI Draft Preview:</b> "
                    f"{html.escape(op['text'][:180])}<audio controls preload='none' src='{op['audio_uri']}'></audio></div>"
                )
            card_parts.append("</div>")
            preview_cards.append("".join(card_parts))

    batch_c_rows = "".join(
        f"<tr><td>{html.escape(b['iso'])}</td><td>{html.escape(b['name'])}</td><td>{html.escape(b['davar_id'])}</td><td>{b['ot_books']} books / {b['ot_verses']:,} verses</td><td>Awaiting Davar .zip export</td></tr>"
        for b in BATCH_C_AWAITING_ZIP
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Davar Old Testament Audio Factory — Live Status &amp; QA</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#020617; color:#e2e8f0; line-height:1.5; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:26px 20px 60px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  .sub {{ color:#94a3b8; font-size:12px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:18px 0 24px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .kpi .v {{ font-size:24px; font-weight:700; color:#2dd4bf; }}
  table {{ width:100%; border-collapse:collapse; background:#0f172a; border-radius:10px; overflow:hidden; margin-bottom:24px; font-size:13px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #1e293b; text-align:left; vertical-align:top; }}
  th {{ background:#1e293b; color:#cbd5e1; }}
  .badge {{ padding:2px 8px; border-radius:6px; font-size:11px; font-weight:600; }}
  .ok {{ background:#064e3b; color:#6ee7b7; }}
  .warn {{ background:#451a03; color:#fdba74; }}
  .fail {{ background:#450a0a; color:#fca5a5; }}
  .muted {{ background:#1e293b; color:#94a3b8; }}
  .bar {{ width:100%; height:6px; background:#1e293b; border-radius:999px; margin-top:6px; overflow:hidden; }}
  .fill {{ height:100%; background:#2dd4bf; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:16px; margin-bottom:16px; }}
  .clip {{ background:#020617; border:1px solid #1e293b; border-radius:8px; padding:10px 12px; margin-top:10px; font-size:13px; }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:8px; }}
  audio {{ width:100%; height:32px; margin-top:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Davar Old Testament Audio Factory (AI-Voiced First-Draft Previews)</h1>
  <div class="sub">Autonomous OmniVoice LoRA training on Davar/Bible Brain NT audio → strict zero-leakage NT holdout gate (up to 3 self-healing attempts) → full batched Old Testament MP3 synthesis. All outputs are transparently tagged as AI-voiced first-draft previews for narrator and community review.</div>
  <div class="kpis">
    <div class="kpi"><div class="sub">API-Ready Queue</div><div class="v">{len(LANGUAGE_SPECS)} languages</div></div>
    <div class="kpi"><div class="sub">OT Verses Synthesized</div><div class="v">{tot_verses_done:,}</div></div>
    <div class="kpi"><div class="sub">OT Audio Hours</div><div class="v">{tot_hours_done:.2f}h</div></div>
    <div class="kpi"><div class="sub">Completed OT Chapters</div><div class="v">{tot_books_done}</div></div>
  </div>
  <table>
    <thead><tr><th>Language</th><th>VM</th><th>State</th><th>Attempts / Gate</th><th>Speaker Sim</th><th>8-Gate QA</th><th>MMS chrF++</th><th>OT Progress</th></tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  <h2>Playable NT Holdout vs. New Old Testament Drafts</h2>
  {"".join(preview_cards) if preview_cards else "<div class='sub'>Audio previews appear as each language passes QA and completes OT synthesis.</div>"}
  <h2 style="margin-top:28px;">Batch C — Awaiting Davar .zip Exports (Cloudflare-gated audio.dbs.org)</h2>
  <table>
    <thead><tr><th>ISO</th><th>Language</th><th>Davar ID</th><th>Available eBible OT</th><th>Status</th></tr></thead>
    <tbody>{batch_c_rows}</tbody>
  </table>
</div>
</body>
</html>"""


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: render_dashboard.py <out.html> <status1.json> [<status2.json> ...]")
    out_html = Path(sys.argv[1])
    statuses = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[2:] if Path(p).exists()]
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(build_dashboard_html(statuses), encoding="utf-8")
    print(f"Rendered dashboard -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
