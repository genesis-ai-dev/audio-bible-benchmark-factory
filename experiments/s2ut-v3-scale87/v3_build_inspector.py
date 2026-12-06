"""Build interactive v3 87-Language Playable Showdown HTML Inspector (all 4 unseen held-out languages)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import wave
from pathlib import Path
from typing import Any

import numpy as np


def encode_wav(path: str | Path | None, n_bins: int = 180) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
    if nch > 1:
        raw = raw.reshape(-1, nch).mean(axis=1)
    dur_s = round(len(raw) / float(sr), 3)
    bs = max(1, len(raw) // n_bins)
    env = [round(float(np.max(np.abs(raw[i * bs : (i + 1) * bs]))), 4) for i in range(min(n_bins, max(1, len(raw) // bs)))]
    return {"b64": base64.b64encode(p.read_bytes()).decode("ascii"), "sr": sr, "duration_s": dur_s, "envelope": env}


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--v3-dir", type=Path, default=data_dir / "s2ut_v3_scale87")
    ap.add_argument("--run1-dir", type=Path, default=data_dir / "s2ut_stage3_results")
    ap.add_argument("--out-html", type=Path, default=data_dir / "s2ut_v3_scale87" / "s2ut_v3_87lang_inspector.html")
    args = ap.parse_args()

    a1_sum = json.loads((args.v3_dir / "arm1_nllb_summary.json").read_text()) if (args.v3_dir / "arm1_nllb_summary.json").is_file() else {}
    a2_sum = json.loads((args.v3_dir / "arm2_qwen_summary.json").read_text()) if (args.v3_dir / "arm2_qwen_summary.json").is_file() else {}
    a3_sum = json.loads((args.v3_dir / "arm3_audio_icl_summary.json").read_text()) if (args.v3_dir / "arm3_audio_icl_summary.json").is_file() else {}

    cards: list[dict[str, Any]] = []
    for iso in ["btt", "abi", "asm", "pap"]:
        r1_p = args.run1_dir / f"eval_{iso}.json"
        if not r1_p.is_file():
            continue
        r1_data = json.loads(r1_p.read_text(encoding="utf-8"))
        r1_show = [r for r in r1_data["verses"] if r.get("saved_gen_wav")][:4]

        a1_by = {}
        if (args.v3_dir / "arm1_nllb" / f"arm1_eval_{iso}.json").is_file():
            a1_by = {r["vref"]: r for r in json.loads((args.v3_dir / "arm1_nllb" / f"arm1_eval_{iso}.json").read_text())["verses"]}
        a2_by = {}
        if (args.v3_dir / "arm2_qwen" / f"arm2_eval_{iso}.json").is_file():
            a2_by = {r["vref"]: r for r in json.loads((args.v3_dir / "arm2_qwen" / f"arm2_eval_{iso}.json").read_text())["verses"]}
        a3_by = {}
        if (args.v3_dir / "arm3_audio_icl" / f"arm3_eval_{iso}.json").is_file():
            a3_by = {r["vref"]: r for r in json.loads((args.v3_dir / "arm3_audio_icl" / f"arm3_eval_{iso}.json").read_text())["luke_lora_icl"]}

        for r in r1_show:
            vr = r["vref"]
            r_a1 = a1_by.get(vr, {})
            r_a2 = a2_by.get(vr, {})
            r_a3 = a3_by.get(vr, {})
            cards.append({
                "iso3": iso,
                "vref": vr,
                "english_text": r.get("english_text", ""),
                "mms_gt_text": r.get("mms_gt_mimi_text", ""),
                "run1_chrf": r.get("gen_chrf"),
                "run1_mms": r.get("mms_gen_target_text", ""),
                "a1_chrf": r_a1.get("chrf_vs_gold"),
                "a1_mms": r_a1.get("mms_text", ""),
                "a1_spans": r_a1.get("flagged_spans", []),
                "a2_chrf": r_a2.get("chrf_vs_gold"),
                "a2_mms": r_a2.get("mms_text", ""),
                "a2_spans": r_a2.get("flagged_spans", []),
                "a3_chrf": r_a3.get("chrf_vs_gold"),
                "a3_mms": r_a3.get("mms_text", ""),
                "tracks": {
                    "gt": encode_wav(r.get("saved_gt_wav")),
                    "run1": encode_wav(r.get("saved_gen_wav")),
                    "arm1": encode_wav(r_a1.get("wav")),
                    "arm2": encode_wav(r_a2.get("wav")),
                    "arm3": encode_wav(r_a3.get("wav")),
                },
            })

    payload = json.dumps({"arm1": a1_sum, "arm2": a2_sum, "arm3": a3_sum, "cards": cards}, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><title>S2ST v3 — 87-Language Speech-BPE Showdown</title>
<style>
  body{{margin:0;padding:24px;background:#0b0f17;color:#e6edf7;font-family:-apple-system,BlinkMacSystemFont,Inter,sans-serif;}}
  .wrap{{max-width:1240px;margin:0 auto;}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;margin:14px 0;}}
  .card{{background:#121926;border:1px solid #24324a;border-radius:12px;padding:16px;margin-bottom:16px;}}
  .track{{background:#182235;border:1px solid #24324a;border-radius:10px;padding:10px;}}
  audio{{width:100%;height:32px;margin-top:6px;}}
  table{{width:100%;border-collapse:collapse;font-size:13px;}} th,td{{padding:6px 8px;border-bottom:1px solid #1e2a3f;text-align:left;}}
  .asr{{font-size:12px;color:#8fa3bf;margin-top:6px;}} .asr b{{color:#e6edf7;}}
  .pill{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;background:#1e293b;color:#34d399;}}
</style></head><body><div class="wrap">
<h1>Audio Bible S2ST v3 — 87-Language (79 Bible Brain + 8 LangQuest CC0) Speech-BPE Showdown</h1>
<div id="scores" class="grid"></div>
<div id="verses"></div>
</div><script>
const D={payload};
const sc=document.getElementById('scores');
for(const iso of ['btt','abi','asm','pap']){{
  const a1=D.arm1.per_language?.[iso], a2=D.arm2.per_language?.[iso], a3=D.arm3?.per_language?.[iso];
  if(!a1&&!a2&&!a3) continue;
  const d=document.createElement('div'); d.className='card';
  d.innerHTML=`<h3 style="margin:0 0 8px">${{iso.toUpperCase()}}</h3><table><thead><tr><th>Arm</th><th>chrF++ (gold)</th><th>chrF++ (GT audio)</th><th>OOV AUROC</th></tr></thead><tbody>
    <tr><td>Run 1 (20-lang Mimi)</td><td>${{a1?.run1_mimi_chrf??a2?.run1_mimi_chrf??a3?.run1_mimi_chrf??'—'}}</td><td>—</td><td>~0.54</td></tr>
    ${{a1?`<tr><td><b>v3 Arm 1 (87L NLLB+BPE)</b></td><td><b>${{a1.chrf_vs_gold.mean}}</b></td><td>${{a1.chrf_vs_gt_audio.mean}}</td><td>${{Math.max(a1.oov_auroc_leak,a1.oov_auroc_max_z).toFixed(3)}}</td></tr>`:''}}
    ${{a2?`<tr><td><b>v3 Arm 2 (87L Qwen3+BPE)</b></td><td><b>${{a2.chrf_vs_gold.mean}}</b></td><td>${{a2.chrf_vs_gt_audio.mean}}</td><td>${{Math.max(a2.oov_auroc_leak,a2.oov_auroc_max_z).toFixed(3)}}</td></tr>`:''}}
    ${{a3?`<tr><td><b>v3 Arm 3 (87L Audio-ICL)</b></td><td><b>${{a3.regimeB_luke_lora_icl_chrf_gold.mean}}</b></td><td>${{a3.regimeB_luke_lora_icl_chrf_gt_audio.mean}}</td><td>${{a3.oov_auroc_leak.toFixed(3)}}</td></tr>`:''}}
  </tbody></table>`;
  sc.appendChild(d);
}}
const vs=document.getElementById('verses');
for(const c of D.cards){{
  const mk=(lbl,tr,ch,asr)=>tr?`<div class="track"><div><b>${{lbl}}</b> ${{ch!=null?`<span class="pill">${{ch}} chrF++</span>`:''}}</div><audio controls preload="none" src="data:audio/wav;base64,${{tr.b64}}"></audio>${{asr?`<div class="asr"><b>MMS:</b> ${{asr}}</div>`:''}}</div>`:'';
  const d=document.createElement('div'); d.className='card';
  d.innerHTML=`<h3 style="margin:0 0 6px;color:#38bdf8">${{c.iso3.toUpperCase()}} · ${{c.vref}}</h3><div style="font-size:13px;margin-bottom:10px;color:#cbd5e1">${{c.english_text}}</div><div class="grid">
    ${{mk('Real Ground Truth',c.tracks.gt,null,c.mms_gt_text)}}
    ${{mk('Run 1 (20L Mimi)',c.tracks.run1,c.run1_chrf,c.run1_mms)}}
    ${{mk('v3 Arm 1 (87L NLLB+BPE+CodeHiFiGAN)',c.tracks.arm1,c.a1_chrf,c.a1_mms)}}
    ${{mk('v3 Arm 2 (87L Qwen3-4B+BPE+CodeHiFiGAN)',c.tracks.arm2,c.a2_chrf,c.a2_mms)}}
    ${{mk('v3 Arm 3 (87L Audio-ICL+BPE+CodeHiFiGAN)',c.tracks.arm3,c.a3_chrf,c.a3_mms)}}
  </div>`;
  vs.appendChild(d);
}}
</script></body></html>"""
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    print(json.dumps({"html": str(args.out_html), "n_cards": len(cards), "size_mb": round(args.out_html.stat().st_size / 1e6, 2)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
