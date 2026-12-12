"""Stage 3: Unified blind evaluation (MMS-1B-all chrF++ + 95% bootstrap CI,
SpeechBrain ECAPA-TDNN, 8-Gate Blind Audio Bible QA) and interactive HTML
learning-curve dashboard with playable side-by-side verse audio.

Run in two phases using existing specialized venvs on hermes-linux:
  1. --phase mms       (in ebible-benchmark-factory/.venv-gpu)
  2. --phase qa_render (in ims-toucan/venv)
"""

from __future__ import annotations

import base64
import html
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_SRC = Path(os.environ.get("AUDIO_FACTORY_SRC", str(THIS_DIR.parents[1] / "src")))
for p in (THIS_DIR, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_utils import ALL_BUDGETS

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "/media/clear/extradrive1/bible-brain-audio"))
BENCH_ROOT = DATA_ROOT / "omnivoice_bench"
RESULTS_DIR = BENCH_ROOT / "results"
LANGS = [x.strip() for x in os.environ.get("OV_BENCH_LANGS", "btt,gbk").split(",") if x.strip()]


def read_wav16(p: str | Path) -> tuple[np.ndarray, float]:
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != 16000 and len(arr) > 1:
        n_out = max(1, round(len(arr) * 16000 / sr))
        arr = np.interp(
            np.linspace(0, 1, n_out, endpoint=False),
            np.linspace(0, 1, len(arr), endpoint=False),
            arr,
        ).astype(np.float32)
    return arr, len(arr) / 16000.0


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def build_track_specs(
    iso: str,
    lang_info: dict[str, Any],
    ov_summary: dict[str, Any],
    f5_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect ordered track definitions for one language."""
    specs: list[dict[str, Any]] = [
        {
            "track_id": "human_gt",
            "model": "human",
            "budget": "gt",
            "label": "Human Studio GT",
            "train_wall_s": 0.0,
            "rtf": 0.0,
            "wavs": [h["gt_wav"] for h in lang_info["holdout_verses"]],
        }
    ]
    ov_lang = ov_summary["languages"][iso]
    for b in ALL_BUDGETS:
        bdata = ov_lang["budgets"][b]
        specs.append(
            {
                "track_id": f"omnivoice_{b}",
                "model": "omnivoice",
                "budget": b,
                "label": f"OmniVoice ({b})",
                "train_wall_s": float(bdata.get("train_wall_s", 0.0)),
                "rtf": float(bdata.get("rtf", 0.0)),
                "wavs": [v["wav_16k"] for v in bdata["verses"]],
            }
        )
    if iso == "gbk" and "0m_dgo_hint" in ov_lang:
        hdata = ov_lang["0m_dgo_hint"]
        specs.append(
            {
                "track_id": "omnivoice_0m_dgo_hint",
                "model": "omnivoice_hint",
                "budget": "0m_dgo_hint",
                "label": "OmniVoice (0m, lang='dgo')",
                "train_wall_s": 0.0,
                "rtf": float(hdata.get("rtf", 0.0)),
                "wavs": [v["wav_16k"] for v in hdata["verses"]],
            }
        )

    f5_lang = f5_summary["languages"][iso]
    for b in ALL_BUDGETS:
        bdata = f5_lang["budgets"][b]
        specs.append(
            {
                "track_id": f"f5tts_{b}",
                "model": "f5tts",
                "budget": b,
                "label": f"F5-TTS ({b})",
                "train_wall_s": float(bdata.get("train_wall_s", 0.0)),
                "rtf": float(bdata.get("rtf", 0.0)),
                "wavs": [v["wav_16k"] for v in bdata["verses"]],
            }
        )
    return specs


def run_mms_phase() -> None:
    import sacrebleu
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    t0 = time.time()
    splits = json.loads((BENCH_ROOT / "splits_manifest.json").read_text(encoding="utf-8"))
    ov_sum = json.loads((RESULTS_DIR / "omnivoice_run_summary.json").read_text(encoding="utf-8"))
    f5_sum = json.loads((RESULTS_DIR / "f5tts_run_summary.json").read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to(device).eval()

    out: dict[str, Any] = {"languages": {}}
    for iso in LANGS:
        lang_info = splits["languages"][iso]
        proc.tokenizer.set_target_lang(iso)
        model.load_adapter(iso)

        specs = build_track_specs(iso, lang_info, ov_sum, f5_sum)
        track_results: dict[str, Any] = {}
        human_texts: list[str] = []

        for sp in specs:
            tid = sp["track_id"]
            per_verse: list[dict[str, Any]] = []
            chrf_gold_list: list[float] = []
            chrf_hum_list: list[float] = []

            for idx, (hitem, wav_path) in enumerate(zip(lang_info["holdout_verses"], sp["wavs"], strict=True)):
                arr, dur_s = read_wav16(wav_path)
                inp = proc(arr, sampling_rate=16000, return_tensors="pt").to(device)
                with torch.no_grad():
                    ids = model(**inp).logits[0].argmax(dim=-1).cpu().tolist()
                hyp = proc.decode(ids)
                if tid == "human_gt":
                    human_texts.append(hyp)

                c_gold = float(sacrebleu.sentence_chrf(hyp, [hitem["native_text"]], word_order=2).score)
                hum_ref = human_texts[idx]
                c_hum = float(sacrebleu.sentence_chrf(hyp, [hum_ref], word_order=2).score) if hum_ref.strip() else 0.0
                chrf_gold_list.append(c_gold)
                chrf_hum_list.append(c_hum)
                per_verse.append(
                    {
                        "vref": hitem["vref"],
                        "duration_s": round(dur_s, 3),
                        "mms_text": hyp,
                        "chrf_vs_gold": round(c_gold, 2),
                        "chrf_vs_human": round(c_hum, 2),
                    }
                )

            track_results[tid] = {
                "track_id": tid,
                "model": sp["model"],
                "budget": sp["budget"],
                "label": sp["label"],
                "train_wall_s": sp["train_wall_s"],
                "rtf": sp["rtf"],
                "mean_chrf_vs_gold": round(float(np.mean(chrf_gold_list)), 2),
                "ci95_chrf_vs_gold": bootstrap_ci(chrf_gold_list),
                "mean_chrf_vs_human": round(float(np.mean(chrf_hum_list)), 2),
                "verses": per_verse,
            }
            print(
                f"[MMS | {iso} | {tid:<22}] chrF++={track_results[tid]['mean_chrf_vs_gold']:5.2f} "
                f"{track_results[tid]['ci95_chrf_vs_gold']} | vsHuman={track_results[tid]['mean_chrf_vs_human']:5.2f}"
            )

        out["languages"][iso] = track_results

    out_path = RESULTS_DIR / "mms_eval_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[MMS] DONE in {time.time() - t0:.1f}s -> {out_path}")


def encode_mp3_data_uri(wav_path: str | Path) -> str:
    """Encode 16kHz WAV to compact 64kbps MP3 data URI (falls back to WAV if needed)."""
    p = Path(wav_path)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp_mp3 = Path(tf.name)
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-codec:a", "libmp3lame", "-b:a", "64k", str(tmp_mp3)],
            check=False,
        )
        if res.returncode == 0 and tmp_mp3.exists() and tmp_mp3.stat().st_size > 200:
            b64 = base64.b64encode(tmp_mp3.read_bytes()).decode("ascii")
            return f"data:audio/mpeg;base64,{b64}"
    finally:
        tmp_mp3.unlink(missing_ok=True)
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _svg_learning_curve(iso: str, lang_name: str, tracks: dict[str, Any], metric_key: str, y_label: str, y_max: float) -> str:
    w, h = 560, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    budgets = ["0m", "10m", "30m", "60m", "full_luke"]
    labels = ["0m (ZS)", "10m", "30m", "60m", "Full (~3h)"]
    xs = [pad_l + (i / (len(budgets) - 1)) * plot_w for i in range(len(budgets))]

    def y_px(v: float) -> float:
        clamped = max(0.0, min(y_max, v))
        return pad_t + plot_h * (1.0 - clamped / y_max)

    lines: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="curve-svg" role="img" aria-label="{html.escape(lang_name)} {html.escape(y_label)}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="22" fill="#e2e8f0" font-size="13" font-weight="600">{html.escape(lang_name)} ({iso}) — {html.escape(y_label)}</text>',
    ]
    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = y_max * frac
        yp = y_px(val)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lbl = f"{val:.2f}" if y_max <= 1.05 else f"{val:.0f}"
        lines.append(f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{lbl}</text>')

    for xp, lbl in zip(xs, labels):
        lines.append(f'<text x="{xp:.1f}" y="{h - 14}" text-anchor="middle" fill="#cbd5e1" font-size="11">{lbl}</text>')

    # Human ceiling line
    hum_val = float(tracks["human_gt"][metric_key])
    hy = y_px(hum_val)
    lines.append(f'<line x1="{pad_l}" y1="{hy:.1f}" x2="{w - pad_r}" y2="{hy:.1f}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.5"/>')
    hum_fmt = f"{hum_val:.3f}" if y_max <= 1.05 else f"{hum_val:.1f}"
    lines.append(f'<text x="{w - pad_r - 2}" y="{max(pad_t + 10, hy - 5):.1f}" text-anchor="end" fill="#cbd5e1" font-size="10">Human GT ({hum_fmt})</text>')

    # Plot OmniVoice (teal) and F5-TTS (amber/orange)
    for prefix, color, name in [("omnivoice", "#2dd4bf", "OmniVoice"), ("f5tts", "#fb923c", "F5-TTS")]:
        pts = []
        vals = []
        for xp, b in zip(xs, budgets):
            v = float(tracks[f"{prefix}_{b}"][metric_key])
            vals.append(v)
            pts.append((xp, y_px(v), v))
        d_str = " ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y, _) in enumerate(pts))
        lines.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>')
        for x, y, v in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="1.5"/>')
            v_str = f"{v:.2f}" if y_max <= 1.05 else f"{v:.1f}"
            dy = -9 if prefix == "omnivoice" else 16
            lines.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{color}" font-size="10" font-weight="600">{v_str}</text>')

    # Bonus dgo hint dot for gbk
    if iso == "gbk" and "omnivoice_0m_dgo_hint" in tracks:
        hv = float(tracks["omnivoice_0m_dgo_hint"][metric_key])
        hy_pt = y_px(hv)
        lines.append(f'<circle cx="{xs[0]:.1f}" cy="{hy_pt:.1f}" r="4.5" fill="#a78bfa" stroke="#0f172a" stroke-width="1.5"/>')
        hfmt = f"{hv:.2f}" if y_max <= 1.05 else f"{hv:.1f}"
        lines.append(f'<text x="{xs[0] + 8:.1f}" y="{hy_pt + 4:.1f}" fill="#a78bfa" font-size="10">0m dgo-hint ({hfmt})</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def render_html_report(
    splits: dict[str, Any],
    summary_export: dict[str, Any],
    verse_payload: dict[str, Any],
) -> str:
    svgs = []
    for iso in LANGS:
        lname = splits["languages"][iso]["name"]
        tracks = summary_export["languages"][iso]["tracks"]
        svgs.append(_svg_learning_curve(iso, lname, tracks, "mean_chrf_vs_gold", "Blind MMS-1B-all chrF++ ↑", 85.0))
        svgs.append(_svg_learning_curve(iso, lname, tracks, "mean_ecapa_sim", "ECAPA Voice Lock ↑", 1.0))

    table_rows = []
    for iso in LANGS:
        tracks = summary_export["languages"][iso]["tracks"]
        for t in tracks.values():
            ci = t["ci95_chrf_vs_gold"]
            t_min = f"{t['train_wall_s'] / 60.0:.1f}m" if t["train_wall_s"] > 0 else "0.0m"
            rtf_s = f"{t['rtf']:.3f}" if t["rtf"] > 0 else "—"
            table_rows.append(
                f"<tr><td>{html.escape(iso)}</td><td>{html.escape(t['label'])}</td>"
                f"<td><strong>{t['mean_chrf_vs_gold']:.2f}</strong> <span class='muted'>[{ci[0]:.1f}, {ci[1]:.1f}]</span></td>"
                f"<td>{t['mean_chrf_vs_human']:.2f}</td>"
                f"<td>{t['mean_ecapa_sim']:.4f}</td>"
                f"<td>{t['mean_gates_passed']:.2f} / 7</td>"
                f"<td>{t_min}</td><td>{rtf_s}</td></tr>"
            )

    payload_json = json.dumps(verse_payload, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmniVoice vs. F5-TTS — Minutes-to-Hours Low-Resource Learning Curve</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #020617; color: #e2e8f0; line-height: 1.5; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 28px 20px 64px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  .sub {{ color: #94a3b8; margin-bottom: 24px; font-size: 14px; }}
  .legend {{ display: flex; gap: 18px; flex-wrap: wrap; margin-bottom: 18px; font-size: 13px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; margin-right: 6px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; margin-bottom: 28px; }}
  .curve-svg {{ width: 100%; height: auto; border: 1px solid #1e293b; border-radius: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #0f172a; border-radius: 12px; overflow: hidden; margin-bottom: 28px; font-size: 13px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #1e293b; }}
  th {{ background: #1e293b; color: #cbd5e1; font-weight: 600; }}
  .muted {{ color: #94a3b8; font-size: 11px; }}
  .inspector {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; }}
  .controls {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 16px; }}
  select {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 8px 12px; font-size: 13px; }}
  .verse-box {{ background: #020617; border: 1px solid #1e293b; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
  .track-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
  .card {{ background: #020617; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; }}
  .card h4 {{ margin: 0 0 6px; font-size: 13px; display: flex; justify-content: space-between; }}
  .badge {{ background: #1e293b; padding: 2px 7px; border-radius: 6px; font-size: 11px; color: #cbd5e1; }}
  audio {{ width: 100%; height: 34px; margin: 6px 0; }}
  .asr {{ font-size: 12px; color: #cbd5e1; word-break: break-word; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>OmniVoice vs. F5-TTS: Minutes → Hours Low-Resource Learning Curve</h1>
  <div class="sub">Zero-leakage holdout benchmark on two 100% unseen languages (<b>btt</b> Bete-Bendi Latin &amp; <b>gbk</b> Gaddi Devanagari): trained strictly on nested Luke prefixes (0m, 10m, 30m, 60m, Full Luke) and evaluated blindly on Acts ch. 1–4 with MMS-1B-all + SpeechBrain ECAPA-TDNN + 8-Gate QA.</div>
  <div class="legend">
    <span><span class="dot" style="background:#2dd4bf"></span>OmniVoice (Qwen3-0.6B NAR, LoRA, native script)</span>
    <span><span class="dot" style="background:#fb923c"></span>F5-TTS v1 Base (335M Flow DiT, use_ema=False, romanized Devanagari)</span>
    <span><span class="dot" style="background:#a78bfa"></span>OmniVoice 0m w/ language='dgo' cousin hint (gbk only)</span>
    <span><span class="dot" style="background:#94a3b8"></span>Human Studio GT ceiling</span>
  </div>

  <div class="grid">
    {"".join(svgs)}
  </div>

  <table>
    <thead>
      <tr><th>ISO</th><th>Model / Budget</th><th>Blind MMS chrF++ [95% CI]</th><th>vs. Human Audio</th><th>ECAPA Voice Lock</th><th>8-Gate QA</th><th>Train Time</th><th>RTF</th></tr>
    </thead>
    <tbody>
      {"".join(table_rows)}
    </tbody>
  </table>

  <div class="inspector">
    <h2 style="margin-top:0;font-size:18px;">Playable Holdout Verse Inspector</h2>
    <div class="controls">
      <label>Language: <select id="langSel"></select></label>
      <label>Verse: <select id="verseSel"></select></label>
    </div>
    <div id="verseInfo" class="verse-box"></div>
    <div id="trackCards" class="track-grid"></div>
  </div>
</div>
<script>
const PAYLOAD = {payload_json};
const langSel = document.getElementById('langSel');
const verseSel = document.getElementById('verseSel');
const verseInfo = document.getElementById('verseInfo');
const trackCards = document.getElementById('trackCards');

for (const iso of Object.keys(PAYLOAD)) {{
  const opt = document.createElement('option');
  opt.value = iso;
  opt.textContent = `${{iso}} — ${{PAYLOAD[iso].name}}`;
  langSel.appendChild(opt);
}}

function populateVerses() {{
  const iso = langSel.value;
  verseSel.innerHTML = '';
  PAYLOAD[iso].verses.forEach((v, i) => {{
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = v.vref;
    verseSel.appendChild(opt);
  }});
  renderVerse();
}}

function renderVerse() {{
  const iso = langSel.value;
  const v = PAYLOAD[iso].verses[Number(verseSel.value) || 0];
  verseInfo.innerHTML = `<div><b>${{v.vref}}</b> &middot; <span class="muted">Gold target:</span> ${{v.native_text}}</div>` +
    (v.source_text ? `<div class="muted" style="margin-top:4px;">English: ${{v.source_text}}</div>` : '');
  trackCards.innerHTML = '';
  for (const t of v.tracks) {{
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      <h4><span>${{t.label}}</span><span class="badge">chrF++ ${{t.chrf_vs_gold.toFixed(1)}} &middot; ECAPA ${{t.ecapa_sim.toFixed(2)}} &middot; ${{t.gates_passed}}/7</span></h4>
      <audio controls preload="none" src="${{t.audio_uri}}"></audio>
      <div class="asr"><span class="muted">MMS-1B:</span> ${{t.mms_text || '<i>(empty)</i>'}}</div>
    `;
    trackCards.appendChild(card);
  }}
}}

langSel.addEventListener('change', populateVerses);
verseSel.addEventListener('change', renderVerse);
populateVerses();
</script>
</body>
</html>"""


def run_qa_render_phase() -> None:
    import torch
    from speechbrain.pretrained import EncoderClassifier

    from audiofactory.qa_battery import (
        AudioBibleQABattery,
        NarratorReferenceProfile,
        ReferenceClip,
        load_wav_mono,
    )

    t0 = time.time()
    splits = json.loads((BENCH_ROOT / "splits_manifest.json").read_text(encoding="utf-8"))
    ov_sum = json.loads((RESULTS_DIR / "omnivoice_run_summary.json").read_text(encoding="utf-8"))
    f5_sum = json.loads((RESULTS_DIR / "f5tts_run_summary.json").read_text(encoding="utf-8"))
    mms_res = json.loads((RESULTS_DIR / "mms_eval_results.json").read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(DATA_ROOT / "hf-cache" / "ecapa_voxceleb"),
        run_opts={"device": device},
    )

    def embed_ecapa(wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32)
        if len(x) < 4000:
            x = np.pad(x, (0, 4000 - len(x)))
        with torch.no_grad():
            e = clf.encode_batch(torch.from_numpy(x).unsqueeze(0).to(device)).squeeze().cpu().numpy().astype(np.float32)
        return e / (float(np.linalg.norm(e)) + 1e-8)

    summary_export: dict[str, Any] = {"languages": {}}
    verse_payload: dict[str, Any] = {}

    for iso in LANGS:
        lang_info = splits["languages"][iso]
        refs: list[ReferenceClip] = []
        for r in lang_info["luke_refs"]:
            w, sr = load_wav_mono(r["wav"], 16000)
            refs.append(ReferenceClip(vref=r["vref"], wav=w, sr=sr, source_text=r.get("source_text", ""), speaker_emb=embed_ecapa(w)))
        profile = NarratorReferenceProfile(language=iso, vq_k=64).fit(
            refs, speaker_backend_name="deterministic:SpeechBrain-ECAPA-TDNN"
        )
        battery = AudioBibleQABattery(profile)

        specs = build_track_specs(iso, lang_info, ov_sum, f5_sum)
        mms_tracks = mms_res["languages"][iso]

        tracks_summary: dict[str, Any] = {}
        # Pre-seed per-verse container
        verse_items = [
            {
                "vref": h["vref"],
                "native_text": h["native_text"],
                "source_text": h.get("source_text", ""),
                "tracks": [],
            }
            for h in lang_info["holdout_verses"]
        ]

        for sp in specs:
            tid = sp["track_id"]
            mtr = mms_tracks[tid]
            ecapas: list[float] = []
            gates: list[int] = []

            for idx, (hitem, wav_path, mv) in enumerate(zip(lang_info["holdout_verses"], sp["wavs"], mtr["verses"], strict=True)):
                w, sr = load_wav_mono(wav_path, 16000)
                emb = embed_ecapa(w)
                rep = battery.audit_verse(
                    item_id=f"{iso}_{tid}_{idx}",
                    vref=hitem["vref"],
                    track=sp["label"],
                    wav=w,
                    sr=sr,
                    source_text=hitem.get("source_text", ""),
                    speaker_emb=emb,
                    asr_text=mv["mms_text"],
                    reference_target_text=hitem["native_text"],
                    asr_chrf=mv["chrf_vs_gold"],
                )
                gmap = {g.gate: g.metrics for g in rep.gates}
                esim = float(gmap["A03_narrator_voice_identity"]["narrator_sim"])
                ecapas.append(esim)
                gates.append(rep.pass_count)
                verse_items[idx]["tracks"].append(
                    {
                        "track_id": tid,
                        "label": sp["label"],
                        "chrf_vs_gold": mv["chrf_vs_gold"],
                        "chrf_vs_human": mv["chrf_vs_human"],
                        "ecapa_sim": round(esim, 4),
                        "gates_passed": rep.pass_count,
                        "mms_text": mv["mms_text"],
                        "audio_uri": encode_mp3_data_uri(wav_path),
                    }
                )

            tracks_summary[tid] = {
                "track_id": tid,
                "model": sp["model"],
                "budget": sp["budget"],
                "label": sp["label"],
                "train_wall_s": round(sp["train_wall_s"], 2),
                "rtf": round(sp["rtf"], 4),
                "mean_chrf_vs_gold": mtr["mean_chrf_vs_gold"],
                "ci95_chrf_vs_gold": mtr["ci95_chrf_vs_gold"],
                "mean_chrf_vs_human": mtr["mean_chrf_vs_human"],
                "mean_ecapa_sim": round(float(np.mean(ecapas)), 4),
                "mean_gates_passed": round(float(np.mean(gates)), 2),
            }
            print(
                f"[QA | {iso} | {tid:<22}] chrF++={tracks_summary[tid]['mean_chrf_vs_gold']:5.2f} | "
                f"ECAPA={tracks_summary[tid]['mean_ecapa_sim']:.4f} | Gates={tracks_summary[tid]['mean_gates_passed']:.2f}/7"
            )

        summary_export["languages"][iso] = {
            "name": lang_info["name"],
            "script": lang_info["script"],
            "source": lang_info["source"],
            "budgets": {
                b: {
                    "n_verses": lang_info["budgets"][b]["n_verses"],
                    "total_minutes": lang_info["budgets"][b]["total_minutes"],
                }
                for b in ("10m", "30m", "60m", "full_luke")
            },
            "tracks": tracks_summary,
        }
        verse_payload[iso] = {"name": lang_info["name"], "verses": verse_items}

    sum_path = RESULTS_DIR / "learning_curve_summary.json"
    sum_path.write_text(json.dumps(summary_export, indent=2, ensure_ascii=False), encoding="utf-8")

    html_str = render_html_report(splits, summary_export, verse_payload)
    html_path = RESULTS_DIR / "omnivoice_vs_f5_learning_curve.html"
    html_path.write_text(html_str, encoding="utf-8")
    print(f"\n[QA+Render] DONE in {time.time() - t0:.1f}s -> {html_path} ({html_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "mms"
    if phase == "mms":
        run_mms_phase()
    elif phase == "qa_render":
        run_qa_render_phase()
    else:
        raise ValueError(f"Unknown phase {phase!r}; expected 'mms' or 'qa_render'")


if __name__ == "__main__":
    main()
