"""Direction 1 — Stage 4: Score all Direction 1 synthesized WAVs with MMS-1B-all vs Run 1 Baseline.

Computes exact apples-to-apples chrF++ (vs GT audio ASR & vs gold text), CER,
and quality-error AUROC on the identical 120 held-out MRK/ACT/ROM/HEB verses for btt and abi.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoProcessor, Wav2Vec2ForCTC

from audiofactory.metrics import cer, chrf, language_clustered_bootstrap


def bootstrap_ci(vals: list[float]) -> tuple[float, float, float]:
    res = language_clustered_bootstrap({"lang": vals}, n_boot=1000, seed=42)
    return float(res["mean"]), float(res["ci_low"]), float(res["ci_high"])


def load_wav_16k(path: str) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


@torch.no_grad()
def transcribe_batch(model: Wav2Vec2ForCTC, processor: AutoProcessor, wavs: list[np.ndarray]) -> list[str]:
    inp = processor(wavs, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(inp.input_values.cuda(non_blocking=True)).logits
    ids = logits.argmax(dim=-1)
    return [t.strip() for t in processor.batch_decode(ids)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--d1-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_v2_d1_results",
    )
    ap.add_argument(
        "--run1-stage3-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_stage3_results",
    )
    args = ap.parse_args()

    t0 = time.time()
    processor = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="btt")
    model = Wav2Vec2ForCTC.from_pretrained(
        "facebook/mms-1b-all", target_lang="btt", ignore_mismatched_sizes=True
    ).cuda().eval()
    print(f"[D1-MMS] Loaded MMS-1B-all in {time.time()-t0:.1f}s", flush=True)

    comparison: dict[str, Any] = {}
    for iso in ("btt", "abi"):
        pred_path = args.d1_dir / f"d1_predictions_{iso}.json"
        if not pred_path.is_file():
            continue
        data = json.loads(pred_path.read_text(encoding="utf-8"))
        r1 = json.loads((args.run1_stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        r1_by_vref = {r["vref"]: r for r in r1["verses"]}

        processor.tokenizer.set_target_lang(iso)
        model.load_adapter(iso)

        verses = data["verses"]
        # Batch transcribe D1 synthesized WAVs
        bs = 16
        for i in range(0, len(verses), bs):
            chunk = verses[i : i + bs]
            wavs = [load_wav_16k(r["d1_wav"]) for r in chunk]
            txts = transcribe_batch(model, processor, wavs)
            for r, txt in zip(chunk, txts, strict=True):
                r1_rec = r1_by_vref[r["vref"]]
                r["d1_mms_text"] = txt
                gt_audio_txt = r1_rec.get("mms_gt_mimi_text", "")
                gold_txt = r1_rec.get("gold_target_text", "")
                r["mms_gt_target_text"] = gt_audio_txt
                r["run1_chrf_vs_gt_audio"] = r1_rec.get("gen_chrf")
                r["run1_mms_gen_text"] = r1_rec.get("mms_gen_target_text", "")
                r["d1_chrf_vs_gt_audio"] = round(chrf(gt_audio_txt, txt), 2) if gt_audio_txt else 0.0
                r["d1_cer_vs_gt_audio"] = round(cer(gt_audio_txt, txt), 4) if gt_audio_txt else 1.0
                r["d1_chrf_vs_gold_text"] = round(chrf(gold_txt, txt), 2) if gold_txt else 0.0
                if r.get("d1_oracle_ipa_wav"):
                    otxt = transcribe_batch(model, processor, [load_wav_16k(r["d1_oracle_ipa_wav"])])[0]
                    r["d1_oracle_mms_text"] = otxt
                    r["d1_oracle_chrf_vs_gt_audio"] = round(chrf(gt_audio_txt, otxt), 2) if gt_audio_txt else 0.0

        d1_chrfs = [r["d1_chrf_vs_gold_text"] for r in verses]
        d1_vs_mimi = [r["d1_chrf_vs_gt_audio"] for r in verses]
        r1_chrfs = [float(r["run1_chrf_vs_gt_audio"]) for r in verses if r.get("run1_chrf_vs_gt_audio") is not None]
        d1_cers = [r["d1_cer_vs_gt_audio"] for r in verses]

        # Poor quality detection AUROC (bottom quartile chrF++)
        q25 = float(np.percentile(d1_chrfs, 25))
        y_poor = [1 if c <= q25 else 0 for c in d1_chrfs]
        auroc_poor = roc_auc_score(y_poor, [r["max_oov_z"] for r in verses]) if len(set(y_poor)) == 2 else 0.5
        auroc_poor_nll = roc_auc_score(y_poor, [r["mean_nll"] for r in verses]) if len(set(y_poor)) == 2 else 0.5

        d1_mean, d1_lo, d1_hi = bootstrap_ci(d1_chrfs)
        d1m_mean, d1m_lo, d1m_hi = bootstrap_ci(d1_vs_mimi)
        r1_mean, r1_lo, r1_hi = bootstrap_ci(r1_chrfs)
        comparison[iso] = {
            "language": data["summary"]["language"],
            "n_verses": len(verses),
            "run1_mimi_chrf": {"mean": round(r1_mean, 2), "ci_low": round(r1_lo, 2), "ci_high": round(r1_hi, 2)},
            "d1_ipa_qwen_toucan_chrf": {"mean": round(d1_mean, 2), "ci_low": round(d1_lo, 2), "ci_high": round(d1_hi, 2)},
            "d1_chrf_vs_gt_audio_asr": {"mean": round(d1m_mean, 2), "ci_low": round(d1m_lo, 2), "ci_high": round(d1m_hi, 2)},
            "delta_chrf_d1_vs_run1": round(d1_mean - r1_mean, 2),
            "d1_mean_cer": round(float(np.mean(d1_cers)), 4),
            "d1_oov_presence_auroc": data["summary"]["oov_presence_auroc_leak"],
            "d1_oov_presence_auroc_max_z": data["summary"]["oov_presence_auroc_max_z"],
            "d1_oov_presence_auroc_leak": data["summary"]["oov_presence_auroc_leak"],
            "d1_poor_quality_auroc_max_z": round(float(auroc_poor), 4),
            "d1_poor_quality_auroc_nll": round(float(auroc_poor_nll), 4),
            "discovered_ipa_neighbors": data["summary"]["discovered_ipa_neighbors"],
        }
        data["eval_comparison"] = comparison[iso]
        pred_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[D1-MMS {iso}] {json.dumps(comparison[iso], indent=2)}", flush=True)

    (args.d1_dir / "d1_mms_summary.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
