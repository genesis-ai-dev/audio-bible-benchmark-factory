"""Stage 2: Run F5-TTS zero-shot (0m) + fine-tuning (10m, 30m, 60m, full_luke)
across btt (Latin) and gbk (Devanagari romanized) on GPU 1.

CRITICAL: Always generates fine-tuned holdouts with use_ema=False!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from importlib.resources import files
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bench_utils import TRAIN_BUDGETS

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "/media/clear/extradrive1/bible-brain-audio"))
BENCH_ROOT = DATA_ROOT / "omnivoice_bench"
F5_ROOT = BENCH_ROOT / "runs" / "f5tts"

BUDGET_HPARAMS: dict[str, dict[str, Any]] = {
    "10m": {"epochs": 180, "lr": "7.5e-5", "warmup_updates": 50},
    "30m": {"epochs": 90, "lr": "7.5e-5", "warmup_updates": 100},
    "60m": {"epochs": 60, "lr": "7.5e-5", "warmup_updates": 150},
    "full_luke": {"epochs": 45, "lr": "7.5e-5", "warmup_updates": 250},
}

LANGS = [x.strip() for x in os.environ.get("OV_BENCH_LANGS", "btt,gbk").split(",") if x.strip()]


def generate_holdouts(
    f5_model: Any,
    lang_info: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    out_16k_dir = out_dir / "holdout_16k"
    out_24k_dir = out_dir / "holdout_24k"
    out_16k_dir.mkdir(parents=True, exist_ok=True)
    out_24k_dir.mkdir(parents=True, exist_ok=True)

    prompt_wav = lang_info["prompt_wav"]
    prompt_text = lang_info["prompt_f5_text"]

    items_out: list[dict[str, Any]] = []
    total_gen_wall_s = 0.0
    total_audio_s = 0.0

    for idx, item in enumerate(lang_info["holdout_verses"]):
        vslug = item["vref"].replace(" ", "_").replace(":", "_")
        wav16_p = out_16k_dir / f"{vslug}.wav"
        wav24_p = out_24k_dir / f"{vslug}.wav"

        t0 = time.time()
        wav_out, sr_out, _ = f5_model.infer(
            ref_file=prompt_wav,
            ref_text=prompt_text,
            gen_text=item["f5_text"],
            nfe_step=32,
            seed=42,
        )
        dt = time.time() - t0
        arr = np.asarray(wav_out, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=0)
        dur_s = len(arr) / float(sr_out)
        total_gen_wall_s += dt
        total_audio_s += dur_s

        sf.write(str(wav24_p), arr, int(sr_out))
        arr16 = librosa.resample(arr, orig_sr=int(sr_out), target_sr=16000) if int(sr_out) != 16000 else arr
        sf.write(str(wav16_p), arr16, 16000)

        items_out.append(
            {
                "vref": item["vref"],
                "wav_16k": str(wav16_p.resolve()),
                "wav_24k": str(wav24_p.resolve()),
                "duration_s": round(dur_s, 3),
                "gen_wall_s": round(dt, 3),
            }
        )
        if (idx + 1) % 5 == 0:
            print(f"    generated {idx + 1}/{len(lang_info['holdout_verses'])} (last={dur_s:.2f}s in {dt:.2f}s)")

    rtf = total_gen_wall_s / max(total_audio_s, 1e-6)
    return {
        "n_verses": len(items_out),
        "total_audio_s": round(total_audio_s, 2),
        "total_gen_wall_s": round(total_gen_wall_s, 2),
        "rtf": round(rtf, 4),
        "verses": items_out,
    }


def train_f5(iso: str, bname: str, ds_name: str, vocab_path: str) -> tuple[Path, float]:
    hp = BUDGET_HPARAMS[bname]
    ckpt_dir = Path(str(files("f5_tts").joinpath(f"../../ckpts/{ds_name}"))).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "model_last.pt"
    done_marker = ckpt_dir / f".done_ep{hp['epochs']}_lr{hp['lr']}"

    if done_marker.exists() and last_ckpt.exists():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        print(f"[F5-TTS | {iso} | {bname}] Reusing checkpoint {last_ckpt} ({meta['train_wall_s']}s)")
        return last_ckpt, float(meta["train_wall_s"])

    print(
        f"[F5-TTS | {iso} | {bname}] Fine-tuning F5TTS_v1_Base "
        f"(epochs={hp['epochs']}, lr={hp['lr']}, warmup={hp['warmup_updates']}, bs=6400 frames)..."
    )
    t0 = time.time()
    cmd = [
        sys.executable,
        "-m",
        "f5_tts.train.finetune_cli",
        "--exp_name",
        "F5TTS_v1_Base",
        "--dataset_name",
        ds_name,
        "--learning_rate",
        str(hp["lr"]),
        "--batch_size_per_gpu",
        "6400",
        "--batch_size_type",
        "frame",
        "--max_samples",
        "32",
        "--grad_accumulation_steps",
        "1",
        "--epochs",
        str(hp["epochs"]),
        "--num_warmup_updates",
        str(hp["warmup_updates"]),
        "--save_per_updates",
        "10000",
        "--keep_last_n_checkpoints",
        "1",
        "--last_per_updates",
        "500",
        "--finetune",
        "--tokenizer",
        "custom",
        "--tokenizer_path",
        vocab_path,
    ]
    subprocess.run(cmd, check=True)
    train_wall_s = round(time.time() - t0, 2)
    assert last_ckpt.exists(), f"Missing F5 checkpoint at {last_ckpt}"
    done_marker.write_text(
        json.dumps({"train_wall_s": train_wall_s, "ckpt": str(last_ckpt)}),
        encoding="utf-8",
    )
    print(f"[F5-TTS | {iso} | {bname}] Finished training in {train_wall_s:.1f}s -> {last_ckpt}")
    return last_ckpt, train_wall_s


def main() -> None:
    from f5_tts.api import F5TTS

    splits_manifest = json.loads((BENCH_ROOT / "splits_manifest.json").read_text(encoding="utf-8"))
    F5_ROOT.mkdir(parents=True, exist_ok=True)
    results_dir = BENCH_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"model": "F5TTS_v1_Base", "languages": {}}

    # Step 1: Zero-shot (0m) using stock F5TTS_v1_Base
    print("[F5-TTS] === Step 1: Zero-Shot (0m) Inference ===")
    f5_zs = F5TTS(model="F5TTS_v1_Base", device="cuda")
    for iso in LANGS:
        lang_info = splits_manifest["languages"][iso]
        summary["languages"].setdefault(iso, {"budgets": {}})
        print(f"[F5-TTS | {iso} | 0m] Generating 20 zero-shot holdout clips...")
        out_dir = F5_ROOT / "outputs" / iso / "0m"
        res_0m = generate_holdouts(f5_zs, lang_info, out_dir)
        res_0m["train_wall_s"] = 0.0
        summary["languages"][iso]["budgets"]["0m"] = res_0m

    del f5_zs
    torch.cuda.empty_cache()

    # Step 2: Fine-tune across 10m -> full_luke and infer with use_ema=False
    for iso in LANGS:
        lang_info = splits_manifest["languages"][iso]
        for bname in TRAIN_BUDGETS:
            binfo = lang_info["budgets"][bname]
            last_ckpt, train_wall_s = train_f5(
                iso,
                bname,
                binfo["f5_dataset_name"],
                binfo["f5_vocab_path"],
            )

            print(f"[F5-TTS | {iso} | {bname}] Generating 20 holdouts (use_ema=False)...")
            f5_ft = F5TTS(
                model="F5TTS_v1_Base",
                ckpt_file=str(last_ckpt),
                vocab_file=binfo["f5_vocab_path"],
                use_ema=False,
                device="cuda",
            )
            out_dir = F5_ROOT / "outputs" / iso / bname
            res = generate_holdouts(f5_ft, lang_info, out_dir)
            res["train_wall_s"] = train_wall_s
            res["ckpt_path"] = str(last_ckpt)
            summary["languages"][iso]["budgets"][bname] = res

            del f5_ft
            torch.cuda.empty_cache()

    out_json = results_dir / "f5tts_run_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[F5-TTS] ALL DONE -> {out_json}")


if __name__ == "__main__":
    main()
