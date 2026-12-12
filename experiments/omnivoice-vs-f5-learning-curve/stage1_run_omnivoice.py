"""Stage 1: Run OmniVoice zero-shot (0m) + LoRA fine-tuning (10m, 30m, 60m, full_luke)
across btt (Latin) and gbk (Devanagari) on GPU 0.

Runs inference in isolated subprocesses so the orchestrator never retains a
CUDA context (~3.9 GiB) during Accelerate training subprocesses.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Avoid HF Hub kernel resolution/rate-limits in worker subprocesses once cached.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
OV_ROOT = BENCH_ROOT / "runs" / "omnivoice"

BUDGET_HPARAMS: dict[str, dict[str, Any]] = {
    "10m": {"steps": 150, "lr": 5e-5, "batch_tokens": 4096, "max_batch_size": 16, "grad_accum": 1, "warmup_steps": 15},
    "30m": {"steps": 300, "lr": 8e-5, "batch_tokens": 4096, "max_batch_size": 16, "grad_accum": 1, "warmup_steps": 25},
    "60m": {"steps": 500, "lr": 1e-4, "batch_tokens": 4096, "max_batch_size": 16, "grad_accum": 2, "warmup_steps": 30},
    "full_luke": {"steps": 1000, "lr": 1e-4, "batch_tokens": 4096, "max_batch_size": 16, "grad_accum": 2, "warmup_steps": 50},
}

LANGS = [x.strip() for x in os.environ.get("OV_BENCH_LANGS", "btt,gbk").split(",") if x.strip()]


def _ensure_mono_np(wav: Any) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0)
    return arr.astype(np.float32)


def generate_holdouts(
    model: Any,
    lang_info: dict[str, Any],
    out_dir: Path,
    language_arg: str | None = None,
) -> dict[str, Any]:
    """Generate 20 holdout WAVs and measure total synthesis RTF."""
    out_16k_dir = out_dir / "holdout_16k"
    out_24k_dir = out_dir / "holdout_24k"
    out_16k_dir.mkdir(parents=True, exist_ok=True)
    out_24k_dir.mkdir(parents=True, exist_ok=True)

    sr = int(getattr(model, "sampling_rate", 24000))
    prompt_wav = lang_info["prompt_wav"]
    prompt_text = lang_info["prompt_native_text"]

    items_out: list[dict[str, Any]] = []
    total_gen_wall_s = 0.0
    total_audio_s = 0.0

    for idx, item in enumerate(lang_info["holdout_verses"]):
        vslug = item["vref"].replace(" ", "_").replace(":", "_")
        wav16_p = out_16k_dir / f"{vslug}.wav"
        wav24_p = out_24k_dir / f"{vslug}.wav"

        t0 = time.time()
        audios = model.generate(
            text=item["native_text"],
            language=language_arg,
            ref_audio=prompt_wav,
            ref_text=prompt_text,
            normalize_text=False,
        )
        dt = time.time() - t0
        arr = _ensure_mono_np(audios[0])
        dur_s = len(arr) / float(sr)
        total_gen_wall_s += dt
        total_audio_s += dur_s

        sf.write(str(wav24_p), arr, sr)
        arr16 = librosa.resample(arr, orig_sr=sr, target_sr=16000) if sr != 16000 else arr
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


def run_infer_worker(iso: str, out_dir: Path, ckpt_dir: str | None, language_arg: str | None) -> dict[str, Any]:
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.lora import load_lora_adapter

    splits_manifest = json.loads((BENCH_ROOT / "splits_manifest.json").read_text(encoding="utf-8"))
    lang_info = splits_manifest["languages"][iso]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=device,
        dtype=torch.bfloat16,
    )
    if ckpt_dir:
        model = load_lora_adapter(model, ckpt_dir, merge=True)
    res = generate_holdouts(model, lang_info, out_dir, language_arg=language_arg)
    meta_p = out_dir / "infer_meta.json"
    meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def infer_in_subprocess(iso: str, out_dir: Path, ckpt_dir: str | None = None, language_arg: str | None = None) -> dict[str, Any]:
    meta_p = out_dir / "infer_meta.json"
    if meta_p.exists():
        data = json.loads(meta_p.read_text(encoding="utf-8"))
        if data.get("verses") and all(Path(v["wav_16k"]).exists() for v in data["verses"]):
            print(f"[OmniVoice | {iso} | {out_dir.name}] Reusing cached inference from {meta_p}")
            return data

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--infer-only",
        "--iso",
        iso,
        "--out-dir",
        str(out_dir),
    ]
    if ckpt_dir:
        cmd.extend(["--ckpt-dir", ckpt_dir])
    if language_arg:
        cmd.extend(["--language-arg", language_arg])
    subprocess.run(cmd, check=True)
    return json.loads(meta_p.read_text(encoding="utf-8"))


def tokenize_split(iso: str, bname: str, jsonl_path: str) -> Path:
    tok_dir = OV_ROOT / "tokens" / iso / bname
    data_lst = tok_dir / "data.lst"
    if data_lst.exists() and data_lst.stat().st_size > 0:
        print(f"[OmniVoice | {iso} | {bname}] Reusing tokens at {data_lst}")
        return data_lst

    tok_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "omnivoice.scripts.extract_audio_tokens",
        "--input_jsonl",
        jsonl_path,
        "--tar_output_pattern",
        str(tok_dir / "audios" / "shard-%06d.tar"),
        "--jsonl_output_pattern",
        str(tok_dir / "txts" / "shard-%06d.jsonl"),
        "--tokenizer_path",
        "bosonai/higgs-audio-v2-tokenizer",
        "--nj_per_gpu",
        "1",
        "--loader_workers",
        "2",
        "--min_num_shards",
        "2",
        "--samples_per_shard",
        "1000",
        "--shuffle",
        "True",
    ]
    print(f"[OmniVoice | {iso} | {bname}] Extracting HiggsAudioV2 tokens...")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[OmniVoice | {iso} | {bname}] Tokenized in {time.time() - t0:.1f}s -> {data_lst}")
    return data_lst


def find_latest_checkpoint(exp_dir: Path) -> Path:
    ckpts = [
        p for p in exp_dir.iterdir()
        if p.is_dir() and p.name.startswith("checkpoint-") and (p / "adapter_config.json").exists()
    ]
    if not ckpts:
        raise FileNotFoundError(f"No LoRA checkpoint-* with adapter_config.json found in {exp_dir}")
    ckpts.sort(key=lambda p: int(p.name.split("-")[-1]))
    return ckpts[-1]


def train_lora(iso: str, bname: str, data_lst: Path) -> tuple[Path, float]:
    hp = BUDGET_HPARAMS[bname]
    exp_dir = OV_ROOT / "exp" / f"{iso}_{bname}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    done_marker = exp_dir / f".done_steps{hp['steps']}"

    if done_marker.exists():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        ckpt = find_latest_checkpoint(exp_dir)
        print(f"[OmniVoice | {iso} | {bname}] Reusing LoRA checkpoint {ckpt} ({meta['train_wall_s']}s)")
        return ckpt, float(meta["train_wall_s"])

    train_cfg = {
        "llm_name_or_path": "Qwen/Qwen3-0.6B",
        "audio_vocab_size": 1025,
        "audio_mask_id": 1024,
        "num_audio_codebook": 8,
        "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2],
        "drop_cond_ratio": 0.1,
        "prompt_ratio_range": [0.0, 0.3],
        "mask_ratio_range": [0.0, 1.0],
        "language_ratio": 0.8,
        "use_pinyin_ratio": 0.0,
        "instruct_ratio": 0.0,
        "only_instruct_ratio": 0.0,
        "resume_from_checkpoint": None,
        "init_from_checkpoint": "k2-fsa/OmniVoice",
        "use_lora": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_bias": "none",
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
        "learning_rate": hp["lr"],
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "steps": hp["steps"],
        "seed": 42,
        "warmup_type": "steps",
        "warmup_steps": hp["warmup_steps"],
        "attn_implementation": "sdpa",
        "max_sample_tokens": 2000,
        "min_sample_tokens": 50,
        "max_batch_size": hp["max_batch_size"],
        "batch_tokens": hp["batch_tokens"],
        "gradient_accumulation_steps": hp["grad_accum"],
        "num_workers": 1,
        "mixed_precision": "bf16",
        "allow_tf32": True,
        "logging_steps": 25,
        "eval_steps": 100000,
        "save_steps": hp["steps"],
        "keep_last_n_checkpoints": 1,
    }
    data_cfg = {
        "train": [
            {
                "manifest_path": [str(data_lst.resolve())],
                "repeat": 1,
            }
        ]
    }
    train_cfg_path = exp_dir / "train_config.json"
    data_cfg_path = exp_dir / "data_config.json"
    train_cfg_path.write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")
    data_cfg_path.write_text(json.dumps(data_cfg, indent=2), encoding="utf-8")

    print(
        f"[OmniVoice | {iso} | {bname}] Launching LoRA training "
        f"(steps={hp['steps']}, lr={hp['lr']}, batch_tokens={hp['batch_tokens']}, grad_accum={hp['grad_accum']})..."
    )
    t0 = time.time()
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        "1",
        "--mixed_precision",
        "bf16",
        "-m",
        "omnivoice.cli.train",
        "--train_config",
        str(train_cfg_path),
        "--data_config",
        str(data_cfg_path),
        "--output_dir",
        str(exp_dir),
    ]
    subprocess.run(cmd, check=True)
    train_wall_s = round(time.time() - t0, 2)
    ckpt = find_latest_checkpoint(exp_dir)
    done_marker.write_text(
        json.dumps({"train_wall_s": train_wall_s, "ckpt": str(ckpt)}),
        encoding="utf-8",
    )
    print(f"[OmniVoice | {iso} | {bname}] Finished training in {train_wall_s:.1f}s -> {ckpt}")
    return ckpt, train_wall_s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer-only", action="store_true")
    parser.add_argument("--iso", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--language-arg", type=str, default=None)
    args = parser.parse_args()

    if args.infer_only:
        assert args.iso and args.out_dir
        run_infer_worker(args.iso, Path(args.out_dir), args.ckpt_dir, args.language_arg)
        return

    splits_manifest = json.loads((BENCH_ROOT / "splits_manifest.json").read_text(encoding="utf-8"))
    OV_ROOT.mkdir(parents=True, exist_ok=True)
    results_dir = BENCH_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"model": "k2-fsa/OmniVoice", "languages": {}}

    # Step 1: Zero-shot baselines (0m) + bonus gbk dgo hint (each in clean subprocess)
    print("[OmniVoice] === Step 1: Zero-Shot (0m) Inference ===")
    for iso in LANGS:
        summary["languages"].setdefault(iso, {"budgets": {}})
        print(f"[OmniVoice | {iso} | 0m] Running zero-shot inference (language=None)...")
        res_0m = infer_in_subprocess(iso, OV_ROOT / "outputs" / iso / "0m", ckpt_dir=None, language_arg=None)
        res_0m["train_wall_s"] = 0.0
        summary["languages"][iso]["budgets"]["0m"] = res_0m

        if iso == "gbk":
            print("[OmniVoice | gbk | 0m_dgo_hint] Bonus cousin-language zero-shot (language='dgo')...")
            res_hint = infer_in_subprocess(iso, OV_ROOT / "outputs" / iso / "0m_dgo_hint", ckpt_dir=None, language_arg="dgo")
            res_hint["train_wall_s"] = 0.0
            summary["languages"][iso]["0m_dgo_hint"] = res_hint

    # Step 2: Tokenize, LoRA fine-tune, and infer across 10m -> full_luke
    for iso in LANGS:
        lang_info = splits_manifest["languages"][iso]
        for bname in TRAIN_BUDGETS:
            binfo = lang_info["budgets"][bname]
            data_lst = tokenize_split(iso, bname, binfo["omnivoice_jsonl"])
            ckpt_dir, train_wall_s = train_lora(iso, bname, data_lst)

            print(f"[OmniVoice | {iso} | {bname}] Running LoRA merged inference from {ckpt_dir}...")
            res = infer_in_subprocess(iso, OV_ROOT / "outputs" / iso / bname, ckpt_dir=str(ckpt_dir), language_arg=None)
            res["train_wall_s"] = train_wall_s
            res["ckpt_dir"] = str(ckpt_dir)
            summary["languages"][iso]["budgets"][bname] = res

    out_json = results_dir / "omnivoice_run_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OmniVoice] ALL DONE -> {out_json}")


if __name__ == "__main__":
    main()
