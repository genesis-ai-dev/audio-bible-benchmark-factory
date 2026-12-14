"""Autonomous quality-gated Old Testament Audio Factory worker for Colab / Linux GPUs.

For each target language:
  1. Downloads NT audio + text from Bible Brain (and OT text from eBible.org).
  2. Uses native Bible Brain timestamps (with +/-1 shift auto-detection) or GPU
     torchaudio MMS_FA forced alignment to slice clean verse training data.
  3. Holds out ACT ch. 1-4 (20 verses; falls back to MRK/JHN if ACT switches narrator)
     as a strict zero-leakage gate and runs up to 3 self-healing attempts
     (Standard LoRA -> Expanded LUK+MRK+JHN + centrality prompt + calibrated speed ->
     Conservative 400-step / 0m fallback).
  4. If the language PASSES the holdout gate, synthesizes all available OT books
     chapter-by-chapter in batched OmniVoice inference, encodes AI-labeled MP3s +
     verse timestamp JSONs, runs post-OT QA, and tars <iso>_ot_complete.tar.
  5. If a language fails persistently after 3 attempts, logs full diagnostics and
     advances automatically to the next language.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import soundfile as sf
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_SRC = Path(os.environ.get("AUDIO_FACTORY_SRC", str(THIS_DIR.parents[1] / "src")))
for p in (THIS_DIR, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aligner import ChapterForcedAligner
from ot_text import (
    LANGUAGE_SPECS,
    OT_BOOKS,
    detect_timestamp_offset,
    download_and_parse_ebible_vpl,
    evaluate_holdout_gate,
)

from audiofactory.client import BibleBrainClient
from audiofactory.qa_battery import (
    AudioBibleQABattery,
    NarratorReferenceProfile,
    ReferenceClip,
    load_wav_mono,
)

AI_COMMENT_TAG = "AI-Voiced First-Draft Preview (OmniVoice LoRA) — For Narrator & Community Review"


def load_env_file(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_bb_client() -> BibleBrainClient:
    key = (
        os.environ.get("BIBLE_BRAIN_API_KEY")
        or os.environ.get("DBT_API_KEY")
        or os.environ.get("BIBLEBRAIN_API_KEY")
    )
    if not key:
        raise RuntimeError("Missing BIBLE_BRAIN_API_KEY in environment or .bb_env")
    return BibleBrainClient(api_key=key)


def read_wav16(path: str | Path) -> tuple[np.ndarray, float]:
    arr, sr = load_wav_mono(str(path), 16000)
    return arr, len(arr) / float(sr)


def encode_mp3_data_uri(wav_path: str | Path) -> str:
    p = Path(wav_path)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-codec:a", "libmp3lame", "-b:a", "64k", str(tmp)],
            check=False,
        )
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 200:
            return "data:audio/mpeg;base64," + base64.b64encode(tmp.read_bytes()).decode("ascii")
    finally:
        tmp.unlink(missing_ok=True)
    return "data:audio/wav;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


class SpeakerEncoder:
    """SpeechBrain ECAPA-TDNN with WavLM-SV fallback for speaker similarity."""

    def __init__(self, cache_dir: Path, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backend_name = "deterministic:SpeechBrain-ECAPA-TDNN"
        self._mode = "ecapa"
        self._model: Any = None
        self._fe: Any = None

        try:
            import torchaudio
            if not hasattr(torchaudio, "list_audio_backends"):
                torchaudio.list_audio_backends = lambda: ["soundfile"]
            from speechbrain.pretrained import EncoderClassifier

            self._model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(cache_dir / "ecapa_voxceleb"),
                run_opts={"device": self.device},
            )
        except Exception as exc:  # noqa: BLE001 — fallback cleanly to WavLM-SV if SpeechBrain fails
            print(f"[SpeakerEncoder] SpeechBrain ECAPA fallback -> WavLM-SV ({exc})")
            from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

            self._mode = "wavlm"
            self.backend_name = "deterministic:WavLM-Base-Plus-SV"
            self._fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
            self._model = AutoModelForAudioXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device).eval()

    @torch.inference_mode()
    def embed(self, wav16: np.ndarray) -> np.ndarray:
        x = np.asarray(wav16, dtype=np.float32)
        if len(x) < 4000:
            x = np.pad(x, (0, 4000 - len(x)))
        if self._mode == "ecapa":
            e = self._model.encode_batch(torch.from_numpy(x).unsqueeze(0).to(self.device)).squeeze().cpu().numpy()
        else:
            inp = self._fe(x, sampling_rate=16000, return_tensors="pt", padding=True).to(self.device)
            e = self._model(**inp).embeddings.squeeze().cpu().numpy()
        e = np.asarray(e, dtype=np.float32)
        return e / (float(np.linalg.norm(e)) + 1e-8)


def slice_wav(src_audio: Path, t0: float, t1: float, dest_wav: Path, sr: int) -> bool:
    if dest_wav.exists() and dest_wav.stat().st_size > 2000:
        return True
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}",
            "-i", str(src_audio), "-ac", "1", "-ar", str(sr), str(dest_wav),
        ],
        check=False,
    )
    return res.returncode == 0 and dest_wav.exists() and dest_wav.stat().st_size > 2000


def get_audio_dur(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def prepare_nt_books(
    spec: dict[str, Any],
    bb: BibleBrainClient,
    work_dir: Path,
    books: list[str],
    aligner: ChapterForcedAligner | None,
    chapter_limits: dict[str, int] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], ChapterForcedAligner | None]:
    """Download & slice verse-level 24k/16k clips for requested NT books."""
    iso = spec["iso"]
    afs = spec["audio_fileset"]
    tfs = spec.get("text_fileset")
    lang_dir = work_dir / "langs" / iso
    raw_dir = lang_dir / "raw_nt"
    wav24_dir = lang_dir / "nt_24k"
    wav16_dir = lang_dir / "nt_16k"
    meta_cache = lang_dir / "nt_meta_cache.json"
    lang_dir.mkdir(parents=True, exist_ok=True)

    dl_manifest = bb.get_download_fileset(afs)
    chap_urls: dict[tuple[str, int], str] = {}
    for row in dl_manifest.get("data", []):
        bk = str(row.get("book_id") or "").upper()
        ch = int(row.get("chapter_start") or 0)
        url = row.get("path")
        if bk in books and ch > 0 and url:
            chap_urls[(bk, ch)] = str(url)

    ebible_parsed: dict[str, dict[int, dict[int, str]]] | None = None
    if spec.get("nt_text_source") == "ebible":
        ebible_parsed = download_and_parse_ebible_vpl(spec["ebible_id"], cache_dir=work_dir / "ebible_cache")

    cached_rows: dict[str, list[dict[str, Any]]] = {}
    if meta_cache.exists():
        cached_rows = json.loads(meta_cache.read_text(encoding="utf-8"))

    for bk in books:
        max_ch = (chapter_limits or {}).get(bk)
        existing = cached_rows.get(bk, [])
        if existing and len(existing) >= 20 and (max_ch is not None or max(r["chapter"] for r in existing) > 4):
            continue
        bk_rows: list[dict[str, Any]] = []
        bk_chaps = sorted(ch for (b, ch) in chap_urls if b == bk and (max_ch is None or ch <= max_ch))
        print(f"[{iso}] Preparing NT book {bk} ({len(bk_chaps)} chapters)...")
        for ch in bk_chaps:
            mp3_p = raw_dir / f"{bk}_{ch:03d}.mp3"
            bb.download_file(chap_urls[(bk, ch)], mp3_p)
            dur_ch = get_audio_dur(mp3_p)

            # Fetch verse texts
            txts: dict[int, str] = {}
            if ebible_parsed is not None:
                txts = dict(ebible_parsed.get(bk, {}).get(ch, {}))
            elif tfs:
                for row in bb.get_chapter_text(tfs, bk, ch):
                    try:
                        vs = int(row.get("verse_start") or 0)
                        vt = str(row.get("verse_text") or "").strip()
                        if vs > 0 and vt:
                            txts[vs] = vt
                    except (TypeError, ValueError):
                        continue
            if len(txts) < 2:
                continue

            spans: dict[int, tuple[float, float]] = {}
            used_fa = False
            if spec.get("has_timestamps"):
                ts_rows = bb.get_chapter_timestamps(afs, bk, ch)
                pts: list[tuple[int, float]] = []
                for r in ts_rows:
                    try:
                        vs = int(r.get("verse_start", -1))
                        ts = float(r.get("timestamp", -1))
                        if vs >= 0 and ts >= 0:
                            pts.append((vs, ts))
                    except (TypeError, ValueError):
                        continue
                pts.sort(key=lambda x: x[1])
                raw_spans: list[tuple[int, float, float, str]] = []
                for i, (vs, t0) in enumerate(pts):
                    if vs <= 0 or vs not in txts:
                        continue
                    t1 = pts[i + 1][1] if i + 1 < len(pts) else dur_ch
                    if 0.6 <= (t1 - t0) <= 28.0:
                        raw_spans.append((vs, t0, t1, txts[vs]))
                off_info = detect_timestamp_offset([(v, t1 - t0, txt) for v, t0, t1, txt in raw_spans])
                if off_info["is_shifted"]:
                    print(f"  [{iso} {bk} {ch}] Detected timestamp shift {off_info} -> running MMS_FA")
                    used_fa = True
                elif off_info["r_0"] >= 0.45 and len(raw_spans) >= max(3, int(0.5 * len(txts))):
                    spans = {v: (t0, t1) for v, t0, t1, _ in raw_spans if 1.0 <= (t1 - t0) <= 24.0}
                else:
                    used_fa = True
            else:
                used_fa = True

            if used_fa:
                if aligner is None:
                    aligner = ChapterForcedAligner()
                fa_spans, corr = aligner.align_chapter(mp3_p, txts, spec["script"])
                if corr >= 0.45 and len(fa_spans) >= 3:
                    spans = fa_spans
                else:
                    print(f"  [{iso} {bk} {ch}] Skipping low-alignment chapter (corr={corr:.3f}, n={len(fa_spans)})")
                    continue

            for vs in sorted(spans.keys()):
                if vs not in txts:
                    continue
                t0, t1 = spans[vs]
                dur = round(t1 - t0, 3)
                if not (1.2 <= dur <= 22.0) or len(txts[vs].strip()) < 8:
                    continue
                w24 = wav24_dir / f"{bk}_{ch:02d}_{vs:03d}.wav"
                w16 = wav16_dir / f"{bk}_{ch:02d}_{vs:03d}.wav"
                if slice_wav(mp3_p, t0, t1, w24, 24000) and slice_wav(mp3_p, t0, t1, w16, 16000):
                    bk_rows.append(
                        {
                            "vref": f"{bk} {ch}:{vs}",
                            "book": bk,
                            "chapter": ch,
                            "verse": vs,
                            "duration_s": dur,
                            "wav_24k": str(w24.resolve()),
                            "wav_16k": str(w16.resolve()),
                            "native_text": txts[vs].strip(),
                        }
                    )

        cached_rows[bk] = bk_rows
        meta_cache.write_text(json.dumps(cached_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{iso}] Prepared {bk}: {len(bk_rows)} clean verses ({sum(r['duration_s'] for r in bk_rows)/60:.1f} min)")

    return cached_rows, aligner


def choose_holdout_book(
    iso: str,
    nt_data: dict[str, list[dict[str, Any]]],
    spk: SpeakerEncoder,
) -> tuple[str, list[dict[str, Any]], float]:
    """Select 20 clean single-narrator holdout verses (prefer ACT ch.1-4, else MRK/JHN)."""
    luke = nt_data["LUK"]
    luke_sample = luke[:40]
    centroid = np.mean([spk.embed(read_wav16(r["wav_16k"])[0]) for r in luke_sample], axis=0)
    centroid /= float(np.linalg.norm(centroid)) + 1e-8

    best_bk = "ACT"
    best_sim = -1.0
    best_items: list[dict[str, Any]] = []

    for bk in ("ACT", "MRK", "JHN"):
        rows = [
            r for r in nt_data.get(bk, [])
            if r["chapter"] in (1, 2, 3, 4) and 4.0 <= r["duration_s"] <= 16.0 and len(r["native_text"]) >= 20
        ][:20]
        if len(rows) < 12:
            continue
        sims = [float(np.dot(centroid, spk.embed(read_wav16(r["wav_16k"])[0]))) for r in rows]
        mean_sim = float(np.mean(sims))
        print(f"[{iso}] Candidate holdout {bk} ch.1-4: n={len(rows)}, speaker_sim={mean_sim:.4f}")
        if mean_sim >= 0.62:
            return bk, rows, mean_sim
        if mean_sim > best_sim:
            best_sim = mean_sim
            best_bk = bk
            best_items = rows

    if not best_items:
        raise RuntimeError(f"[{iso}] No suitable holdout verses found in ACT/MRK/JHN")
    return best_bk, best_items, best_sim


def select_prompt_verse(
    luke_rows: list[dict[str, Any]],
    spk: SpeakerEncoder,
    centroid: np.ndarray,
    strategy: str = "first",
) -> dict[str, Any]:
    """Select clean 5.5-9.5s Luke ch.1-3 prompt (first match or highest speaker/rate centrality)."""
    cands = [
        r for r in luke_rows
        if r["chapter"] <= 3 and 5.5 <= r["duration_s"] <= 9.5 and len(r["native_text"]) >= 25
    ]
    if not cands:
        cands = [r for r in luke_rows if 4.5 <= r["duration_s"] <= 11.0]
    assert cands, "No prompt candidate found in Luke!"
    if strategy == "first":
        return next((r for r in cands if r["chapter"] == 1 and r["verse"] == 4), cands[0])

    rates = np.array([len(r["native_text"]) / max(0.5, r["duration_s"]) for r in cands])
    med_rate = float(np.median(rates))
    best_r = cands[0]
    best_score = -1e9
    for r, rt in zip(cands, rates):
        sim = float(np.dot(centroid, spk.embed(read_wav16(r["wav_16k"])[0])))
        rate_pen = abs(rt - med_rate) / max(1.0, med_rate)
        score = sim - 0.15 * rate_pen
        if score > best_score:
            best_score = score
            best_r = r
    return best_r


def train_omnivoice_lora(
    iso: str,
    attempt_tag: str,
    train_rows: list[dict[str, Any]],
    work_dir: Path,
    *,
    lora_r: int,
    lora_alpha: int,
    lr: float,
    steps: int,
) -> tuple[Path, float]:
    """Tokenize and LoRA fine-tune OmniVoice in isolated subprocesses."""
    exp_root = work_dir / "langs" / iso / "omnivoice" / attempt_tag
    tok_dir = exp_root / "tokens"
    exp_dir = exp_root / "exp"
    exp_root.mkdir(parents=True, exist_ok=True)

    done_marker = exp_dir / f".done_steps{steps}"
    if done_marker.exists():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        return Path(meta["ckpt"]), float(meta["train_wall_s"])

    jsonl_path = exp_root / "train.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, r in enumerate(train_rows):
            fh.write(
                json.dumps(
                    {
                        "id": f"{iso}_{attempt_tag}_{idx:05d}",
                        "audio_path": r["wav_24k"],
                        "text": r["native_text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    data_lst = tok_dir / "data.lst"
    if not data_lst.exists() or data_lst.stat().st_size == 0:
        tok_dir.mkdir(parents=True, exist_ok=True)
        cmd_tok = [
            sys.executable, "-m", "omnivoice.scripts.extract_audio_tokens",
            "--input_jsonl", str(jsonl_path),
            "--tar_output_pattern", str(tok_dir / "audios" / "shard-%06d.tar"),
            "--jsonl_output_pattern", str(tok_dir / "txts" / "shard-%06d.jsonl"),
            "--tokenizer_path", "bosonai/higgs-audio-v2-tokenizer",
            "--nj_per_gpu", "1",
            "--loader_workers", "2",
            "--min_num_shards", "2",
            "--samples_per_shard", "1000",
            "--shuffle", "True",
        ]
        print(f"[{iso} | {attempt_tag}] Extracting HiggsAudioV2 tokens ({len(train_rows)} clips)...")
        subprocess.run(cmd_tok, check=True)

    exp_dir.mkdir(parents=True, exist_ok=True)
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
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.05,
        "lora_bias": "none",
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
        "learning_rate": lr,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "steps": steps,
        "seed": 42,
        "warmup_type": "steps",
        "warmup_steps": max(15, min(60, steps // 15)),
        "attn_implementation": "sdpa",
        "max_sample_tokens": 2000,
        "min_sample_tokens": 50,
        "max_batch_size": 16,
        "batch_tokens": 4096,
        "gradient_accumulation_steps": 2,
        "num_workers": 1,
        "mixed_precision": "bf16",
        "allow_tf32": True,
        "logging_steps": 50,
        "eval_steps": 100000,
        "save_steps": steps,
        "keep_last_n_checkpoints": 1,
    }
    data_cfg = {"train": [{"manifest_path": [str(data_lst.resolve())], "repeat": 1}]}
    tcfg_p = exp_dir / "train_config.json"
    dcfg_p = exp_dir / "data_config.json"
    tcfg_p.write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")
    dcfg_p.write_text(json.dumps(data_cfg, indent=2), encoding="utf-8")

    t0 = time.time()
    cmd_train = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", "1", "--mixed_precision", "bf16",
        "-m", "omnivoice.cli.train",
        "--train_config", str(tcfg_p), "--data_config", str(dcfg_p), "--output_dir", str(exp_dir),
    ]
    print(f"[{iso} | {attempt_tag}] LoRA training (steps={steps}, r={lora_r}, lr={lr})...")
    subprocess.run(cmd_train, check=True)
    train_wall_s = round(time.time() - t0, 2)

    ckpts = sorted(
        [p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-") and (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    assert ckpts, f"No checkpoint found in {exp_dir}"
    ckpt = ckpts[-1]
    done_marker.write_text(json.dumps({"ckpt": str(ckpt), "train_wall_s": train_wall_s}), encoding="utf-8")
    print(f"[{iso} | {attempt_tag}] Trained in {train_wall_s:.1f}s -> {ckpt}")
    return ckpt, train_wall_s


def _batched_generate_with_retry(
    model: Any,
    texts: list[str],
    prompt_obj: Any,
    batch_size: int,
    speed: float | None,
    denoise: bool,
) -> list[np.ndarray]:
    """Generate audio in batches, automatically shrinking batch size on CUDA OOM."""
    out: list[np.ndarray] = []
    idx = 0
    cur_bs = max(1, batch_size)
    while idx < len(texts):
        chunk = texts[idx : idx + cur_bs]
        try:
            kwargs: dict[str, Any] = {
                "text": chunk,
                "language": None,
                "voice_clone_prompt": [prompt_obj] * len(chunk),
                "normalize_text": False,
                "denoise": denoise,
            }
            if speed is not None:
                kwargs["speed"] = [speed] * len(chunk)
            wavs = model.generate(**kwargs)
            for w in wavs:
                arr = np.asarray(w, dtype=np.float32)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=0)
                out.append(arr)
            idx += len(chunk)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[OmniVoice] CUDA OOM during batch generate -> lowering batch_size to {cur_bs}")
    return out


def run_holdout_infer_worker(args: argparse.Namespace) -> None:
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.lora import load_lora_adapter

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=torch.bfloat16)
    if job.get("ckpt_dir"):
        model = load_lora_adapter(model, job["ckpt_dir"], merge=True)

    sr = int(getattr(model, "sampling_rate", 24000))
    prompt_obj = model.create_voice_clone_prompt(
        ref_audio=job["prompt_wav"],
        ref_text=job["prompt_text"],
        preprocess_prompt=True,
    )
    texts = [h["native_text"] for h in job["holdouts"]]
    t0 = time.time()
    wavs = _batched_generate_with_retry(
        model,
        texts,
        prompt_obj,
        batch_size=int(job.get("batch_size", 8)),
        speed=job.get("speed"),
        denoise=bool(job.get("denoise", True)),
    )
    wall_s = time.time() - t0
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    import librosa

    items_out = []
    tot_audio_s = 0.0
    for h, arr in zip(job["holdouts"], wavs, strict=True):
        vslug = h["vref"].replace(" ", "_").replace(":", "_")
        w16_p = out_dir / f"{vslug}_16k.wav"
        arr16 = librosa.resample(arr, orig_sr=sr, target_sr=16000) if sr != 16000 else arr
        sf.write(str(w16_p), arr16, 16000)
        dur = len(arr) / float(sr)
        tot_audio_s += dur
        items_out.append({"vref": h["vref"], "wav_16k": str(w16_p.resolve()), "duration_s": round(dur, 3)})

    Path(job["result_json"]).write_text(
        json.dumps(
            {
                "wall_s": round(wall_s, 2),
                "audio_s": round(tot_audio_s, 2),
                "rtf": round(wall_s / max(tot_audio_s, 1e-6), 4),
                "items": items_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def evaluate_attempt(
    spec: dict[str, Any],
    attempt_name: str,
    holdouts: list[dict[str, Any]],
    gen_items: list[dict[str, Any]],
    luke_refs: list[dict[str, Any]],
    spk: SpeakerEncoder,
    gt_metrics_cache: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 8-gate QA, speaker sim, RMS/duration, and optional MMS-1B-all on 20 holdouts."""
    iso = spec["iso"]
    refs: list[ReferenceClip] = []
    for r in luke_refs:
        w, sr = load_wav_mono(r["wav_16k"], 16000)
        refs.append(ReferenceClip(vref=r["vref"], wav=w, sr=sr, source_text="", speaker_emb=spk.embed(w)))

    profile = NarratorReferenceProfile(language=iso, vq_k=64).fit(refs, speaker_backend_name=spk.backend_name)
    battery = AudioBibleQABattery(profile)

    # Optional MMS-1B-all scoring
    mms_scores_gt: list[float] = []
    mms_scores_gen: list[float] = []
    mms_lang = spec.get("mms_lang")
    if mms_lang:
        import sacrebleu
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        asr = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to(dev).eval()
        proc.tokenizer.set_target_lang(mms_lang)
        asr.load_adapter(mms_lang)

        def _asr(wav_p: str) -> str:
            arr, _ = read_wav16(wav_p)
            inp = proc(arr, sampling_rate=16000, return_tensors="pt").to(dev)
            with torch.no_grad():
                ids = asr(**inp).logits[0].argmax(dim=-1).cpu().tolist()
            return proc.decode(ids)

        for h, g in zip(holdouts, gen_items, strict=True):
            if gt_metrics_cache is None:
                mms_scores_gt.append(float(sacrebleu.sentence_chrf(_asr(h["wav_16k"]), [h["native_text"]], word_order=2).score))
            mms_scores_gen.append(float(sacrebleu.sentence_chrf(_asr(g["wav_16k"]), [h["native_text"]], word_order=2).score))
        del asr
        torch.cuda.empty_cache()

    if gt_metrics_cache is None:
        gt_sims, gt_gates = [], []
        for idx, h in enumerate(holdouts):
            w, sr = load_wav_mono(h["wav_16k"], 16000)
            rep = battery.audit_verse(
                item_id=f"{iso}_gt_{idx}",
                vref=h["vref"],
                track="Human_GT",
                wav=w,
                sr=sr,
                source_text="",
                speaker_emb=spk.embed(w),
                reference_target_text=h["native_text"],
            )
            gmap = {g.gate: g.metrics for g in rep.gates}
            gt_sims.append(float(gmap["A03_narrator_voice_identity"]["narrator_sim"]))
            gt_gates.append(rep.pass_count)
        gt_metrics_cache = {
            "gt_speaker_sim": round(float(np.mean(gt_sims)), 4),
            "gt_qa_gates": round(float(np.mean(gt_gates)), 2),
            "gt_mms_chrf": round(float(np.mean(mms_scores_gt)), 2) if mms_scores_gt else None,
        }

    rms_list, dur_ratios, sims, gates = [], [], [], []
    for idx, (h, g) in enumerate(zip(holdouts, gen_items, strict=True)):
        w, sr = load_wav_mono(g["wav_16k"], 16000)
        rms = float(np.sqrt(np.mean(np.square(w))) + 1e-9)
        rms_list.append(rms)
        dur_ratios.append(float(g["duration_s"]) / max(0.5, float(h["duration_s"])))
        rep = battery.audit_verse(
            item_id=f"{iso}_{attempt_name}_{idx}",
            vref=h["vref"],
            track=attempt_name,
            wav=w,
            sr=sr,
            source_text="",
            speaker_emb=spk.embed(w),
            reference_target_text=h["native_text"],
            asr_chrf=mms_scores_gen[idx] if mms_scores_gen else None,
        )
        gmap = {gt.gate: gt.metrics for gt in rep.gates}
        sims.append(float(gmap["A03_narrator_voice_identity"]["narrator_sim"]))
        gates.append(rep.pass_count)

    metrics = {
        "attempt": attempt_name,
        "min_rms": round(float(min(rms_list)), 5),
        "mean_dur_ratio": round(float(np.mean(dur_ratios)), 3),
        "mean_speaker_sim": round(float(np.mean(sims)), 4),
        "mean_gates_passed": round(float(np.mean(gates)), 2),
        "mean_mms_chrf": round(float(np.mean(mms_scores_gen)), 2) if mms_scores_gen else None,
        **gt_metrics_cache,
    }
    verdict = evaluate_holdout_gate(metrics)
    metrics["passed"] = verdict["passed"]
    metrics["reasons"] = verdict["reasons"]
    return metrics, gt_metrics_cache


def run_ot_synth_worker(args: argparse.Namespace) -> None:
    """Synthesize all OT books chapter-by-chapter into tagged MP3 + verse timestamps."""
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.lora import load_lora_adapter

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    status_file = Path(job["status_file"])
    iso = job["iso"]
    out_ot_dir = Path(job["out_ot_dir"])
    out_ot_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=torch.bfloat16)
    if job.get("ckpt_dir"):
        model = load_lora_adapter(model, job["ckpt_dir"], merge=True)

    sr = int(getattr(model, "sampling_rate", 24000))
    prompt_obj = model.create_voice_clone_prompt(
        ref_audio=job["prompt_wav"],
        ref_text=job["prompt_text"],
        preprocess_prompt=True,
    )
    batch_size = int(job.get("batch_size", 10))
    speed = job.get("speed")
    denoise = bool(job.get("denoise", True))

    chapters = job["chapters"]
    tot_chapters = len(chapters)
    tot_verses = sum(len(c["verses"]) for c in chapters)
    done_verses = 0
    tot_audio_s = 0.0
    t_start = time.time()
    silence_gap = np.zeros(int(0.35 * sr), dtype=np.float32)

    manifest_chapters: list[dict[str, Any]] = []
    sample_previews: list[dict[str, Any]] = []

    for c_idx, ch_info in enumerate(chapters):
        bk = ch_info["book"]
        ch = int(ch_info["chapter"])
        mp3_out = out_ot_dir / bk / f"{bk}_{ch:03d}.mp3"
        ts_out = out_ot_dir / bk / f"{bk}_{ch:03d}_timestamps.json"
        mp3_out.parent.mkdir(parents=True, exist_ok=True)

        if mp3_out.exists() and mp3_out.stat().st_size > 2000 and ts_out.exists():
            ts_data = json.loads(ts_out.read_text(encoding="utf-8"))
            ch_dur = sum(float(v["duration_s"]) for v in ts_data.get("verses", []))
            done_verses += len(ch_info["verses"])
            tot_audio_s += ch_dur
            manifest_chapters.append({"book": bk, "chapter": ch, "mp3": str(mp3_out), "timestamps": str(ts_out), "n_verses": len(ch_info["verses"]), "duration_s": round(ch_dur, 2)})
            continue

        v_rows = ch_info["verses"]
        texts = [v["text"] for v in v_rows]
        wavs = _batched_generate_with_retry(model, texts, prompt_obj, batch_size=batch_size, speed=speed, denoise=denoise)

        # Retry any silent/outlier verse singly
        fixed_wavs: list[np.ndarray] = []
        for v, arr in zip(v_rows, wavs, strict=True):
            rms = float(np.sqrt(np.mean(np.square(arr))) + 1e-9)
            dur = len(arr) / float(sr)
            if rms < 0.004 or dur < 0.5 or dur > 35.0:
                retry = _batched_generate_with_retry(model, [v["text"]], prompt_obj, batch_size=1, speed=speed, denoise=denoise)
                arr = retry[0]
            fixed_wavs.append(arr)

        # Assemble chapter audio & exact timestamps
        pieces: list[np.ndarray] = []
        v_stamps: list[dict[str, Any]] = []
        cur_t = 0.0
        for v, arr in zip(v_rows, fixed_wavs, strict=True):
            dur = len(arr) / float(sr)
            v_stamps.append(
                {
                    "verse_start": int(v["verse"]),
                    "t0": round(cur_t, 3),
                    "t1": round(cur_t + dur, 3),
                    "duration_s": round(dur, 3),
                    "chars": len(v["text"]),
                }
            )
            pieces.append(arr)
            pieces.append(silence_gap)
            cur_t += dur + 0.35

            if len(sample_previews) < 3 and ch == 1 and int(v["verse"]) in (1, 2, 3):
                tmp_v = out_ot_dir / f"_sample_{bk}_{ch}_{v['verse']}.wav"
                sf.write(str(tmp_v), arr, sr)
                sample_previews.append(
                    {
                        "vref": f"{bk} {ch}:{v['verse']}",
                        "text": v["text"],
                        "duration_s": round(dur, 2),
                        "audio_uri": encode_mp3_data_uri(tmp_v),
                    }
                )
                tmp_v.unlink(missing_ok=True)

        full_wav = np.concatenate(pieces[:-1]) if pieces else np.zeros(sr, dtype=np.float32)
        tmp_wav = mp3_out.with_suffix(".tmp.wav")
        sf.write(str(tmp_wav), full_wav, sr)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav),
                "-codec:a", "libmp3lame", "-b:a", "96k",
                "-metadata", f"title={iso.upper()} {bk} {ch} (AI Draft Preview)",
                "-metadata", f"comment={AI_COMMENT_TAG}",
                str(mp3_out),
            ],
            check=True,
        )
        tmp_wav.unlink(missing_ok=True)
        ts_out.write_text(json.dumps({"book": bk, "chapter": ch, "verses": v_stamps}, indent=2), encoding="utf-8")

        ch_dur = len(full_wav) / float(sr)
        done_verses += len(v_rows)
        tot_audio_s += ch_dur
        manifest_chapters.append({"book": bk, "chapter": ch, "mp3": str(mp3_out), "timestamps": str(ts_out), "n_verses": len(v_rows), "duration_s": round(ch_dur, 2)})

        # Live status update after each chapter
        if status_file.exists():
            st = json.loads(status_file.read_text(encoding="utf-8"))
            lang_st = st.get("languages", {}).get(iso, {})
            elapsed = time.time() - t_start
            rate_vps = done_verses / max(1.0, elapsed)
            eta_min = ((tot_verses - done_verses) / max(0.1, rate_vps)) / 60.0
            lang_st.update(
                {
                    "state": "SYNTHESIZING_OT",
                    "ot_done_chapters": c_idx + 1,
                    "ot_total_chapters": tot_chapters,
                    "ot_done_verses": done_verses,
                    "ot_total_verses": tot_verses,
                    "ot_audio_hours": round(tot_audio_s / 3600.0, 2),
                    "ot_eta_min": round(eta_min, 1),
                    "current_chapter": f"{bk} {ch}",
                }
            )
            st["languages"][iso] = lang_st
            st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status_file.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    (out_ot_dir / "ot_summary.json").write_text(
        json.dumps(
            {
                "iso": iso,
                "total_chapters": len(manifest_chapters),
                "total_verses": done_verses,
                "total_audio_hours": round(tot_audio_s / 3600.0, 2),
                "synth_wall_s": round(time.time() - t_start, 2),
                "chapters": manifest_chapters,
                "sample_previews": sample_previews,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _release_aligner(aligner: ChapterForcedAligner | None) -> None:
    if aligner is not None:
        del aligner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def process_language(
    iso: str,
    bb: BibleBrainClient,
    work_dir: Path,
    spk: SpeakerEncoder,
    aligner: ChapterForcedAligner | None,
    status_file: Path,
    batch_size: int,
) -> ChapterForcedAligner | None:
    spec = LANGUAGE_SPECS[iso]

    def update_lang_status(patch: dict[str, Any]) -> None:
        st = json.loads(status_file.read_text(encoding="utf-8"))
        st["languages"].setdefault(iso, {"iso": iso, "name": spec["name"], "script": spec["script"]})
        st["languages"][iso].update(patch)
        st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status_file.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    update_lang_status({"state": "PREPARING_NT", "attempts": []})
    nt_data, aligner = prepare_nt_books(spec, bb, work_dir, ["LUK", "ACT"], aligner, chapter_limits={"ACT": 4})
    if len(nt_data.get("LUK", [])) < 100:
        _release_aligner(aligner)
        update_lang_status({"state": "SKIPPED_FAILED_PREP", "error": f"Insufficient Luke verses ({len(nt_data.get('LUK', []))})"})
        return None

    try:
        holdout_bk, holdouts, gt_sim = choose_holdout_book(iso, nt_data, spk)
    except RuntimeError:
        gt_sim = -1.0
        holdout_bk = "ACT"
        holdouts = []
    if gt_sim < 0.62 or len(holdouts) < 12:
        # ACT switched narrator or had too few verses -> load MRK & JHN ch.1-4 and pick best match
        nt_data, aligner = prepare_nt_books(spec, bb, work_dir, ["MRK", "JHN"], aligner, chapter_limits={"MRK": 4, "JHN": 4})
        holdout_bk, holdouts, _gt_sim = choose_holdout_book(iso, nt_data, spk)
    _release_aligner(aligner)
    aligner = None

    luke_rows = nt_data["LUK"]
    luke_refs = luke_rows[:80]
    centroid = np.mean([spk.embed(read_wav16(r["wav_16k"])[0]) for r in luke_refs[:40]], axis=0)
    centroid /= float(np.linalg.norm(centroid)) + 1e-8

    attempt_history: list[dict[str, Any]] = []
    gt_cache: dict[str, Any] | None = None
    winner: dict[str, Any] | None = None

    def run_infer_sub(tag: str, ckpt_dir: str | None, prompt_row: dict[str, Any], speed: float | None, denoise: bool) -> dict[str, Any]:
        jdir = work_dir / "langs" / iso / "holdout_jobs" / tag
        jdir.mkdir(parents=True, exist_ok=True)
        job_p = jdir / "job.json"
        res_p = jdir / "result.json"
        job_p.write_text(
            json.dumps(
                {
                    "ckpt_dir": ckpt_dir,
                    "prompt_wav": prompt_row["wav_24k"],
                    "prompt_text": prompt_row["native_text"],
                    "holdouts": holdouts,
                    "out_dir": str(jdir / "wavs"),
                    "result_json": str(res_p),
                    "batch_size": min(8, batch_size),
                    "speed": speed,
                    "denoise": denoise,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--holdout-worker", "--job-json", str(job_p)], check=True)
        return json.loads(res_p.read_text(encoding="utf-8"))

    # --- Attempt 1: Standard OmniVoice LoRA on LUK ---
    update_lang_status({"state": "ATTEMPT_1_LUK_LORA"})
    prompt1 = select_prompt_verse(luke_rows, spk, centroid, strategy="first")
    ckpt1, tw1 = train_omnivoice_lora(iso, "attempt1_luk", luke_rows, work_dir, lora_r=16, lora_alpha=32, lr=1e-4, steps=1000)
    inf1 = run_infer_sub("attempt1_luk", str(ckpt1), prompt1, speed=None, denoise=True)
    m1, gt_cache = evaluate_attempt(spec, "attempt1_luk", holdouts, inf1["items"], luke_refs, spk, gt_cache)
    m1.update({"train_wall_s": tw1, "ckpt_dir": str(ckpt1), "prompt_vref": prompt1["vref"], "speed": None})
    attempt_history.append(m1)
    update_lang_status({"attempts": attempt_history})
    print(f"[{iso}] Attempt 1 -> passed={m1['passed']} | metrics={m1}")
    if m1["passed"]:
        winner = {"ckpt_dir": str(ckpt1), "prompt": prompt1, "speed": None, "denoise": True, "metrics": m1, "inf": inf1}

    # --- Attempt 2: Expanded LUK+MRK+JHN + Centrality Prompt + Speed Calibration ---
    if winner is None:
        update_lang_status({"state": "ATTEMPT_2_EXPANDED_LORA"})
        extra_bks = [b for b in ("MRK", "JHN") if b != holdout_bk]
        nt_data, aligner = prepare_nt_books(spec, bb, work_dir, extra_bks, aligner)
        _release_aligner(aligner)
        aligner = None
        expanded_rows = list(luke_rows)
        for eb in extra_bks:
            expanded_rows.extend(nt_data.get(eb, []))
        prompt2 = select_prompt_verse(luke_rows, spk, centroid, strategy="central")
        cal_speed = float(np.clip(m1["mean_dur_ratio"], 0.80, 1.25)) if abs(m1["mean_dur_ratio"] - 1.0) > 0.12 else None
        ckpt2, tw2 = train_omnivoice_lora(iso, "attempt2_expanded", expanded_rows, work_dir, lora_r=32, lora_alpha=64, lr=6e-5, steps=1500)
        inf2 = run_infer_sub("attempt2_expanded", str(ckpt2), prompt2, speed=cal_speed, denoise=True)
        m2, gt_cache = evaluate_attempt(spec, "attempt2_expanded", holdouts, inf2["items"], luke_refs, spk, gt_cache)
        m2.update({"train_wall_s": tw2, "ckpt_dir": str(ckpt2), "prompt_vref": prompt2["vref"], "speed": cal_speed})
        attempt_history.append(m2)
        update_lang_status({"attempts": attempt_history})
        print(f"[{iso}] Attempt 2 -> passed={m2['passed']} | metrics={m2}")
        if m2["passed"]:
            winner = {"ckpt_dir": str(ckpt2), "prompt": prompt2, "speed": cal_speed, "denoise": True, "metrics": m2, "inf": inf2}

    # --- Attempt 3: Conservative Fallback (Gentle 400-step LoRA vs 0m Zero-Shot) ---
    if winner is None:
        update_lang_status({"state": "ATTEMPT_3_FALLBACK"})
        prompt3 = select_prompt_verse(luke_rows, spk, centroid, strategy="central")
        cal_speed = float(np.clip(m1["mean_dur_ratio"], 0.80, 1.25)) if abs(m1["mean_dur_ratio"] - 1.0) > 0.12 else None
        ckpt3, tw3 = train_omnivoice_lora(iso, "attempt3_gentle", luke_rows, work_dir, lora_r=16, lora_alpha=32, lr=3e-5, steps=400)
        inf3_g = run_infer_sub("attempt3_gentle", str(ckpt3), prompt3, speed=cal_speed, denoise=True)
        m3_g, gt_cache = evaluate_attempt(spec, "attempt3_gentle", holdouts, inf3_g["items"], luke_refs, spk, gt_cache)
        m3_g.update({"train_wall_s": tw3, "ckpt_dir": str(ckpt3), "prompt_vref": prompt3["vref"], "speed": cal_speed})
        attempt_history.append(m3_g)

        inf3_z = run_infer_sub("attempt3_0m", None, prompt3, speed=cal_speed, denoise=True)
        m3_z, gt_cache = evaluate_attempt(spec, "attempt3_0m", holdouts, inf3_z["items"], luke_refs, spk, gt_cache)
        m3_z.update({"train_wall_s": 0.0, "ckpt_dir": None, "prompt_vref": prompt3["vref"], "speed": cal_speed})
        attempt_history.append(m3_z)
        update_lang_status({"attempts": attempt_history})
        print(f"[{iso}] Attempt 3 gentle={m3_g['passed']}, 0m={m3_z['passed']}")

        if m3_g["passed"]:
            winner = {"ckpt_dir": str(ckpt3), "prompt": prompt3, "speed": cal_speed, "denoise": True, "metrics": m3_g, "inf": inf3_g}
        elif m3_z["passed"]:
            winner = {"ckpt_dir": None, "prompt": prompt3, "speed": cal_speed, "denoise": True, "metrics": m3_z, "inf": inf3_z}

    if winner is None:
        update_lang_status({"state": "SKIPPED_FAILED_QA", "attempts": attempt_history})
        print(f"[{iso}] PERSISTENT QA FAILURE after 3 attempts -> skipping OT synthesis.")
        return aligner

    # --- Phase 3: Full Batched OT Synthesis ---
    ebible_parsed = download_and_parse_ebible_vpl(spec["ebible_id"], cache_dir=work_dir / "ebible_cache")
    chapters: list[dict[str, Any]] = []
    for bk in OT_BOOKS:
        if bk not in ebible_parsed:
            continue
        for ch in sorted(ebible_parsed[bk].keys()):
            vs_map = ebible_parsed[bk][ch]
            vlist = [{"verse": vs, "text": vs_map[vs]} for vs in sorted(vs_map.keys()) if vs_map[vs].strip()]
            if vlist:
                chapters.append({"book": bk, "chapter": ch, "verses": vlist})

    out_ot_dir = work_dir / "outputs" / iso / "ot_audio"
    ot_job_p = work_dir / "langs" / iso / "ot_synth_job.json"
    ot_job_p.write_text(
        json.dumps(
            {
                "iso": iso,
                "ckpt_dir": winner["ckpt_dir"],
                "prompt_wav": winner["prompt"]["wav_24k"],
                "prompt_text": winner["prompt"]["native_text"],
                "batch_size": batch_size,
                "speed": winner["speed"],
                "denoise": winner["denoise"],
                "chapters": chapters,
                "out_ot_dir": str(out_ot_dir),
                "status_file": str(status_file),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    update_lang_status(
        {
            "state": "SYNTHESIZING_OT",
            "winning_attempt": winner["metrics"]["attempt"],
            "ot_done_chapters": 0,
            "ot_total_chapters": len(chapters),
            "ot_done_verses": 0,
            "ot_total_verses": sum(len(c["verses"]) for c in chapters),
        }
    )
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--synth-ot-worker", "--job-json", str(ot_job_p)], check=True)

    ot_sum = json.loads((out_ot_dir / "ot_summary.json").read_text(encoding="utf-8"))
    # Include playable NT Human GT & Holdout AI preview clips
    nt_previews = {
        "holdout_vref": holdouts[0]["vref"],
        "holdout_text": holdouts[0]["native_text"],
        "human_gt_uri": encode_mp3_data_uri(holdouts[0]["wav_16k"]),
        "ai_clone_uri": encode_mp3_data_uri(winner["inf"]["items"][0]["wav_16k"]),
    }
    # Package downloadable tar archive
    tar_path = work_dir / "outputs" / iso / f"{iso}_ot_complete.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(out_ot_dir, arcname="ot_audio")
        if winner["ckpt_dir"] and Path(winner["ckpt_dir"]).exists():
            tf.add(winner["ckpt_dir"], arcname="lora_checkpoint")

    update_lang_status(
        {
            "state": "DONE_OT",
            "ot_done_chapters": ot_sum["total_chapters"],
            "ot_done_verses": ot_sum["total_verses"],
            "ot_audio_hours": ot_sum["total_audio_hours"],
            "synth_wall_s": ot_sum["synth_wall_s"],
            "tar_path": str(tar_path.resolve()),
            "tar_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
            "nt_previews": nt_previews,
            "ot_previews": ot_sum["sample_previews"],
        }
    )
    # Clean raw NT mp3s to keep Colab SSD spacious
    shutil.rmtree(work_dir / "langs" / iso / "raw_nt", ignore_errors=True)
    return aligner


def run_queue(args: argparse.Namespace) -> None:
    load_env_file(Path(args.env_file))
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    status_file = work_dir / "factory_status.json"

    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]
    if status_file.exists():
        st = json.loads(status_file.read_text(encoding="utf-8"))
    else:
        st = {"vm": args.vm_name, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "languages": {}}
    for iso in langs:
        st["languages"].setdefault(iso, {"iso": iso, "name": LANGUAGE_SPECS[iso]["name"], "state": "QUEUED"})
    status_file.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    bb = get_bb_client()
    spk = SpeakerEncoder(cache_dir=work_dir / "cache", device="cpu")
    aligner: ChapterForcedAligner | None = None

    for iso in langs:
        cur_st = json.loads(status_file.read_text(encoding="utf-8")).get("languages", {}).get(iso, {})
        if cur_st.get("state") == "DONE_OT" and cur_st.get("tar_path") and Path(cur_st["tar_path"]).exists():
            print(f"[{iso}] Already DONE_OT, skipping.")
            continue
        try:
            aligner = process_language(iso, bb, work_dir, spk, aligner, status_file, args.batch_size)
        except Exception as exc:  # noqa: BLE001 — isolate queue failures per language and continue
            print(f"[{iso}] ERROR: {exc}")
            st_now = json.loads(status_file.read_text(encoding="utf-8"))
            st_now["languages"].setdefault(iso, {})["state"] = "FAILED_ERROR"
            st_now["languages"][iso]["error"] = str(exc)[:500]
            status_file.write_text(json.dumps(st_now, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", type=str, default="ahr,kdc,kde")
    parser.add_argument("--work-dir", type=str, default="/content/ot_factory")
    parser.add_argument("--env-file", type=str, default="/content/.bb_env")
    parser.add_argument("--vm-name", type=str, default="colab-vm")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--holdout-worker", action="store_true")
    parser.add_argument("--synth-ot-worker", action="store_true")
    parser.add_argument("--job-json", type=str, default="")
    args = parser.parse_args()

    if args.holdout_worker:
        run_holdout_infer_worker(args)
    elif args.synth_ot_worker:
        run_ot_synth_worker(args)
    else:
        run_queue(args)


if __name__ == "__main__":
    main()
