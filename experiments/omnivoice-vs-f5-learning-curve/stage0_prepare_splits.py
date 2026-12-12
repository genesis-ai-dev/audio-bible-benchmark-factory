"""Stage 0: Prepare unified zero-leakage cumulative Luke splits (10m, 30m, 60m, full_luke)
and held-out Acts verses for Bete-Bendi (btt) and Gaddi (gbk).

Runs inside the F5-TTS venv so it can resolve F5's vocab.txt and emit both
OmniVoice JSONL manifests (native script, no language_id) and F5-TTS Arrow
datasets (normalized/romanized script) from the exact same verse prefixes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

import soundfile as sf
from datasets import Dataset

THIS_DIR = Path(__file__).resolve().parent
REPO_SRC = Path(os.environ.get("AUDIO_FACTORY_SRC", str(THIS_DIR.parents[1] / "src")))
for p in (THIS_DIR, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_utils import (
    BUDGET_TARGETS_S,
    normalize_for_f5_vocab,
    select_cumulative_prefixes,
)

from audiofactory.open_corpora import download_snow_mountain

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "/media/clear/extradrive1/bible-brain-audio"))
BENCH_ROOT = DATA_ROOT / "omnivoice_bench"
DAVAR_BTT_ROOT = DATA_ROOT / "davar_narrator_demo_v1" / "btt"


def load_chapter_texts(fileset_id: str, book: str, chapter: int) -> dict[int, str]:
    p = DATA_ROOT / "s2ut_meta" / fileset_id / f"{book}_{chapter:03d}_txt.json"
    if not p.exists():
        return {}
    rows = json.loads(p.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for r in rows:
        try:
            vs = int(r.get("verse_start", 0))
            txt = str(r.get("verse_text") or "").strip()
            if vs > 0 and txt:
                out[vs] = txt
        except (TypeError, ValueError):
            continue
    return out


def wav_duration_s(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.duration)


def resample_to_wav(src: Path, dest: Path, sr: int) -> float:
    if not dest.exists() or dest.stat().st_size < 2000:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(sr),
                str(dest),
            ],
            check=True,
        )
    return wav_duration_s(dest)


def prepare_btt(vocab_set: set[str]) -> dict[str, Any]:
    manifest = json.loads((DAVAR_BTT_ROOT / "demo_manifest_btt.json").read_text(encoding="utf-8"))
    luke_dir = DAVAR_BTT_ROOT / "luke_train_24k"

    train_rows: list[dict[str, Any]] = []
    for ch in range(1, 25):
        txts = load_chapter_texts("BTTPDTN1DA", "LUK", ch)
        for vs in sorted(txts.keys()):
            wav_p = luke_dir / f"LUK_{ch:02d}_{vs:03d}.wav"
            if not wav_p.exists() or wav_p.stat().st_size < 2000:
                continue
            dur = round(wav_duration_s(wav_p), 3)
            if not (1.2 <= dur <= 22.0):
                continue
            raw_txt = txts[vs].strip()
            f5_txt = normalize_for_f5_vocab(raw_txt, "btt", vocab_set)
            if len(f5_txt) < 8:
                continue
            train_rows.append(
                {
                    "vref": f"LUK {ch}:{vs}",
                    "chapter": ch,
                    "verse": vs,
                    "audio_path": str(wav_p.resolve()),
                    "duration_s": dur,
                    "native_text": raw_txt,
                    "f5_text": f5_txt,
                }
            )

    prompt_vref = manifest["prompt_vref"]
    prompt_row = next((r for r in train_rows if r["vref"] == prompt_vref), None)
    assert prompt_row is not None, f"Missing prompt_vref {prompt_vref} in btt train_rows"

    return {
        "iso": "btt",
        "name": "Bete-Bendi (Nigeria)",
        "script": "Latin",
        "source": "Bible Brain Public Domain (BTTPDTN1DA)",
        "train_book": "LUK",
        "holdout_book": manifest["holdout_book"],
        "prompt_vref": prompt_row["vref"],
        "prompt_wav": prompt_row["audio_path"],
        "prompt_native_text": prompt_row["native_text"],
        "prompt_f5_text": prompt_row["f5_text"],
        "train_rows": train_rows,
        "luke_refs": manifest["luke_refs"],
        "holdout_verses": [
            {
                "vref": h["vref"],
                "book": h["book"],
                "chapter": h["chapter"],
                "verse": h["verse"],
                "duration_s": h["duration_s"],
                "gt_wav": h["gt_wav"],
                "source_text": h.get("source_text", ""),
                "native_text": h["target_text"],
                "f5_text": h["f5_text"],
            }
            for h in manifest["holdout_verses"]
        ],
    }


def prepare_gbk(vocab_set: set[str]) -> dict[str, Any]:
    sm_root = BENCH_ROOT / "snow_mountain_raw"
    gaddi_manifest = sm_root / "gaddi" / "manifest.jsonl"
    if not gaddi_manifest.exists():
        print("[Stage0] Downloading Snow Mountain Gaddi (gbk) LUK + ACT...")
        download_snow_mountain("gaddi", dest_root=sm_root, books=["LUK", "ACT"], keep_archives=False)
    else:
        print(f"[Stage0] Reusing existing Snow Mountain Gaddi manifest at {gaddi_manifest}")

    records = [json.loads(line) for line in gaddi_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    luke_recs = [r for r in records if r["book"] == "LUK" and r.get("text")]
    act_recs = [r for r in records if r["book"] == "ACT" and r.get("text")]

    gbk_data_dir = BENCH_ROOT / "data" / "gbk"
    train_wav_dir = gbk_data_dir / "luke_24k"
    holdout_gt_dir = gbk_data_dir / "holdout_gt_16k"
    train_wav_dir.mkdir(parents=True, exist_ok=True)
    holdout_gt_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, Any]] = []
    luke_refs: list[dict[str, Any]] = []
    eng_cache: dict[tuple[str, int], dict[int, str]] = {}

    for rec in sorted(luke_recs, key=lambda r: (int(r["chapter"]), int(r["verse"]))):
        ch, vs = int(rec["chapter"]), int(rec["verse"])
        src_wav = Path(rec["audio_path"])
        if not src_wav.exists():
            continue
        out_wav = train_wav_dir / f"LUK_{ch:02d}_{vs:03d}.wav"
        dur = round(resample_to_wav(src_wav, out_wav, 24000), 3)
        if not (1.2 <= dur <= 22.0):
            continue
        raw_txt = rec["text"].strip()
        f5_txt = normalize_for_f5_vocab(raw_txt, "gbk", vocab_set)
        if len(f5_txt) < 8:
            continue
        train_rows.append(
            {
                "vref": f"LUK {ch}:{vs}",
                "chapter": ch,
                "verse": vs,
                "audio_path": str(out_wav.resolve()),
                "duration_s": dur,
                "native_text": raw_txt,
                "f5_text": f5_txt,
            }
        )
        if len(luke_refs) < 80:
            if ("LUK", ch) not in eng_cache:
                eng_cache[("LUK", ch)] = load_chapter_texts("ENGESVN1DA", "LUK", ch)
            luke_refs.append(
                {
                    "vref": f"LUK {ch}:{vs}",
                    "wav": str(out_wav.resolve()),
                    "duration_s": dur,
                    "source_text": eng_cache[("LUK", ch)].get(vs, ""),
                    "target_text": raw_txt,
                }
            )

    # Pick a clean 5-9.5s Luke ch.1 prompt clip (prefer LUK 1:4 or earliest matching)
    ch1 = [r for r in train_rows if r["chapter"] == 1 and 5.0 <= r["duration_s"] <= 9.5 and len(r["f5_text"]) >= 25]
    assert ch1, "No suitable Luke ch.1 prompt verse found for gbk!"
    prompt_row = next((r for r in ch1 if r["verse"] == 4), ch1[0])

    # Select 20 clean held-out verses from ACT ch. 1-4 (zero held-out book leakage)
    holdout_verses: list[dict[str, Any]] = []
    for rec in sorted(act_recs, key=lambda r: (int(r["chapter"]), int(r["verse"]))):
        if len(holdout_verses) >= 20:
            break
        ch, vs = int(rec["chapter"]), int(rec["verse"])
        if ch not in (1, 2, 3, 4):
            continue
        src_wav = Path(rec["audio_path"])
        if not src_wav.exists():
            continue
        out_gt = holdout_gt_dir / f"ACT_{ch:02d}_{vs:03d}_gt.wav"
        dur = round(resample_to_wav(src_wav, out_gt, 16000), 3)
        if not (4.0 <= dur <= 16.0):
            continue
        raw_txt = rec["text"].strip()
        f5_txt = normalize_for_f5_vocab(raw_txt, "gbk", vocab_set)
        if len(f5_txt) < 20:
            continue
        if ("ACT", ch) not in eng_cache:
            eng_cache[("ACT", ch)] = load_chapter_texts("ENGESVN1DA", "ACT", ch)
        holdout_verses.append(
            {
                "vref": f"ACT {ch}:{vs}",
                "book": "ACT",
                "chapter": ch,
                "verse": vs,
                "duration_s": dur,
                "gt_wav": str(out_gt.resolve()),
                "source_text": eng_cache[("ACT", ch)].get(vs, ""),
                "native_text": raw_txt,
                "f5_text": f5_txt,
            }
        )

    assert len(holdout_verses) == 20, f"Expected 20 gbk ACT holdouts, got {len(holdout_verses)}"
    return {
        "iso": "gbk",
        "name": "Gaddi (India)",
        "script": "Devanagari",
        "source": "Snow Mountain (CC BY-SA 4.0, Davar TLF overlap)",
        "train_book": "LUK",
        "holdout_book": "ACT",
        "prompt_vref": prompt_row["vref"],
        "prompt_wav": prompt_row["audio_path"],
        "prompt_native_text": prompt_row["native_text"],
        "prompt_f5_text": prompt_row["f5_text"],
        "train_rows": train_rows,
        "luke_refs": luke_refs,
        "holdout_verses": holdout_verses,
    }


def materialize_splits(lang_info: dict[str, Any], vocab_src: Path) -> dict[str, Any]:
    iso = lang_info["iso"]
    prefixes = select_cumulative_prefixes(lang_info["train_rows"], BUDGET_TARGETS_S)

    lang_data_dir = BENCH_ROOT / "data" / iso
    lang_data_dir.mkdir(parents=True, exist_ok=True)

    budget_meta: dict[str, Any] = {}
    for bname, rows in prefixes.items():
        # Ensure the shared prompt clip is inside every non-zero training split
        assert any(r["vref"] == lang_info["prompt_vref"] for r in rows), (
            f"{iso}/{bname} missing prompt {lang_info['prompt_vref']}"
        )
        total_s = round(sum(float(r["duration_s"]) for r in rows), 2)

        # 1. OmniVoice JSONL (native script, NO language_id -> trains with language="None")
        ov_jsonl = lang_data_dir / f"omnivoice_{bname}.jsonl"
        with ov_jsonl.open("w", encoding="utf-8") as fh:
            for r in rows:
                vslug = f"LUK_{r['chapter']:02d}_{r['verse']:03d}"
                fh.write(
                    json.dumps(
                        {
                            "id": f"{iso}_{bname}_{vslug}",
                            "audio_path": r["audio_path"],
                            "text": r["native_text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # 2. F5-TTS custom Arrow dataset + duration.json + vocab.txt
        ds_name = f"ov_bench_{iso}_{bname}"
        f5_data_dir = Path(str(files("f5_tts").joinpath(f"../../data/{ds_name}_custom"))).resolve()
        f5_data_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vocab_src, f5_data_dir / "vocab.txt")
        raw_dir = f5_data_dir / "raw"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        f5_rows = [
            {"audio_path": r["audio_path"], "text": r["f5_text"], "duration": r["duration_s"]}
            for r in rows
        ]
        Dataset.from_list(f5_rows).save_to_disk(str(raw_dir))
        (f5_data_dir / "duration.json").write_text(
            json.dumps({"duration": [r["duration_s"] for r in rows]}),
            encoding="utf-8",
        )

        budget_meta[bname] = {
            "n_verses": len(rows),
            "total_seconds": total_s,
            "total_minutes": round(total_s / 60.0, 2),
            "omnivoice_jsonl": str(ov_jsonl.resolve()),
            "f5_dataset_name": ds_name,
            "f5_data_dir": str(f5_data_dir),
            "f5_vocab_path": str((f5_data_dir / "vocab.txt").resolve()),
        }
        print(
            f"[Stage0 | {iso} | {bname}] {len(rows)} verses | {total_s/60.0:.2f} min | "
            f"OV={ov_jsonl.name} | F5={ds_name}"
        )

    out_lang = {k: v for k, v in lang_info.items() if k != "train_rows"}
    out_lang["budgets"] = budget_meta
    return out_lang


def main() -> None:
    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    vocab_src = Path(str(files("f5_tts").joinpath("infer/examples/vocab.txt")))
    vocab_set = set(vocab_src.read_text(encoding="utf-8").splitlines())

    btt_info = materialize_splits(prepare_btt(vocab_set), vocab_src)
    gbk_info = materialize_splits(prepare_gbk(vocab_set), vocab_src)

    manifest = {
        "bench_root": str(BENCH_ROOT.resolve()),
        "languages": {
            "btt": btt_info,
            "gbk": gbk_info,
        },
    }
    out_path = BENCH_ROOT / "splits_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Stage0] Wrote splits manifest -> {out_path}")


if __name__ == "__main__":
    main()
