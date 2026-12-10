"""Command-line interface for Bible Brain Audio Factory (`audiofactory`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from audiofactory import __version__
from audiofactory.catalog import DownloadableCatalog
from audiofactory.client import BibleBrainClient
from audiofactory.config import FactoryConfig
from audiofactory.datacommons import DataCommonsClient, parse_dataset_ref
from audiofactory.davar import (
    ingest_davar_archive,
    load_davar_catalog,
    summarize_davar_catalog,
)
from audiofactory.jesusfilm import (
    FEATURED_VIDEOS,
    JesusFilmClient,
    download_jesusfilm_variant,
)
from audiofactory.langquest import (
    DEFAULT_R2_BUCKET,
    DEFAULT_READ_URL,
    LangQuestReadGateClient,
    download_clips_batch,
)
from audiofactory.open_corpora import (
    BIBLETTS_LANGUAGES,
    SNOW_MOUNTAIN_LANGUAGES,
    download_bibletts,
    download_snow_mountain,
)
from audiofactory.panels import (
    save_panel,
    select_drama_contrast_panel,
    select_language_panel,
)
from audiofactory.pipeline import materialize_fileset
from audiofactory.plan import SUPPORTED_TRACKS
from audiofactory.runner import (
    execute_experiment,
    scaffold_experiment,
    validate_experiment,
)
from audiofactory.storage import ResultRegistry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audiofactory",
        description="Reproducible factory & model-training playground for downloadable Bible Brain audio Bibles.",
    )
    p.add_argument("--version", action="version", version=f"audiofactory {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # sync-catalog
    s_sync = sub.add_parser("sync-catalog", help="Fetch /api/download/list and /api/timestamps into local SQLite.")
    s_sync.add_argument("--workers", type=int, default=10, help="Concurrent page fetch workers.")
    s_sync.add_argument("--export-summary", type=str, default=None, help="Optional JSON path for catalog stats.")

    # stats
    sub.add_parser("stats", help="Show summary counts from the local downloadable catalog.")

    # search
    s_search = sub.add_parser("search", help="Query downloadable audio Bibles in the local catalog.")
    s_search.add_argument("--iso", type=str, default=None, help="ISO 639-3 code (e.g. abi, eng, swh).")
    s_search.add_argument("--language", type=str, default=None, help="Substring match on language name.")
    s_search.add_argument("--licensor", type=str, default=None, help="Substring match on licensor.")
    s_search.add_argument("--testament", type=str, default=None, choices=["NT", "OT", "Complete", "Portion", "Story"])
    s_search.add_argument("--non-drama", action="store_true", help="Only non-drama (*1DA) recordings.")
    s_search.add_argument("--drama", action="store_true", help="Only dramatized (*2DA) recordings.")
    s_search.add_argument("--has-timestamps", action="store_true", help="Only filesets with verse timestamps.")
    s_search.add_argument("--has-text", action="store_true", help="Only filesets with paired downloadable text.")
    s_search.add_argument("--same-bible-text", action="store_true", help="Require exact same-Bible text fileset.")
    s_search.add_argument("--codec", type=str, default="mp3", help="Codec filter (mp3, opus16, or 'any').")
    s_search.add_argument("--limit", type=int, default=30)

    # select-panel
    s_panel = sub.add_parser("select-panel", help="Freeze an outcome-independent multilingual audio panel.")
    s_panel.add_argument("--name", type=str, required=True, help="Panel name (e.g. audio-triple-v1).")
    s_panel.add_argument("--kind", type=str, default="multilingual", choices=["multilingual", "drama-contrast"])
    s_panel.add_argument("--n-languages", type=int, default=12)
    s_panel.add_argument("--seed", type=int, default=20261130)
    s_panel.add_argument("--testament", type=str, default="NT")
    s_panel.add_argument("--allow-drama", action="store_true", help="Allow drama filesets (default: non-drama only).")
    s_panel.add_argument("--licensor", type=str, default=None, help="Optional licensor filter (e.g. 'Public Domain').")
    s_panel.add_argument("--english-anchor", type=str, default="ENGESVN1DA")
    s_panel.add_argument("--out-dir", type=str, default=None, help="Output dir (default: panels/<name>).")

    # materialize
    s_mat = sub.add_parser(
        "materialize",
        help="Download chapters for a verified downloadable fileset, slice verses via ffmpeg, and emit JSONL manifests.",
    )
    s_mat.add_argument("fileset_id", type=str, help="Downloadable audio fileset ID (e.g. ABIWBTN1DA).")
    s_mat.add_argument("--books", type=str, default=None, help="Comma-separated book codes (e.g. MRK,JHN).")
    s_mat.add_argument("--max-chapters", type=int, default=None, help="Cap chapters downloaded (great for smoke tests).")
    s_mat.add_argument("--text-fileset", type=str, default=None, help="Override paired text fileset ID.")
    s_mat.add_argument("--english-anchor", type=str, default=None, help="Parallel English audio fileset (e.g. ENGESVN1DA).")
    s_mat.add_argument("--no-slice", action="store_true", help="Skip ffmpeg verse slicing (chapter audio + metadata only).")
    s_mat.add_argument("--format", type=str, default="wav", choices=["wav", "flac", "mp3"])
    s_mat.add_argument("--sample-rate", type=int, default=16000)
    s_mat.add_argument("--include-headers", action="store_true", help="Include verse 0 chapter headers.")
    s_mat.add_argument("--drop-anomalous", action="store_true", help="Exclude anomalous timestamp spans from splits.")
    s_mat.add_argument("--seed", type=int, default=42)

    # new
    s_new = sub.add_parser("new", help="Scaffold a new experiment directory under experiments/.")
    s_new.add_argument("name", type=str, help="Experiment slug/name.")
    s_new.add_argument("--track", type=str, required=True, choices=sorted(SUPPORTED_TRACKS))
    s_new.add_argument("--question", type=str, default=None)

    # validate
    s_val = sub.add_parser("validate", help="Offline validation of an experiment's plan.yaml and module.")
    s_val.add_argument("experiment_dir", type=str)

    # run
    s_run = sub.add_parser("run", help="Execute an experiment and persist immutable run artifacts + registry entry.")
    s_run.add_argument("experiment_dir", type=str)
    s_run.add_argument("--smoke", type=int, default=None, help="Optional small unit cap for smoke runs.")

    # runs
    s_runs = sub.add_parser("runs", help="List recent runs recorded in the SQLite result registry.")
    s_runs.add_argument("--limit", type=int, default=20)

    # Data Commons Developer API commands
    s_dcl = sub.add_parser("dc-list", help="List published datasets from the Data Commons Developer API.")
    s_dcl.add_argument("--org", type=str, default=None, help="Filter by organization slug (e.g. xri, masakhane).")
    s_dcl.add_argument(
        "--data-type",
        type=str,
        default=None,
        choices=["text", "audio", "video", "parallel_text", "lexical", "other"],
    )
    s_dcl.add_argument("--language", type=str, action="append", default=None, help="ISO-639 code (repeatable).")
    s_dcl.add_argument("--license", type=str, default=None, help="License code (e.g. cc0-1.0, cc-by-sa-4.0).")
    s_dcl.add_argument("--hosting", type=str, default=None, choices=["hosted", "linked"])
    s_dcl.add_argument("--search", type=str, default=None, help="Case-insensitive search across title/desc/publisher.")
    s_dcl.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON.")

    s_dci = sub.add_parser("dc-info", help="Show dataset metadata and cardMarkdown from Data Commons.")
    s_dci.add_argument("dataset", type=str, help="Dataset identifier '<org>/<slug>' (e.g. xri/biafada-kriol-speech).")
    s_dci.add_argument("--card", action="store_true", help="Print full dataset cardMarkdown.")

    s_dcf = sub.add_parser("dc-files", help="List files inside a Data Commons dataset.")
    s_dcf.add_argument("dataset", type=str, help="Dataset identifier '<org>/<slug>'.")
    s_dcf.add_argument("--kind", type=str, default="file", choices=["file", "folder", "all"])
    s_dcf.add_argument("--prefix", type=str, default=None, help="Filter paths starting with prefix (e.g. pairs/).")

    s_dcd = sub.add_parser("dc-download", help="Download files from a Data Commons dataset into AUDIO_FACTORY_DATA_DIR.")
    s_dcd.add_argument("dataset", type=str, help="Dataset identifier '<org>/<slug>'.")
    s_dcd.add_argument("--prefix", type=str, default=None, help="Only download paths starting with prefix.")
    s_dcd.add_argument("--max-files", type=int, default=None, help="Cap number of files downloaded.")
    s_dcd.add_argument("--overwrite", action="store_true", help="Re-download files even when cached.")
    s_dcd.add_argument("--dry-run", action="store_true", help="List files and total size without downloading.")

    # LangQuest CC0 oral Bible translation commands
    s_lqs = sub.add_parser("lq-summary", help="List LangQuest CC0 oral Bible languages ranked by target recordings.")
    s_lqs.add_argument("--limit", type=int, default=50)
    s_lqs.add_argument("--json", action="store_true", dest="as_json")

    s_lqe = sub.add_parser("lq-export", help="Export a verse-aligned CC0 audio manifest JSONL for a LangQuest language.")
    s_lqe.add_argument("--iso", type=str, required=True, help="Language code (ISO 639-3 or Glottocode, e.g. khj, sat).")
    s_lqe.add_argument("--books", type=str, default=None, help="Optional comma-separated USFM books (e.g. LUK,MRK,ACT,ROM,HEB).")
    s_lqe.add_argument("--max-events", type=int, default=15000)
    s_lqe.add_argument("--out", type=str, default=None, help="Output JSONL path (default: data/langquest/manifests/<iso>.jsonl).")

    s_lqd = sub.add_parser("lq-download", help="Download CC0 audio clips for a LangQuest language from R2 with SHA-256 checks.")
    s_lqd.add_argument("--iso", type=str, required=True)
    s_lqd.add_argument("--books", type=str, default=None)
    s_lqd.add_argument("--limit", type=int, default=100, help="Max clips to download (0 = all).")
    s_lqd.add_argument("--workers", type=int, default=4)
    s_lqd.add_argument("--overwrite", action="store_true")

    # Davar Audio Bibles local catalog & sanctioned archive ingestion
    s_dvc = sub.add_parser("davar-catalog", help="Summarize or filter a local Davar Audio Bibles catalog JSON.")
    s_dvc.add_argument("--catalog", type=str, default=None, help="Path to davar_catalog_seed.json or DBS index.json.")
    s_dvc.add_argument("--iso", type=str, default=None)
    s_dvc.add_argument("--scope", type=str, default=None, help="Filter scope (FB, OT, NT, NP, FA).")
    s_dvc.add_argument("--partner", type=str, default=None, help="Filter partner code (e.g. TLF, WFW, BIB, BCS).")
    s_dvc.add_argument("--limit", type=int, default=30)

    s_dvi = sub.add_parser("davar-ingest", help="Unpack a locally downloaded Davar .zip or folder into chapter manifests.")
    s_dvi.add_argument("source", type=str, help="Path to downloaded Davar .zip or extracted chapter folder.")
    s_dvi.add_argument("--bible-id", type=str, default=None, help="Override Davar Bible ID (default: stem of source).")
    s_dvi.add_argument("--out-dir", type=str, default=None, help="Destination root (default: data/davar/ingested).")

    # Open CC BY-SA 4.0 corpora: Snow Mountain (15 Indian languages) & BibleTTS (OpenSLR 129, 6 African languages)
    s_sml = sub.add_parser("sm-list", help="List all 15 Indian languages in Snow Mountain (bridgeconn/snow-mountain, CC BY-SA 4.0).")
    s_sml.add_argument("--davar-overlap-only", action="store_true", help="Only show languages overlapping Davar's North-India TLF catalog.")
    s_sml.add_argument("--json", action="store_true", dest="as_json")

    s_smd = sub.add_parser("sm-download", help="Download verse-aligned studio WAVs + transcripts from Snow Mountain (zero API key).")
    s_smd.add_argument("language", type=str, help="Language slug or ISO-639-3 code (e.g. dogri, dgo, kulvi, kfx, pahari_mahasui).")
    s_smd.add_argument("--books", type=str, default=None, help="Comma-separated USFM books (e.g. LUK,ACT,PHM). Omit for all books.")
    s_smd.add_argument("--out-dir", type=str, default=None, help="Destination root (default: data/snow_mountain).")
    s_smd.add_argument("--overwrite", action="store_true")
    s_smd.add_argument("--keep-archives", action="store_true", help="Keep downloaded .tar.gz archives after extraction.")

    s_btl = sub.add_parser("bibletts-list", help="List all 6 Sub-Saharan African studio languages in BibleTTS (OpenSLR 129, CC BY-SA 4.0).")
    s_btl.add_argument("--json", action="store_true", dest="as_json")

    s_btd = sub.add_parser("bibletts-download", help="Download 48 kHz studio FLAC + transcripts from OpenSLR 129 BibleTTS (zero API key).")
    s_btd.add_argument("language", type=str, help="Language slug or ISO-639-3 code (e.g. hausa, hau, ewe, yoruba, lingala).")
    s_btd.add_argument("--splits", type=str, default=None, help="Optional comma-separated splits to extract (train,dev,test).")
    s_btd.add_argument("--books", type=str, default=None, help="Optional comma-separated USFM books to extract (e.g. LUK,ACT,COL).")
    s_btd.add_argument("--out-dir", type=str, default=None, help="Destination root (default: data/bibletts).")
    s_btd.add_argument("--overwrite", action="store_true")
    s_btd.add_argument("--delete-archive", action="store_true", help="Delete the .tgz archive after extraction.")

    # Jesus Film Project public GraphQL & parallel audio/VTT connector
    s_jfc = sub.add_parser("jf-catalog", help="List top multi-language films & collections on jesusfilm.org (zero auth).")
    s_jfc.add_argument("--limit", type=int, default=40)
    s_jfc.add_argument("--featured", action="store_true", help="Show curated Scripture film IDs offline.")
    s_jfc.add_argument("--json", action="store_true", dest="as_json")

    s_jfl = sub.add_parser("jf-languages", help="List spoken languages & VTT subtitle availability for a Jesus Film video ID.")
    s_jfl.add_argument("video_id", type=str, nargs="?", default="1_jf-0-0", help="Video ID (default: 1_jf-0-0 JESUS film).")
    s_jfl.add_argument("--iso", type=str, default=None, help="Filter by ISO-639-3 code.")
    s_jfl.add_argument("--search", type=str, default=None, help="Substring match on language name or slug.")
    s_jfl.add_argument("--with-subtitles", action="store_true", help="Only languages with WebVTT/SRT scripts.")
    s_jfl.add_argument("--limit", type=int, default=50)
    s_jfl.add_argument("--json", action="store_true", dest="as_json")

    s_jfcl = sub.add_parser("jf-clips", help="List Bible-cited scene/chapter clips inside a Jesus Film feature or LUMO collection.")
    s_jfcl.add_argument("video_id", type=str, nargs="?", default="1_jf-0-0", help="Video/collection ID (e.g. 1_jf-0-0, GOLukeCollection).")
    s_jfcl.add_argument("--json", action="store_true", dest="as_json")

    s_jfd = sub.add_parser("jf-download", help="Download audio (16 kHz WAV) + VTT scripts from jesusfilm.org for one or more languages.")
    s_jfd.add_argument("video_id", type=str, help="Video or clip ID (e.g. 1_jf-0-0 or 1_jf6102-0-0).")
    s_jfd.add_argument("--lang-ids", type=str, default=None, help="Comma-separated Jesus Film language IDs (e.g. 529,496,21028).")
    s_jfd.add_argument("--iso", type=str, default=None, help="Comma-separated ISO-639-3 codes (resolved automatically; e.g. eng,fra,dgo).")
    s_jfd.add_argument("--quality", type=str, default="distroLow", help="Preferred MP4 quality to extract audio from (default: distroLow).")
    s_jfd.add_argument("--sample-rate", type=int, default=16000)
    s_jfd.add_argument("--slice-vtt", action="store_true", help="Slice WAV into per-cue parallel utterances using VTT timestamps.")
    s_jfd.add_argument("--keep-video", action="store_true", help="Keep the downloaded MP4 alongside the extracted WAV.")
    s_jfd.add_argument("--out-dir", type=str, default=None, help="Destination root (default: data/jesusfilm).")
    s_jfd.add_argument("--overwrite", action="store_true")

    # Open 8-Gate Blind Audio Bible QA Battery
    s_qa = sub.add_parser("qa-audit", help="Run the 8-Gate Blind Audio Bible QA Battery on a directory of WAV files.")
    s_qa.add_argument("--ref-dir", type=str, required=True, help="Directory of clean reference narrator WAV clips (e.g. Luke).")
    s_qa.add_argument("--cand-dir", type=str, required=True, help="Directory of candidate WAV clips to audit blindly.")
    s_qa.add_argument("--language", type=str, default="und")
    s_qa.add_argument("--track", type=str, default="candidate")
    s_qa.add_argument("--out-json", type=str, default=None, help="Optional JSON report path.")
    s_qa.add_argument("--out-html", type=str, default=None, help="Optional self-contained interactive HTML viewer path.")
    s_qa.add_argument("--embed-audio", action="store_true", help="Embed base64 audio inside the HTML viewer.")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = FactoryConfig.load()

    if args.command == "sync-catalog":
        client = BibleBrainClient(cfg.require_api_key(), base_url=cfg.api_base_url)
        catalog = DownloadableCatalog(cfg.catalog_db)

        def _prog(done: int, total: int) -> None:
            print(f"[sync-catalog] fetched page {done}/{total}", file=sys.stderr)

        stats = catalog.sync_from_client(client, max_workers=args.workers, progress_cb=_prog)
        if args.export_summary:
            catalog.export_summary_json(args.export_summary)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    if args.command == "stats":
        catalog = DownloadableCatalog(cfg.catalog_db)
        print(json.dumps(catalog.stats(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "search":
        catalog = DownloadableCatalog(cfg.catalog_db)
        is_drama = False if args.non_drama else (True if args.drama else None)
        codec = None if args.codec.lower() == "any" else args.codec
        rows = catalog.query(
            codec=codec,
            has_timestamps=True if args.has_timestamps else None,
            has_paired_text=True if args.has_text else None,
            same_bible_text_only=args.same_bible_text,
            is_drama=is_drama,
            testament=args.testament,
            iso3=args.iso,
            licensor_contains=args.licensor,
            language_contains=args.language,
            limit=args.limit,
        )
        for r in rows:
            ts_tag = "TS" if r.has_timestamps else "--"
            dr_tag = "drama" if r.is_drama else "clean"
            txt_tag = f"text={r.paired_text_fileset_id}({r.paired_text_match})" if r.paired_text_fileset_id else "no-text"
            print(f"{r.fileset_id:<18} {r.iso3} {r.testament:<7} {dr_tag:<5} {ts_tag}  {txt_tag:<28}  {r.language} [{r.licensor}]")
        print(f"\nShowing {len(rows)} matching downloadable filesets.", file=sys.stderr)
        return 0

    if args.command == "select-panel":
        catalog = DownloadableCatalog(cfg.catalog_db)
        if args.kind == "drama-contrast":
            panel = select_drama_contrast_panel(
                catalog, name=args.name, n_languages=args.n_languages, seed=args.seed, testament=args.testament
            )
        else:
            panel = select_language_panel(
                catalog,
                name=args.name,
                n_languages=args.n_languages,
                seed=args.seed,
                testament=args.testament,
                is_drama=None if args.allow_drama else False,
                licensor_contains=args.licensor,
                english_anchor_fileset=args.english_anchor,
            )
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.repo_root / "panels" / args.name)
        saved = save_panel(panel, out_dir)
        print(json.dumps({"saved": str(saved), "panel_sha256": panel["panel_sha256"]}, indent=2))
        return 0

    if args.command == "materialize":
        catalog = DownloadableCatalog(cfg.catalog_db)
        allowlist = catalog.allowlist()
        if not allowlist:
            raise RuntimeError("Local catalog is empty. Run `audiofactory sync-catalog` first.")
        client = BibleBrainClient(
            cfg.require_api_key(),
            base_url=cfg.api_base_url,
            downloadable_allowlist=allowlist,
        )
        books = [b.strip().upper() for b in args.books.split(",") if b.strip()] if args.books else None
        manifest = materialize_fileset(
            client=client,
            catalog=catalog,
            audio_fileset_id=args.fileset_id,
            data_dir=cfg.data_dir,
            books=books,
            max_chapters=args.max_chapters,
            text_fileset_id=args.text_fileset,
            english_anchor_fileset_id=args.english_anchor,
            slice_verses=not args.no_slice,
            audio_format=args.format,
            sample_rate=args.sample_rate,
            include_headers=args.include_headers,
            drop_anomalous=args.drop_anomalous,
            split_seed=args.seed,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    if args.command == "new":
        created = scaffold_experiment(
            cfg.repo_root / "experiments",
            name=args.name,
            track=args.track,
            question=args.question,
        )
        print(json.dumps({"created": str(created)}, indent=2))
        return 0

    if args.command == "validate":
        print(json.dumps(validate_experiment(args.experiment_dir), indent=2))
        return 0

    if args.command == "run":
        res = execute_experiment(args.experiment_dir, config=cfg, smoke=args.smoke)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "runs":
        reg = ResultRegistry(cfg.runs_dir)
        print(json.dumps(reg.list(limit=args.limit), indent=2, ensure_ascii=False))
        return 0

    if args.command == "dc-list":
        dc = DataCommonsClient(cfg.require_datacommons_api_key(), base_url=cfg.datacommons_base_url)
        rows = dc.list_datasets(
            search=args.search,
            org=args.org,
            license_code=args.license,
            languages=args.language,
            data_type=args.data_type,
            hosting=args.hosting,
        )
        if args.as_json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            for d in rows:
                mb = (d.get("size") or 0) / (1024 * 1024)
                langs = ",".join(d.get("languageCodes") or [])[:18]
                lic = (d.get("license") or {}).get("code", "")
                print(
                    f"{d['identifier']:<44} {d['dataType']:<13} {lic:<14} {mb:8.1f} MB  [{langs}]  {d['title']}"
                )
            print(f"\nShowing {len(rows)} Data Commons datasets.", file=sys.stderr)
        return 0

    if args.command == "dc-info":
        org, slug = parse_dataset_ref(args.dataset)
        dc = DataCommonsClient(cfg.require_datacommons_api_key(), base_url=cfg.datacommons_base_url)
        detail = dc.get_dataset(org, slug)
        if args.card:
            print(detail.get("cardMarkdown") or "")
        else:
            meta = {k: v for k, v in detail.items() if k != "cardMarkdown"}
            print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.command == "dc-files":
        org, slug = parse_dataset_ref(args.dataset)
        dc = DataCommonsClient(cfg.require_datacommons_api_key(), base_url=cfg.datacommons_base_url)
        kind = None if args.kind == "all" else args.kind
        entries = dc.list_files(org, slug, kind=kind, prefix=args.prefix)
        total_bytes = 0
        for e in entries:
            sz = int(e.get("size") or 0)
            total_bytes += sz
            print(f"[{e['kind']:<6}] {sz / (1024 * 1024):8.2f} MB  {e['path']}")
        print(
            f"\nTotal: {len(entries)} entries ({total_bytes / (1024 * 1024):.2f} MB).",
            file=sys.stderr,
        )
        return 0

    if args.command == "dc-download":
        org, slug = parse_dataset_ref(args.dataset)
        dc = DataCommonsClient(cfg.require_datacommons_api_key(), base_url=cfg.datacommons_base_url)
        entries = dc.list_files(org, slug, kind="file", prefix=args.prefix)
        if args.max_files is not None:
            entries = entries[: args.max_files]
        dest_root = cfg.data_dir / "datacommons" / org / slug
        if args.dry_run:
            total_mb = sum(int(e.get("size") or 0) for e in entries) / (1024 * 1024)
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "dataset": f"{org}/{slug}",
                        "dest_root": str(dest_root),
                        "files": [e["path"] for e in entries],
                        "total_mb": round(total_mb, 2),
                    },
                    indent=2,
                )
            )
            return 0

        results = []
        for idx, entry in enumerate(entries, 1):
            print(f"[dc-download {idx}/{len(entries)}] {entry['path']}", file=sys.stderr)
            dl = dc.download_entry(f"{org}/{slug}", entry, dest_root, overwrite=args.overwrite)
            results.append(
                {
                    "path": dl.entry_path,
                    "local_path": str(dl.local_path),
                    "bytes": dl.bytes_written,
                    "sha256": dl.sha256,
                    "verified": dl.verified,
                    "cached": dl.cached,
                }
            )
        print(
            json.dumps(
                {
                    "dataset": f"{org}/{slug}",
                    "dest_root": str(dest_root),
                    "files_downloaded": len(results),
                    "total_bytes": sum(r["bytes"] for r in results),
                    "files": results,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "lq-summary":
        lq = LangQuestReadGateClient(
            cfg.require_langquest_read_token(),
            read_url=os.environ.get("LANGQUEST_READ_URL", DEFAULT_READ_URL),
        )
        rows = lq.list_languages_summary(limit=args.limit)
        if args.as_json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            print(f"{'CODE':<12} {'PROJS':>5} {'RECORDINGS':>11} {'VERSE_MARKS':>11} {'BOOKS':>5}  NAME")
            for r in rows:
                print(
                    f"{r.get('code', '')!s:<12} {int(r.get('n_projects') or 0):>5} "
                    f"{int(r.get('n_target_recordings') or 0):>11} {int(r.get('n_verse_marks') or 0):>11} "
                    f"{int(r.get('n_marked_books') or 0):>5}  {r.get('name', '')}"
                )
        return 0

    if args.command == "lq-export":
        lq = LangQuestReadGateClient(
            cfg.require_langquest_read_token(),
            read_url=os.environ.get("LANGQUEST_READ_URL", DEFAULT_READ_URL),
        )
        books = {b.strip().upper() for b in args.books.split(",") if b.strip()} if args.books else None
        clips = lq.fetch_language_clips(args.iso, books=books, max_events=args.max_events)
        out_path = Path(args.out) if args.out else (cfg.data_dir / "langquest" / "manifests" / f"{args.iso.lower()}.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for c in clips:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        total_min = sum(c.duration_ms for c in clips) / 60000.0
        n_vref = sum(1 for c in clips if c.vref)
        books_found = sorted({c.book for c in clips if c.book})
        print(
            json.dumps(
                {
                    "language_code": args.iso,
                    "manifest": str(out_path),
                    "total_clips": len(clips),
                    "verse_labeled_clips": n_vref,
                    "total_minutes": round(total_min, 2),
                    "books": books_found,
                    "license": "CC0-1.0",
                },
                indent=2,
            )
        )
        return 0

    if args.command == "lq-download":
        lq = LangQuestReadGateClient(
            cfg.require_langquest_read_token(),
            read_url=os.environ.get("LANGQUEST_READ_URL", DEFAULT_READ_URL),
        )
        books = {b.strip().upper() for b in args.books.split(",") if b.strip()} if args.books else None
        clips = lq.fetch_language_clips(args.iso, books=books)
        if args.limit > 0:
            clips = clips[: args.limit]
        dest_dir = cfg.data_dir / "langquest" / "raw" / args.iso.lower()
        bucket = os.environ.get("LANGQUEST_R2_BUCKET", DEFAULT_R2_BUCKET)
        acct = os.environ.get("LANGQUEST_CF_ACCOUNT_ID") or None
        downloaded = download_clips_batch(
            clips, dest_dir, bucket=bucket, account_id=acct, workers=args.workers, overwrite=args.overwrite
        )
        print(
            json.dumps(
                {
                    "language_code": args.iso,
                    "dest_dir": str(dest_dir),
                    "clips_downloaded": len(downloaded),
                    "total_minutes": round(sum(c["duration_ms"] for c in downloaded) / 60000.0, 2),
                    "license": "CC0-1.0",
                },
                indent=2,
            )
        )
        return 0

    if args.command == "davar-catalog":
        cat_path = Path(args.catalog) if args.catalog else (cfg.data_dir / "davar" / "davar_catalog_seed.json")
        entries = load_davar_catalog(cat_path)
        if args.iso:
            entries = [e for e in entries if e.iso3 == args.iso.lower()]
        if args.scope:
            entries = [e for e in entries if e.scope.upper() == args.scope.upper()]
        if args.partner:
            entries = [e for e in entries if args.partner.upper() in e.partner.upper()]
        print(
            json.dumps(
                {
                    "summary": summarize_davar_catalog(entries),
                    "matches": [e.to_dict() for e in entries[: args.limit]],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "davar-ingest":
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.data_dir / "davar" / "ingested")
        summary = ingest_davar_archive(args.source, out_dir=out_dir, bible_id=args.bible_id)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "sm-list":
        langs = list(SNOW_MOUNTAIN_LANGUAGES.values())
        if args.davar_overlap_only:
            langs = [lang for lang in langs if lang.davar_tlf_overlap]
        if args.as_json:
            print(json.dumps([lang.to_dict() for lang in langs], indent=2, ensure_ascii=False))
        else:
            print(f"{'SLUG':<20} {'ISO':<4} {'SCOPE':<5} {'BOOKS':>5} {'SIZE_GB':>7} {'DAVAR_TLF':<9} NAME")
            for lang in langs:
                tag = "YES" if lang.davar_tlf_overlap else "-"
                print(
                    f"{lang.slug:<20} {lang.iso3:<4} {lang.scope:<5} {lang.n_books:>5} "
                    f"{lang.size_gb:>7.2f} {tag:<9} {lang.name}"
                )
        return 0

    if args.command == "sm-download":
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.data_dir / "snow_mountain")
        books = [b.strip().upper() for b in args.books.split(",") if b.strip()] if args.books else None
        summary = download_snow_mountain(
            args.language,
            dest_root=out_dir,
            books=books,
            overwrite=args.overwrite,
            keep_archives=args.keep_archives,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "bibletts-list":
        langs = list(BIBLETTS_LANGUAGES.values())
        if args.as_json:
            print(json.dumps([lang.to_dict() for lang in langs], indent=2, ensure_ascii=False))
        else:
            print(f"{'SLUG':<14} {'ISO':<4} {'SR':>6} {'DATACOMMONS_ID':<32} ARCHIVE_URL")
            for lang in langs:
                print(
                    f"{lang.slug:<14} {lang.iso3:<4} {lang.sample_rate:>6} "
                    f"{lang.datacommons_id:<32} {lang.archive_url}"
                )
        return 0

    if args.command == "bibletts-download":
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.data_dir / "bibletts")
        splits = [s.strip().lower() for s in args.splits.split(",") if s.strip()] if args.splits else None
        books = [b.strip().upper() for b in args.books.split(",") if b.strip()] if args.books else None
        summary = download_bibletts(
            args.language,
            dest_root=out_dir,
            splits=splits,
            books=books,
            overwrite=args.overwrite,
            keep_archive=not args.delete_archive,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "jf-catalog":
        if args.featured:
            if args.as_json:
                print(json.dumps(FEATURED_VIDEOS, indent=2, ensure_ascii=False))
            else:
                for vid, desc in FEATURED_VIDEOS.items():
                    print(f"{vid:<20} {desc}")
            return 0
        jf = JesusFilmClient()
        rows = jf.list_top_videos(limit=args.limit)
        if args.as_json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            print(f"{'VIDEO_ID':<22} {'LABEL':<12} {'LANGS':>5} {'CLIPS':>5}  TITLE")
            for r in rows:
                print(
                    f"{r['id']:<22} {r['label']:<12} {r['variant_languages_count']:>5} "
                    f"{r['children_count']:>5}  {r['title']}"
                )
        return 0

    if args.command == "jf-languages":
        jf = JesusFilmClient()
        rows = jf.list_video_languages(args.video_id)
        if args.iso:
            target_iso = args.iso.strip().lower()
            rows = [r for r in rows if r["iso3"] == target_iso]
        if args.search:
            q = args.search.strip().lower()
            rows = [r for r in rows if q in r["name"].lower() or q in r["slug"].lower() or q in r["iso3"]]
        if args.with_subtitles:
            rows = [r for r in rows if r["has_subtitles"]]
        if args.as_json:
            print(json.dumps(rows[: args.limit], indent=2, ensure_ascii=False))
        else:
            print(f"{'LANG_ID':<9} {'ISO3':<5} {'VTT':<4} {'NAME':<32} SLUG")
            for r in rows[: args.limit]:
                vtt_tag = "YES" if r["has_subtitles"] else "-"
                print(f"{r['language_id']:<9} {r['iso3']:<5} {vtt_tag:<4} {r['name'][:31]:<32} {r['slug']}")
            print(f"\nMatched {len(rows)} languages on {args.video_id} (showing up to {args.limit}).", file=sys.stderr)
        return 0

    if args.command == "jf-clips":
        jf = JesusFilmClient()
        clips = jf.list_video_clips(args.video_id)
        if args.as_json:
            print(json.dumps(clips, indent=2, ensure_ascii=False))
        else:
            print(f"{'#':>3} {'CLIP_ID':<18} {'LANGS':>5} {'CITATIONS':<24} TITLE")
            for c in clips:
                cites = ", ".join(c["bible_citations"])[:23]
                print(f"{c['order']:>3} {c['id']:<18} {c['variant_languages_count']:>5} {cites:<24} {c['title']}")
        return 0

    if args.command == "jf-download":
        jf = JesusFilmClient()
        lang_ids: list[str] = []
        if args.lang_ids:
            lang_ids.extend([x.strip() for x in args.lang_ids.split(",") if x.strip()])
        if args.iso:
            wanted_isos = {x.strip().lower() for x in args.iso.split(",") if x.strip()}
            all_langs = jf.list_video_languages(args.video_id)
            seen_iso: set[str] = set()
            for r in all_langs:
                if r["iso3"] in wanted_isos and r["iso3"] not in seen_iso:
                    lang_ids.append(r["language_id"])
                    seen_iso.add(r["iso3"])
        if not lang_ids:
            raise ValueError("Provide --lang-ids (e.g. 529,496) or --iso (e.g. eng,fra).")
        out_dir = Path(args.out_dir) if args.out_dir else (cfg.data_dir / "jesusfilm")
        results = [
            download_jesusfilm_variant(
                jf,
                video_id=args.video_id,
                language_id=lid,
                dest_root=out_dir,
                prefer_quality=args.quality,
                sample_rate=args.sample_rate,
                keep_video=args.keep_video,
                slice_vtt=args.slice_vtt,
                overwrite=args.overwrite,
            )
            for lid in lang_ids
        ]
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0

    if args.command == "qa-audit":
        from audiofactory.qa_battery import (
            AudioBibleQABattery,
            NarratorReferenceProfile,
            ReferenceClip,
            load_wav_mono,
        )
        from audiofactory.qa_viewer import (
            build_audio_qa_viewer_html,
            encode_audio_data_uri,
        )

        ref_wavs = sorted(Path(args.ref_dir).glob("*.wav"))
        cand_wavs = sorted(Path(args.cand_dir).glob("*.wav"))
        refs = []
        for rp in ref_wavs:
            w, sr = load_wav_mono(rp, 16000)
            refs.append(ReferenceClip(vref=rp.stem, wav=w, sr=sr))
        profile = NarratorReferenceProfile(language=args.language).fit(refs)
        battery = AudioBibleQABattery(profile)
        reports = []
        viewer_items = []
        for cp in cand_wavs:
            w, sr = load_wav_mono(cp, 16000)
            rep = battery.audit_verse(item_id=cp.stem, vref=cp.stem, track=args.track, wav=w, sr=sr)
            reports.append(rep)
            d = rep.to_dict()
            if args.embed_audio:
                d["audio_uri"] = encode_audio_data_uri(cp)
            viewer_items.append(d)
        passage = battery.gate_a08_passage_macro_drift(reports)
        out_payload = {
            "language": args.language,
            "track": args.track,
            "n_refs": len(refs),
            "n_audited": len(reports),
            "passage_a08": passage.to_dict(),
            "verses": [r.to_dict() for r in reports],
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.out_html:
            html_out = build_audio_qa_viewer_html(
                title=f"8-Gate Blind Audio Bible QA — {args.language} ({args.track})",
                subtitle=f"Calibrated on {len(refs)} reference clips · Audited {len(reports)} clips",
                items=viewer_items,
                passage_audits=[{"track": args.track, "language": args.language, **passage.to_dict()}],
            )
            Path(args.out_html).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_html).write_text(html_out, encoding="utf-8")
        print(
            json.dumps(
                {
                    "language": args.language,
                    "track": args.track,
                    "n_audited": len(reports),
                    "pass_count": sum(1 for r in reports if r.overall_verdict == "PASS"),
                    "warn_count": sum(1 for r in reports if r.overall_verdict == "WARN"),
                    "fail_count": sum(1 for r in reports if r.overall_verdict == "FAIL"),
                    "passage_a08_verdict": passage.verdict,
                },
                indent=2,
            )
        )
        return 0

    return 1
