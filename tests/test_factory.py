"""Offline unit tests for Bible Brain Audio Factory (zero network or paid calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audiofactory.canon import format_vref, parse_fileset_id, parse_vref
from audiofactory.catalog import DownloadableCatalog
from audiofactory.client import BibleBrainClient, NonDownloadableError
from audiofactory.config import FactoryConfig, redact_secrets, sanitize_url
from audiofactory.datacommons import (
    DataCommonsClient,
    DataCommonsError,
    parse_dataset_ref,
)
from audiofactory.metrics import (
    _chrf_fallback,
    cer,
    chrf,
    duration_isomorphism_scores,
    language_clustered_bootstrap,
    wer,
)
from audiofactory.panels import (
    assign_chapter_splits,
    select_drama_contrast_panel,
    select_language_panel,
)
from audiofactory.pipeline import compute_verse_spans
from audiofactory.plan import ExperimentPlan
from audiofactory.runner import (
    execute_experiment,
    scaffold_experiment,
    validate_experiment,
)


def test_secret_sanitization_strips_keys_and_signatures() -> None:
    signed = (
        "https://d1gd73roq7kqw6.cloudfront.net/audio/AAAMLT/AAAMLTN1DA/file.mp3"
        "?x-amz-transaction=123&Expires=9999&Signature=SECRET_SIG&Key-Pair-Id=APKA123&key=MY_UUID"
    )
    clean = sanitize_url(signed)
    assert clean is not None
    assert "SECRET_SIG" not in clean
    assert "MY_UUID" not in clean
    assert "APKA123" not in clean
    assert "x-amz-transaction=123" in clean

    redacted = redact_secrets("GET https://4.dbt.io/api/download/list?v=4&key=abc-123-def failed")
    assert "abc-123-def" not in redacted
    assert "key=REDACTED" in redacted


def test_canon_and_fileset_parsing() -> None:
    assert format_vref("mrk", 1, 2) == "MRK 1:2"
    assert format_vref("mrk", 1, 2, 4) == "MRK 1:2-4"
    assert parse_vref("MRK 1:2-4") == ("MRK", 1, 2, 4)
    assert parse_vref("1CO 13:1") == ("1CO", 13, 1, 1)

    parsed_clean = parse_fileset_id("ABIWBTN1DA")
    assert parsed_clean["iso3"] == "abi"
    assert parsed_clean["bible_id"] == "ABIWBT"
    assert parsed_clean["testament"] == "NT"
    assert parsed_clean["is_drama"] is False
    assert parsed_clean["codec"] == "mp3"

    parsed_opus = parse_fileset_id("AAAMLTN2DA-opus16")
    assert parsed_opus["iso3"] == "aaa"
    assert parsed_opus["testament"] == "NT"
    assert parsed_opus["is_drama"] is True
    assert parsed_opus["codec"] == "opus16"


def test_client_enforces_downloadable_allowlist() -> None:
    client = BibleBrainClient("dummy-key", downloadable_allowlist=["ABIWBTN1DA"])
    with pytest.raises(NonDownloadableError):
        client.get_download_fileset("STREAMING_ONLY_FS")
    with pytest.raises(NonDownloadableError):
        client.get_chapter_text("RESTRICTED_TEXT", "MRK", 1)


def test_catalog_ingest_query_and_panel_selection(tmp_path: Path) -> None:
    catalog = DownloadableCatalog(tmp_path / "catalog.sqlite3")
    items = [
        {"type": "audio", "language": "Abidji", "licensor": "Hosanna", "fileset_id": "ABIWBTN1DA"},
        {"type": "audio_drama", "language": "Abidji", "licensor": "Hosanna", "fileset_id": "ABIWBTN2DA"},
        {"type": "text_plain", "language": "Abidji", "licensor": "used with permission", "fileset_id": "ABIWBT"},
        {"type": "audio", "language": "English", "licensor": "Hosanna", "fileset_id": "ENGESVN1DA"},
        {"type": "text_plain", "language": "English", "licensor": "Crossway", "fileset_id": "ENGESV"},
        {"type": "audio", "language": "Swahili", "licensor": "Public Domain", "fileset_id": "SWHULBN1DA"},
        {"type": "text_plain", "language": "Swahili", "licensor": "Public Domain", "fileset_id": "SWHULB"},
    ]
    stats = catalog.ingest(items, timestamp_fileset_ids=["ABIWBTN1DA", "ENGESVN1DA", "SWHULBN1DA"])
    assert stats["triple_same_bible_filesets"] == 3
    assert stats["public_domain_mp3_filesets"] == 1

    panel = select_language_panel(catalog, name="test-panel", n_languages=2, seed=7)
    assert panel["selection_criteria"]["n_languages_selected"] == 2
    assert all(row["iso3"] != "eng" for row in panel["languages"])

    contrast = select_drama_contrast_panel(catalog, name="contrast-test", n_languages=2, seed=7)
    assert len(contrast["pairs"]) == 1
    assert contrast["pairs"][0]["non_drama_fileset_id"] == "ABIWBTN1DA"
    assert contrast["pairs"][0]["drama_fileset_id"] == "ABIWBTN2DA"


def test_zero_leakage_chapter_splits() -> None:
    chapters = [("MRK", i) for i in range(1, 17)]
    splits = assign_chapter_splits(chapters, seed=42, train_frac=0.75, dev_frac=0.125)
    assert set(splits.values()) == {"train", "dev", "test"}
    train_set = {k for k, v in splits.items() if v == "train"}
    dev_set = {k for k, v in splits.items() if v == "dev"}
    test_set = {k for k, v in splits.items() if v == "test"}
    assert train_set.isdisjoint(dev_set)
    assert train_set.isdisjoint(test_set)
    assert dev_set.isdisjoint(test_set)


def test_compute_verse_spans_hygiene() -> None:
    raw_ts = [
        {"verse_start": "0", "timestamp": 0.0},
        {"verse_start": "1", "timestamp": 5.0},
        {"verse_start": "2", "timestamp": 11.5},
        {"verse_start": "3", "timestamp": 11.6},  # too short (0.1s)
    ]
    texts = {1: "The beginning of the gospel of Jesus Christ.", 2: "As it is written in Isaiah.", 3: "A voice crying."}
    spans = compute_verse_spans("MRK", 1, raw_ts, chapter_duration_s=18.0, verse_texts=texts)
    assert spans[0].is_header is True
    assert spans[1].is_anomalous is False
    assert spans[1].vref == "MRK 1:1"
    assert spans[1].duration_s == pytest.approx(6.5)
    assert "too_short" in spans[2].anomaly_reasons


def test_metrics_and_duration_isomorphism() -> None:
    assert cer("hello world", "hello world") == 0.0
    assert wer("hello world", "hello earth") == pytest.approx(0.5)
    assert chrf("hello world", "hello world") == pytest.approx(100.0)
    # Fallback must match sacrebleu.sentence_chrf (whitespace-stripped char n-grams)
    assert _chrf_fallback("in the beginning god created", "in beginning the god made") == pytest.approx(
        chrf("in the beginning god created", "in beginning the god made"), abs=0.05
    )

    # Clean proportional durations with one extreme corrupted outlier at index 4
    anc = [5.0, 8.0, 6.0, 10.0, 7.0, 9.0, 5.5, 11.0]
    tgt = [6.0, 9.5, 7.2, 12.0, 28.0, 10.8, 6.6, 13.1]
    chars = [80, 130, 95, 160, 110, 145, 90, 175]
    res = duration_isomorphism_scores(tgt, anc, chars)
    z = res["per_verse_anomaly_z"]
    assert z[4] == max(z) and z[4] > 3.0

    boot = language_clustered_bootstrap({"abi": [0.8, 0.9], "swh": [0.7, 0.85]}, n_boot=200, seed=1)
    assert 0.7 <= boot["mean"] <= 0.9
    assert boot["ci_low"] <= boot["mean"] <= boot["ci_high"]


def test_plan_validation_rejects_random_verse_split(tmp_path: Path) -> None:
    bad_plan = tmp_path / "plan.yaml"
    bad_plan.write_text(
        """schema_version: 1
name: leaky-test
track: asr
question: "Test"
decision: "Test"
baseline_arm: base
primary_metric: cer
data:
  split_unit: verse
execution:
  model: test
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="never random verse"):
        ExperimentPlan.load(bad_plan)


def test_scaffold_validate_and_execute_experiment(tmp_path: Path) -> None:
    exp_dir = scaffold_experiment(tmp_path / "experiments", name="smoke-exp", track="asr")
    val = validate_experiment(exp_dir)
    assert val["ok"] is True
    cfg = FactoryConfig(
        repo_root=tmp_path,
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        catalog_db=tmp_path / "data" / "catalog" / "catalog.sqlite3",
        ebible_corpus_dir=None,
    )
    res = execute_experiment(exp_dir, config=cfg, smoke=3)
    assert res["status"] == "completed"
    run_dir = Path(res["run_dir"])
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "trials.jsonl").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"


def test_datacommons_redaction_parsing_and_pagination(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    leaked = redact_secrets("Authorization: Bearer dc_live_FAKE_TOKEN_1234567890 failed")
    assert "FAKE_TOKEN_1234567890" not in leaked
    assert "dc_live_REDACTED" in leaked

    assert parse_dataset_ref("xri/biafada-kriol-speech") == ("xri", "biafada-kriol-speech")
    with pytest.raises(ValueError, match="Expected '<org>/<slug>'"):
        parse_dataset_ref("invalid-slug-only")

    client = DataCommonsClient("dc_live_test_key")
    pages = [
        {"datasets": [{"identifier": "xri/a"}], "nextCursor": "cur1"},
        {"datasets": [{"identifier": "xri/b"}], "nextCursor": "cur2"},
        {"datasets": [], "nextCursor": None},  # spec explicitly allows empty last page
    ]
    seen_cursors: list[str | None] = []

    def _fake_request_json(path_or_url: str, params: dict | None = None):
        seen_cursors.append((params or {}).get("cursor"))
        return pages.pop(0)

    monkeypatch.setattr(client, "_request_json", _fake_request_json)
    ds = client.list_datasets(org="xri")
    assert [d["identifier"] for d in ds] == ["xri/a", "xri/b"]
    assert seen_cursors == [None, "cur1", "cur2"]

    # Path traversal must be rejected on download_entry
    with pytest.raises(ValueError, match="Unsafe entry path"):
        client.download_entry(
            "xri/test",
            {"path": "../escape.txt", "downloadUrl": "https://datacommons.bible/api/v1/x"},
            tmp_path / "dest",
        )

    err = DataCommonsError(403, "access_not_granted", "Need approval")
    assert err.code == "access_not_granted"
    assert "403" in str(err)

