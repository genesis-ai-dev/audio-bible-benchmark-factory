"""Jesus Film Project public GraphQL & media connector (``jesusfilm.org``).

Queries the public ``https://api-gateway.central.jesusfilm.org/`` GraphQL supergraph
used by ``jesusfilm.org/watch`` to catalog multi-language Scripture films (including
the 2,313-language *JESUS* film ``1_jf-0-0`` and its 61 Bible-cited scene clips, the
four *LUMO* word-for-word Gospel films, *Magdalena*, and *Story of Jesus for Children*),
download WebVTT/SRT scripts, and extract 16 kHz mono audio + cue-sliced parallel speech
utterances via ``ffmpeg``.

Downloaded audio/scripts remain governed by Jesus Film Project terms and are kept in
the gitignored local ``data/jesusfilm/`` directory (never committed to git).
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

JESUSFILM_GRAPHQL_URL = "https://api-gateway.central.jesusfilm.org/"

# High-value multi-language Bible films & collections on jesusfilm.org
FEATURED_VIDEOS: dict[str, str] = {
    "1_jf-0-0": "JESUS (Gospel of Luke feature film, 61 scene clips, 2,300+ languages)",
    "GOMattCollection": "LUMO - The Gospel of Matthew (25 chapters, word-for-word Scripture)",
    "GOMarkCollection": "LUMO - The Gospel of Mark (15 chapters, word-for-word Scripture)",
    "GOLukeCollection": "LUMO - The Gospel of Luke (26 chapters, word-for-word Scripture)",
    "GOJohnCollection": "LUMO - The Gospel of John (22 chapters, word-for-word Scripture)",
    "1_wl60-0-0": "Magdalena (44 clips, 240+ languages)",
    "1_cl-0-0": "The Story of Jesus for Children (190+ languages)",
    "1_wjv-0-0": "Walking with Jesus - Africa (5 episodes, 125+ languages)",
}

_VTT_TIME_RE = re.compile(
    r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class VttCue:
    index: int
    start_s: float
    end_s: float
    text: str

    @property
    def duration_s(self) -> float:
        return round(max(0.0, self.end_s - self.start_s), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": self.duration_s,
            "text": self.text,
        }


def _hms_to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return (int(h) if h else 0) * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def parse_vtt_cues(vtt_text: str) -> list[VttCue]:
    """Parse WebVTT (or SRT) content into ordered timed ``VttCue`` objects."""
    cues: list[VttCue] = []
    lines = vtt_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        m = _VTT_TIME_RE.match(line)
        if not m:
            i += 1
            continue
        start_s = _hms_to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end_s = _hms_to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1
        text_lines: list[str] = []
        while i < n and lines[i].strip() != "":
            cleaned = _HTML_TAG_RE.sub("", lines[i].strip()).strip()
            if cleaned:
                text_lines.append(cleaned)
            i += 1
        text = " ".join(text_lines).strip()
        if text and end_s > start_s:
            cues.append(VttCue(index=len(cues) + 1, start_s=start_s, end_s=end_s, text=text))
    return cues


def select_best_download_url(downloads: list[dict[str, Any]], *, prefer_quality: str = "distroLow") -> dict[str, Any] | None:
    """Pick the smallest/cleanest MP4 download entry matching quality preference."""
    if not downloads:
        return None
    order = [prefer_quality, "distroLow", "low", "sd", "distroSd", "high", "distroHigh"]
    by_q = {str(d.get("quality", "")): d for d in downloads if d.get("url")}
    for q in order:
        if q in by_q:
            return by_q[q]
    valid = [d for d in downloads if d.get("url")]
    return min(valid, key=lambda d: int(d.get("size") or 10**12)) if valid else None


def format_bible_citations(citations: list[dict[str, Any]] | None) -> list[str]:
    """Format GraphQL ``bibleCitations`` into compact strings like ``Luke 1:1-2:20``."""
    out: list[str] = []
    for c in citations or []:
        book_obj = c.get("bibleBook") or {}
        osis = str(book_obj.get("osisId") or book_obj.get("id") or "").strip()
        cs, vs = c.get("chapterStart"), c.get("verseStart")
        ce, ve = c.get("chapterEnd"), c.get("verseEnd")
        if not osis:
            continue
        if cs is not None and vs is not None:
            if ce is not None and ve is not None and (ce != cs or ve != vs):
                span = f"{cs}:{vs}-{ve}" if ce == cs else f"{cs}:{vs}-{ce}:{ve}"
            else:
                span = f"{cs}:{vs}"
            out.append(f"{osis} {span}")
        else:
            out.append(osis)
    return out


class JesusFilmClient:
    """Zero-auth GraphQL client for public ``jesusfilm.org`` media & subtitles."""

    def __init__(self, endpoint: str = JESUSFILM_GRAPHQL_URL, *, timeout: int = 30) -> None:
        self.endpoint = endpoint
        self.timeout = timeout

    def query(self, gql_query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = json.dumps({"query": gql_query, "variables": variables or {}}).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "audio-bible-benchmark-factory/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("errors"):
            raise RuntimeError(f"Jesus Film GraphQL error: {data['errors']}")
        return data.get("data") or {}

    def list_top_videos(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """List top multi-language feature films, collections, and series."""
        q = """
        query ListTopVideos($limit: Int) {
          videos(where: { labels: [featureFilm, collection, series] }, limit: $limit) {
            id
            slug
            label
            variantLanguagesCount
            childrenCount
            title(languageId: "529") { value }
          }
        }
        """
        rows = self.query(q, {"limit": limit}).get("videos") or []
        out = []
        for v in rows:
            title = (v.get("title") or [{}])[0].get("value", "") if v.get("title") else ""
            out.append(
                {
                    "id": v["id"],
                    "slug": v.get("slug") or "",
                    "label": v.get("label") or "",
                    "variant_languages_count": int(v.get("variantLanguagesCount") or 0),
                    "children_count": int(v.get("childrenCount") or 0),
                    "title": title,
                }
            )
        out.sort(key=lambda r: -r["variant_languages_count"])
        return out

    def list_video_languages(self, video_id: str) -> list[dict[str, Any]]:
        """Return all available spoken language variants + subtitle availability for a video."""
        q = """
        query VideoLanguages($id: ID!) {
          video(id: $id) {
            id
            slug
            variantLanguagesWithSlug {
              slug
              language {
                id
                iso3
                bcp47
                name(primary: true) { value }
              }
            }
            subtitles {
              edition
              vttSrc
              srtSrc
              language { id iso3 }
            }
          }
        }
        """
        video = self.query(q, {"id": video_id}).get("video")
        if not video:
            raise ValueError(f"Jesus Film video not found: {video_id!r}")

        sub_by_lang: dict[str, list[dict[str, str]]] = {}
        for sub in video.get("subtitles") or []:
            lid = str((sub.get("language") or {}).get("id") or "")
            if lid and sub.get("vttSrc"):
                sub_by_lang.setdefault(lid, []).append(
                    {
                        "edition": str(sub.get("edition") or ""),
                        "vtt_url": str(sub.get("vttSrc") or ""),
                        "srt_url": str(sub.get("srtSrc") or ""),
                    }
                )

        langs: list[dict[str, Any]] = []
        for row in video.get("variantLanguagesWithSlug") or []:
            lang = row.get("language") or {}
            lid = str(lang.get("id") or "")
            names = lang.get("name") or []
            name = str(names[0].get("value") or "") if names else ""
            subs = sub_by_lang.get(lid, [])
            langs.append(
                {
                    "language_id": lid,
                    "iso3": str(lang.get("iso3") or "").lower(),
                    "bcp47": str(lang.get("bcp47") or ""),
                    "name": name,
                    "slug": str(row.get("slug") or ""),
                    "has_subtitles": bool(subs),
                    "subtitle_editions": sorted({s["edition"] for s in subs if s["edition"]}),
                }
            )
        langs.sort(key=lambda r: (r["iso3"] or "zzz", r["name"]))
        return langs

    def list_video_clips(self, video_id: str) -> list[dict[str, Any]]:
        """List child scene/chapter clips of a feature film or collection with Bible citations."""
        q = """
        query VideoClips($id: ID!) {
          video(id: $id) {
            id
            children {
              id
              slug
              variantLanguagesCount
              title(languageId: "529") { value }
              bibleCitations {
                bibleBook { id osisId }
                chapterStart
                verseStart
                chapterEnd
                verseEnd
              }
            }
          }
        }
        """
        video = self.query(q, {"id": video_id}).get("video")
        if not video:
            raise ValueError(f"Jesus Film video not found: {video_id!r}")
        clips = []
        for idx, c in enumerate(video.get("children") or [], 1):
            title = (c.get("title") or [{}])[0].get("value", "") if c.get("title") else ""
            clips.append(
                {
                    "order": idx,
                    "id": c["id"],
                    "slug": c.get("slug") or "",
                    "title": title,
                    "variant_languages_count": int(c.get("variantLanguagesCount") or 0),
                    "bible_citations": format_bible_citations(c.get("bibleCitations")),
                }
            )
        return clips

    def get_variant_detail(self, video_id: str, language_id: str) -> dict[str, Any]:
        """Fetch download URLs, HLS stream, edition, Bible citations, and matching subtitles."""
        q = """
        query VariantDetail($id: ID!, $langId: ID!) {
          video(id: $id) {
            id
            slug
            title(languageId: "529") { value }
            bibleCitations {
              bibleBook { id osisId }
              chapterStart
              verseStart
              chapterEnd
              verseEnd
            }
            variant(languageId: $langId) {
              id
              slug
              duration
              hls
              videoEdition { name }
              language { id iso3 bcp47 name(primary: true) { value } }
              downloads { quality size url }
              subtitle(languageId: $langId) {
                vttSrc
                srtSrc
                edition
              }
            }
            englishSubtitle: subtitles {
              edition
              vttSrc
              srtSrc
              language { id iso3 }
            }
          }
        }
        """
        video = self.query(q, {"id": video_id, "langId": str(language_id)}).get("video")
        if not video:
            raise ValueError(f"Jesus Film video not found: {video_id!r}")
        var = video.get("variant")
        if not var:
            raise ValueError(f"No variant for video={video_id!r} language_id={language_id!r}")

        edition = str((var.get("videoEdition") or {}).get("name") or "")
        lang = var.get("language") or {}
        lang_name = (lang.get("name") or [{}])[0].get("value", "") if lang.get("name") else ""

        # Pick same-language VTT matching edition (or first available)
        target_vtt = ""
        target_srt = ""
        for sub in var.get("subtitle") or []:
            if sub.get("vttSrc") and (not target_vtt or sub.get("edition") == edition):
                target_vtt = str(sub["vttSrc"])
                target_srt = str(sub.get("srtSrc") or "")

        # Also pick English reference VTT matching the EXACT same edition for aligned parallel slicing!
        english_vtt = ""
        for sub in video.get("englishSubtitle") or []:
            if (
                str((sub.get("language") or {}).get("id") or "") == "529"
                and sub.get("vttSrc")
                and (not english_vtt or sub.get("edition") == edition)
            ):
                english_vtt = str(sub["vttSrc"])

        return {
            "video_id": video["id"],
            "slug": video.get("slug") or "",
            "title": (video.get("title") or [{}])[0].get("value", "") if video.get("title") else "",
            "bible_citations": format_bible_citations(video.get("bibleCitations")),
            "variant_id": var["id"],
            "language_id": str(lang.get("id") or language_id),
            "iso3": str(lang.get("iso3") or "").lower(),
            "bcp47": str(lang.get("bcp47") or ""),
            "language_name": lang_name,
            "edition": edition,
            "duration_s": int(var.get("duration") or 0),
            "hls": str(var.get("hls") or ""),
            "downloads": var.get("downloads") or [],
            "target_vtt_url": target_vtt,
            "target_srt_url": target_srt,
            "english_vtt_url": english_vtt,
        }


def _download_url(url: str, dest: Path, *, overwrite: bool = False, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "audio-bible-benchmark-factory/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def extract_audio_wav(media_path: Path, wav_path: Path, *, sample_rate: int = 16000) -> Path:
    """Extract clean mono WAV audio from a downloaded MP4/media file via ``ffmpeg``."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return wav_path


def slice_wav_by_cues(
    wav_path: Path,
    cues: list[VttCue],
    out_dir: Path,
    *,
    prefix: str,
    pad_s: float = 0.08,
    min_dur_s: float = 0.4,
) -> list[dict[str, Any]]:
    """Slice a mono WAV into per-cue utterances using ``ffmpeg``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for cue in cues:
        if cue.duration_s < min_dur_s:
            continue
        start = max(0.0, cue.start_s - pad_s)
        dur = cue.duration_s + 2 * pad_s
        clip_path = out_dir / f"{prefix}_cue{cue.index:04d}.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(wav_path),
            "-c",
            "copy",
            str(clip_path),
        ]
        subprocess.run(cmd, check=True)
        results.append(
            {
                **cue.to_dict(),
                "audio_path": str(clip_path.resolve()),
            }
        )
    return results


def download_jesusfilm_variant(
    client: JesusFilmClient,
    *,
    video_id: str,
    language_id: str,
    dest_root: str | Path,
    prefer_quality: str = "distroLow",
    sample_rate: int = 16000,
    keep_video: bool = False,
    slice_vtt: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download audio + VTT scripts for one Jesus Film video/language variant."""
    detail = client.get_variant_detail(video_id, language_id)
    dl = select_best_download_url(detail["downloads"], prefer_quality=prefer_quality)
    if not dl:
        raise RuntimeError(f"No direct MP4 download found for {video_id} language_id={language_id}")

    iso_tag = detail["iso3"] or f"lang{detail['language_id']}"
    var_dir = Path(dest_root) / video_id / f"{iso_tag}_{detail['language_id']}"
    var_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download VTT scripts (target language if available + English anchor matching edition)
    target_cues: list[VttCue] = []
    english_cues: list[VttCue] = []
    target_vtt_path: Path | None = None
    english_vtt_path: Path | None = None

    if detail["target_vtt_url"]:
        target_vtt_path = _download_url(detail["target_vtt_url"], var_dir / "target.vtt", overwrite=overwrite)
        target_cues = parse_vtt_cues(target_vtt_path.read_text(encoding="utf-8", errors="replace"))
    if detail["english_vtt_url"]:
        english_vtt_path = _download_url(detail["english_vtt_url"], var_dir / "english_ref.vtt", overwrite=overwrite)
        english_cues = parse_vtt_cues(english_vtt_path.read_text(encoding="utf-8", errors="replace"))

    # 2. Download smallest MP4 -> extract 16 kHz mono WAV -> optionally remove MP4
    mp4_path = _download_url(str(dl["url"]), var_dir / f"{detail['variant_id']}_{dl['quality']}.mp4", overwrite=overwrite)
    wav_path = var_dir / f"{detail['variant_id']}.wav"
    if overwrite or not wav_path.exists():
        extract_audio_wav(mp4_path, wav_path, sample_rate=sample_rate)
    if not keep_video and mp4_path.exists():
        mp4_path.unlink()

    # 3. Optional cue-level utterance slicing (uses target VTT if present, else English edition VTT)
    sliced: list[dict[str, Any]] = []
    active_cues = target_cues or english_cues
    cue_source = "target_vtt" if target_cues else ("english_ref_vtt" if english_cues else "none")
    if slice_vtt and active_cues:
        sliced = slice_wav_by_cues(
            wav_path,
            active_cues,
            var_dir / "cues",
            prefix=detail["variant_id"],
        )
        manifest_path = var_dir / "cues_manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as fh:
            for item in sliced:
                fh.write(
                    json.dumps(
                        {
                            "video_id": video_id,
                            "variant_id": detail["variant_id"],
                            "iso3": detail["iso3"],
                            "language_id": detail["language_id"],
                            "edition": detail["edition"],
                            "bible_citations": detail["bible_citations"],
                            "cue_source": cue_source,
                            **item,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    summary = {
        "source": "jesusfilm.org",
        "video_id": video_id,
        "title": detail["title"],
        "bible_citations": detail["bible_citations"],
        "variant_id": detail["variant_id"],
        "language_id": detail["language_id"],
        "iso3": detail["iso3"],
        "language_name": detail["language_name"],
        "edition": detail["edition"],
        "duration_s": detail["duration_s"],
        "download_quality": dl["quality"],
        "audio_wav": str(wav_path.resolve()),
        "target_vtt": str(target_vtt_path.resolve()) if target_vtt_path else None,
        "english_ref_vtt": str(english_vtt_path.resolve()) if english_vtt_path else None,
        "target_cue_count": len(target_cues),
        "english_cue_count": len(english_cues),
        "sliced_utterances": len(sliced),
        "cue_source": cue_source,
    }
    (var_dir / "metadata.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
