"""GPU CTC forced alignment using torchaudio.pipelines.MMS_FA for NT chapters
without Bible Brain verse timestamps (e.g., dhn, ukr, zaj, mgh) or shifted books.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torchaudio
from ot_text import text_to_mms_fa_tokens

logger = logging.getLogger(__name__)


class ChapterForcedAligner:
    """Aligns full Bible chapter audio to verse texts via torchaudio MMS_FA."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bundle = torchaudio.pipelines.MMS_FA
        self.model = self.bundle.get_model().to(self.device).eval()
        self.dictionary = self.bundle.get_dict()
        self.sample_rate = int(self.bundle.sample_rate)  # 16000

    @torch.inference_mode()
    def align_chapter(
        self,
        audio_path: str | Path,
        verse_texts: dict[int, str],
        script: str,
    ) -> tuple[dict[int, tuple[float, float]], float]:
        """Align a full chapter MP3/WAV against sorted {verse_num: text}.

        Returns:
            (spans_by_verse, pearson_r_dur_vs_chars)
        """
        wav, sr = torchaudio.load(str(audio_path))
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        total_dur_s = float(wav.size(1)) / float(self.sample_rate)
        ordered_vs = [vs for vs in sorted(verse_texts.keys()) if verse_texts[vs].strip()]
        if not ordered_vs:
            return {}, 0.0

        # Build flat token list & record exact word/char span per verse
        flat_words: list[str] = []
        verse_word_ranges: list[tuple[int, int, int]] = []
        for vs in ordered_vs:
            toks = text_to_mms_fa_tokens(verse_texts[vs], script)
            if not toks:
                continue
            start_w = len(flat_words)
            flat_words.extend(toks)
            end_w = len(flat_words)
            verse_word_ranges.append((vs, start_w, end_w))

        if not flat_words:
            return {}, 0.0

        # Encode entire chapter (chunked safely if > 12 min to avoid quadratic OOM)
        wav_dev = wav.to(self.device)
        amp_ctx = torch.amp.autocast(self.device.type, dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
        with amp_ctx:
            if wav_dev.size(1) <= 12 * 60 * self.sample_rate:
                emission, _ = self.model(wav_dev)
            else:
                chunks = torch.split(wav_dev, 6 * 60 * self.sample_rate, dim=1)
                ems = [self.model(c)[0] for c in chunks]
                emission = torch.cat(ems, dim=1)
        emission = emission.float()  # [1, T, V]
        log_probs = torch.log_softmax(emission, dim=-1)

        # Map words -> character IDs in MMS_FA dictionary
        word_char_counts: list[int] = []
        target_ids: list[int] = []
        star_id = int(self.dictionary.get("*", 0))
        for w in flat_words:
            cids = [int(self.dictionary.get(ch, star_id)) for ch in w]
            word_char_counts.append(len(cids))
            target_ids.extend(cids)

        targets = torch.tensor([target_ids], dtype=torch.int32, device=self.device)
        T_frames = log_probs.size(1)
        if targets.size(1) >= T_frames:
            logger.warning("Target length %d >= emission frames %d in %s", targets.size(1), T_frames, audio_path)
            return {}, 0.0

        aligned_tokens, _scores = torchaudio.functional.forced_align(log_probs, targets, blank=0)
        token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], _scores[0])

        # Group merged character spans back into words
        word_spans: list[tuple[int, int]] = []
        cur = 0
        for wc in word_char_counts:
            seg = token_spans[cur : cur + wc]
            cur += wc
            if seg:
                word_spans.append((int(seg[0].start), int(seg[-1].end)))
            else:
                word_spans.append((0, 0))

        frame_to_sec = total_dur_s / float(max(1, T_frames))
        raw_spans: list[tuple[int, float, float, str]] = []
        for idx, (vs, w0, w1) in enumerate(verse_word_ranges):
            f_start = word_spans[w0][0]
            f_end = word_spans[w1 - 1][1]
            # Extend slightly into natural inter-verse pause (up to midpoint to next verse)
            t0 = max(0.0, f_start * frame_to_sec - 0.12)
            if idx + 1 < len(verse_word_ranges):
                next_f_start = word_spans[verse_word_ranges[idx + 1][1]][0]
                mid_pause = ((f_end + next_f_start) * 0.5) * frame_to_sec
                t1 = min(total_dur_s, max(f_end * frame_to_sec + 0.12, min(mid_pause, f_end * frame_to_sec + 0.45)))
            else:
                t1 = min(total_dur_s, f_end * frame_to_sec + 0.35)

            if t1 > t0:
                raw_spans.append((vs, round(t0, 3), round(t1, 3), verse_texts[vs]))

        if len(raw_spans) < 3:
            return {}, 0.0

        durs = np.array([s[2] - s[1] for s in raw_spans], dtype=np.float64)
        clens = np.array([max(1, len(s[3].strip())) for s in raw_spans], dtype=np.float64)
        corr = float(np.corrcoef(durs, clens)[0, 1]) if np.std(durs) > 1e-6 and np.std(clens) > 1e-6 else 0.0

        spans = {
            vs: (t0, t1)
            for vs, t0, t1, _ in raw_spans
            if 1.0 <= (t1 - t0) <= 24.0
        }
        return spans, round(corr, 4)
