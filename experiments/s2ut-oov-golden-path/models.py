"""PyTorch models for Multilingual Discrete-Unit S2UT (Mimi RVQ0 + Speaker-Conditioned RVQ1..7 Refiner)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

MIMI_VOCAB = 2048
PAD_UNIT = 2048
BOS_UNIT = 2049
EOS_UNIT = 2050
UNIT_VOCAB_SIZE = 2051  # 0..2047 Mimi codes + PAD, BOS, EOS

SRC_PAD = 0
SRC_UNK = 1
SRC_SEP = 2  # separates English word tokens from English speech RVQ0 tokens
SRC_OFFSET_SPEECH = 3  # 3 .. 3+2047 reserved for English Mimi RVQ0 tokens
SRC_OFFSET_WORDS = SRC_OFFSET_SPEECH + MIMI_VOCAB  # 2051+ for English source words

_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|[0-9]+")


def tokenize_english_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


class EnglishWordVocab:
    """Clean word-level vocabulary over English source Bible text for exact word-indexed cross-attention."""

    def __init__(self, word_to_id: dict[str, int]) -> None:
        self.word_to_id = dict(word_to_id)
        self.id_to_word = {v: k for k, v in self.word_to_id.items()}

    @classmethod
    def build(cls, texts: list[str], min_freq: int = 1) -> EnglishWordVocab:
        counts = Counter()
        for t in texts:
            counts.update(tokenize_english_words(t))
        w2i: dict[str, int] = {}
        next_id = SRC_OFFSET_WORDS
        for word, c in counts.most_common():
            if c >= min_freq:
                w2i[word] = next_id
                next_id += 1
        return cls(w2i)

    @property
    def vocab_size(self) -> int:
        return SRC_OFFSET_WORDS + len(self.word_to_id) + 1

    def encode_verse(self, text: str, eng_rvq0: list[int] | None = None, max_speech: int = 120) -> tuple[list[int], list[str]]:
        words = tokenize_english_words(text)
        word_ids = [self.word_to_id.get(w, SRC_UNK) for w in words]
        ids = list(word_ids)
        if eng_rvq0:
            # Downsample 12.5 Hz English speech by 2x (6.25 Hz) so encoder stays compact
            ds = eng_rvq0[::2][:max_speech]
            ids.append(SRC_SEP)
            ids.extend(SRC_OFFSET_SPEECH + int(u) for u in ds)
        return ids, words

    def to_dict(self) -> dict[str, int]:
        return dict(self.word_to_id)

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> EnglishWordVocab:
        return cls(d)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(out)
        x = x + self.ff(self.norm2(x))
        return x


class DecoderLayerWithCrossAttn(nn.Module):
    """Pre-norm Transformer decoder layer with language bias + optional cross-attention export."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.lang_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        lang_vec: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        mem_key_padding_mask: torch.Tensor | None = None,
        return_cross_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = x + self.lang_proj(lang_vec).unsqueeze(1)
        h = self.norm1(x)
        sa, _ = self.self_attn(
            h,
            h,
            h,
            attn_mask=causal_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop(sa)

        h2 = self.norm2(x)
        ca, ca_weights = self.cross_attn(
            h2,
            mem,
            mem,
            key_padding_mask=mem_key_padding_mask,
            need_weights=return_cross_attn,
            average_attn_weights=True,
        )
        x = x + self.drop(ca)
        x = x + self.ff(self.norm3(x))
        return x, ca_weights


class SemanticS2UTModel(nn.Module):
    """Multilingual Source(Word+Speech) -> Target Mimi RVQ[0] Discrete-Unit Translator."""

    def __init__(
        self,
        src_vocab_size: int,
        num_langs: int,
        *,
        d_model: int = 512,
        n_heads: int = 8,
        enc_layers: int = 6,
        dec_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "src_vocab_size": src_vocab_size,
            "num_langs": num_langs,
            "d_model": d_model,
            "n_heads": n_heads,
            "enc_layers": enc_layers,
            "dec_layers": dec_layers,
            "d_ff": d_ff,
            "dropout": dropout,
        }
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=SRC_PAD)
        self.tgt_emb = nn.Embedding(UNIT_VOCAB_SIZE, d_model, padding_idx=PAD_UNIT)
        self.lang_emb = nn.Embedding(num_langs, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=1024)
        self.drop = nn.Dropout(dropout)

        self.encoder = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(d_model)
        self.decoder = nn.ModuleList(
            [DecoderLayerWithCrossAttn(d_model, n_heads, d_ff, dropout) for _ in range(dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, UNIT_VOCAB_SIZE, bias=False)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids == SRC_PAD
        x = self.drop(self.pos(self.src_emb(src_ids) * math.sqrt(self.config["d_model"])))
        for layer in self.encoder:
            x = layer(x, key_padding_mask=src_pad_mask)
        return self.enc_norm(x), src_pad_mask

    def decode(
        self,
        tgt_in_ids: torch.Tensor,
        mem: torch.Tensor,
        mem_pad_mask: torch.Tensor,
        lang_ids: torch.Tensor,
        *,
        return_cross_attn: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        T = tgt_in_ids.size(1)
        causal_mask = torch.triu(
            torch.ones(T, T, device=tgt_in_ids.device, dtype=torch.bool), diagonal=1
        )
        tgt_pad_mask = tgt_in_ids == PAD_UNIT
        lang_vec = self.lang_emb(lang_ids)  # [B, D]
        x = self.drop(self.pos(self.tgt_emb(tgt_in_ids) * math.sqrt(self.config["d_model"])))
        attns: list[torch.Tensor] = []
        for layer in self.decoder:
            x, ca = layer(
                x,
                mem,
                lang_vec,
                causal_mask=causal_mask,
                tgt_key_padding_mask=tgt_pad_mask,
                mem_key_padding_mask=mem_pad_mask,
                return_cross_attn=return_cross_attn,
            )
            if return_cross_attn and ca is not None:
                attns.append(ca)
        logits = self.lm_head(self.dec_norm(x))
        return logits, attns

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        *,
        return_cross_attn: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        mem, mem_pad = self.encode(src_ids)
        return self.decode(tgt_in_ids, mem, mem_pad, lang_ids, return_cross_attn=return_cross_attn)

    def add_new_language(self, init_from_lang_id: int) -> int:
        """Expand lang_emb by 1 slot, warm-starting from an existing training language embedding."""
        old = self.lang_emb
        new_num = old.num_embeddings + 1
        new_emb = nn.Embedding(new_num, old.embedding_dim, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new_emb.weight[: old.num_embeddings].copy_(old.weight)
            new_emb.weight[old.num_embeddings].copy_(old.weight[init_from_lang_id])
        self.lang_emb = new_emb
        self.config["num_langs"] = new_num
        return new_num - 1

    @torch.no_grad()
    def generate(
        self,
        src_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        *,
        max_len: int = 240,
        min_len: int = 8,
        repetition_penalty: float = 1.12,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Autoregressive decoding returning units, per-step entropy, and top-layer cross-attention."""
        self.eval()
        mem, mem_pad = self.encode(src_ids)
        B = src_ids.size(0)
        ys = torch.full((B, 1), BOS_UNIT, dtype=torch.long, device=src_ids.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src_ids.device)
        entropies: list[torch.Tensor] = []

        for step in range(max_len):
            logits, _ = self.decode(ys, mem, mem_pad, lang_ids, return_cross_attn=False)
            next_logits = logits[:, -1, :].float()  # [B, V]
            next_logits[:, PAD_UNIT] = -1e9
            next_logits[:, BOS_UNIT] = -1e9
            if step < min_len:
                next_logits[:, EOS_UNIT] = -1e9

            # Light repetition penalty over recent 12-frame window (prevents infinite stutter loops)
            if repetition_penalty > 1.0 and ys.size(1) > 1:
                recent = ys[:, max(1, ys.size(1) - 12) :]
                for b in range(B):
                    uniq = torch.unique(recent[b])
                    for tok in uniq:
                        t_i = int(tok.item())
                        if t_i < MIMI_VOCAB:
                            if next_logits[b, t_i] > 0:
                                next_logits[b, t_i] /= repetition_penalty
                            else:
                                next_logits[b, t_i] *= repetition_penalty

            probs = F.softmax(next_logits, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
            entropies.append(ent)

            if temperature > 0.0:
                next_tok = torch.multinomial(F.softmax(next_logits / temperature, dim=-1), num_samples=1)
            else:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)

            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, EOS_UNIT), next_tok)
            ys = torch.cat([ys, next_tok], dim=1)
            finished = finished | (next_tok.squeeze(1) == EOS_UNIT)
            if bool(finished.all()):
                break

        # Final single pass to capture clean cross-attention over the generated sequence
        tgt_in = ys[:, :-1]
        _, attns = self.decode(tgt_in, mem, mem_pad, lang_ids, return_cross_attn=True)
        # Average last 2 decoder layers' cross-attention: [B, T, S]
        mean_ca = torch.stack(attns[-2:], dim=0).mean(dim=0)
        return {
            "units": ys[:, 1:],  # [B, T] (excludes BOS, includes EOS)
            "entropies": torch.stack(entropies, dim=1),  # [B, T]
            "cross_attn": mean_ca,  # [B, T, S]
        }


class AcousticRefiner(nn.Module):
    """Non-autoregressive SoundStorm-style refiner: RVQ[0] + speaker prompt embedding -> RVQ[1..7]."""

    def __init__(
        self,
        *,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 6,
        d_ff: int = 1536,
        n_acoustic_q: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "n_acoustic_q": n_acoustic_q,
            "dropout": dropout,
        }
        self.q0_emb = nn.Embedding(UNIT_VOCAB_SIZE, d_model, padding_idx=PAD_UNIT)
        # Speaker timbre extractor from reference clips' acoustic tokens (q=1..7)
        self.ref_q_embs = nn.ModuleList([nn.Embedding(MIMI_VOCAB, d_model) for _ in range(n_acoustic_q)])
        self.spk_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=1024)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, MIMI_VOCAB) for _ in range(n_acoustic_q)])

    def compute_speaker_embedding(self, ref_q1_7: torch.Tensor, ref_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute pooled speaker embedding [B, D] from reference acoustic codes [B, 7, T_ref]."""
        acc = sum(self.ref_q_embs[i](ref_q1_7[:, i, :].clamp(0, MIMI_VOCAB - 1)) for i in range(len(self.ref_q_embs)))
        acc = acc / len(self.ref_q_embs)
        if ref_mask is not None:
            w = (~ref_mask).float().unsqueeze(-1)
            pooled = (acc * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        else:
            pooled = acc.mean(dim=1)
        return self.spk_proj(pooled)

    def forward(self, q0: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        """Return logits [B, 7, T, 2048] for acoustic codebooks 1..7."""
        pad_mask = q0 == PAD_UNIT
        x = self.pos(self.q0_emb(q0) * math.sqrt(self.config["d_model"])) + spk_emb.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, key_padding_mask=pad_mask)
        x = self.norm(x)
        return torch.stack([head(x) for head in self.heads], dim=1)
