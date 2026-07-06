from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from unicodedata import normalize

import mlx.core as mx
import numpy as np

from .graph import MlxGraph

AVAILABLE_LANGS = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi",
    "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
    "ru", "sk", "sl", "sv", "tr", "uk", "vi",
]


class UnicodeProcessor:
    def __init__(self, unicode_indexer_path: str | Path):
        with open(unicode_indexer_path, "r") as f:
            raw = json.load(f)
        self.indexer = raw if isinstance(raw, list) else {int(k): int(v) for k, v in raw.items()}

    def _preprocess_text(self, text: str, lang: str) -> str:
        text = normalize("NFKD", text)
        emoji_pattern = re.compile(
            "[\U0001f600-\U0001f64f\U0001f300-\U0001f5ff\U0001f680-\U0001f6ff"
            "\U0001f700-\U0001f77f\U0001f780-\U0001f7ff\U0001f800-\U0001f8ff"
            "\U0001f900-\U0001f9ff\U0001fa00-\U0001fa6f\U0001fa70-\U0001faff"
            "\u2600-\u26ff\u2700-\u27bf\U0001f1e6-\U0001f1ff]+",
            flags=re.UNICODE,
        )
        text = emoji_pattern.sub("", text)
        replacements = {
            "–": "-", "‑": "-", "—": "-", "_": " ", "\u201c": '"',
            "\u201d": '"', "\u2018": "'", "\u2019": "'", "´": "'", "`": "'",
            "[": " ", "]": " ", "|": " ", "/": " ", "#": " ", "→": " ", "←": " ",
        }
        for k, v in replacements.items():
            text = text.replace(k, v)
        text = re.sub(r"[♥☆♡©\\]", "", text)
        for k, v in {"@": " at ", "e.g.,": "for example, ", "i.e.,": "that is, "}.items():
            text = text.replace(k, v)
        text = re.sub(r" ,", ",", text)
        text = re.sub(r" \.", ".", text)
        text = re.sub(r" !", "!", text)
        text = re.sub(r" \?", "?", text)
        text = re.sub(r" ;", ";", text)
        text = re.sub(r" :", ":", text)
        text = re.sub(r" '", "'", text)
        while '""' in text:
            text = text.replace('""', '"')
        while "''" in text:
            text = text.replace("''", "'")
        while "``" in text:
            text = text.replace("``", "`")
        text = re.sub(r"\s+", " ", text).strip()
        if not re.search(r"[.!?;:,'\"')\]}…。」』】〉》›»]$", text):
            text += "."
        if lang not in AVAILABLE_LANGS:
            raise ValueError(f"Invalid language: {lang}")
        return f"<{lang}>{text}</{lang}>"

    def __call__(self, text_list: list[str], lang_list: list[str]) -> tuple[mx.array, mx.array]:
        text_list = [self._preprocess_text(t, lang) for t, lang in zip(text_list, lang_list)]
        lengths = np.array([len(text) for text in text_list], dtype=np.int64)
        text_ids = np.zeros((len(text_list), lengths.max()), dtype=np.int64)
        for i, text in enumerate(text_list):
            text_ids[i, : len(text)] = [self.indexer[ord(char)] for char in text]
        return mx.array(text_ids), length_to_mask(mx.array(lengths))


@dataclass
class Style:
    ttl: mx.array
    dp: mx.array


class TextToSpeech:
    def __init__(
        self,
        cfgs: dict,
        text_processor: UnicodeProcessor,
        duration_predictor: MlxGraph,
        text_encoder: MlxGraph,
        vector_estimator: MlxGraph,
        vocoder: MlxGraph,
    ):
        self.cfgs = cfgs
        self.text_processor = text_processor
        self.duration_predictor = duration_predictor
        self.text_encoder = text_encoder
        self.vector_estimator = vector_estimator
        self.vocoder = vocoder
        self.sample_rate = cfgs["ae"]["sample_rate"]
        self.base_chunk_size = cfgs["ae"]["base_chunk_size"]
        self.chunk_compress_factor = cfgs["ttl"]["chunk_compress_factor"]
        self.ldim = cfgs["ttl"]["latent_dim"]

    def sample_noisy_latent(self, duration: mx.array) -> tuple[mx.array, mx.array]:
        duration_np = np.array(duration)
        bsz = len(duration_np)
        wav_len_max = duration_np.max() * self.sample_rate
        wav_lengths = (duration_np * self.sample_rate).astype(np.int64)
        chunk_size = self.base_chunk_size * self.chunk_compress_factor
        latent_len = int(np.ceil(wav_len_max / chunk_size))
        latent_dim = self.ldim * self.chunk_compress_factor
        noisy_latent = mx.random.normal((bsz, latent_dim, latent_len), dtype=mx.float32)
        latent_mask = get_latent_mask(
            mx.array(wav_lengths), self.base_chunk_size, self.chunk_compress_factor
        )
        return noisy_latent * latent_mask, latent_mask

    def _infer(
        self,
        text_list: list[str],
        lang_list: list[str],
        style: Style,
        total_step: int,
        speed: float = 1.05,
    ) -> tuple[mx.array, mx.array]:
        if len(text_list) != style.ttl.shape[0]:
            raise ValueError("Number of texts must match number of style vectors")
        bsz = len(text_list)
        text_ids, text_mask = self.text_processor(text_list, lang_list)
        duration = self.duration_predictor(
            text_ids=text_ids, style_dp=style.dp, text_mask=text_mask
        )[0]
        duration = duration / speed
        text_emb = self.text_encoder(
            text_ids=text_ids, style_ttl=style.ttl, text_mask=text_mask
        )[0]
        xt, latent_mask = self.sample_noisy_latent(duration)
        total_step_mx = mx.array([total_step] * bsz, dtype=mx.float32)
        for step in range(total_step):
            current_step = mx.array([step] * bsz, dtype=mx.float32)
            xt = self.vector_estimator(
                noisy_latent=xt,
                text_emb=text_emb,
                style_ttl=style.ttl,
                text_mask=text_mask,
                latent_mask=latent_mask,
                current_step=current_step,
                total_step=total_step_mx,
            )[0]
            mx.eval(xt)
        wav = self.vocoder(latent=xt)[0]
        mx.eval(wav, duration)
        return wav, duration

    def __call__(
        self,
        text: str,
        lang: str,
        style: Style,
        total_step: int,
        speed: float = 1.05,
        silence_duration: float = 0.3,
    ) -> tuple[mx.array, mx.array]:
        if style.ttl.shape[0] != 1:
            raise ValueError("Single speaker text to speech only supports single style")
        max_len = 120 if lang in ("ko", "ja") else 300
        wav_cat = None
        dur_cat = None
        for chunk in chunk_text(text, max_len=max_len):
            wav, duration = self._infer([chunk], [lang], style, total_step, speed)
            if wav_cat is None:
                wav_cat = wav
                dur_cat = duration
            else:
                silence = mx.zeros((1, int(silence_duration * self.sample_rate)), dtype=mx.float32)
                wav_cat = mx.concatenate([wav_cat, silence, wav], axis=1)
                dur_cat = dur_cat + duration + silence_duration
        return wav_cat, dur_cat

    def batch(
        self,
        text_list: list[str],
        lang_list: list[str],
        style: Style,
        total_step: int,
        speed: float = 1.05,
    ) -> tuple[mx.array, mx.array]:
        return self._infer(text_list, lang_list, style, total_step, speed)


def length_to_mask(lengths: mx.array, max_len: Optional[int] = None) -> mx.array:
    max_len = max_len or int(np.array(mx.max(lengths)).item())
    ids = mx.arange(0, max_len)
    mask = (ids < mx.expand_dims(lengths, axis=1)).astype(mx.float32)
    return mx.reshape(mask, (-1, 1, max_len))


def get_latent_mask(wav_lengths: mx.array, base_chunk_size: int, chunk_compress_factor: int) -> mx.array:
    latent_size = base_chunk_size * chunk_compress_factor
    latent_lengths = (wav_lengths + latent_size - 1) // latent_size
    return length_to_mask(latent_lengths)


def load_cfgs(model_dir: str | Path) -> dict:
    with open(Path(model_dir) / "tts.json", "r") as f:
        return json.load(f)


def load_text_processor(model_dir: str | Path) -> UnicodeProcessor:
    return UnicodeProcessor(Path(model_dir) / "unicode_indexer.json")


def load_text_to_speech(model_dir: str | Path) -> TextToSpeech:
    model_dir = Path(model_dir)
    cfgs = load_cfgs(model_dir)
    text_processor = load_text_processor(model_dir)
    return TextToSpeech(
        cfgs=cfgs,
        text_processor=text_processor,
        duration_predictor=MlxGraph.load(model_dir / "duration_predictor"),
        text_encoder=MlxGraph.load(model_dir / "text_encoder"),
        vector_estimator=MlxGraph.load(model_dir / "vector_estimator"),
        vocoder=MlxGraph.load(model_dir / "vocoder"),
    )


def load_voice_style(voice_style_paths: list[str | Path], verbose: bool = False) -> Style:
    bsz = len(voice_style_paths)
    with open(voice_style_paths[0], "r") as f:
        first_style = json.load(f)
    ttl_dims = first_style["style_ttl"]["dims"]
    dp_dims = first_style["style_dp"]["dims"]
    ttl_style = np.zeros([bsz, ttl_dims[1], ttl_dims[2]], dtype=np.float32)
    dp_style = np.zeros([bsz, dp_dims[1], dp_dims[2]], dtype=np.float32)
    for i, voice_style_path in enumerate(voice_style_paths):
        with open(voice_style_path, "r") as f:
            voice_style = json.load(f)
        ttl_style[i] = np.array(voice_style["style_ttl"]["data"], dtype=np.float32).reshape(ttl_dims[1], ttl_dims[2])
        dp_style[i] = np.array(voice_style["style_dp"]["data"], dtype=np.float32).reshape(dp_dims[1], dp_dims[2])
    if verbose:
        print(f"Loaded {bsz} voice styles")
    return Style(mx.array(ttl_style), mx.array(dp_style))


@contextmanager
def timer(name: str):
    start = time.time()
    print(f"{name}...")
    yield
    print(f"  -> {name} completed in {time.time() - start:.2f} sec")


def sanitize_filename(text: str, max_len: int) -> str:
    return re.sub(r"[^\w]", "_", text[:max_len], flags=re.UNICODE)


def chunk_text(text: str, max_len: int = 300) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    chunks: list[str] = []
    for paragraph in paragraphs:
        pattern = r"(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?<!Prof\.)(?<!Sr\.)(?<!Jr\.)(?<!Ph\.D\.)(?<!etc\.)(?<!e\.g\.)(?<!i\.e\.)(?<!vs\.)(?<!Inc\.)(?<!Ltd\.)(?<!Co\.)(?<!Corp\.)(?<!St\.)(?<!Ave\.)(?<!Blvd\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+"
        current = ""
        for sentence in re.split(pattern, paragraph):
            if len(current) + len(sentence) + 1 <= max_len:
                current += (" " if current else "") + sentence
            else:
                if current:
                    chunks.append(current.strip())
                current = sentence
        if current:
            chunks.append(current.strip())
    return chunks or [text]
