#!/usr/bin/env python3
"""Build a Piper-training-ready dataset from generated speech clips.

For each voice spec in ``piper_dataset/specs/<voice>.json`` this script:

1. decodes the raw clip (mp3) and converts it to the format Piper training
   expects -- mono, 16-bit PCM, 22050 Hz;
2. trims leading/trailing silence and reports the trim offsets so timestamps
   stay accurate against the *raw* source;
3. segments the audio with an energy-based VAD;
4. writes per-word and per-phrase timestamps;
5. writes LJSpeech-style ``metadata.csv`` plus a path-qualified variant.

Timestamps here are *estimated*, not transcribed.  Whisper ASR is the usual
tool for this, but its model weights live on hosts that are unreachable from
this environment (see README).  Because every clip is synthesized from text we
already know exactly, alignment is done by mapping the known word sequence onto
the VAD speech segments, weighted by syllable count.  Word boundaries are
therefore approximate to roughly +/- one syllable; phrase boundaries are real
(they come from measured silence).  Run Whisper on the resulting wavs if you
need ASR-grade per-word timings.

Usage:
    python piper_dataset/tools/build_dataset.py --voice voice-03
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 22050
FRAME_MS = 20.0
HOP_MS = 10.0
SILENCE_PAD_MS = 30.0
MERGE_GAP_MS = 160.0
MIN_SEGMENT_MS = 90.0
TRIM_REL_DB = 38.0  # relative to peak, for edge trimming

VOWELS = "aeiouyàáâäåæèéêëìíîïòóôöøùúûü"


def vowel_groups(word: str) -> int:
    """Cheap syllable estimate: count runs of vowel letters."""
    w = unicodedata.normalize("NFKD", word.lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    w = w.replace("'", "").replace("\u2019", "")
    groups = 0
    prev = False
    for ch in w:
        is_v = ch in VOWELS
        if is_v and not prev:
            groups += 1
        prev = is_v
    return max(1, groups)


def trim_silence(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
    """Trim near-silent edges, keep a small pad. Returns (audio, start, end)."""
    if audio.size == 0:
        return audio, 0, 0
    frame = max(1, int(sr * FRAME_MS / 1000.0))
    hop = max(1, int(sr * HOP_MS / 1000.0))
    peak = float(np.max(np.abs(audio))) or 1.0
    thresh = peak * 10 ** (-TRIM_REL_DB / 20.0)

    voiced_frames = []
    for start in range(0, max(1, audio.size - frame + 1), hop):
        chunk = audio[start : start + frame]
        if chunk.size and float(np.sqrt(np.mean(chunk**2))) > thresh:
            voiced_frames.append(start)

    if not voiced_frames:
        return audio, 0, audio.size

    pad = int(sr * SILENCE_PAD_MS / 1000.0)
    first = max(0, voiced_frames[0] - pad)
    last = min(audio.size, voiced_frames[-1] + frame + pad)
    return audio[first:last], first, last


def vad_segments(
    audio: np.ndarray,
    sr: int,
    merge_gap_ms: float = MERGE_GAP_MS,
    min_segment_ms: float = MIN_SEGMENT_MS,
) -> list[dict]:
    """Energy VAD -> list of {start,end} speech segments in seconds."""
    frame = max(1, int(sr * FRAME_MS / 1000.0))
    hop = max(1, int(sr * HOP_MS / 1000.0))

    rms = []
    times = []
    for start in range(0, max(1, audio.size - frame + 1), hop):
        chunk = audio[start : start + frame]
        rms.append(float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0)
        times.append((start + frame / 2) / sr)

    if not rms:
        return []

    rms_db = 20.0 * np.log10(np.maximum(np.asarray(rms), 1e-9))
    peak_db = float(np.max(rms_db))
    noise_floor = float(np.percentile(rms_db, 10))
    thresh_db = max(noise_floor + 8.0, peak_db - 32.0)

    spans = []
    cur = None
    for t, db in zip(times, rms_db):
        if db > thresh_db:
            cur = [t, t] if cur is None else [cur[0], t]
        elif cur is not None:
            spans.append(cur)
            cur = None
    if cur is not None:
        spans.append(cur)

    half = FRAME_MS / 2000.0
    merged = []
    for s, e in spans:
        s, e = max(0.0, s - half), e + half
        if merged and s - merged[-1][1] <= merge_gap_ms / 1000.0:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    segments = [
        {"start": round(s, 3), "end": round(e, 3), "dur": round(e - s, 3)}
        for s, e in merged
        if (e - s) * 1000.0 >= min_segment_ms
    ]
    return segments


def align_words(words: list[str], segments: list[dict], duration: float) -> list[dict]:
    """Map known words onto measured speech segments by syllable weight."""
    if not words:
        return []
    if not segments:
        return []

    weights = [vowel_groups(w) for w in words]
    total_weight = float(sum(weights)) or float(len(words))
    speech_time = sum(seg["dur"] for seg in segments)
    # scale weights so allocations fill measured speech, not the whole file
    per_weight = speech_time / total_weight

    out = []
    seg_idx = 0
    seg_used = 0.0
    for word, weight in zip(words, weights):
        need = weight * per_weight
        cursor = segments[min(seg_idx, len(segments) - 1)]
        start = cursor["start"] + seg_used
        remaining = need
        end = start
        while remaining > 1e-6 and seg_idx < len(segments):
            seg = segments[seg_idx]
            avail = seg["dur"] - seg_used
            take = min(avail, remaining)
            end = seg["start"] + seg_used + take
            seg_used += take
            remaining -= take
            if seg_used >= seg["dur"] - 1e-6:
                seg_idx += 1
                seg_used = 0.0
        out.append(
            {
                "word": word,
                "start": round(min(max(start, 0.0), duration), 3),
                "end": round(min(max(end, 0.0), duration), 3),
            }
        )

    # guarantee monotonic, non-empty spans
    for i, w in enumerate(out):
        if w["end"] <= w["start"]:
            w["end"] = round(w["start"] + 0.02, 3)
        if i and w["start"] < out[i - 1]["end"]:
            w["start"] = out[i - 1]["end"]
            if w["end"] <= w["start"]:
                w["end"] = round(w["start"] + 0.02, 3)
    return out


def load_spec(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def process_clip(item: dict, raw_dir: Path, out_dir: Path) -> dict:
    clip_id = item["id"]
    raw_path = raw_dir / f"{clip_id}.mp3"
    if not raw_path.exists():
        raise FileNotFoundError(f"missing raw clip: {raw_path}")

    audio, sr = sf.read(str(raw_path), always_2d=True, dtype="float64")
    audio = audio.mean(axis=1)  # mono
    if sr != TARGET_SR:
        g = math.gcd(int(TARGET_SR), int(sr))
        audio = resample_poly(audio, TARGET_SR // g, sr // g)
        sr = TARGET_SR

    trimmed, t_start, t_end = trim_silence(audio, sr)
    peak = float(np.max(np.abs(trimmed))) or 1.0
    trimmed = trimmed * (0.891 / peak)  # -1 dBFS headroom
    pcm16 = np.clip(trimmed * 32767.0, -32768, 32767).astype(np.int16)

    wav_rel = Path("wavs") / f"{clip_id}.wav"
    wav_path = out_dir / wav_rel
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), pcm16, sr, subtype="PCM_16")

    duration = pcm16.size / sr
    segments = vad_segments(trimmed, sr)
    words = align_words(item["text"].split(), segments, duration)

    return {
        "id": clip_id,
        "wav": str(wav_rel).replace("\\", "/"),
        "text": item["text"],
        "source": item.get("source", ""),
        "source_line": item.get("source_line"),
        "language": "en",
        "voice": item["voice"],
        "voice_id": item.get("voice_id"),
        "style": item.get("style", ""),
        "duration_s": round(duration, 3),
        "sample_rate": sr,
        "channels": 1,
        "subtype": "PCM_16",
        "trim": {
            "raw_duration_s": round(audio.size / sr, 3),
            "start_s": round(t_start / sr, 3),
            "end_s": round(t_end / sr, 3),
        },
        "segments": segments,
        "words": words,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voice", required=True, help="voice spec name, e.g. voice-03")
    ap.add_argument("--raw-dir", default="/tmp/piper_raw", help="dir with raw mp3 clips")
    args = ap.parse_args()

    spec_path = root / "specs" / f"{args.voice}.json"
    spec = load_spec(spec_path)
    out_dir = root / args.voice
    raw_dir = Path(args.raw_dir)

    clips = []
    for item in spec["items"]:
        item.setdefault("voice", spec["voice"])
        item.setdefault("voice_id", spec.get("voice_id"))
        item.setdefault("style", spec.get("style", ""))
        clip = process_clip(item, raw_dir, out_dir)
        clips.append(clip)
        print(f"  {clip['id']}: {clip['duration_s']:.2f}s, "
              f"{len(clip['segments'])} segments, {len(clip['words'])} words")

    # LJSpeech-style metadata for `piper_train.preprocess --dataset-format ljspeech`
    with (out_dir / "metadata.csv").open("w", encoding="utf-8", newline="\n") as fh:
        for c in clips:
            fh.write(f"{c['id']}|{c['text']}\n")

    # Variant whose first column is the wav path relative to the dataset dir
    with (out_dir / "metadata_paths.csv").open("w", encoding="utf-8", newline="\n") as fh:
        for c in clips:
            fh.write(f"{c['wav']}|{c['text']}\n")

    timestamps = {
        "voice": spec["voice"],
        "voice_id": spec.get("voice_id"),
        "language": spec.get("language", "en"),
        "tier": spec.get("tier", ""),
        "sample_rate": TARGET_SR,
        "alignment": {
            "method": "vad+syllable-weighted-known-text",
            "whisper_used": False,
            "whisper_unavailable_reason": (
                "Whisper model weights are hosted on openaipublic.azureedge.net and "
                "huggingface.co, which are unreachable from the build environment."
            ),
            "word_timing_accuracy": "approximate (+/- ~1 syllable)",
            "segment_timing_accuracy": "measured from silence boundaries",
        },
        "clip_count": len(clips),
        "total_duration_s": round(sum(c["duration_s"] for c in clips), 3),
        "clips": clips,
    }
    (out_dir / "timestamps.json").write_text(
        json.dumps(timestamps, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "language": "en",
        "sample_rate": TARGET_SR,
        "clips_per_voice": 10,
        "voices": {},
    }
    manifest["voices"][spec["voice"]] = {
        "voice_id": spec.get("voice_id"),
        "style": spec.get("style", ""),
        "tier": spec.get("tier", ""),
        "clips": len(clips),
        "total_duration_s": timestamps["total_duration_s"],
        "dataset_dir": spec["voice"],
        "built_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\n{spec['voice']}: {len(clips)} clips, "
          f"{timestamps['total_duration_s']:.2f}s total -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
