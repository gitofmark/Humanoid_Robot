#!/usr/bin/env python3
"""Split one batch's long per-voice takes into 100 clips and emit Piper data.

The speech generator returns one long take per voice (10 lines in a single
call).  This tool cuts each take back into its 10 lines, trims silence,
normalizes, aligns timestamps, and writes the batch into ``dataset/``:

    dataset/wav/<id>.wav                 22050 Hz, 16-bit mono
    dataset/metadata.csv                 <id>|<voice_name>|<text>
    dataset/metadata_ljspeech.csv        <id>|<text>
    dataset/metadata_piper.csv           <id>|<speaker_id>|<text>
    dataset/speakers.json                voice_name -> speaker_id, style
    dataset/timestamps/batch-<N>.json    durations, segments, word timings
    dataset/state.json                   offset + processed-ID ledger

Splitting: an energy VAD finds every speech run; a dynamic program assigns run
boundaries to the 10 known lines, minimizing deviation from syllable-weighted
expected durations and preferring to cut in the longest silences.  Because the
DP has exactly 10 slots it always returns 10 clips, even if the generator's
inter-sentence pauses are too short for a naive gap threshold.

Whisper is unavailable in this environment (see RULES.md); boundaries here are
measured silence plus known-text weighting, not ASR.

Usage:
    python piper_dataset/tools/split_batch.py --batch 1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from build_dataset import (  # noqa: E402
    TARGET_SR,
    align_words,
    trim_silence,
    vad_segments,
    vowel_groups,
)

PAD_S = 0.04
MIN_CUT_GAP_S = 0.15
SUSPECT_LO, SUSPECT_HI = 0.55, 1.9


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(TARGET_SR), int(sr))
        audio = resample_poly(audio, TARGET_SR // g, sr // g)
        sr = TARGET_SR
    return audio, sr


def speech_runs(audio: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Fine-grained speech runs (short merge gap, low min length)."""
    segs = vad_segments(audio, sr, merge_gap_ms=90.0, min_segment_ms=45.0)
    return [(s["start"], s["end"]) for s in segs]


def _dp(
    runs: list[tuple[float, float]],
    syll: list[int],
    rate: float,
    tol: float,
    penalty: float,
    gap_weight: float,
    min_gap: float,
) -> list[tuple[int, int]]:
    """Optimal partition into len(syll) groups for a given articulation rate.

    A group's speech time (summed voiced runs, silence excluded) should equal
    syllables/rate. Deviation beyond ``tol`` is penalized linearly; each cut is
    rewarded by log(pause length). Cuts in pauses shorter than ``min_gap`` are
    effectively forbidden.
    """
    k_total, n = len(syll), len(runs)
    starts = np.array([r[0] for r in runs])
    ends = np.array([r[1] for r in runs])
    expected = np.array(syll, dtype=float) / rate

    INF = 1e18
    dp = np.full((k_total + 1, n + 1), INF)
    back = np.zeros((k_total + 1, n + 1), dtype=int)
    dp[0, 0] = 0.0

    for k in range(1, k_total + 1):
        for i in range(k, n + 1):
            best, bj = INF, -1
            for j in range(k - 1, i):
                if dp[k - 1, j] >= INF:
                    continue
                speech = float((ends[j:i] - starts[j:i]).sum())
                if speech <= 0:
                    continue
                dev = abs(speech - expected[k - 1]) / max(expected[k - 1], 1e-6)
                cost = dp[k - 1, j] + penalty * max(0.0, dev - tol)
                if j > 0:
                    gap = max(starts[j] - ends[j - 1], 0.01)
                    cost -= gap_weight * math.log(gap)
                    if gap < min_gap:
                        cost += 50.0
                if cost < best:
                    best, bj = cost, j
            dp[k, i] = best
            back[k, i] = bj

    if dp[k_total, n] >= INF:
        return []
    bounds, i = [], n
    for k in range(k_total, 0, -1):
        j = back[k, i]
        bounds.append((j, i))
        i = j
    bounds.reverse()
    return bounds


def dp_split(runs: list[tuple[float, float]], syll: list[int]) -> list[tuple[int, int]]:
    """Fit a per-voice articulation rate, then split into exactly len(syll) groups."""
    if not runs:
        return []
    starts = np.array([r[0] for r in runs])
    ends = np.array([r[1] for r in runs])
    total_speech = float((ends - starts).sum())
    if total_speech <= 0:
        return []

    rate = sum(syll) / total_speech
    bounds: list[tuple[int, int]] = []
    for _ in range(5):
        bounds = _dp(runs, syll, rate, tol=0.12, penalty=25.0,
                     gap_weight=0.3, min_gap=MIN_CUT_GAP_S)
        if not bounds:
            return []
        rates = [
            syll[k] / float((ends[j:i] - starts[j:i]).sum())
            for k, (j, i) in enumerate(bounds)
        ]
        new_rate = float(np.mean(rates))
        if abs(new_rate - rate) < 1e-4:
            rate = new_rate
            break
        rate = new_rate
    return bounds


def boundary_confidence(
    runs: list[tuple[float, float]], bounds: list[tuple[int, int]]
) -> tuple[str, float]:
    """How clearly the chosen cuts stand out from other pauses in the take."""
    starts = np.array([r[0] for r in runs])
    ends = np.array([r[1] for r in runs])
    gaps = starts[1:] - ends[:-1]
    if not len(gaps):
        return "n/a", 0.0
    cuts = [j - 1 for k, (j, _) in enumerate(bounds) if k > 0]
    pct = [100.0 * float((gaps < gaps[c]).mean()) for c in cuts if 0 <= c < len(gaps)]
    mean_pct = float(np.mean(pct)) if pct else 0.0
    min_gap = float(min((gaps[c] for c in cuts if 0 <= c < len(gaps)), default=0.0))
    if mean_pct >= 70 and min_gap >= 0.25:
        return "high", mean_pct
    if mean_pct >= 45 and min_gap >= MIN_CUT_GAP_S:
        return "medium", mean_pct
    return "low", mean_pct


def fallback_split(
    runs: list[tuple[float, float]], syll: list[int], duration: float
) -> list[tuple[float, float]]:
    """No usable silence: cut proportionally by syllable weight."""
    p = np.array(syll, dtype=float) + 1.5
    p /= p.sum()
    cuts, acc = [], 0.0
    for share in p[:-1]:
        acc += float(share) * duration
        cuts.append(acc)
    edges = [0.0] + cuts + [duration]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def process_voice(entry: dict, dataset_dir: Path) -> list[dict]:
    raw = Path(entry["raw_audio"])
    if not raw.exists():
        raise FileNotFoundError(f"missing take for {entry['voice_name']}: {raw}")

    audio, sr = load_mono(raw)
    items = entry["items"]
    syll = [sum(vowel_groups(w) for w in it["text"].split()) for it in items]

    runs = speech_runs(audio, sr)
    bounds = dp_split(runs, syll) if len(runs) >= len(items) else []
    method = "vad-dp"

    if bounds:
        edges = [(runs[j][0], runs[i - 1][1]) for j, i in bounds]
        confidence, cut_percentile = boundary_confidence(runs, bounds)
    else:
        edges = fallback_split(runs, syll, audio.size / sr)
        method = "proportional-fallback"
        confidence, cut_percentile = "low", 0.0

    out = []
    for item, (s, e), syl in zip(items, edges, syll):
        lo = max(0, int((s - PAD_S) * sr))
        hi = min(audio.size, int((e + PAD_S) * sr))
        clip = audio[lo:hi]
        trimmed, _, _ = trim_silence(clip, sr)
        peak = float(np.max(np.abs(trimmed))) or 1.0
        trimmed = trimmed * (0.891 / peak)
        pcm = np.clip(trimmed * 32767.0, -32768, 32767).astype(np.int16)

        wav_path = dataset_dir / "wav" / f"{item['id']}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), pcm, TARGET_SR, subtype="PCM_16")

        dur = pcm.size / TARGET_SR
        segments = vad_segments(trimmed, TARGET_SR)
        words = align_words(item["text"].split(), segments, dur)

        expected = syl * 0.21  # rough English articulation rate, for sanity only
        ratio = dur / expected if expected else 1.0

        out.append(
            {
                "id": item["id"],
                "wav": f"wav/{item['id']}.wav",
                "text": item["text"],
                "voice_name": entry["voice_name"],
                "speaker_id": entry["speaker_id"],
                "engine_voice_id": entry["engine_voice_id"],
                "source": item["source"],
                "source_line": item["source_line"],
                "language": "en",
                "duration_s": round(dur, 3),
                "sample_rate": TARGET_SR,
                "channels": 1,
                "subtype": "PCM_16",
                "speech_syllables": syl,
                "duration_ratio": round(ratio, 2),
                "suspect": not (SUSPECT_LO <= ratio <= SUSPECT_HI),
                "split_method": method,
                "boundary_confidence": confidence,
                "cut_pause_percentile": round(cut_percentile, 1),
                "segments": segments,
                "words": words,
            }
        )
    return out


def rebuild_metadata(dataset_dir: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: r["id"])
    (dataset_dir / "metadata.csv").write_text(
        "".join(f"{r['id']}|{r['voice_name']}|{r['text']}\n" for r in rows), encoding="utf-8"
    )
    (dataset_dir / "metadata_ljspeech.csv").write_text(
        "".join(f"{r['id']}|{r['text']}\n" for r in rows), encoding="utf-8"
    )
    (dataset_dir / "metadata_piper.csv").write_text(
        "".join(f"{r['id']}|{r['speaker_id']}|{r['text']}\n" for r in rows), encoding="utf-8"
    )


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    pkg = root / "piper_dataset"
    dataset_dir = root / "dataset"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, required=True)
    args = ap.parse_args()

    plan = json.loads((pkg / "specs" / f"batch-{args.batch}.json").read_text(encoding="utf-8"))
    dataset_dir.mkdir(parents=True, exist_ok=True)

    clips: list[dict] = []
    print(f"batch {args.batch}: {len(plan['voices'])} voices")
    for entry in plan["voices"]:
        voice_clips = process_voice(entry, dataset_dir)
        clips.extend(voice_clips)
        total = sum(c["duration_s"] for c in voice_clips)
        bad = [c["id"] for c in voice_clips if c["suspect"]]
        flag = f"  SUSPECT: {bad}" if bad else ""
        print(f"  {entry['voice_name']:<4} {len(voice_clips)} clips  "
              f"{total:5.1f}s  conf={voice_clips[0]['boundary_confidence']:<6} "
              f"pause_pct={voice_clips[0]['cut_pause_percentile']:>5.1f}{flag}")

    if len(clips) != 100:
        print(f"ERROR: produced {len(clips)} clips, expected 100", file=sys.stderr)
        return 1

    # timestamps for this batch
    ts_dir = dataset_dir / "timestamps"
    ts_dir.mkdir(parents=True, exist_ok=True)
    (ts_dir / f"batch-{args.batch}.json").write_text(
        json.dumps(
            {
                "batch": args.batch,
                "language": "en",
                "sample_rate": TARGET_SR,
                "alignment": {
                    "method": "vad-dp + syllable-weighted known-text",
                    "whisper_used": False,
                    "whisper_unavailable_reason": (
                        "Whisper weights are hosted on openaipublic.azureedge.net and "
                        "huggingface.co, unreachable from this environment."
                    ),
                    "segment_timing_accuracy": "measured from silence boundaries",
                    "word_timing_accuracy": "approximate (~1 syllable)",
                },
                "clip_count": len(clips),
                "total_duration_s": round(sum(c["duration_s"] for c in clips), 3),
                "clips": clips,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # metadata: rebuild from all batches so far (idempotent, no duplicate ids)
    rows: list[dict] = []
    seen: set[str] = set()
    for ts_file in sorted(ts_dir.glob("batch-*.json")):
        for c in json.loads(ts_file.read_text(encoding="utf-8"))["clips"]:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            rows.append(
                {
                    "id": c["id"],
                    "voice_name": c["voice_name"],
                    "text": c["text"],
                    "speaker_id": c["speaker_id"],
                }
            )
    rebuild_metadata(dataset_dir, rows)

    (dataset_dir / "speakers.json").write_text(
        json.dumps(
            {
                v["voice_name"]: {
                    "speaker_id": v["speaker_id"],
                    "style": v["style"],
                    "engine_voice_id": v["engine_voice_id"],
                    "clips": sum(1 for c in clips if c["voice_name"] == v["voice_name"]),
                }
                for v in plan["voices"]
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # ledger
    state_path = dataset_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "next_offset": 0, "batch": 0, "processed_ids": [], "batches": []
    }
    new_ids = [c["id"] for c in clips]
    state["processed_ids"] = sorted(set(state["processed_ids"]) | set(new_ids))
    state["next_offset"] = plan["offset"] + 100
    state["batch"] = args.batch
    state["batches"] = [
        b for b in state["batches"] if b.get("batch") != args.batch
    ] + [
        {
            "batch": args.batch,
            "offset": plan["offset"],
            "id_first": new_ids[0],
            "id_last": new_ids[-1],
            "clips": len(clips),
            "total_duration_s": round(sum(c["duration_s"] for c in clips), 3),
            "completed_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    ]
    state["batches"].sort(key=lambda b: b["batch"])
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    suspect = [c["id"] for c in clips if c["suspect"]]
    print(f"\n100 clips -> {dataset_dir}/wav/")
    print(f"total audio {sum(c['duration_s'] for c in clips):.1f}s")
    print(f"id range {new_ids[0]}..{new_ids[-1]}")
    print(f"suspect durations: {len(suspect)}" + (f" {suspect}" if suspect else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
