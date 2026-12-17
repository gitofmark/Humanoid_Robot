#!/usr/bin/env python3
"""Plan one batch: pick the next 100 unused corpus lines and split them 10 per voice.

Writes ``piper_dataset/specs/batch-<N>.json`` containing, per voice, the exact
10 lines and the single prompt string to hand to the speech generator (lines
joined by blank lines so the engine inserts paragraph pauses).

Reads/writes the ledger in ``dataset/state.json`` -- planning does not advance
it, ``split_batch.py`` does, so a failed run cannot burn IDs.

Usage:
    python piper_dataset/tools/batch_plan.py --batch 1
    python piper_dataset/tools/batch_plan.py --batch 1 --print-prompts
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CORPUS_ORDER = [
    ("g", "0000000001_0300000050_General.txt"),
    ("c", "3000000001_3000000300_Chat.txt"),
    ("s", "4000000001_4000000300_CustomerService.txt"),
]

VOICES = [
    {"voice_name": "v00", "speaker_id": 0, "engine_voice_id": "voice-00", "style": "male, narration"},
    {"voice_name": "v01", "speaker_id": 1, "engine_voice_id": "voice-01", "style": "female, narration"},
    {"voice_name": "v02", "speaker_id": 2, "engine_voice_id": "voice-02", "style": "male, conversational"},
    {"voice_name": "v03", "speaker_id": 3, "engine_voice_id": "voice-03", "style": "male, narration, deep steady read (selected)"},
    {"voice_name": "v04", "speaker_id": 4, "engine_voice_id": "voice-04", "style": "male, conversational"},
    {"voice_name": "v05", "speaker_id": 5, "engine_voice_id": "voice-05", "style": "male, educational"},
    {"voice_name": "v06", "speaker_id": 6, "engine_voice_id": "voice-06", "style": "male, narration"},
    {"voice_name": "v07", "speaker_id": 7, "engine_voice_id": "voice-07", "style": "male, conversational"},
    {"voice_name": "v08", "speaker_id": 8, "engine_voice_id": "voice-08", "style": "male, educational"},
    {"voice_name": "v09", "speaker_id": 9, "engine_voice_id": "voice-09", "style": "male, advertising"},
]

LINES_PER_VOICE = 10
BATCH_SIZE = 100
MIN_WORDS, MAX_WORDS = 4, 26


def load_corpus(root: Path) -> list[dict]:
    lines: list[dict] = []
    for prefix, fname in CORPUS_ORDER:
        path = root / "corpora" / fname
        if not path.exists():
            print(f"warning: missing corpus {path}", file=sys.stderr)
            continue
        for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "\t" not in raw:
                continue
            cid, text = raw.split("\t", 1)
            cid, text = cid.strip(), text.strip()
            if not cid or not text:
                continue
            words = len(text.split())
            if not MIN_WORDS <= words <= MAX_WORDS:
                continue
            if re.search(r"[\u2026]|\.\.\.", text):
                continue
            lines.append(
                {
                    "id": cid,
                    "text": text,
                    "source": fname,
                    "source_prefix": prefix,
                    "source_line": lineno,
                    "words": words,
                }
            )
    return lines


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"next_offset": 0, "batch": 0, "processed_ids": [], "batches": []}


def main() -> int:
    root = Path(__file__).resolve().parents[2] / "piper_dataset"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--print-prompts", action="store_true")
    args = ap.parse_args()

    state = load_state(root.parent / "dataset" / "state.json")
    offset = state["next_offset"]
    corpus = load_corpus(root)
    seen = set(state["processed_ids"])

    window = [l for l in corpus[offset:] if l["id"] not in seen][:BATCH_SIZE]
    if len(window) < BATCH_SIZE:
        print(f"only {len(window)} unused lines left; need {BATCH_SIZE}", file=sys.stderr)
        return 2

    plan = {
        "batch": args.batch,
        "offset": offset,
        "id_range": [window[0]["id"], window[-1]["id"]],
        "voices": [],
    }
    for vi, voice in enumerate(VOICES):
        chunk = window[vi * LINES_PER_VOICE : (vi + 1) * LINES_PER_VOICE]
        entry = dict(voice)
        entry["items"] = [
            {"id": it["id"], "text": it["text"], "source": it["source"],
             "source_line": it["source_line"]}
            for it in chunk
        ]
        entry["prompt_text"] = "\n\n".join(it["text"] for it in chunk)
        entry["raw_audio"] = f"/tmp/piper_raw/b{args.batch}_{voice['voice_name']}.mp3"
        plan["voices"].append(entry)

    spec_path = root / "specs" / f"batch-{args.batch}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"batch {args.batch}: {len(window)} lines, ids {plan['id_range'][0]}..{plan['id_range'][1]}")
    for v in plan["voices"]:
        print(f"  {v['voice_name']} <- {v['engine_voice_id']}: "
              f"{len(v['items'])} lines ({v['items'][0]['id']}..{v['items'][-1]['id']}), "
              f"{len(v['prompt_text'])} chars")
    print(f"plan -> {spec_path}")
    if args.print_prompts:
        for v in plan["voices"]:
            print(f"\n===== {v['voice_name']} | {v['engine_voice_id']} =====")
            print(v["prompt_text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
