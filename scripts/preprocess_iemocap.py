"""Preprocess the IEMOCAP dataset into per-modality CSV manifests.

Keeps {ang, hap, sad, neu}, automatically merging exc -> hap.

Outputs CSVs under the outputs/manifests/ directory:
    outputs/manifests/iemocap_audio_manifest.csv  -> wav_path  (per-utterance .wav)
    outputs/manifests/iemocap_text_manifest.csv   -> transcript

Usage:
    python scripts/preprocess_iemocap.py
    python scripts/preprocess_iemocap.py --dataset-root D:\IEMOCAP --out-dir outputs/manifests
"""

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import config

# 4-class target set (post-merge).
KEEP_EMOTIONS = {"ang", "hap", "sad", "neu"}

# Merge rules applied before filtering.
MERGE_RULES = {"exc": "hap"}

EMOTION_NAMES = {
    "ang": "anger",
    "hap": "happiness",
    "sad": "sadness",
    "neu": "neutral",
}

# [start - end]	utt_id	emotion	[v, a, d]
EMO_LINE_RE = re.compile(
    r"^\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s+(\S+)\s+(\S+)\s+\[([\d.,\s]+)\]"
)

# Columns shared by all three modality manifests.
SHARED_FIELDS = [
    "session", "dialog", "utt_id", "speaker",
    "emotion", "emotion_name",
    "valence", "activation", "dominance",
]


def parse_emo_evaluation(emo_path: Path) -> List[Dict]:
    """Parse one EmoEvaluation file into utterance dicts."""
    entries: List[Dict] = []
    with emo_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = EMO_LINE_RE.match(line.strip())
            if not m:
                continue
            start_s, end_s, utt_id, emotion, vad_s = m.groups()
            try:
                v, a, d = (float(x.strip()) for x in vad_s.split(","))
            except ValueError:
                v, a, d = -1.0, -1.0, -1.0
            entries.append({
                "start": float(start_s),
                "end": float(end_s),
                "utt_id": utt_id,
                "emotion": emotion,
                "valence": v,
                "activation": a,
                "dominance": d,
            })
    return entries


def parse_transcription(trans_path: Path) -> Dict[str, str]:
    """Parse a dialog transcription file into {utt_id: transcript}."""
    transcripts: Dict[str, str] = {}
    if not trans_path.is_file():
        return transcripts
    with trans_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) < 2:
                continue
            utt_id = parts[0]
            remainder = parts[1]
            if "]" in remainder:
                remainder = remainder.split("]:", 1)[-1]
            transcripts[utt_id] = remainder.strip()
    return transcripts


def speaker_from_utt(utt_id: str) -> str:
    m = re.search(r"_([FM])\d+$", utt_id)
    return m.group(1) if m else "?"


def collect_dataset(dataset_root: Path):
    """Walk all sessions, merge exc->hap, keep 4 classes.

    Returns two lists of dicts: audio_rows and text_rows.
    Each row carries the shared metadata columns plus a modality-specific
    field (wav_path / transcript + start/end/duration).
    """
    audio_rows: List[Dict] = []
    text_rows: List[Dict] = []

    sessions = sorted(
        p for p in dataset_root.iterdir()
        if p.is_dir() and p.name.startswith("Session")
    )

    for session_dir in sessions:
        session = session_dir.name
        emo_dir = session_dir / "dialog" / "EmoEvaluation"
        trans_dir = session_dir / "dialog" / "transcriptions"
        sent_wav_root = session_dir / "sentences" / "wav"

        if not emo_dir.is_dir():
            continue

        for emo_file in sorted(emo_dir.glob("Ses*.txt")):
            dialog = emo_file.stem
            trans_file = trans_dir / emo_file.name
            sent_wav_dir = sent_wav_root / dialog
            transcripts = parse_transcription(trans_file)

            if not sent_wav_dir.is_dir():
                continue

            for entry in parse_emo_evaluation(emo_file):
                utt_id = entry["utt_id"]
                emotion = MERGE_RULES.get(entry["emotion"], entry["emotion"])
                if emotion not in KEEP_EMOTIONS:
                    continue

                wav_path = sent_wav_dir / f"{utt_id}.wav"
                if not wav_path.is_file():
                    continue

                shared = {
                    "session": session,
                    "dialog": dialog,
                    "utt_id": utt_id,
                    "speaker": speaker_from_utt(utt_id),
                    "emotion": emotion,
                    "emotion_name": EMOTION_NAMES[emotion],
                    "valence": entry["valence"],
                    "activation": entry["activation"],
                    "dominance": entry["dominance"],
                }

                audio_rows.append({**shared, "wav_path": str(wav_path)})
                text_rows.append({**shared, "transcript": transcripts.get(utt_id, "")})

    return audio_rows, text_rows


def write_csv(rows: List[Dict], out_path: Path, extra_fields: List[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = SHARED_FIELDS + extra_fields
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ok] wrote {len(rows):>5} rows -> {out_path}")


def print_summary(rows: List[Dict], label: str) -> None:
    emo_counts = Counter(r["emotion"] for r in rows)
    sess_counts = Counter(r["session"] for r in rows)

    print(f"\n=== {label} distribution ===")
    for emo, n in sorted(emo_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {emo:<4} {n:>5}  ({EMOTION_NAMES.get(emo, emo)})")

    print(f"=== {label} per-session ===")
    for sess, n in sorted(sess_counts.items()):
        print(f"  {sess}: {n}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Preprocess IEMOCAP into per-modality CSV manifests (audio/text)."
    )
    p.add_argument("--dataset-root", type=Path, default=None,
                   help="IEMOCAP root. Defaults to config.DATASET_ROOT.")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/manifests"),
                   help="Output directory for the CSV manifests.")
    args = p.parse_args()

    dataset_root = args.dataset_root or config.DATASET_ROOT
    if not dataset_root.is_dir():
        raise SystemExit(f"Dataset root not found: {dataset_root}")

    print(f"Dataset root : {dataset_root}")
    print(f"Out dir      : {args.out_dir}")
    print("Merges       : exc->hap")
    print("Keep         : ang hap sad neu")

    audio_rows, text_rows = collect_dataset(dataset_root)
    if not audio_rows:
        raise SystemExit("No utterances collected. Check dataset root.")

    write_csv(audio_rows, args.out_dir / "iemocap_audio_manifest.csv", ["wav_path"])
    write_csv(text_rows,  args.out_dir / "iemocap_text_manifest.csv",  ["transcript"])

    print("\n--- Summary ---")
    print_summary(audio_rows, "Audio")
    print_summary(text_rows, "Text")


if __name__ == "__main__":
    main()