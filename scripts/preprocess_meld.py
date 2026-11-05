"""Preprocess the MELD dataset into per-modality CSV manifests (audio/text).

MELD (Multimodal EmotionLines Dataset) contains multi-party dialogues from Friends TV show
with 7 emotion categories: {anger, disgust, fear, joy, neutral, sadness, surprise}
and 3 sentiment categories: {positive, neutral, negative}.

Inputs under MELD root:
    MELD Raw/
        train/
            train_sent_emo.csv
            train_splits/dia{D}_utt{U}.mp4
        dev_sent_emo.csv
        dev/dev_splits_complete/dia{D}_utt{U}.mp4
        test_sent_emo.csv
        test/output_repeated_splits_test/dia{D}_utt{U}.mp4

Outputs under outputs/manifests/:
    outputs/manifests/meld_audio_manifest.csv  -> wav_path (16kHz mono .wav or .mp4)
    outputs/manifests/meld_text_manifest.csv   -> transcript

Usage:
    python scripts/preprocess_meld.py
    python scripts/preprocess_meld.py --dataset-root "E:\MER-Datasets\MELD" --extract-wav
"""

import argparse
import csv
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Target 7-class emotion set for MELD
MELD_7_EMOTIONS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]

# Mapping from raw MELD emotions to target 7 classes
RAW_TO_7CLASS_MAP = {
    "neutral": "neutral",
    "surprise": "surprise",
    "fear": "fear",
    "sadness": "sadness",
    "joy": "joy",
    "disgust": "disgust",
    "anger": "anger",
}

# Columns in MELD manifests
SHARED_FIELDS = [
    "session", "dialog", "utt_id", "speaker",
    "emotion", "emotion_name", "sentiment",
    "season", "episode", "start_time", "end_time",
]


def clean_meld_text(text: str) -> str:
    """Clean typical encoding artifacts in MELD transcripts."""
    if not isinstance(text, str):
        return ""
    t = text.strip()
    # Replace invalid ASCII question marks that were intended as apostrophes/quotes
    t = re.sub(r"(\w)\?([stmdve]|ll|re)\b", r"\1'\2", t, flags=re.IGNORECASE)
    t = t.replace("\x92", "'").replace("\x93", '"').replace("\x94", '"')
    t = t.replace("’", "'").replace("“", '"').replace("”", '"')
    return t


def extract_wav_clip(mp4_path: Path, wav_path: Path, sr: int = 16000) -> bool:
    """Extract 16kHz mono WAV from MP4 clip using ffmpeg."""
    if wav_path.is_file() and wav_path.stat().st_size > 44:
        return True
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
        str(wav_path)
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        return res.returncode == 0 and wav_path.is_file()
    except Exception:
        return False


def find_meld_splits(raw_root: Path) -> Dict[str, Tuple[Path, Path]]:
    """Locate CSV files and MP4 clip folders for train, dev, and test splits."""
    candidates = {
        "train": (
            raw_root / "train" / "train_sent_emo.csv" if (raw_root / "train" / "train_sent_emo.csv").is_file()
            else raw_root / "train_sent_emo.csv",
            raw_root / "train" / "train_splits"
        ),
        "dev": (
            raw_root / "dev_sent_emo.csv" if (raw_root / "dev_sent_emo.csv").is_file()
            else raw_root / "dev" / "dev_sent_emo.csv",
            raw_root / "dev" / "dev_splits_complete" if (raw_root / "dev" / "dev_splits_complete").is_dir()
            else raw_root / "dev" / "dev_splits"
        ),
        "test": (
            raw_root / "test_sent_emo.csv" if (raw_root / "test_sent_emo.csv").is_file()
            else raw_root / "test" / "test_sent_emo.csv",
            raw_root / "test" / "output_repeated_splits_test" if (raw_root / "test" / "output_repeated_splits_test").is_dir()
            else raw_root / "test" / "test_splits"
        ),
    }
    return candidates


def collect_meld_dataset(
    dataset_root: Path,
    wav_out_dir: Optional[Path] = None,
    extract_wav: bool = True,
    num_workers: int = 8,
    skip_missing_media: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    """Parse all MELD splits, extract WAVs (optional), and construct audio/text manifest rows."""
    raw_root = dataset_root / "MELD Raw" if (dataset_root / "MELD Raw").is_dir() else dataset_root
    splits = find_meld_splits(raw_root)

    audio_rows: List[Dict] = []
    text_rows: List[Dict] = []
    extraction_tasks: List[Tuple[Path, Path]] = []

    for split_name, (csv_path, media_dir) in splits.items():
        if not csv_path.is_file():
            print(f"  [warn] Missing CSV for split '{split_name}': {csv_path}")
            continue
        if not media_dir.is_dir():
            print(f"  [warn] Missing media directory for split '{split_name}': {media_dir}")
            continue

        print(f"Processing split '{split_name}' from {csv_path.name} ...")
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                d_id = row.get("Dialogue_ID", "").strip()
                u_id = row.get("Utterance_ID", "").strip()
                if not d_id or not u_id:
                    continue

                raw_emotion = row.get("Emotion", "").strip().lower()
                if raw_emotion not in RAW_TO_7CLASS_MAP:
                    continue
                emotion = RAW_TO_7CLASS_MAP[raw_emotion]

                dia_idx = int(d_id)
                utt_idx = int(u_id)
                mp4_name = f"dia{dia_idx}_utt{utt_idx}.mp4"
                mp4_path = media_dir / mp4_name

                # Unique global utterance identifier across splits
                utt_id = f"{split_name}_dia{dia_idx}_utt{utt_idx}"
                dialog_name = f"d{dia_idx}"

                speaker = row.get("Speaker", "").strip() or "Unknown"
                sentiment = row.get("Sentiment", "").strip().lower()
                transcript = clean_meld_text(row.get("Utterance", ""))

                season = row.get("Season", "").strip()
                episode = row.get("Episode", "").strip()
                start_time = row.get("StartTime", "").strip()
                end_time = row.get("EndTime", "").strip()

                if not mp4_path.is_file():
                    if skip_missing_media:
                        continue
                    final_audio_path = str(mp4_path)
                else:
                    if extract_wav and wav_out_dir is not None:
                        wav_path = wav_out_dir / split_name / f"dia{dia_idx}_utt{utt_idx}.wav"
                        extraction_tasks.append((mp4_path, wav_path))
                        final_audio_path = str(wav_path)
                    else:
                        final_audio_path = str(mp4_path)

                shared_data = {
                    "session": split_name,
                    "dialog": dialog_name,
                    "utt_id": utt_id,
                    "speaker": speaker,
                    "emotion": emotion,
                    "emotion_name": emotion,
                    "sentiment": sentiment,
                    "season": season,
                    "episode": episode,
                    "start_time": start_time,
                    "end_time": end_time,
                }

                audio_rows.append({**shared_data, "wav_path": final_audio_path})
                text_rows.append({**shared_data, "transcript": transcript})

    # Run parallel ffmpeg audio extraction if requested
    if extract_wav and extraction_tasks:
        print(f"\nExtracting {len(extraction_tasks)} 16kHz WAV clips via ffmpeg ({num_workers} workers)...")
        completed = 0
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(extract_wav_clip, src, dst) for src, dst in extraction_tasks]
            for f in as_completed(futures):
                if f.result():
                    completed += 1
                if completed % 2000 == 0 or completed == len(extraction_tasks):
                    print(f"  [audio extraction] {completed}/{len(extraction_tasks)} clips converted.")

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
    spk_counts = Counter(r["speaker"] for r in rows)

    print(f"\n=== {label} 7-Class Distribution ({len(rows)} Total Utterances) ===")
    for emo in MELD_7_EMOTIONS:
        n = emo_counts.get(emo, 0)
        pct = (n / max(len(rows), 1)) * 100.0
        print(f"  {emo:<10}: {n:>5} ({pct:>5.1f}%)")

    print(f"\n=== {label} Split Counts ===")
    for sess, n in sorted(sess_counts.items()):
        print(f"  {sess:<8}: {n:>5}")

    print(f"\n=== Top 6 Main Characters ===")
    for spk, n in spk_counts.most_common(6):
        print(f"  {spk:<12}: {n:>5}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Preprocess MELD dataset into per-modality CSV manifests (audio/text)."
    )
    p.add_argument(
        "--dataset-root", type=Path, default=Path(r"E:\MER-Datasets\MELD"),
        help="MELD root directory (containing 'MELD Raw').",
    )
    p.add_argument(
        "--out-dir", type=Path, default=Path("outputs/manifests"),
        help="Output directory for manifests.",
    )
    p.add_argument(
        "--wav-dir", type=Path, default=None,
        help="Directory to extract 16kHz WAV files. Defaults to <dataset-root>/audio_16k.",
    )
    p.add_argument(
        "--extract-wav", action="store_true", default=True,
        help="Extract 16kHz mono WAV files from MP4 video clips.",
    )
    p.add_argument(
        "--no-extract-wav", dest="extract_wav", action="store_false",
        help="Skip WAV extraction and reference original MP4 clips directly.",
    )
    p.add_argument(
        "--num-workers", type=int, default=12,
        help="Number of threads for parallel audio conversion.",
    )
    args = p.parse_args()

    dataset_root = args.dataset_root
    if not dataset_root.is_dir():
        raise SystemExit(f"MELD root not found: {dataset_root}")

    wav_dir = args.wav_dir or (dataset_root / "audio_16k")

    print("=" * 60)
    print("MELD Preprocessing Pipeline")
    print(f"Dataset root : {dataset_root}")
    print(f"Out dir      : {args.out_dir}")
    print(f"Extract WAV  : {args.extract_wav} (Target: {wav_dir})")
    print("=" * 60)

    audio_rows, text_rows = collect_meld_dataset(
        dataset_root=dataset_root,
        wav_out_dir=wav_dir,
        extract_wav=args.extract_wav,
        num_workers=args.num_workers,
        skip_missing_media=True,
    )

    if not audio_rows:
        raise SystemExit("No utterances collected. Please check dataset root.")

    write_csv(audio_rows, args.out_dir / "meld_audio_manifest.csv", ["wav_path"])
    write_csv(text_rows,  args.out_dir / "meld_text_manifest.csv",  ["transcript"])

    print_summary(audio_rows, "MELD Audio")
    print_summary(text_rows, "MELD Text")
    print("\n[Done] MELD preprocessing completed successfully!")


if __name__ == "__main__":
    main()
