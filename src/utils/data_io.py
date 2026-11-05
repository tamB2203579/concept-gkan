import csv
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def read_manifest(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_concepts(path: Path) -> List[str]:
    if not path.is_file():
        raise SystemExit(f"Concept file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        concepts = json.load(f)
    if not isinstance(concepts, list) or not concepts:
        raise SystemExit(f"Concept file is empty or not a list: {path}")
    return [str(c) for c in concepts]


def load_utterance_meta(manifest_path: Path) -> pd.DataFrame:
    """Load manifest as DataFrame with dialog metadata."""
    df = pd.read_csv(manifest_path)
    if "utt_id" in df.columns:
        df.set_index("utt_id", inplace=True)
    return df
