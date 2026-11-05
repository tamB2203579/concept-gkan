import json
from pathlib import Path
from typing import List, Optional, Union, Tuple

import torch
import torch.nn.functional as F

from src.config import config
from src.utils.encoder import TextEncoder


def get_concept_strings(
    concepts_path: Optional[Union[str, Path]] = None,
    dataset_name: Optional[str] = None,
) -> List[str]:
    """Load concept strings from JSON file without computing embeddings."""
    if concepts_path is not None:
        path = Path(concepts_path)
    else:
        path = config.get_concepts_path("filtered", dataset_name=dataset_name)

    if not path.is_file():
        alt_path = config.CONCEPTS_DIR / "concepts_filtered.json"
        if alt_path.is_file():
            path = alt_path
        else:
            raise FileNotFoundError(f"Concept JSON file not found at {path} or {alt_path}")

    with path.open("r", encoding="utf-8") as f:
        concepts: List[str] = json.load(f)

    if not isinstance(concepts, list) or not concepts:
        raise ValueError(f"Expected non-empty list of concept strings in {path}")

    return concepts


def load_concept_anchor_embeddings(
    concepts_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
    dataset_name: Optional[str] = None,
) -> torch.Tensor:
    """Compute concept anchor embeddings z_T = E_t(T) on-the-fly directly in memory.

    No concept embedding files are cached or saved to the local disk.

    Args:
        concepts_path: Path to the JSON file containing a list of concept strings.
        device: Torch device for encoding.
        dataset_name: Dataset name to resolve dataset-prefixed concept file.

    Returns:
        torch.Tensor of shape (K, D) float32, L2-normalized.
    """
    concepts = get_concept_strings(concepts_path, dataset_name=dataset_name)

    print(f"[concept_anchors] Computing {len(concepts)} concept anchors")
    encoder = TextEncoder(device=device)
    encoder.model.eval()
    with torch.no_grad():
        inputs = encoder.tokenizer(
            concepts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(encoder.device)
        outputs = encoder.model(**inputs, output_hidden_states=True)
        cls_emb = outputs.hidden_states[-1][:, 0]  # [K, D]
        cls_emb = F.normalize(cls_emb, p=2, dim=-1)

    return cls_emb.float().cpu()


def compute_similarity_adjacency(anchor_embeddings: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity matrix between concept anchors for adjacency initialization.

    Args:
        anchor_embeddings: (K, D) Concept representations.

    Returns:
        (K, K) Similarity matrix with diagonal clamped or preserved.
    """
    norm_emb = F.normalize(anchor_embeddings, p=2, dim=-1)
    sim = torch.matmul(norm_emb, norm_emb.T)
    return sim


def resolve_concept_partition(
    n_concepts: int,
    partition: Optional[Union[List[int], Tuple[int, ...]]] = None,
    concepts_dir: Optional[Union[str, Path]] = None,
    dataset_name: Optional[str] = None,
) -> List[int]:
    """Dynamically determine concept partition [k_audio, k_text] summing to n_concepts.

    Splits concepts strictly per modality (Audio vs Text) without any partition ratio.

    Strategy:
      1. If sub-modality files (audio, text) exist and their lengths sum to n_concepts,
         use those exact counts.
      2. If an explicit partition [ka, kt] matching n_concepts is provided, use it.
      3. Otherwise, split evenly between audio and text (ka = n_concepts // 2, kt = n_concepts - ka).
    """
    if n_concepts <= 0:
        return []

    # 1. Check if individual modality JSON files exist in concepts_dir
    cdir = Path(concepts_dir) if concepts_dir is not None else config.CONCEPTS_DIR
    d = dataset_name or config.DATASET_NAME
    a_path = cdir / f"{d}_concepts_filtered_audio.json" if (cdir / f"{d}_concepts_filtered_audio.json").is_file() else cdir / "concepts_filtered_audio.json"
    t_path = cdir / f"{d}_concepts_filtered_text.json" if (cdir / f"{d}_concepts_filtered_text.json").is_file() else cdir / "concepts_filtered_text.json"

    if a_path.is_file() and t_path.is_file():
        try:
            with a_path.open("r", encoding="utf-8") as f:
                a_len = len(json.load(f))
            with t_path.open("r", encoding="utf-8") as f:
                t_len = len(json.load(f))
            if a_len > 0 and t_len > 0 and (a_len + t_len) == n_concepts:
                return [a_len, t_len]
        except Exception:
            pass

    # 2. If explicit partition matches n_concepts exactly, use it
    if partition is not None and len(partition) == 2 and sum(partition) == n_concepts:
        return [int(x) for x in partition]

    # 3. For small n_concepts (< 2), single partition
    if n_concepts < 2:
        return [n_concepts]

    # 4. Even distribution between audio and text
    ka = n_concepts // 2
    kt = n_concepts - ka
    return [ka, kt]
