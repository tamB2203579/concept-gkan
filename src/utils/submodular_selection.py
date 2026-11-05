from typing import Dict, List, Sequence
import numpy as np


def compute_discriminability_scores(
    concept_embeddings: np.ndarray,
    sample_embeddings: np.ndarray,
    class_labels: Sequence[int],
    num_classes: int,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute discriminability score D(c) for each candidate concept.

    Args:
        concept_embeddings: (M, D) normalized embeddings of candidate concepts.
        sample_embeddings: (N, D) normalized embeddings of training samples.
        class_labels: (N,) integer class indices in {0, ..., num_classes - 1}.
        num_classes: Total number of classes.
        eps: Small epsilon for numerical stability.

    Returns:
        (M,) array of discriminability scores D(c). Higher is more discriminative.
    """
    labels = np.asarray(class_labels)
    M = concept_embeddings.shape[0]
    sim_yc = np.zeros((num_classes, M), dtype=np.float64)

    # 1. Compute Sim(y, c) = (1 / |X_y|) * sum_{x in X_y} x . T(c)^T
    for y in range(num_classes):
        mask = (labels == y)
        if not np.any(mask):
            sim_yc[y, :] = eps
            continue
        class_samples = sample_embeddings[mask]  # (N_y, D)
        # Dot product with all concept embeddings
        dots = class_samples @ concept_embeddings.T  # (N_y, M)
        # Shift cosine from [-1, 1] to positive [0, 1] to avoid negative likelihoods
        dots_pos = np.clip((dots + 1.0) / 2.0, eps, 1.0)
        sim_yc[y, :] = np.mean(dots_pos, axis=0)

    # 2. Compute normalized class association Sim_bar(y | c)
    # sum across all classes for each concept: (M,)
    denom = np.sum(sim_yc, axis=0, keepdims=True)  # (1, M)
    denom = np.maximum(denom, eps)
    sim_bar = sim_yc / denom  # (num_classes, M), each column sums to 1.0

    # 3. Compute negative entropy D(c) = sum_{y' in Y} Sim_bar(y'|c) * log(Sim_bar(y'|c))
    sim_bar_safe = np.clip(sim_bar, eps, 1.0)
    d_scores = np.sum(sim_bar_safe * np.log(sim_bar_safe), axis=0)  # (M,)

    return d_scores.astype(np.float32)


def greedy_submodular_select(
    candidate_concepts: Sequence[str],
    candidate_embeddings: np.ndarray,
    discriminability_scores: np.ndarray,
    k: int,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> List[str]:
    """Select k concepts from candidate set S_y using greedy submodular optimization.

    Objective:
        F(C_y) = alpha * sum_{c in C_y} D(c) + beta * sum_{c1 in S_y} max_{c2 in C_y} phi(c1, c2)

    Args:
        candidate_concepts: List of concept strings in S_y.
        candidate_embeddings: (M, D) normalized concept embeddings.
        discriminability_scores: (M,) D(c) score for each candidate concept.
        k: Number of concepts to select (k <= len(candidate_concepts)).
        alpha: Weight for discriminability term.
        beta: Weight for coverage term.

    Returns:
        List of k selected concept strings.
    """
    M = len(candidate_concepts)
    if M == 0:
        return []
    if k >= M:
        return list(candidate_concepts)

    # Intra-concept cosine similarity matrix: (M, M) in [0, 1]
    raw_sim = candidate_embeddings @ candidate_embeddings.T
    phi = np.clip((raw_sim + 1.0) / 2.0, 0.0, 1.0)

    selected_indices: List[int] = []
    selected_set = set()

    # Track max similarity for each candidate c1 in S_y to any element in C_y (init 0.0)
    current_max_coverage = np.zeros(M, dtype=np.float64)

    for step in range(k):
        best_gain = -float("inf")
        best_idx = -1

        for c_idx in range(M):
            if c_idx in selected_set:
                continue

            # Discriminability marginal gain: alpha * D(c)
            d_gain = alpha * float(discriminability_scores[c_idx])

            # Coverage marginal gain: beta * sum_{c1 in S_y} (max(current_max, phi(c1, c)) - current_max)
            new_coverage = np.maximum(current_max_coverage, phi[:, c_idx])
            c_gain = beta * float(np.sum(new_coverage - current_max_coverage))

            total_gain = d_gain + c_gain
            if total_gain > best_gain or best_idx == -1:
                best_gain = total_gain
                best_idx = c_idx

        if best_idx == -1:
            break

        selected_indices.append(best_idx)
        selected_set.add(best_idx)
        current_max_coverage = np.maximum(current_max_coverage, phi[:, best_idx])

    return [candidate_concepts[i] for i in selected_indices]


def submodular_concept_selection_per_class(
    class_to_candidates: Dict[str, List[str]],
    concept_embeddings_map: Dict[str, np.ndarray],
    sample_embeddings: np.ndarray,
    class_labels: Sequence[int],
    emotion_classes: List[str],
    k_per_class: int,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> List[str]:
    """Perform submodular concept selection independently for each class and combine results.

    Args:
        class_to_candidates: Mapping from emotion class name to candidate concept strings.
        concept_embeddings_map: Mapping from concept string to (D,) normalized embedding.
        sample_embeddings: (N, D) normalized sample representations.
        class_labels: (N,) class labels matching sample_embeddings.
        emotion_classes: Ordered list of emotion class names.
        k_per_class: Number of concepts to select per class.
        alpha: Discriminability weight.
        beta: Coverage weight.

    Returns:
        Deduplicated, class-balanced list of selected concepts.
    """
    num_classes = len(emotion_classes)
    class_to_idx = {name: idx for idx, name in enumerate(emotion_classes)}

    # Collect all unique candidate concepts across all classes
    all_unique_concepts = []
    seen = set()
    for cand_list in class_to_candidates.values():
        for c in cand_list:
            if c not in seen:
                seen.add(c)
                all_unique_concepts.append(c)

    if not all_unique_concepts:
        return []

    # Stack concept embeddings
    emb_dim = next(iter(concept_embeddings_map.values())).shape[0]
    all_embs = np.zeros((len(all_unique_concepts), emb_dim), dtype=np.float32)
    for i, c in enumerate(all_unique_concepts):
        all_embs[i] = concept_embeddings_map[c]

    # Compute global discriminability scores for all candidates
    global_d_scores = compute_discriminability_scores(
        concept_embeddings=all_embs,
        sample_embeddings=sample_embeddings,
        class_labels=class_labels,
        num_classes=num_classes,
    )
    concept_to_d_score = {c: global_d_scores[i] for i, c in enumerate(all_unique_concepts)}

    final_selected: List[str] = []
    global_selected_set = set()

    for emotion in emotion_classes:
        candidates = class_to_candidates.get(emotion, [])
        if not candidates:
            continue

        # Filter out already selected concepts to ensure distinct class concepts
        valid_candidates = [c for c in candidates if c not in global_selected_set]
        if not valid_candidates:
            valid_candidates = candidates

        cand_embs = np.array([concept_embeddings_map[c] for c in valid_candidates], dtype=np.float32)
        d_scores = np.array([concept_to_d_score[c] for c in valid_candidates], dtype=np.float32)

        k = min(k_per_class, len(valid_candidates))
        selected_for_class = greedy_submodular_select(
            candidate_concepts=valid_candidates,
            candidate_embeddings=cand_embs,
            discriminability_scores=d_scores,
            k=k,
            alpha=alpha,
            beta=beta,
        )

        for c in selected_for_class:
            if c not in global_selected_set:
                global_selected_set.add(c)
                final_selected.append(c)

    return final_selected
