from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from src.config import config, DATASET_PRESETS
from src.utils.data_io import load_utterance_meta


class ConversationalGraph:
    """Builder for per-dialogue conversation graphs built dynamically in-memory.

    Each HeteroData produced carries:
      - vertex features: utterance.audio_x, utterance.text_x, speaker_ids
      - sparse dialogue structure: ``("utterance", "semantic", "utterance").edge_index``
        (static windowed neighbour edges) and ``edge_pos`` (window position in [0, w)),
        so no dense N x N adjacency is ever materialized.
      - metadata: emotion_labels, utt_ids, dialog_id

    Edge weights and chronological turn trajectories are computed at runtime in
    ConvMamba from conversational turn sequence and speaker IDs.
    """

    def __init__(
        self,
        manifest_path: Optional[Path] = None,
        text_manifest: Optional[Path] = None,
        emotion_map: Optional[Dict[str, int]] = None,
        audio_raw_path: Optional[Path] = None,
        text_raw_path: Optional[Path] = None,
        audio_mask_path: Optional[Path] = None,
        text_mask_path: Optional[Path] = None,
        features_dir: Optional[Path] = None,
        dataset_name: Optional[str] = None,
        window_past: Optional[int] = None,
        window_future: Optional[int] = None,
    ):
        self.dataset_name = dataset_name or config.DATASET_NAME
        self.manifest_path = manifest_path or text_manifest or config.get_audio_manifest(self.dataset_name)
        preset = DATASET_PRESETS.get(self.dataset_name, DATASET_PRESETS.get("iemocap", {}))
        self.emotion_map = emotion_map if emotion_map is not None else dict(preset.get("emotion_map", config.EMOTION_MAP))
        self.audio_raw_path = audio_raw_path
        self.text_raw_path = text_raw_path
        self.audio_mask_path = audio_mask_path
        self.text_mask_path = text_mask_path
        self.features_dir = Path(features_dir) if features_dir else None
        self.window_past = int(window_past if window_past is not None else getattr(config, "SEM_WINDOW_PAST", 4))
        self.window_future = int(window_future if window_future is not None else getattr(config, "SEM_WINDOW_FUTURE", 4))

    def _get_raw_features(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Load raw audio and text features and optional padding masks for multimodal fusion."""
        d_name = self.dataset_name or config.DATASET_NAME
        feat_dir = self.features_dir or config.FEATURES_DIR

        if self.audio_raw_path:
            a_path = Path(self.audio_raw_path)
        else:
            a_path = feat_dir / f"{d_name}_audio_raw.npy"

        if self.text_raw_path:
            t_path = Path(self.text_raw_path)
        else:
            t_path = feat_dir / f"{d_name}_text_raw.npy"

        if not a_path.is_file():
            raise FileNotFoundError(f"Audio raw features not found at {a_path}. Run extract-features first.")
        if not t_path.is_file():
            raise FileNotFoundError(f"Text raw features not found at {t_path}. Run extract-features first.")

        a_arr = np.load(str(a_path), mmap_mode="r").astype(np.float32)
        t_arr = np.load(str(t_path), mmap_mode="r").astype(np.float32)

        # Flatten if an extra singleton dimension exists
        if a_arr.ndim == 3 and a_arr.shape[1] == 1:
            a_arr = a_arr.squeeze(1)
        if t_arr.ndim == 3 and t_arr.shape[1] == 1:
            t_arr = t_arr.squeeze(1)

        # Optional mask files (check explicit path -> check co-located mask -> check feat_dir)
        if self.audio_mask_path:
            a_mask_path = Path(self.audio_mask_path)
        else:
            cand_a_mask = a_path.parent / a_path.name.replace("audio_raw", "audio_mask")
            a_mask_path = cand_a_mask if cand_a_mask.is_file() else (feat_dir / f"{d_name}_audio_mask.npy")

        if self.text_mask_path:
            t_mask_path = Path(self.text_mask_path)
        else:
            cand_t_mask = t_path.parent / t_path.name.replace("text_raw", "text_mask")
            t_mask_path = cand_t_mask if cand_t_mask.is_file() else (feat_dir / f"{d_name}_text_mask.npy")

        a_mask = np.load(str(a_mask_path), mmap_mode="r").astype(np.uint8) if a_mask_path.is_file() else None
        t_mask = np.load(str(t_mask_path), mmap_mode="r").astype(np.uint8) if t_mask_path.is_file() else None

        return a_arr, t_arr, a_mask, t_mask

    def _build_window_edges(self, num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build static windowed dialogue edges as a sparse COO edge list.

        For every centre utterance ``i`` and offset ``o in [-p, f]`` with a valid
        neighbour ``j = i + o``, emits an edge ``source=j -> target=i`` tagged with its
        window position ``pos = o + p in [0, w)``. Cost is O(N * w) ints, never N x N.
        """
        n = int(num_nodes)
        w = self.window_past + self.window_future + 1
        if n <= 0:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )

        centers = torch.arange(n, dtype=torch.long).unsqueeze(1)  # [N, 1]
        offsets = torch.arange(-self.window_past, self.window_future + 1, dtype=torch.long).unsqueeze(0)  # [1, w]
        positions = torch.arange(w, dtype=torch.long).unsqueeze(0).expand(n, -1)  # [N, w]

        neighbors = centers + offsets  # [N, w]
        valid = (neighbors >= 0) & (neighbors < n)  # [N, w]

        dst = centers.expand(n, w)[valid]  # target centre i
        src = neighbors[valid]  # source neighbour j
        pos = positions[valid]  # window position

        edge_index = torch.stack([src, dst], dim=0)  # [2, E]
        return edge_index, pos

    def build(self) -> List[HeteroData]:
        """Build lightweight dialogue graphs on-the-fly directly in-memory."""
        meta = load_utterance_meta(self.manifest_path)
        audio_all, text_all, audio_mask_all, text_mask_all = self._get_raw_features()

        if len(meta) != audio_all.shape[0] or len(meta) != text_all.shape[0]:
            raise ValueError(
                f"Mismatch: manifest has {len(meta)} utterances, but audio has {audio_all.shape[0]} and text has {text_all.shape[0]}"
            )

        meta_reset = meta.reset_index()
        meta_reset["_dialog_key"] = (
            meta_reset["session"].astype(str) + "/" + meta_reset["dialog"].astype(str)
        )

        emotion_map = self.emotion_map if self.emotion_map is not None else dict(config.EMOTION_MAP)

        all_graphs: List[HeteroData] = []
        for dialog_key in sorted(meta_reset["_dialog_key"].unique()):
            idx_df = meta_reset[meta_reset["_dialog_key"] == dialog_key]
            indices = torch.from_numpy(idx_df.index.values.copy())

            speakers = np.asarray(idx_df["speaker"].values)
            unique_spks = list(np.unique(speakers))
            spk_ids = torch.tensor([unique_spks.index(s) for s in speakers], dtype=torch.long)

            # Labels
            default_label = len(emotion_map) - 1
            label_tensor = torch.tensor(
                [emotion_map.get(str(e), default_label) for e in idx_df["emotion"].values],
                dtype=torch.long,
            )

            idx_np = indices.numpy()
            h = HeteroData()
            h["utterance"].audio_x = torch.from_numpy(np.asarray(audio_all[idx_np], dtype=np.float32))
            h["utterance"].text_x = torch.from_numpy(np.asarray(text_all[idx_np], dtype=np.float32))
            if audio_mask_all is not None:
                h["utterance"].audio_mask = torch.from_numpy(np.asarray(audio_mask_all[idx_np], dtype=np.uint8))
            if text_mask_all is not None:
                h["utterance"].text_mask = torch.from_numpy(np.asarray(text_mask_all[idx_np], dtype=np.uint8))
            h["utterance"].speaker_ids = spk_ids
            h["utterance"].num_nodes = len(idx_df)

            h.utt_ids = (
                idx_df["utt_id"].tolist()
                if "utt_id" in idx_df.columns
                else idx_df.index.tolist()
            )
            h.emotion_labels = label_tensor
            h.dialog_id = dialog_key

            # Static sparse windowed dialogue structure (no dense adjacency)
            edge_index, edge_pos = self._build_window_edges(len(idx_df))
            edge_store = h["utterance", "semantic", "utterance"]
            edge_store.edge_index = edge_index
            edge_store.edge_pos = edge_pos

            all_graphs.append(h)

        return all_graphs


class LatentConceptGraphLayer(nn.Module):
    """Single Layer of the Multi-Layer Latent Concept Graph (LCG).

    Paper-Faithful Graph CBM Formulation:
      V_emb^l = σ( Â^l [ V_act^{l-1} ⊙ V_emb^{l-1} ] )
      V_act^l = σ( Â^l · V_act^{l-1} )

    Where:
      Â^l = D̃^{-1/2} (A^l + I) D̃^{-1/2} with learnable signed adjacency A^l.
    """

    def __init__(
        self,
        num_concepts: int,
        hidden_dim: int,
        dropout: float = 0.1,
        prior_adj: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_concepts = num_concepts

        # 1. Learnable Signed Adjacency Matrix A^l
        self.raw_adj = nn.Parameter(torch.randn(num_concepts, num_concepts) * 0.01)

        # 2. Prior Adjacency & Gating (if external prior provided)
        if prior_adj is not None:
            self.register_buffer("prior_adj", prior_adj.float())
            self.prior_gate = nn.Parameter(torch.tensor(0.0))  # sigmoid(0.0) = 0.5
        else:
            self.prior_adj = None
            self.prior_gate = None

        # 3. Activation functions, dropout, and residual gating
        self.act_emb = nn.ReLU()
        self.act_act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        # Learnable residual gate gamma in (0, 1) initialized to sigmoid(0.0) = 0.5
        # Ensures concept activations retain intrinsic evidence and prevents over-smoothing
        self.gamma_gate = nn.Parameter(torch.tensor(0.0))

    def get_renormalized_adj(self, eps: float = 1e-8) -> torch.Tensor:
        r"""Compute Kipf Renormalized Adjacency Matrix \hat{A}^l = D^{-1/2} \tilde{A} D^{-1/2}."""
        if self.prior_adj is not None and self.prior_gate is not None:
            g = torch.sigmoid(self.prior_gate)
            base_adj = g * self.prior_adj + (1.0 - g) * self.raw_adj
        else:
            base_adj = self.raw_adj

        adj_tilde = base_adj + torch.eye(self.num_concepts, device=self.raw_adj.device)

        # Degree matrix D_tilde (sum over row / out-degree) with absolute value clamp for signed adj
        deg = torch.sum(torch.abs(adj_tilde), dim=1)  # (K,)
        deg_inv_sqrt = torch.pow(deg.clamp(min=eps), -0.5)  # (K,)
        deg_mat_inv_sqrt = torch.diag(deg_inv_sqrt)  # (K, K)

        # Symmetric normalization: D^{-1/2} \tilde{A} D^{-1/2}
        adj_hat = deg_mat_inv_sqrt @ adj_tilde @ deg_mat_inv_sqrt
        return adj_hat

    def forward(
        self,
        v_emb: torch.Tensor,
        v_act: torch.Tensor,
        return_logits: bool = False,
    ):
        """Forward pass of a single LCG layer with residual connection.

        Args:
            v_emb: (B, K, D) Current concept representations.
            v_act: (B, K, 1) Concept activation scores.

        Returns:
            v_emb_next: (B, K, D) Updated concept representations.
            v_act_next: (B, K, 1) Updated concept activations.
        """
        is_single = v_emb.dim() == 2
        if is_single:
            v_emb = v_emb.unsqueeze(0)
            v_act = v_act.unsqueeze(0)

        # 1. Kipf Renormalized Adjacency Matrix (K, K)
        adj_hat = self.get_renormalized_adj()

        # 2. Dynamic Gating: V_act ⊙ V_emb
        gated_emb = v_act * v_emb  # (B, K, D)

        # 3. Message Passing over concept graph
        mp_emb = torch.einsum("kj,bjd->bkd", adj_hat, gated_emb)
        mp_act = torch.einsum("kj,bjd->bkd", adj_hat, v_act)

        # 4. Residual Updates: V^l = (1 - gamma) * V^{l-1} + gamma * σ(Â^l · V^{l-1})
        gamma = torch.sigmoid(self.gamma_gate)
        v_emb_update = self.dropout(self.act_emb(mp_emb))
        v_act_update = self.dropout(self.act_act(mp_act))

        v_emb_next = (1.0 - gamma) * v_emb + gamma * v_emb_update
        v_act_next = (1.0 - gamma) * v_act + gamma * v_act_update

        if is_single:
            v_emb_next = v_emb_next.squeeze(0)
            v_act_next = v_act_next.squeeze(0)
            mp_act = mp_act.squeeze(0)

        if return_logits:
            return v_emb_next, v_act_next, mp_act
        return v_emb_next, v_act_next


class LatentConceptGraph(nn.Module):
    """Multi-Layer Latent Concept Graph (LCG) Module.

    Stacks L layers of LatentConceptGraphLayer with Activation-Weighted Pooling for z_g.
    """

    def __init__(
        self,
        num_concepts: int = 39,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        concept_embeddings: Optional[torch.Tensor] = None,
        prior_adj: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if concept_embeddings is not None and hasattr(concept_embeddings, "shape") and len(concept_embeddings.shape) > 1:
            input_dim = int(concept_embeddings.shape[1])

        self.num_concepts = num_concepts

        # Concept embedding projection (maps raw BGE concept vectors to hidden_dim)
        if input_dim != hidden_dim:
            self.concept_proj = nn.Linear(input_dim, hidden_dim, bias=False)
            nn.init.orthogonal_(self.concept_proj.weight)
        else:
            self.concept_proj = nn.Identity()

        # Initial Concept semantic embeddings V_emb^0
        if concept_embeddings is not None:
            if concept_embeddings.shape[0] != num_concepts:
                raise ValueError(
                    f"concept_embeddings count {concept_embeddings.shape[0]} != num_concepts {num_concepts}"
                )
            self.register_buffer("init_concept_emb", concept_embeddings.float())
        else:
            self.init_concept_emb = nn.Parameter(
                torch.randn(num_concepts, input_dim) * 0.02
            )

        # Stack L layers (each with learnable random Gaussian adjacency A^l)
        self.layers = nn.ModuleList([
            LatentConceptGraphLayer(
                num_concepts=num_concepts,
                hidden_dim=hidden_dim,
                dropout=dropout,
                prior_adj=prior_adj,
            )
            for _ in range(num_layers)
        ])

    def _get_sparsity_loss(self) -> torch.Tensor:
        """Compute L1 sparsity loss across all layer adjacency matrices."""
        loss = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.layers:
            loss = loss + torch.sum(torch.abs(layer.raw_adj))
        return loss

    def forward(
        self,
        concept_activations: torch.Tensor,
        concept_embeddings: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> Dict[str, Any]:
        """Forward pass through the Multi-Layer Latent Concept Graph.

        Args:
            concept_activations: (B, K) or (K,) Concept activations v_act^0.
            concept_embeddings: Optional (K, D_in) override for concept embeddings.

        Returns:
            Dict containing:
              - c_final: (B, K) Final LCG-updated activations c̃ = V_act^L.
              - z_g: (B, D) Activation-weighted concept graph embedding.
              - z_concept: alias for z_g.
              - v_emb: (B, K, D) Final concept embeddings V_emb^L.
              - v_act: (B, K) Final concept activations (same as c_final).
              - adj_matrices: List of per-layer renormalized adjacency matrices.
              - adj_merged: Merged adjacency matrix.
              - sparsity_loss: L1 regularization loss on raw_adj.
        """
        is_single = concept_activations.dim() == 1
        if is_single:
            concept_activations = concept_activations.unsqueeze(0)  # (1, K)

        B, K = concept_activations.shape
        if K != self.num_concepts:
            raise ValueError(f"Activation columns {K} != expected num_concepts {self.num_concepts}")

        # 1. Initialize V_emb^0: (B, K, hidden_dim)
        raw_emb = concept_embeddings if concept_embeddings is not None else self.init_concept_emb
        v_emb_0 = self.concept_proj(raw_emb)  # (K, hidden_dim)
        v_emb_0 = v_emb_0.unsqueeze(0).expand(B, -1, -1)  # (B, K, hidden_dim)
        v_emb = v_emb_0.clone()

        # 2. Initialize V_act^0: (B, K, 1)
        v_act = concept_activations.unsqueeze(-1).float()

        # 3. Message Passing through L layers
        adj_matrices = []
        post_logits = None
        for layer_idx, layer in enumerate(self.layers):
            adj_matrices.append(layer.get_renormalized_adj())
            if return_logits and layer_idx == len(self.layers) - 1:
                v_emb, v_act, post_logits = layer(v_emb, v_act, return_logits=True)
            else:
                v_emb, v_act = layer(v_emb, v_act)

        # 4. Activation-Weighted Concept Pooling:
        #    w_k = c̃_k / (∑_j c̃_j + ε)
        #    z_g = ∑_k w_k · V_emb^L[k]
        c_final = v_act.squeeze(-1)  # (B, K)
        weights = v_act / (torch.sum(v_act, dim=1, keepdim=True) + 1e-6)  # (B, K, 1)
        z_g = torch.sum(weights * v_emb, dim=1)                            # (B, D)
        z_concept = z_g

        # 5. Merged adjacency & sparsity
        adj_merged = torch.stack(adj_matrices, dim=0).mean(dim=0)
        sparsity_loss = self._get_sparsity_loss()

        v_act_initial = concept_activations.clone()
        if is_single:
            c_final = c_final.squeeze(0)
            z_concept = z_concept.squeeze(0)
            z_g = z_g.squeeze(0)
            v_emb = v_emb.squeeze(0)
            v_act_ret = c_final
            v_act_initial_ret = v_act_initial.squeeze(0)
        else:
            v_act_ret = c_final
            v_act_initial_ret = v_act_initial

        result = {
            "c_final": c_final,
            "v_act_initial": v_act_initial_ret,
            "z_g": z_g,
            "z_concept": z_concept,
            "v_emb": v_emb,
            "v_act": v_act_ret,
            "adj_matrices": adj_matrices,
            "adj_merged": adj_merged,
            "sparsity_loss": sparsity_loss,
        }
        if return_logits:
            if post_logits is None:
                raise ValueError("Post-graph logits require at least one LCG layer")
            post_logits = post_logits.squeeze(-1)
            result["concept_logits_post"] = post_logits.squeeze(0) if is_single else post_logits
        return result
