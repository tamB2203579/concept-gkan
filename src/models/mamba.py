"""Conversational Mamba (ConvMamba) with Concept Bottlenecks.

A biologically and psychologically grounded Dual-Track Selective State-Space Model (S6)
for Emotion Recognition in Conversations (ERC).

Theoretical Formulation:
  1. Multimodal Fusion: CrossGatedDomainFusion (Wav2Vec2 + BERT) -> h_local (D)
  2. Track A (Intra-Speaker SSM): Asynchronous state updates tracking emotional inertia
     per speaker without cross-speaker corruption.
  3. Track B (Inter-Speaker SSM): Chronological bidirectional selective scan tracking
     conversational contagion and interpersonal triggers.
  4. Adaptive Dynamic Cross-Gate: Fuses emotional inertia and partner contagion.
  5. Concept Space & LCG Alignment: Modality-Disentangled Concept Grounding (MDCB)
     followed by Latent Concept Graph (LCG) reasoning.
  6. Readout Head: Linear readout from concept bottleneck -> Emotion logits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.utils import to_dense_batch

from src.config import config
from src.models.fusion import CrossGatedDomainFusion
from src.models.graphs import LatentConceptGraph
from src.utils.concept_anchors import resolve_concept_partition


# 1. Pure PyTorch Native Selective State-Space Scan (S6)
class SelectiveStateSpaceScan(nn.Module):
    """Pure PyTorch vectorized Selective State-Space Model (S6).

    Discretizes continuous parameters (A, B) using input-dependent step-size Delta:
      Delta_t = softplus(Linear(x_t) + bias)
      A_bar_t = exp(Delta_t * A)
      B_bar_t = Delta_t * B_t
      h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
      y_t = C_t * h_t + D * x_t

    Runs in O(N) linear time without requiring external CUDA/C++ Ninja compilation.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        dt_rank: Optional[int] = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank or math.ceil(d_model / 16)

        # 1. Continuous A initialization via HiPPO (diagonal representation)
        # Stored as log(-A) for guaranteed stability (eigenvalues strictly negative)
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)
        self.a_log = nn.Parameter(torch.log(a))

        # 2. Skip parameter D
        self.d = nn.Parameter(torch.ones(d_model))

        # 3. Input-dependent projection for Delta (step size)
        self.dt_proj = nn.Linear(self.dt_rank, d_model, bias=True)

        # Initialize dt_proj bias to cover [dt_min, dt_max] smoothly
        dt = torch.exp(
            torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.weight.data.uniform_(-0.01, 0.01)

        # 4. Projections from input x -> (Delta_rank, B, C)
        self.x_proj = nn.Linear(d_model, self.dt_rank + 2 * d_state, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        """Vectorized selective scan over a sequence.

        Args:
            x: Input tensor of shape (B, T, d_model)
            mask: Optional boolean sequence mask of shape (B, T), True for valid turns
            reverse: If True, scans backward in time (prospective scanning)

        Returns:
            y: Output tensor of shape (B, T, d_model)
        """
        B, T, D = x.shape
        N = self.d_state

        if reverse:
            x = torch.flip(x, dims=[1])
            if mask is not None:
                mask = torch.flip(mask, dims=[1])

        # Input-dependent parameters: (B, T, dt_rank + 2*N)
        x_dbl = self.x_proj(x)
        delta_rank, b_proj, c_proj = torch.split(
            x_dbl, [self.dt_rank, N, N], dim=-1
        )

        # Delta: (B, T, D)
        delta = F.softplus(self.dt_proj(delta_rank))

        # Discretize continuous A: A_bar = exp(delta * A), shape (B, T, D, N)
        a_mat = -torch.exp(self.a_log.float())  # (D, N)
        delta_a = torch.exp(delta.unsqueeze(-1) * a_mat.unsqueeze(0).unsqueeze(0))

        # Discretize B: B_bar * x, shape (B, T, D, N)
        delta_b_x = (delta * x).unsqueeze(-1) * b_proj.unsqueeze(2)

        # C_proj: shape (B, T, 1, N)
        c_proj = c_proj.unsqueeze(2)

        # Sequential scan over T (highly optimized in pure PyTorch)
        h = torch.zeros(B, D, N, device=x.device, dtype=x.dtype)
        y_list: List[torch.Tensor] = []

        for t in range(T):
            da_t = delta_a[:, t]       # (B, D, N)
            dbx_t = delta_b_x[:, t]    # (B, D, N)
            c_t = c_proj[:, t]         # (B, 1, N)

            if mask is not None:
                m_t = mask[:, t].view(B, 1, 1).to(dtype=x.dtype)
                h = m_t * (da_t * h + dbx_t) + (1.0 - m_t) * h
            else:
                h = da_t * h + dbx_t

            y_t = (h * c_t).sum(dim=-1)  # (B, D)
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)  # (B, T, D)
        y = y + x * self.d.view(1, 1, D)

        if reverse:
            y = torch.flip(y, dims=[1])

        return y


# 2. Dual-Track Modules: Intra-Speaker (Inertia) & Inter-Speaker (Contagion)
class IntraSpeakerMambaTrack(nn.Module):
    """Track A: Intra-Speaker Emotional Inertia State-Space Track.

    Models how an individual speaker's emotional state evolves across their own
    turns without being contaminated by interlocutor interruptions.
    """

    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.ssm = SelectiveStateSpaceScan(d_model=d_model, d_state=d_state)

    def forward(
        self,
        x: torch.Tensor,
        speaker_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Scans each speaker's sequence of turns independently.

        Args:
            x: (B, T, D)
            speaker_ids: (B, T) with speaker labels (e.g. 0, 1)
            mask: (B, T) boolean sequence mask
        """
        B, T, D = x.shape
        out = torch.zeros_like(x)

        if mask is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=x.device)

        valid_speakers = speaker_ids[mask].unique().tolist()

        for spk in valid_speakers:
            spk_mask = mask & (speaker_ids == spk)
            if not spk_mask.any():
                continue

            y_spk = self.ssm(x, mask=spk_mask)
            out = torch.where(spk_mask.unsqueeze(-1), y_spk, out)

        return out


class InterSpeakerMambaTrack(nn.Module):
    """Track B: Inter-Speaker Conversational Contagion State-Space Track.

    Models chronological conversation flow and emotional contagion across all turns,
    optionally bidirectional (forward past context + backward prospective reaction).
    """

    def __init__(self, d_model: int, d_state: int = 16, bidirectional: bool = True):
        super().__init__()
        self.bidirectional = bidirectional
        self.ssm_fwd = SelectiveStateSpaceScan(d_model=d_model, d_state=d_state)
        if bidirectional:
            self.ssm_bwd = SelectiveStateSpaceScan(d_model=d_model, d_state=d_state)
            self.proj = nn.Linear(d_model * 2, d_model)
        else:
            self.ssm_bwd = None
            self.proj = None

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chronological selective scan over full dialogue."""
        y_fwd = self.ssm_fwd(x, mask=mask, reverse=False)
        if self.bidirectional and self.ssm_bwd is not None and self.proj is not None:
            y_bwd = self.ssm_bwd(x, mask=mask, reverse=True)
            return self.proj(torch.cat([y_fwd, y_bwd], dim=-1))
        return y_fwd


# 3. Conversational Mamba Layer & Multi-Layer Model
class ConversationalMambaLayer(nn.Module):
    """Single layer combining Dual-Track Mamba with Adaptive Dynamic Gating."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)

        self.norm = nn.LayerNorm(d_model)

        # 1. In-projection (projects to 2 * d_inner for SSM branch and gate branch)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 2. 1D Causal Depthwise Convolution for local conversational turn window
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        self.d_conv = d_conv

        # 3. Dual-Track State-Space Models
        self.track_self = IntraSpeakerMambaTrack(d_model=self.d_inner, d_state=d_state)
        self.track_cross = InterSpeakerMambaTrack(
            d_model=self.d_inner, d_state=d_state, bidirectional=bidirectional
        )

        # 4. Adaptive Dynamic Inertia-Interaction Gate
        self.gate_proj = nn.Linear(self.d_inner * 2, self.d_inner)

        # 5. Out-projection & Regularization
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        speaker_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through conversational Mamba block.

        Args:
            x: (B, T, D)
            speaker_ids: (B, T)
            mask: (B, T)
        """
        residual = x
        x_norm = self.norm(x)

        B, T, _ = x.shape
        xz = self.in_proj(x_norm)  # (B, T, 2 * d_inner)
        x_branch, z_gate = torch.split(xz, [self.d_inner, self.d_inner], dim=-1)

        # Depthwise 1D causal convolution: (B, d_inner, T)
        x_conv = x_branch.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :T]  # Truncate causal padding to length T
        x_conv = x_conv.transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Track A: Intra-Speaker Emotional Inertia
        h_self = self.track_self(x_conv, speaker_ids=speaker_ids, mask=mask)

        # Track B: Inter-Speaker Conversational Contagion
        h_cross = self.track_cross(x_conv, mask=mask)

        # Adaptive Inertia-Contagion Dynamic Cross-Gate
        cat_tracks = torch.cat([h_self, h_cross], dim=-1)
        gate_coeff = torch.sigmoid(self.gate_proj(cat_tracks))
        h_fused = gate_coeff * h_self + (1.0 - gate_coeff) * h_cross

        # Multiplicative gating with z_gate (SiLU branch)
        y = h_fused * F.silu(z_gate)

        # Out projection & residual
        out = self.out_proj(y)
        out = residual + self.dropout(out)

        if mask is not None:
            out = out * mask.unsqueeze(-1).to(dtype=out.dtype)

        return out


class ConversationalMambaModel(nn.Module):
    """Multi-layer stack of Conversational Mamba Layers."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            ConversationalMambaLayer(
                d_model=hidden_dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                bidirectional=bidirectional,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        speaker_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, speaker_ids=speaker_ids, mask=mask)
        return self.final_norm(x)


# 4. End-to-End Conversational Mamba Model with Concept Bottlenecks (ConvMamba)
class ConvMamba(nn.Module):
    """Conversational Mamba Network for Multimodal Emotion Recognition in Conversations.

    Replaces B-spline graph message passing with a Dual-Track Selective State-Space
    dynamical system (S6) while retaining 100% of the interpretable Concept Bottleneck
    Model (CBM), Latent Concept Graph (LCG), and counterfactual intervention engine.

    Pipeline:
      1. Node Init: CrossGatedDomainFusion (Wav2Vec2 audio + BERT text) -> h_local (D)
      2. Dialogue Modeling: Stacked Conversational Mamba Layers -> h_conv (D)
      3. Concept Grounding: Modality-Disentangled Concept Bottlenecks (MDCB)
      4. Structured Reasoning: Latent Concept Graph (LCG)
      5. Readout Head: Linear Classifier -> Emotion Logits
    """

    def __init__(
        self,
        node_dims: Dict[str, int] = {"utterance": 128},
        num_classes: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        n_concepts: int = 0,
        concept_dim: int = 768,
        concept_embeddings: Optional[torch.Tensor] = None,
        use_cbm: bool = True,
        audio_dim: int = 768,
        text_dim: int = 768,
        fusion_proj_dim: Optional[int] = None,
        num_bottleneck_tokens: Optional[int] = None,
        concept_partition: Optional[Union[List[int], Tuple[int, ...]]] = None,
        ablation: str = "none",
        **kwargs: Any,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.ablation = (ablation or "none").lower()
        if self.ablation not in {"none", "audio_only", "text_only"}:
            raise ValueError(
                f"Unknown ablation mode: '{self.ablation}'. Must be one of ['none', 'audio_only', 'text_only']"
            )

        if concept_embeddings is not None:
            n_concepts = int(concept_embeddings.shape[0])
        self.n_concepts = n_concepts
        self.use_cbm = use_cbm and (self.n_concepts > 0)

        nb_tokens = (
            num_bottleneck_tokens
            if num_bottleneck_tokens is not None
            else getattr(config, "FUSION_NUM_BOTTLENECK_TOKENS", 16)
        )

        if self.use_cbm and self.n_concepts > 0:
            self.concept_partition = resolve_concept_partition(
                self.n_concepts, partition=concept_partition
            )
        else:
            self.concept_partition = [self.n_concepts] if self.n_concepts > 0 else []
        self._last_fusion_aux: Optional[Dict[str, torch.Tensor]] = None

        # 1. Multimodal Fusion Engine
        if self.ablation == "audio_only":
            self.fusion = None
            self.ablation_proj = nn.Sequential(
                nn.Linear(audio_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.ablation == "text_only":
            self.fusion = None
            self.ablation_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.ablation_proj = None
            f_proj_dim = (
                fusion_proj_dim
                if fusion_proj_dim is not None
                else getattr(config, "FUSION_PROJ_DIM", 256)
            )
            self.fusion = CrossGatedDomainFusion(
                audio_dim=audio_dim,
                text_dim=text_dim,
                proj_dim=f_proj_dim,
                hidden_dim=hidden_dim,
                num_bottleneck_tokens=nb_tokens,
                dropout=dropout,
            )

        self.node_norm = nn.LayerNorm(hidden_dim)
        utt_dim = node_dims.get("utterance", hidden_dim)
        self.proj_utt = nn.Linear(utt_dim, hidden_dim) if utt_dim != hidden_dim else nn.Identity()

        # 2. Conversational Mamba Stack (Dual-Track Selective SSM)
        self.mamba = ConversationalMambaModel(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            bidirectional=bidirectional,
        )

        # 3. Latent Concept Graph (LCG) & Concept Anchors
        if self.use_cbm:
            if concept_embeddings is not None:
                concept_embeddings = concept_embeddings.float()
                if concept_embeddings.ndim == 3:
                    concept_embeddings = concept_embeddings.mean(dim=1)
                concept_dim = int(concept_embeddings.shape[1])
            else:
                concept_embeddings = torch.randn(n_concepts, concept_dim) * 0.02

            self.register_buffer("concept_embeddings", concept_embeddings)

            self.lcg = LatentConceptGraph(
                num_concepts=n_concepts,
                input_dim=concept_dim,
                hidden_dim=hidden_dim,
                num_layers=3,
                dropout=dropout,
                concept_embeddings=self.concept_embeddings,
            )
            self.concept_bias = nn.Parameter(torch.zeros(n_concepts))
            self.concept_temperature = nn.Parameter(torch.tensor(0.3))
            bottleneck_dim = n_concepts

            self.head_audio = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.head_text = nn.Linear(hidden_dim, hidden_dim, bias=False)
            nn.init.orthogonal_(self.head_audio.weight)
            nn.init.orthogonal_(self.head_text.weight)

            priv_dim = getattr(self.fusion, "priv_dim", hidden_dim)
            self.proj_concept_audio = nn.Linear(priv_dim, hidden_dim, bias=False)
            self.proj_concept_text = nn.Linear(priv_dim, hidden_dim, bias=False)
            nn.init.orthogonal_(self.proj_concept_audio.weight)
            nn.init.orthogonal_(self.proj_concept_text.weight)
        else:
            self.register_buffer("concept_embeddings", torch.empty(0))
            self.lcg = None
            self.concept_bias = None
            self.head_audio = None
            self.head_text = None
            self.proj_concept_audio = None
            self.proj_concept_text = None
            bottleneck_dim = hidden_dim

        # 4. Classifier Readout Head & Regularization
        self.feat_dropout = nn.Dropout(dropout)
        self.cbm_dropout = nn.Dropout(dropout)
        if self.use_cbm:
            self.readout = nn.Linear(bottleneck_dim, num_classes)
        else:
            self.readout = nn.Sequential(
                nn.LayerNorm(bottleneck_dim),
                nn.Dropout(dropout),
                nn.Linear(bottleneck_dim, num_classes),
            )

    def _project(self, data: HeteroData) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project raw multimodal tokens into local utterance vectors h_local."""
        if "utterance" not in data.node_types:
            raise RuntimeError("No utterance nodes found in dialogue data")

        utt_store = data["utterance"]
        audio_mask = getattr(utt_store, "audio_mask", None)
        text_mask = getattr(utt_store, "text_mask", None)

        audio_raw = self.feat_dropout(utt_store.audio_x)
        text_raw = self.feat_dropout(utt_store.text_x)

        if self.ablation == "audio_only":
            x_a = audio_raw
            if x_a.ndim == 3:
                if audio_mask is not None:
                    pad_mask = audio_mask if audio_mask.dtype == torch.bool else (audio_mask == 0)
                    valid = (~pad_mask).unsqueeze(-1).float()
                    pooled = (x_a * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
                else:
                    pooled = x_a.mean(dim=1)
            else:
                pooled = x_a
            fused = self.ablation_proj(pooled)
            self._last_fusion_aux = None
        elif self.ablation == "text_only":
            x_t = text_raw
            if x_t.ndim == 3:
                if text_mask is not None:
                    pad_mask = text_mask if text_mask.dtype == torch.bool else (text_mask == 0)
                    valid = (~pad_mask).unsqueeze(-1).float()
                    pooled = (x_t * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
                else:
                    pooled = x_t.mean(dim=1)
            else:
                pooled = x_t
            fused = self.ablation_proj(pooled)
            self._last_fusion_aux = None
        else:
            res_fusion = self.fusion(
                audio_raw,
                text_raw,
                audio_mask=audio_mask,
                text_mask=text_mask,
            )
            if isinstance(res_fusion, tuple):
                fused, fusion_aux = res_fusion
            else:
                fused = res_fusion
                fusion_aux = getattr(self.fusion, "last_aux", None)
            self._last_fusion_aux = fusion_aux

        h_feat = fused if fused.size(-1) == self.hidden_dim else self.proj_utt(fused)
        h_local = self.node_norm(h_feat)

        # Batch indices and speaker IDs
        batch_vec = getattr(utt_store, "batch", None)
        if batch_vec is None:
            batch_vec = torch.zeros(h_local.size(0), dtype=torch.long, device=h_local.device)

        speaker_ids = getattr(utt_store, "speaker_ids", None)
        if speaker_ids is None:
            speaker_ids = torch.zeros(h_local.size(0), dtype=torch.long, device=h_local.device)

        return h_local, batch_vec, speaker_ids

    def forward(
        self,
        data: HeteroData,
        return_dict: bool = False,
        concept_interventions: Optional[Dict[int, float]] = None,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """End-to-End ConvMamba Forward Pass."""
        # 1. Project node features with Multimodal Fusion -> h_local
        h_local, batch_vec, speaker_ids = self._project(data)

        # 2. Vectorized Conversational Mamba Scanning
        h_dense, mask = to_dense_batch(h_local, batch_vec)
        spk_dense, _ = to_dense_batch(speaker_ids, batch_vec)

        # Scan dialogues through Dual-Track Mamba
        h_conv_dense = self.mamba(h_dense, speaker_ids=spk_dense, mask=mask)

        # Flatten back to packed PyG utterance order: (N_total, D)
        h_conv = h_conv_dense[mask]

        # 3. Modality-Disentangled Concept Grounding & LCG Reasoning
        lcg_out = None
        v_act = None
        v_shared = None
        v_audio = None
        v_text = None
        c_final = None
        z_g = None
        concept_logits_pre = None
        concept_logits_post = None
        v_act_initial = None

        if self.use_cbm and self.lcg is not None and self.n_concepts > 0:
            v_emb_0 = self.lcg.concept_proj(self.concept_embeddings)

            if self.head_audio is not None:
                if (
                    len(self.concept_partition) != 2
                    or sum(self.concept_partition) != self.n_concepts
                ):
                    self.concept_partition = resolve_concept_partition(
                        self.n_concepts, partition=self.concept_partition
                    )

                ka, kt = self.concept_partition
                v_emb_a = v_emb_0[:ka]
                v_emb_t = v_emb_0[ka : ka + kt]

                bias_a = self.concept_bias[:ka] if self.concept_bias is not None else 0.0
                bias_t = (
                    self.concept_bias[ka : ka + kt]
                    if self.concept_bias is not None
                    else 0.0
                )

                h_a = self.head_audio(h_conv)
                h_t = self.head_text(h_conv)

                if self._last_fusion_aux is not None:
                    f_audio = self._last_fusion_aux.get("eps_a_refined")
                    f_text = self._last_fusion_aux.get("eps_t_refined")

                    if f_audio is not None and self.proj_concept_audio is not None:
                        h_a = h_a + self.proj_concept_audio(f_audio)
                    if f_text is not None and self.proj_concept_text is not None:
                        h_t = h_t + self.proj_concept_text(f_text)

                norm_a = F.normalize(h_a, p=2, dim=-1)
                norm_t = F.normalize(h_t, p=2, dim=-1)
                norm_emb_a = F.normalize(v_emb_a, p=2, dim=-1)
                norm_emb_t = F.normalize(v_emb_t, p=2, dim=-1)

                temp = self.concept_temperature.clamp(min=0.05, max=1.0)
                sim_a = (torch.matmul(norm_a, norm_emb_a.t()) + bias_a) / temp
                sim_t = (torch.matmul(norm_t, norm_emb_t.t()) + bias_t) / temp

                v_act = torch.cat([sim_a, sim_t], dim=-1)
                v_act_initial = v_act.clone()
                v_audio = sim_a
                v_text = sim_t
            else:
                v_act = torch.matmul(h_conv, v_emb_0.t()) + self.concept_bias
                v_act_initial = v_act.clone()

            # Optional Concept Interventions (Counterfactual Analysis)
            if concept_interventions:
                for c_idx, target_val in concept_interventions.items():
                    if 0 <= c_idx < self.n_concepts:
                        v_act[:, c_idx] = float(target_val)

            # LCG Cross-Concept Relational Reasoning
            lcg_res = self.lcg(v_act, concept_embeddings=self.concept_embeddings)
            if isinstance(lcg_res, dict):
                c_final = lcg_res.get("c_final", v_act)
                z_g = lcg_res.get("z_g", None)
                concept_logits_post = lcg_res.get("v_act", None)
            else:
                c_final = lcg_res

            lcg_out = c_final
            c_dropped = self.cbm_dropout(c_final)
            logits = self.readout(c_dropped)
        else:
            logits = self.readout(h_conv)

        if not return_dict:
            return logits

        return {
            "logits": logits,
            "h_local": h_local,
            "h_conv": h_conv,
            "lcg_out": lcg_out,
            "v_act": v_act,
            "v_act_initial": v_act_initial,
            "v_shared": v_shared,
            "v_audio": v_audio,
            "v_text": v_text,
            "c_final": c_final,
            "z_g": z_g,
            "concept_logits_pre": concept_logits_pre,
            "concept_logits_post": concept_logits_post,
            "fusion_aux": self._last_fusion_aux,
        }
