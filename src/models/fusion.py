from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.config import config


class SelfAttentionTransformerLayer(nn.Module):
    """Self-Attention Transformer (SAT) Block.

    Provides intra-stream contextual reasoning with Pre-LayerNorm,
    Multi-Head Self-Attention, Feed-Forward Network, and residual connections:
        X' = LN(X + Dropout(MHA(X)))
        Y  = LN(X' + Dropout(FFN(X')))
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        ffn_ratio: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        # Add & Norm after attention
        self.norm1 = nn.LayerNorm(dim)

        # Feed forward network
        ffn_dim = dim * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )

        # Add & Norm after FFN
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. Self-attention
        attn_out, _ = self.attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.drop(attn_out))

        # 2. Feed forward
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.drop(ffn_out))

        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        return x


class AttentionBottleneck(nn.Module):
    """Multimodal Attention Bottleneck.

    Employs a condensed set of k learnable latent tokens tau to mediate cross-modal attention:
      1. tau' = LayerNorm(tau + Dropout(CrossAttn(Q=tau, K=context, V=context)))
      2. x_cross = LayerNorm(x_sat + Dropout(CrossAttn(Q=x_sat, K=tau', V=tau')))
    """

    def __init__(
        self,
        dim: int,
        num_tokens: int = 16,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Learnable latent bottleneck tokens tau (Google DeepMind Attention Bottleneck)
        self.latent_tokens = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)

        # Cross-Attention 1: Distill context into bottleneck tokens (Q=tau, K=context, V=context)
        self.attn_distill = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_distill = nn.LayerNorm(dim)

        # Cross-Attention 2: Primary stream queries distilled bottleneck tokens (Q=x_sat, K=tau', V=tau')
        self.attn_query = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_sat: torch.Tensor,
        context: torch.Tensor,
        context_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b_sz = x_sat.size(0)
        tau = self.latent_tokens.expand(b_sz, -1, -1)

        # 1. Distill context into bottleneck latent tokens tau'
        tau_prime, _ = self.attn_distill(
            query=tau,
            key=context,
            value=context,
            key_padding_mask=context_padding_mask,
            need_weights=False,
        )
        tau_prime = self.norm_distill(tau + self.dropout(tau_prime))

        # 2. Target stream queries distilled bottleneck tokens
        x_cross_delta, _ = self.attn_query(
            query=x_sat,
            key=tau_prime,
            value=tau_prime,
            need_weights=False,
        )
        x_cross_delta = self.dropout(x_cross_delta)
        return x_cross_delta


class AdaptiveCrossModalGate(nn.Module):
    """Adaptive Cross-Modal Injection / Retention Gate.

    Computes an element-wise cross-modal retention/injection gate g in (0, 1):
      g = sigmoid(W_gate [x_sat; x_cross_delta] + b_gate)
      out = LayerNorm(x_sat + (1.0 - g) * dropout(x_cross_delta))
    where:
      - x_sat: intra-modal representation of primary modality after SAT.
      - x_cross_delta: cross-modal update queried from latent bottleneck tokens.
      - (1 - g): adaptive injection ratio controlling cross-modal information flow.
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_sat: torch.Tensor, x_cross_delta: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([x_sat, x_cross_delta], dim=-1)
        g = self.gate_net(cat)
        injected = x_sat + (1.0 - g) * self.dropout(x_cross_delta)
        return self.norm(injected)


class BottleneckCrossAttentionModule(nn.Module):
    """Bottleneck Cross-Attention Module (BCAM) with SAT Backbone and Adaptive Cross-Modal Gate.

    Consists of:
      1. SAT layer at the front to process primary input signal: x_sat = SAT(x)
      2. Attention Bottleneck cross-attention to distill context: x_cross_delta = AttentionBottleneck(x_sat, context)
      3. Adaptive Cross-Modal Gate for single-residual injection: out = Gate(x_sat, x_cross_delta)
    """

    def __init__(
        self,
        dim: int,
        num_tokens: int = 16,
        num_heads: int = 4,
        ffn_ratio: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 1. SAT front layer to process input signal
        self.sat = SelfAttentionTransformerLayer(
            dim=dim, num_heads=num_heads, ffn_ratio=ffn_ratio, dropout=dropout
        )

        # 2. Attention Bottleneck Cross-Attention
        self.bottleneck_attn = AttentionBottleneck(
            dim=dim, num_tokens=num_tokens, num_heads=num_heads, dropout=dropout
        )

        # 3. Adaptive Cross-Modal Gate
        self.gate = AdaptiveCrossModalGate(dim=dim, dropout=dropout)
        self.forget_gate = self.gate

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        context_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx = context if context is not None else x
        ctx_mask = context_padding_mask if (context is not None and context_padding_mask is not None) else (key_padding_mask if context is None else None)

        # 1. SAT front layer processes the primary input signal
        x_sat = self.sat(x, key_padding_mask=key_padding_mask)

        # 2. Bottleneck Cross-Attention with the other modality context
        x_cross_delta = self.bottleneck_attn(x_sat, context=ctx, context_padding_mask=ctx_mask)

        # 3. Adaptive Cross-Modal Gate fusion
        out = self.gate(x_sat, x_cross_delta)

        if key_padding_mask is not None:
            out = out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        return out


class Conv1DProjector(nn.Module):
    """1D Temporal Convolutional Projector.

    Maps sequence features [B, T, in_dim] -> [B, T', out_dim], with optional
    temporal downsampling via stride while mixing each position with its local neighbours.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_dim, out_dim, kernel_size=kernel_size, padding=padding
        )
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: [B, T, D] -> transpose for Conv1d [B, D, T]
        h = self.conv(x.transpose(1, 2))
        h = h.transpose(1, 2)  # [B, T', out_dim]
        h = self.drop(self.act(self.norm(h)))

        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        return h, pad_mask


class CrossGatedDomainFusion(nn.Module):
    """Unified Cross-Gated Domain-Separated Bottleneck Fusion (CG-DSBF) for 3D sequence representations.

    Primary multimodal fusion architecture unifying:
      1. Modality Projection: Conv1D projection for audio [B, T_a, D_a] and text [B, T_t, D_t] to common proj_dim.
      2. Invariant Domain: Shared subspace projections (pi_a, pi_t) concatenated as 3D sequence pi_seq [B, T_a+T_t, inv_dim].
      3. Private Domain: Direct modality projections refined through Audio-Text BCAM -> eps_a_bar, eps_t_bar.
      4. Invariant Cross-Attention: eps_a_bar and eps_t_bar individually query Invariant pi_seq through BCAM -> v_audio, v_text.
      5. Post-Synthesis: Stacking common and private modality representations M = [h_l^c, h_a^c, h_l^p, h_a^p] in R^(4 x d_h) -> Multi-head Self-Attention M_bar -> Joint-vector concatenation h^out in R^(4*d_h) -> projection to h_fused [B, hidden_dim].

    Args:
        audio_dim: Raw audio feature dimension.
        text_dim: Raw text feature dimension.
        proj_dim: Common projection dimension d_k.
        hidden_dim: Fused output dimension.
        inv_dim: Invariant shared subspace dimension.
        priv_dim: Private modality subspace dimension.
        num_bottleneck_tokens: Number of learnable latent bottleneck tokens.
        num_heads: Cross-attention heads.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        audio_dim: int = 768,
        text_dim: int = 768,
        proj_dim: int = 128,
        hidden_dim: int = 128,
        inv_dim: Optional[int] = None,
        priv_dim: Optional[int] = None,
        num_bottleneck_tokens: int = 16,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        proj_dim = proj_dim if proj_dim is not None else getattr(config, "FUSION_PROJ_DIM", 128)
        num_bottleneck_tokens = num_bottleneck_tokens if num_bottleneck_tokens is not None else getattr(config, "FUSION_NUM_BOTTLENECK_TOKENS", 16)

        inv_dim = inv_dim if inv_dim is not None else hidden_dim
        priv_dim = priv_dim if priv_dim is not None else hidden_dim

        self.hidden_dim = hidden_dim
        self.inv_dim = inv_dim
        self.priv_dim = priv_dim

        # 1. Modality Input Projectors (fixed strides: audio=2 to halve 200-frame sequence, text=1)
        self.proj_audio = Conv1DProjector(
            in_dim=audio_dim,
            out_dim=proj_dim,
            kernel_size=3,
            padding=1,
            dropout=dropout,
        )
        self.proj_text = Conv1DProjector(
            in_dim=text_dim,
            out_dim=proj_dim,
            kernel_size=3,
            padding=1,
            dropout=dropout,
        )

        # 2. Invariant Shared Subspace Encoder
        self.proj_inv = nn.Sequential(
            nn.Linear(proj_dim, inv_dim),
            nn.LayerNorm(inv_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inv_dim, inv_dim),
            nn.LayerNorm(inv_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 3. Modality-Private Subspace Encoders (Audio & Text)
        self.proj_priv_a = nn.Sequential(
            nn.Linear(proj_dim, priv_dim),
            nn.LayerNorm(priv_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_priv_t = nn.Sequential(
            nn.Linear(proj_dim, priv_dim),
            nn.LayerNorm(priv_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 4. Bottleneck Cross-Attention Modules (SAT + Bottleneck Adapter)
        # 4a. Private Audio-Text Cross-Attention (dim=priv_dim)
        self.bcam_audio = BottleneckCrossAttentionModule(
            dim=priv_dim, num_tokens=num_bottleneck_tokens, num_heads=num_heads, dropout=dropout,
        )
        self.bcam_text = BottleneckCrossAttentionModule(
            dim=priv_dim, num_tokens=num_bottleneck_tokens, num_heads=num_heads, dropout=dropout,
        )

        # 4b. Invariant Cross-Attention: Private streams interact with Invariant pi via BCAM
        self.bcam_audio_inv = BottleneckCrossAttentionModule(
            dim=priv_dim, num_tokens=num_bottleneck_tokens, num_heads=num_heads, dropout=dropout,
        )
        self.bcam_text_inv = BottleneckCrossAttentionModule(
            dim=priv_dim, num_tokens=num_bottleneck_tokens, num_heads=num_heads, dropout=dropout,
        )

        # 5. Modality Reconstruction Decoders
        self.recon_audio = nn.Sequential(
            nn.Linear(inv_dim + priv_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )
        self.recon_text = nn.Sequential(
            nn.Linear(inv_dim + priv_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )

        # 6. Post-Synthesis Multi-Headed Self-Attention and Joint-Vector Concatenation Projection
        num_reps = 4  # M = [h_l^c, h_a^c, h_l^p, h_a^p] in R^(B x 4 x d_h)
        self.sat_post = SelfAttentionTransformerLayer(
            dim=hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.proj_fused = nn.Sequential(
            nn.Linear(num_reps * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm_post = nn.LayerNorm(hidden_dim)
        self.drop_post = nn.Dropout(dropout)

        self.last_aux: Optional[Dict[str, torch.Tensor]] = None

    def forward(
        self,
        audio: torch.Tensor,
        text: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Perform multimodal fusion across invariant and private subspaces for 3D sequences.
        
        Args:
            audio: [B, T_audio, D_audio] 3D frame sequence.
            text: [B, T_text, D_text] 3D token sequence.
            audio_mask: Optional [B, T_audio] frame mask (1/True = valid, 0/False = pad, or bool key_padding_mask).
            text_mask: Optional [B, T_text] token mask (1/True = valid, 0/False = pad, or bool key_padding_mask).

        Returns:
            h_fused: [B, hidden_dim] fused utterance representation.
            aux: Dictionary of invariant and private subspace representations.
        """
        # Standardize padding masks (True = padding token/frame)
        audio_pad_mask: Optional[torch.Tensor] = None
        if audio_mask is not None:
            audio_pad_mask = audio_mask if audio_mask.dtype == torch.bool else (audio_mask == 0)

        text_pad_mask: Optional[torch.Tensor] = None
        if text_mask is not None:
            text_pad_mask = text_mask if text_mask.dtype == torch.bool else (text_mask == 0)

        def masked_mean(t: torch.Tensor, pad_mask: Optional[torch.Tensor]) -> torch.Tensor:
            if pad_mask is not None:
                valid = (~pad_mask).unsqueeze(-1).float()
                return (t * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            return t.mean(dim=1)

        # 1. Modality projection ([B, T, D] -> [B, T, proj_dim])
        feat_a, audio_pad_mask = self.proj_audio(audio, audio_pad_mask)
        feat_t, text_pad_mask = self.proj_text(text, text_pad_mask)

        # 2. Shared invariant subspace (pi as unified 3D sequence)
        pi_a = self.proj_inv(feat_a)  # [B, T_a, inv_dim]
        pi_t = self.proj_inv(feat_t)  # [B, T_t, inv_dim]
        pi_seq = torch.cat([pi_a, pi_t], dim=1)  # [B, T_a + T_t, inv_dim]

        pi_mask: Optional[torch.Tensor] = None
        if audio_pad_mask is not None and text_pad_mask is not None:
            pi_mask = torch.cat([audio_pad_mask, text_pad_mask], dim=1)
        elif audio_pad_mask is not None:
            pi_mask = torch.cat([audio_pad_mask, torch.zeros((audio.size(0), feat_t.size(1)), dtype=torch.bool, device=audio.device)], dim=1)
        elif text_pad_mask is not None:
            pi_mask = torch.cat([torch.zeros((audio.size(0), feat_a.size(1)), dtype=torch.bool, device=audio.device), text_pad_mask], dim=1)

        # 3. Private Domain Extractor (E_a^p, E_l^p -> BCAM cross-attention)
        phi_a_1 = self.proj_priv_a(feat_a)  # [B, T_a, priv_dim] (phi_a^(1))
        phi_l_1 = self.proj_priv_t(feat_t)  # [B, T_t, priv_dim] (phi_l^(1))

        # Acoustic BCAM: primary phi_a^(1), context phi_l^(1) -> phi_a^(2)
        phi_a_2 = self.bcam_audio(
            phi_a_1, context=phi_l_1, key_padding_mask=audio_pad_mask, context_padding_mask=text_pad_mask
        )
        # Language BCAM: primary phi_l^(1), context phi_a^(1) -> phi_l^(2)
        phi_l_2 = self.bcam_text(
            phi_l_1, context=phi_a_1, key_padding_mask=text_pad_mask, context_padding_mask=audio_pad_mask
        )

        # 3b. Modality Reconstruction
        recon_input_a = torch.cat([pi_a, phi_a_1], dim=-1)
        recon_input_t = torch.cat([pi_t, phi_l_1], dim=-1)
        u_hat_a = self.recon_audio(recon_input_a)
        u_hat_t = self.recon_text(recon_input_t)

        # 4. Shared-Private Integration (BCAM with shared domain pi_M^(2))
        # Acoustic Shared-Private BCAM: primary phi_a^(2), context pi_seq -> v_audio
        v_audio = self.bcam_audio_inv(
            phi_a_2, context=pi_seq, key_padding_mask=audio_pad_mask, context_padding_mask=pi_mask
        )
        # Language Shared-Private BCAM: primary phi_l^(2), context pi_seq -> v_text
        v_text = self.bcam_text_inv(
            phi_l_2, context=pi_seq, key_padding_mask=text_pad_mask, context_padding_mask=pi_mask
        )

        # 5. Output Synthesis Stage
        # 5a. Extract pooled common (h_m^c) and private (h_m^p) representations
        pi_a_vec = masked_mean(pi_a, audio_pad_mask)
        pi_t_vec = masked_mean(pi_t, text_pad_mask)
        v_a_vec = masked_mean(v_audio, audio_pad_mask)
        v_t_vec = masked_mean(v_text, text_pad_mask)

        # 5b. Stack representations
        M = torch.stack([pi_t_vec, pi_a_vec, v_t_vec, v_a_vec], dim=1)  # [B, 4, hidden_dim]

        # 5c. Multi-Headed Self-Attention
        M_bar = self.sat_post(M)  # [B, 4, hidden_dim]

        # 5d. Joint-Vector Concatenation
        h_out = torch.cat([M_bar[:, i] for i in range(M_bar.size(1))], dim=-1)  # [B, 4 * hidden_dim]

        # 5e. Project joint-vector h^out to fused representation h_fused [B, hidden_dim]
        if h_out.size(-1) != self.proj_fused[0].in_features:
            raise RuntimeError(
                f"Dimension mismatch in CrossGatedDomainFusion: h_out has dim {h_out.size(-1)} "
                f"but proj_fused expects {self.proj_fused[0].in_features}"
            )

        h_fused = self.drop_post(self.norm_post(self.proj_fused(h_out) + M_bar.mean(dim=1)))
        aux = {
            "pi_a": pi_a_vec,
            "pi_t": pi_t_vec,
            "pi": masked_mean(pi_seq, pi_mask),
            "eps_a": masked_mean(phi_a_1, audio_pad_mask),
            "eps_t": masked_mean(phi_l_1, text_pad_mask),
            "eps_a_bar": masked_mean(phi_a_2, audio_pad_mask),
            "eps_t_bar": masked_mean(phi_l_2, text_pad_mask),
            "v_audio": v_a_vec,
            "v_text": v_t_vec,
            "eps_a_refined": v_a_vec,
            "eps_t_refined": v_t_vec,
            "u_a": feat_a,
            "u_t": feat_t,
            "u_hat_a": u_hat_a,
            "u_hat_t": u_hat_t,
            "audio_pad_mask": audio_pad_mask,
            "text_pad_mask": text_pad_mask,
        }
        self.last_aux = aux
        return h_fused, aux
