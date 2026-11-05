from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import config


class GraphCBMContrastiveCriterion(nn.Module):
    """Paper-Exact Graph CBM Dual Contrastive Regularization Criterion (TMLR 03/2026).

    Components:
      1. Embedding Contrast: L_emb = NT-Xent(z_v, z_g, tau)
         Aligns conversational utterance representation z_v with activation-weighted
         concept graph embedding z_g.
      2. Activation Contrast: L_act = NT-Xent(f3(z_v), c̃, tau)
         Aligns projected utterance representation f3(z_v) in R^K with propagated
         concept activations c̃ in R^K.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        n_concepts: int = 40,
        temperature: float = 0.3,
    ):
        super().__init__()
        self.temperature = temperature

        # f3: R^d -> R^K projection head for activation contrast
        self.f3 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_concepts),
        )

    def forward(
        self,
        z_v: torch.Tensor,
        z_g: torch.Tensor,
        c_final: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute dual embedding and activation contrastive losses.

        Args:
            z_v: (N, D) Utterance representations (h_conv).
            z_g: (N, D) Activation-weighted concept graph embeddings.
            c_final: (N, K) Propagated concept activations c̃.
            labels: (N,) Optional emotion class labels.

        Returns:
            total_contrast_loss (L_emb + L_act), loss_dict
        """
        if z_v is None or z_g is None or c_final is None:
            device = z_v.device if z_v is not None else torch.device("cpu")
            zero_loss = torch.tensor(0.0, device=device, requires_grad=True)
            return zero_loss, {"loss_emb": zero_loss, "loss_act": zero_loss, "loss_contrast": zero_loss}

        # 1. Embedding Contrastive Loss: L_emb = NT-Xent(z_v, z_g)
        loss_emb = nt_xent_loss(z_v, z_g, temperature=self.temperature, labels=labels)

        # 2. Activation Contrastive Loss: L_act = NT-Xent(f3(z_v), c̃)
        f3_zv = self.f3(z_v)  # (N, K)
        loss_act = nt_xent_loss(f3_zv, c_final, temperature=self.temperature, labels=labels)

        total_loss = loss_emb + loss_act
        loss_dict = {
            "loss_emb": loss_emb,
            "loss_act": loss_act,
            "loss_contrast": total_loss,
        }
        return total_loss, loss_dict


def nt_xent_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    temperature: float = 0.3,
    labels: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Normalized Temperature-scaled Cross-Entropy (NT-Xent) Loss with Supervised Negative Filtering across the batch.

    Args:
        anchor: (N, D) Anchor embeddings.
        positive: (N, D) Corresponding positive view embeddings.
        temperature: Temperature scaling parameter tau (default 0.3).
        labels: (N,) Optional ground-truth emotion labels to mask false negatives.
        eps: Epsilon for numerical stability.

    Returns:
        Scalar NT-Xent loss.
    """
    N = anchor.size(0)
    if N <= 1:
        return torch.tensor(0.0, device=anchor.device, requires_grad=True)

    # L2-normalize representations onto the unit hypersphere
    anchor_norm = F.normalize(anchor, p=2, dim=-1, eps=eps)
    pos_norm = F.normalize(positive, p=2, dim=-1, eps=eps)

    # Batch-wide NT-Xent similarity matrix with Supervised Negative Filtering
    sim_matrix = torch.matmul(anchor_norm, pos_norm.T) / max(temperature, 1e-4)
    if labels is not None:
        lab = labels.long()
        same = lab.unsqueeze(0) == lab.unsqueeze(1)
        eye = torch.eye(N, dtype=torch.bool, device=sim_matrix.device)
        sim_matrix = sim_matrix.masked_fill(same & ~eye, float("-inf"))
    labels_target = torch.arange(N, device=anchor.device)
    loss = F.cross_entropy(sim_matrix, labels_target)
    return loss


def orthogonality_loss(
    z_shared: torch.Tensor,
    z_private: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute mean squared cosine similarity between shared and private representations per sample.

    L_sep = (1/N) sum_i ( (z_shared_i / ||z_shared_i||_2) . (z_private_i / ||z_private_i||_2) )^2
    Guarantees sample-wise orthogonality between invariant and private modality subspaces.
    """
    norm_s = F.normalize(z_shared, p=2, dim=-1, eps=eps)
    norm_p = F.normalize(z_private, p=2, dim=-1, eps=eps)
    dot = (norm_s * norm_p).sum(dim=-1)
    return torch.mean(dot.pow(2))


def compute_joint_loss(
    out: Union[torch.Tensor, Dict[str, Any]],
    labels: torch.Tensor,
    contrastive_criterion: Optional[GraphCBMContrastiveCriterion] = None,
    alpha: float = 0.2,
    beta: float = 0.003,
    alpha_emb: Optional[float] = None,
    alpha_act: Optional[float] = None,
    label_smoothing: float = 0.1,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float], List[torch.Tensor]]:
    """Compute multi-task joint loss across train and evaluation.

    Components:
      L_total = L_Task (weighted CE with label smoothing) + alpha_emb * L_emb + alpha_act * L_act + beta * L_sparse + regularizers (loss_sep, loss_inv, loss_recon)

    Returns:
      total_loss, loss_dict, list_of_task_loss_tensors
    """
    loss_components: List[torch.Tensor] = []

    if isinstance(out, dict):
        logits = out["logits"]
        loss_task = F.cross_entropy(
            logits, labels, weight=class_weights, label_smoothing=label_smoothing
        )

        total_loss = loss_task
        loss_components.append(loss_task)
        loss_dict: Dict[str, float] = {"loss_task": loss_task.item(), "loss_ce": loss_task.item()}

        # 1. Contrastive Regularization Block
        if contrastive_criterion is not None:
            z_v = out.get("h_conv", out.get("h_local"))
            z_g = out.get("z_g", out.get("z_concept"))
            c_final = out.get("c_final", out.get("v_act"))

            _, contrast_dict = contrastive_criterion(
                z_v=z_v,
                z_g=z_g,
                c_final=c_final,
                labels=labels,
            )

            w_emb = alpha if alpha_emb is None else alpha_emb
            w_act = alpha if alpha_act is None else alpha_act

            loss_emb = contrast_dict.get("loss_emb")
            loss_act = contrast_dict.get("loss_act")

            if isinstance(loss_emb, torch.Tensor) and w_emb > 0.0:
                total_loss = total_loss + w_emb * loss_emb
                if loss_emb.requires_grad:
                    loss_components.append(w_emb * loss_emb)
            if isinstance(loss_act, torch.Tensor) and w_act > 0.0:
                total_loss = total_loss + w_act * loss_act
                if loss_act.requires_grad:
                    loss_components.append(w_act * loss_act)

            for k, v in contrast_dict.items():
                loss_dict[k] = v.item() if isinstance(v, torch.Tensor) else float(v)

        # 2. L1 Sparsity Regularization on LCG Adjacency: beta * L_sparse
        if "sparsity_loss" in out and out["sparsity_loss"] is not None:
            sparse_l = out["sparsity_loss"]
            if beta > 0.0:
                total_loss = total_loss + beta * sparse_l
                if sparse_l.requires_grad:
                    loss_components.append(beta * sparse_l)
            loss_dict["loss_sparse"] = sparse_l.item()

        # 3. Domain Separation, Invariance & Reconstruction Regularizers
        fusion_aux = out.get("fusion_aux")
        if isinstance(fusion_aux, dict):
            pi_a = fusion_aux.get("pi_a")
            pi_t = fusion_aux.get("pi_t")
            eps_a = fusion_aux.get("eps_a")
            eps_t = fusion_aux.get("eps_t")

            # A. Orthogonality Loss (L_sep): pi_M _|_ eps_M (Sample-wise squared cosine similarity)
            if pi_a is not None and eps_a is not None and pi_t is not None and eps_t is not None:
                loss_sep_a = orthogonality_loss(pi_a, eps_a)
                loss_sep_t = orthogonality_loss(pi_t, eps_t)
                loss_sep = loss_sep_a + loss_sep_t

                w_sep_raw = getattr(config, "FUSION_LAMBDA_SEP", 0.05)
                w_sep = float(w_sep_raw) if w_sep_raw is not None else 0.05
                if w_sep > 0.0:
                    total_loss = total_loss + w_sep * loss_sep
                    if loss_sep.requires_grad:
                        loss_components.append(w_sep * loss_sep)
                loss_dict["loss_sep"] = loss_sep.item()

            # B. Cross-Modal Invariance Loss (L_inv): pi_a ~ pi_t
            if pi_a is not None and pi_t is not None:
                cos_inv = F.cosine_similarity(pi_a, pi_t, dim=-1)
                loss_inv = torch.mean(1.0 - cos_inv)

                w_inv_raw = getattr(config, "FUSION_LAMBDA_INV", 0.05)
                w_inv = float(w_inv_raw) if w_inv_raw is not None else 0.05
                if w_inv > 0.0:
                    total_loss = total_loss + w_inv * loss_inv
                    if loss_inv.requires_grad:
                        loss_components.append(w_inv * loss_inv)
                loss_dict["loss_inv"] = loss_inv.item()

            # C. Modality Reconstruction Loss (L_recon): u_m ~ D_m([pi_m; eps_m])
            u_a = fusion_aux.get("u_a")
            u_t = fusion_aux.get("u_t")
            u_hat_a = fusion_aux.get("u_hat_a")
            u_hat_t = fusion_aux.get("u_hat_t")
            if u_a is not None and u_hat_a is not None and u_t is not None and u_hat_t is not None:
                a_mask = fusion_aux.get("audio_pad_mask")
                t_mask = fusion_aux.get("text_pad_mask")

                if a_mask is not None:
                    val_a = (~a_mask).unsqueeze(-1).float()
                    loss_rec_a = ((u_hat_a - u_a) ** 2 * val_a).sum() / (val_a.sum() * u_a.size(-1)).clamp(min=1.0)
                else:
                    loss_rec_a = F.mse_loss(u_hat_a, u_a)

                if t_mask is not None:
                    val_t = (~t_mask).unsqueeze(-1).float()
                    loss_rec_t = ((u_hat_t - u_t) ** 2 * val_t).sum() / (val_t.sum() * u_t.size(-1)).clamp(min=1.0)
                else:
                    loss_rec_t = F.mse_loss(u_hat_t, u_t)

                loss_recon = 0.5 * (loss_rec_a + loss_rec_t)
                w_recon_raw = getattr(config, "FUSION_LAMBDA_RECON", 0.1)
                w_recon = float(w_recon_raw) if w_recon_raw is not None else 0.1
                if w_recon > 0.0:
                    total_loss = total_loss + w_recon * loss_recon
                    if loss_recon.requires_grad:
                        loss_components.append(w_recon * loss_recon)
                loss_dict["loss_recon"] = loss_recon.item()

        return total_loss, loss_dict, loss_components

    loss = F.cross_entropy(out, labels, weight=class_weights, label_smoothing=label_smoothing)
    return loss, {"loss_ce": loss.item()}, [loss]
