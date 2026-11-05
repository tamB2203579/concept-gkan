import time
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch_geometric.data import HeteroData

from src.baselines.dialogueGCN import DialogueGCNModel
from src.baselines.dialogueRNN import DialogueRNNModel
from src.pipeline.train_mamba import DialogueSplitter


def seed_everything(seed: int = 42) -> None:
    """Sets random seeds for reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class UtteranceFeaturePooler:
    """Turns 3D per-utterance sequences into 2D utterance vectors."""

    @staticmethod
    def pool(feat_3d: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pool 3D sequential representations [N_utts, T, D] into 2D utterance representations [N_utts, D].

        Uses masked mean pooling over valid frames/tokens if mask is provided.
        """
        if feat_3d.ndim == 2:
            return feat_3d
        if mask is not None:
            if mask.dtype != torch.bool:
                valid_mask = (mask > 0).float()
            else:
                valid_mask = mask.float()
            valid_mask_expanded = valid_mask.unsqueeze(-1)  # [N, T, 1]
            sum_feat = (feat_3d * valid_mask_expanded).sum(dim=1)
            denom = valid_mask_expanded.sum(dim=1).clamp(min=1.0)
            return sum_feat / denom
        return feat_3d.mean(dim=1)

    @classmethod
    def extract_vector(
        cls,
        graph: HeteroData,
        modalities: Sequence[str] = ("text", "audio"),
    ) -> torch.Tensor:
        """Extract and concatenate multimodal utterance representations from a dialogue graph."""
        feats: List[torch.Tensor] = []
        utt = graph["utterance"]

        if "text" in modalities and hasattr(utt, "text_x"):
            mask_t = getattr(utt, "text_mask", None)
            text_vec = cls.pool(utt.text_x, mask_t)
            feats.append(text_vec)

        if "audio" in modalities and hasattr(utt, "audio_x"):
            mask_a = getattr(utt, "audio_mask", None)
            audio_vec = cls.pool(utt.audio_x, mask_a)
            feats.append(audio_vec)

        if not feats:
            raise ValueError("No matching modalities found in graph utterance store.")
        if len(feats) == 1:
            return feats[0]
        return torch.cat(feats, dim=-1)


class DialogueBatchCollator:
    """Collates dialogue HeteroData graphs into the tensor batch format used by DialogueRNN / DialogueGCN."""

    @staticmethod
    def collate(
        batch_graphs: List[HeteroData],
        n_speakers: int = 2,
        modalities: Sequence[str] = ("text", "audio"),
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int], torch.Tensor]:
        """Collate a list of dialogue HeteroData graphs into tensor batch format required by DialogueRNN / DialogueGCN.

        Returns:
            U: [max_seq_len, B, D_m]
            qmask: [max_seq_len, B, n_speakers]
            umask: [B, max_seq_len]
            seq_lengths: list of lengths [L_1, ..., L_B]
            labels: [sum(seq_lengths)]
        """
        B = len(batch_graphs)
        seq_lengths = [int(g["utterance"].num_nodes) for g in batch_graphs]
        max_seq_len = max(seq_lengths)

        dialogue_feats = [UtteranceFeaturePooler.extract_vector(g, modalities) for g in batch_graphs]
        D_m = dialogue_feats[0].size(-1)

        U = torch.zeros(max_seq_len, B, D_m, dtype=torch.float32)
        qmask = torch.zeros(max_seq_len, B, n_speakers, dtype=torch.float32)
        umask = torch.zeros(B, max_seq_len, dtype=torch.float32)

        for b, (g, feats) in enumerate(zip(batch_graphs, dialogue_feats)):
            L = seq_lengths[b]
            U[:L, b, :] = feats
            umask[b, :L] = 1.0

            spk_ids = g["utterance"].speaker_ids
            for t in range(L):
                spk = int(spk_ids[t].item())
                spk = min(max(0, spk), n_speakers - 1)
                qmask[t, b, spk] = 1.0

        labels = torch.cat([g.emotion_labels for g in batch_graphs])

        if device is not None:
            U = U.to(device)
            qmask = qmask.to(device)
            umask = umask.to(device)
            labels = labels.to(device)

        return U, qmask, umask, seq_lengths, labels


class BaselineMetrics:
    """Accuracy / F1 / per-class metrics for baseline classifiers."""

    @staticmethod
    def compute(
        log_prob: torch.Tensor,
        labels: torch.Tensor,
        num_classes: int = 4,
    ) -> Dict[str, float]:
        """Compute accuracy, weighted F1, macro F1, and per-class metrics."""
        preds_np = log_prob.argmax(dim=-1).detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()

        acc = accuracy_score(labels_np, preds_np)
        f1_weighted = f1_score(labels_np, preds_np, average="weighted", zero_division=0)
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            labels_np, preds_np, average="macro", zero_division=0
        )

        p_c, r_c, f1_c, _ = precision_recall_fscore_support(
            labels_np, preds_np, labels=list(range(num_classes)), average=None, zero_division=0
        )

        metrics = {
            "acc": float(acc),
            "f1_weighted": float(f1_weighted),
            "f1_macro": float(f1_macro),
            "precision_macro": float(p_macro),
            "recall_macro": float(r_macro),
        }
        for c in range(num_classes):
            metrics[f"f1_class_{c}"] = float(f1_c[c])
            metrics[f"acc_class_{c}"] = float(r_c[c])
            metrics[f"recall_class_{c}"] = float(r_c[c])
            metrics[f"precision_class_{c}"] = float(p_c[c])

        return metrics


class BaselineModelFactory:
    """Instantiates DialogueRNN / DialogueGCN baseline models."""

    @staticmethod
    def create(
        model_name: str,
        feature_dim: int,
        num_classes: int,
        n_speakers: int,
        max_seq_len: int = 150,
        dropout: float = 0.2,
        device: Optional[torch.device] = None,
    ) -> nn.Module:
        """Instantiate DialogueRNN or DialogueGCN baseline model."""
        name_norm = model_name.strip().lower()
        if name_norm in ("dialoguernn", "dialog_rnn", "drnn"):
            model = DialogueRNNModel(
                D_m=feature_dim,
                D_g=150,
                D_p=150,
                D_e=100,
                n_speakers=n_speakers,
                n_classes=num_classes,
                listener_state=False,
                dropout=dropout,
                bidirectional=True,
            )
        elif name_norm in ("dialoguegcn", "dialog_gcn", "dgcn"):
            model = DialogueGCNModel(
                base_model="DialogueRNN",
                D_m=feature_dim,
                D_e=100,
                graph_hidden_size=64,
                n_speakers=n_speakers,
                max_seq_len=max_seq_len,
                window_past=10,
                window_future=10,
                n_classes=num_classes,
                dropout=dropout,
                nodal_attention=False,
                avec=False,
                no_cuda=False,
            )
        else:
            raise ValueError(f"Unknown baseline model name: '{model_name}'. Choose 'dialogueRNN', 'dialogueGCN'.")

        if device is not None:
            model = model.to(device)
        return model


class BaselineTrainer:
    """Runs train / evaluate passes for a DialogueRNN or DialogueGCN model."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        batch_size: int = 16,
        n_speakers: int = 2,
        modalities: Sequence[str] = ("text", "audio"),
        max_grad_norm: float = 5.0,
        class_weights: Optional[torch.Tensor] = None,
        num_classes: int = 4,
    ):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.n_speakers = n_speakers
        self.modalities = modalities
        self.max_grad_norm = max_grad_norm
        self.class_weights = class_weights
        self.num_classes = num_classes

    def _forward_log_prob(self, U, qmask, umask, seq_lengths) -> torch.Tensor:
        if isinstance(self.model, DialogueGCNModel):
            out = self.model(U, qmask, umask, seq_lengths)
            return out[0] if isinstance(out, tuple) else out
        return self.model(U, qmask, umask, seq_lengths)

    def train_epoch(
        self,
        graphs: List[HeteroData],
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """Train one epoch of DialogueRNN or DialogueGCN."""
        self.model.train()
        bs = self.batch_size if self.batch_size > 0 else len(graphs)

        total_loss = 0.0
        total_utts = 0
        all_log_probs: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []

        # Shuffle dialogue order each epoch
        perm = list(range(len(graphs)))
        random.shuffle(perm)
        shuffled_graphs = [graphs[idx] for idx in perm]

        for i in range(0, len(shuffled_graphs), bs):
            batch_g = shuffled_graphs[i : i + bs]
            U, qmask, umask, seq_lengths, labels = DialogueBatchCollator.collate(
                batch_g, n_speakers=self.n_speakers, modalities=self.modalities, device=self.device
            )

            optimizer.zero_grad()

            log_prob = self._forward_log_prob(U, qmask, umask, seq_lengths)

            loss = F.nll_loss(log_prob, labels, weight=self.class_weights)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            optimizer.step()

            n_u = labels.size(0)
            total_loss += loss.item() * n_u
            total_utts += n_u

            all_log_probs.append(log_prob.detach().cpu())
            all_labels.append(labels.detach().cpu())

        cat_log_probs = torch.cat(all_log_probs, dim=0)
        cat_labels = torch.cat(all_labels, dim=0)

        num_classes = cat_log_probs.size(-1)
        metrics = BaselineMetrics.compute(cat_log_probs, cat_labels, num_classes=num_classes)
        metrics["loss"] = total_loss / max(total_utts, 1)
        return metrics

    @torch.no_grad()
    def evaluate(
        self,
        graphs: List[HeteroData],
    ) -> Dict[str, float]:
        """Evaluate DialogueRNN or DialogueGCN on validation or test dialogue graphs."""
        self.model.eval()
        bs = self.batch_size if self.batch_size > 0 else len(graphs)

        total_loss = 0.0
        total_utts = 0
        all_log_probs: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []

        for i in range(0, len(graphs), bs):
            batch_g = graphs[i : i + bs]
            U, qmask, umask, seq_lengths, labels = DialogueBatchCollator.collate(
                batch_g, n_speakers=self.n_speakers, modalities=self.modalities, device=self.device
            )

            log_prob = self._forward_log_prob(U, qmask, umask, seq_lengths)

            loss = F.nll_loss(log_prob, labels, weight=self.class_weights)

            n_u = labels.size(0)
            total_loss += loss.item() * n_u
            total_utts += n_u

            all_log_probs.append(log_prob.detach().cpu())
            all_labels.append(labels.detach().cpu())

        cat_log_probs = torch.cat(all_log_probs, dim=0)
        cat_labels = torch.cat(all_labels, dim=0)

        metrics = BaselineMetrics.compute(cat_log_probs, cat_labels, num_classes=self.num_classes)
        metrics["loss"] = total_loss / max(total_utts, 1)
        return metrics


class BaselinePipeline:
    """Trains and evaluates a single baseline run with early stopping and test evaluation."""

    def run(
        self,
        model_name: str,
        graphs: List[HeteroData],
        dataset_name: str = "iemocap",
        epochs: int = 60,
        batch_size: int = 16,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        dropout: float = 0.2,
        patience: int = 15,
        seed: int = 42,
        val_session: Optional[str] = None,
        test_session: Optional[str] = "Session5",
        modalities: Sequence[str] = ("text", "audio"),
        device: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        _device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Set seeds
        seed_everything(seed)

        # 1. Split Train, Val, Test
        test_s_name = str(test_session).strip() if test_session and str(test_session).strip().lower() not in {"none", "null", "", "false"} else "Session5"
        train_val, test_g = DialogueSplitter.get_fixed_split(graphs, val_sessions=[test_s_name])

        val_is_none = (val_session is None or str(val_session).strip().lower() in {"none", "null", "", "false"})
        if not val_is_none:
            val_s_name = str(val_session).strip()
            train_g, val_g = DialogueSplitter.get_fixed_split(train_val, val_sessions=[val_s_name])
        else:
            train_g = list(train_val)
            val_g = list(test_g)
            patience = 0

        # Dataset properties
        is_iemocap = (dataset_name.lower() == "iemocap")
        num_classes = 4 if is_iemocap else 7
        n_speakers = 2 if is_iemocap else 9

        # Determine input feature dimension and max dialogue length
        sample_feat = UtteranceFeaturePooler.extract_vector(graphs[0], modalities)
        feature_dim = sample_feat.size(-1)
        max_dialogue_len = max(int(g["utterance"].num_nodes) for g in graphs)
        max_seq_len = max_dialogue_len + 15

        # 2. Instantiate Baseline Model
        model = BaselineModelFactory.create(
            model_name=model_name,
            feature_dim=feature_dim,
            num_classes=num_classes,
            n_speakers=n_speakers,
            max_seq_len=max_seq_len,
            dropout=dropout,
            device=_device,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
        )

        if verbose:
            print(f"\n=======================================================")
            print(f" Baseline: {model_name} | Seed: {seed} | Dataset: {dataset_name}")
            print(f" Feature Dim: {feature_dim} ({'+'.join(modalities)}) | Classes: {num_classes} | Max Seq Len: {max_seq_len}")
            print(f" Split: Train={len(train_g)} d / Val={len(val_g)} d / Test={len(test_g)} d ({test_s_name})")
            print(f" Optimizer: Adam(lr={lr}, wd={weight_decay}) | Device: {_device}")
            print(f"=======================================================")

        best_val_wf1 = -1.0
        best_val_epoch = -1
        best_state: Optional[Dict[str, Any]] = None
        no_improve = 0

        history: Dict[str, list] = {
            "train_loss": [], "train_acc": [], "train_wf1": [],
            "val_loss": [], "val_acc": [], "val_wf1": [],
        }

        trainer = BaselineTrainer(
            model=model,
            device=_device,
            batch_size=batch_size,
            n_speakers=n_speakers,
            modalities=modalities,
            num_classes=num_classes,
        )

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            tr_metrics = trainer.train_epoch(graphs=train_g, optimizer=optimizer)

            val_metrics = trainer.evaluate(graphs=val_g)

            val_wf1 = val_metrics["f1_weighted"]
            scheduler.step(val_wf1)

            history["train_loss"].append(tr_metrics["loss"])
            history["train_acc"].append(tr_metrics["acc"])
            history["train_wf1"].append(tr_metrics["f1_weighted"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["acc"])
            history["val_wf1"].append(val_wf1)

            if val_wf1 > best_val_wf1:
                best_val_wf1 = val_wf1
                best_val_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
                star = " (*)"
            else:
                no_improve += 1
                star = ""

            if verbose and (epoch % 5 == 0 or epoch == 1 or star):
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | "
                    f"Tr Loss: {tr_metrics['loss']:.4f} Acc: {tr_metrics['acc']:.4f} WF1: {tr_metrics['f1_weighted']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['acc']:.4f} WF1: {val_wf1:.4f}{star}"
                )

            if patience > 0 and no_improve >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (no improvement in {patience} epochs).")
                break

        total_time = time.time() - t0

        # 3. Test Evaluation with Best Model
        if best_state is not None:
            model.load_state_dict({k: v.to(_device) for k, v in best_state.items()})

        test_metrics = trainer.evaluate(graphs=test_g)
        for k in list(test_metrics.keys()):
            test_metrics[f"test_{k}"] = test_metrics[k]

        if verbose:
            print(f"\n--- Test Results (Best Epoch: {best_val_epoch}, Val WF1: {best_val_wf1*100:.2f}%) ---")
            print(
                f"Test Acc (WA): {test_metrics['acc']*100:.2f}% | "
                f"Test F1 Weighted: {test_metrics['f1_weighted']*100:.2f}% | "
                f"Test F1 Macro: {test_metrics['f1_macro']*100:.2f}%"
            )
            for c in range(num_classes):
                print(f"  Class {c} F1: {test_metrics.get(f'f1_class_{c}', 0.0)*100:.2f}%")

        return {
            "model_name": model_name,
            "seed": seed,
            "dataset": dataset_name,
            "best_epoch": best_val_epoch,
            "best_val_wf1": float(best_val_wf1),
            "test_metrics": test_metrics,
            "history": history,
            "total_time_sec": total_time,
        }


def pool_utterance_features(feat_3d: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    return UtteranceFeaturePooler.pool(feat_3d, mask)


def extract_utterance_vector(
    graph: HeteroData,
    modalities: Sequence[str] = ("text", "audio"),
) -> torch.Tensor:
    return UtteranceFeaturePooler.extract_vector(graph, modalities)


def collate_dialogue_batch(
    batch_graphs: List[HeteroData],
    n_speakers: int = 2,
    modalities: Sequence[str] = ("text", "audio"),
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int], torch.Tensor]:
    return DialogueBatchCollator.collate(batch_graphs, n_speakers=n_speakers, modalities=modalities, device=device)


def compute_metrics(
    log_prob: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int = 4,
) -> Dict[str, float]:
    return BaselineMetrics.compute(log_prob, labels, num_classes=num_classes)


def train_baseline_epoch(
    model: nn.Module,
    graphs: List[HeteroData],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int = 16,
    n_speakers: int = 2,
    modalities: Sequence[str] = ("text", "audio"),
    max_grad_norm: float = 5.0,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    trainer = BaselineTrainer(
        model=model,
        device=device,
        batch_size=batch_size,
        n_speakers=n_speakers,
        modalities=modalities,
        max_grad_norm=max_grad_norm,
        class_weights=class_weights,
    )
    return trainer.train_epoch(graphs=graphs, optimizer=optimizer)


def evaluate_baseline(
    model: nn.Module,
    graphs: List[HeteroData],
    device: torch.device,
    batch_size: int = 16,
    n_speakers: int = 2,
    modalities: Sequence[str] = ("text", "audio"),
    class_weights: Optional[torch.Tensor] = None,
    num_classes: int = 4,
) -> Dict[str, float]:
    trainer = BaselineTrainer(
        model=model,
        device=device,
        batch_size=batch_size,
        n_speakers=n_speakers,
        modalities=modalities,
        class_weights=class_weights,
        num_classes=num_classes,
    )
    return trainer.evaluate(graphs=graphs)


def create_baseline_model(
    model_name: str,
    feature_dim: int,
    num_classes: int,
    n_speakers: int,
    max_seq_len: int = 150,
    dropout: float = 0.2,
    device: Optional[torch.device] = None,
) -> nn.Module:
    return BaselineModelFactory.create(
        model_name=model_name,
        feature_dim=feature_dim,
        num_classes=num_classes,
        n_speakers=n_speakers,
        max_seq_len=max_seq_len,
        dropout=dropout,
        device=device,
    )


def run(
    model_name: str,
    graphs: List[HeteroData],
    dataset_name: str = "iemocap",
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    dropout: float = 0.2,
    patience: int = 15,
    seed: int = 42,
    val_session: Optional[str] = None,
    test_session: Optional[str] = "Session5",
    modalities: Sequence[str] = ("text", "audio"),
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate a single baseline run with early stopping and test evaluation."""
    return BaselinePipeline().run(
        model_name=model_name,
        graphs=graphs,
        dataset_name=dataset_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        patience=patience,
        seed=seed,
        val_session=val_session,
        test_session=test_session,
        modalities=modalities,
        device=device,
        verbose=verbose,
    )
