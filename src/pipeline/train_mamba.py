import time
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import HeteroData, Batch
from sklearn.metrics import precision_recall_fscore_support

from src.config import config
from src.utils.tracker import ExperimentTracker, compute_macro_metrics, compute_weighted_metrics
from src.models.mamba import ConvMamba
from src.models.losses import GraphCBMContrastiveCriterion, compute_joint_loss
from src.utils.concept_anchors import load_concept_anchor_embeddings, resolve_concept_partition


def seed_everything(seed: int = 42) -> None:
    """Sets random seeds for reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class DialogueSplitter:
    """Splits dialogue data into train/val/test partitions strictly by session."""

    @staticmethod
    def get_fixed_split(
        graphs: List[HeteroData],
        train_sessions: Optional[List[str]] = None,
        val_sessions: Optional[List[str]] = None,
    ) -> Tuple[List[HeteroData], List[HeteroData]]:
        if not graphs:
            return [], []

        def _matches_session(dialog_id: str, session_patterns: List[str]) -> bool:
            if not session_patterns:
                return False
            for pattern in session_patterns:
                p = str(pattern).strip().lower()
                if not p:
                    continue
                d_parts = [part.lower() for part in str(dialog_id).replace("\\", "/").split("/")]
                if any(p == part or p in part for part in d_parts):
                    return True
            return False

        train_g, val_g = [], []
        for g in graphs:
            did = str(getattr(g, "dialog_id", ""))
            if _matches_session(did, val_sessions or []):
                val_g.append(g)
            elif train_sessions is None or _matches_session(did, train_sessions):
                train_g.append(g)

        if val_sessions and not val_g:
            target = str(val_sessions[0]) if val_sessions else "val"
            print(f"Warning: Session '{target}' not matched in dialog IDs.")
            return graphs, []

        return train_g, val_g


class ConvMambaMetrics:
    """Per-class and aggregate metric computation for Conversational Mamba predictions."""

    @staticmethod
    def compute_class_metrics(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> Dict[str, float]:
        """Compute per-class accuracy, precision, recall, and F1."""
        accs: Dict[str, float] = {}
        preds_np = preds.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()

        p, r, f1, s = precision_recall_fscore_support(
            labels_np,
            preds_np,
            labels=list(range(num_classes)),
            average=None,
            zero_division=0,
        )
        for c in range(num_classes):
            accs[f"acc_class_{c}"] = float(r[c])
            accs[f"recall_class_{c}"] = float(r[c])
            accs[f"precision_class_{c}"] = float(p[c])
            accs[f"f1_class_{c}"] = float(f1[c])
            accs[f"support_class_{c}"] = float(s[c])
        return accs


class ConvMambaTrainer:
    """Owns one ConvMamba model and runs train/eval/inference passes over dialogue sequences."""

    def __init__(
        self,
        model: ConvMamba,
        device: torch.device,
        batch_size: int = 16,
        max_grad_norm: float = 1.0,
        contrastive_criterion: Optional[GraphCBMContrastiveCriterion] = None,
        alpha: float = 0.2,
        beta: float = 0.003,
        alpha_emb: Optional[float] = None,
        alpha_act: Optional[float] = None,
        num_classes: Optional[int] = None,
        label_smoothing: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
    ):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.contrastive_criterion = contrastive_criterion
        self.alpha = alpha
        self.beta = beta
        self.alpha_emb = alpha_emb
        self.alpha_act = alpha_act
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.class_weights = class_weights

    def train_epoch(
        self,
        graphs: List[HeteroData],
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        model = self.model
        device = self.device
        contrastive_criterion = self.contrastive_criterion
        alpha = self.alpha
        beta = self.beta
        alpha_emb = self.alpha_emb
        alpha_act = self.alpha_act
        label_smoothing = self.label_smoothing

        model.train()
        if contrastive_criterion is not None:
            contrastive_criterion.train()
        bs = self.batch_size if self.batch_size > 0 else len(graphs)
        total_loss, total_loss_task, total_correct, n = 0.0, 0.0, 0, 0
        loss_components_sum: Dict[str, float] = {}

        # Shuffle dialogues per epoch to break trajectory memorization
        indices = torch.randperm(len(graphs)).tolist()
        shuffled_graphs = [graphs[idx] for idx in indices]

        for i in range(0, len(shuffled_graphs), bs):
            batch_g = shuffled_graphs[i:i + bs]
            labels = torch.cat([g.emotion_labels for g in batch_g]).to(device)

            optimizer.zero_grad()

            batch = Batch.from_data_list(batch_g).to(device)
            out = model(batch, return_dict=True)

            loss, loss_dict, _ = compute_joint_loss(
                out=out,
                labels=labels,
                contrastive_criterion=contrastive_criterion,
                alpha=alpha,
                beta=beta,
                alpha_emb=alpha_emb,
                alpha_act=alpha_act,
                label_smoothing=label_smoothing,
                class_weights=self.class_weights,
            )
            loss.backward()
            trainable = [p for group in optimizer.param_groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(trainable, self.max_grad_norm)
            optimizer.step()

            logits = out["logits"] if isinstance(out, dict) else out
            utt_count = labels.size(0)
            total_loss += loss.item() * utt_count
            loss_task_val = loss_dict.get("loss_task", loss.item())
            total_loss_task += loss_task_val * utt_count
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            for k, v in loss_dict.items():
                loss_components_sum[k] = loss_components_sum.get(k, 0.0) + v * utt_count
            n += utt_count

        res = {
            "loss": total_loss / max(n, 1),
            "loss_task": total_loss_task / max(n, 1),
            "acc": total_correct / max(n, 1),
        }
        for k, v in loss_components_sum.items():
            res[k] = v / max(n, 1)
        return res

    @torch.no_grad()
    def evaluate(
        self,
        graphs: List[HeteroData],
    ) -> Dict[str, float]:
        model = self.model
        device = self.device
        contrastive_criterion = self.contrastive_criterion
        alpha = self.alpha
        beta = self.beta
        alpha_emb = self.alpha_emb
        alpha_act = self.alpha_act
        num_classes = self.num_classes
        label_smoothing = self.label_smoothing

        model.eval()
        if contrastive_criterion is not None:
            contrastive_criterion.eval()
        total_loss, total_loss_task, total_correct, n = 0.0, 0.0, 0, 0
        all_preds, all_labels = [], []
        loss_components_sum: Dict[str, float] = {}

        bs = self.batch_size if self.batch_size > 0 else len(graphs)
        for i in range(0, len(graphs), bs):
            batch_g = graphs[i:i + bs]
            labels = torch.cat([g.emotion_labels for g in batch_g]).to(device)

            batch = Batch.from_data_list(batch_g).to(device)
            out = model(batch, return_dict=True)

            loss, loss_dict, _ = compute_joint_loss(
                out=out,
                labels=labels,
                contrastive_criterion=contrastive_criterion,
                alpha=alpha,
                beta=beta,
                alpha_emb=alpha_emb,
                alpha_act=alpha_act,
                label_smoothing=label_smoothing,
                class_weights=self.class_weights,
            )

            logits = out["logits"] if isinstance(out, dict) else out
            preds = logits.argmax(dim=1)
            utt_count = labels.size(0)
            total_loss += loss.item() * utt_count
            loss_task_val = loss_dict.get("loss_task", loss.item())
            total_loss_task += loss_task_val * utt_count
            total_correct += (preds == labels).sum().item()
            for k, v in loss_dict.items():
                loss_components_sum[k] = loss_components_sum.get(k, 0.0) + v * utt_count
            n += utt_count
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

        cat_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0)
        cat_labels = torch.cat(all_labels, dim=0) if all_labels else torch.empty(0)

        res = {
            "loss": total_loss / max(n, 1),
            "loss_task": total_loss_task / max(n, 1),
            "acc": total_correct / max(n, 1),
        }
        for k, v in loss_components_sum.items():
            res[k] = v / max(n, 1)

        if num_classes is not None and cat_preds.numel() > 0:
            res.update(
                ConvMambaMetrics.compute_class_metrics(
                    cat_preds, cat_labels, num_classes
                )
            )
            macro_m = compute_macro_metrics(cat_preds.numpy(), cat_labels.numpy())
            weighted_m = compute_weighted_metrics(cat_preds.numpy(), cat_labels.numpy())
            res["f1_macro"] = macro_m.get("f1_macro", macro_m.get("f1", 0.0))
            res["precision_macro"] = macro_m.get("precision_macro", macro_m.get("precision", 0.0))
            res["recall_macro"] = macro_m.get("recall_macro", macro_m.get("recall", 0.0))
            res["f1_weighted"] = weighted_m.get("f1_weighted", weighted_m.get("f1", 0.0))
            res["precision_weighted"] = weighted_m.get("precision_weighted", weighted_m.get("precision", 0.0))
            res["recall_weighted"] = weighted_m.get("recall_weighted", weighted_m.get("recall", 0.0))
        return res

    @torch.no_grad()
    def save_test_predictions(
        self,
        test_g: List[HeteroData],
        run_dir: Path,
        id2name: Optional[Dict[int, str]] = None,
    ) -> None:
        model = self.model
        device = self.device
        model.eval()
        all_logits, all_labels = [], []
        all_c_finals, all_v_acts = [], []
        utt_ids: List[str] = []

        for g in test_g:
            batch = Batch.from_data_list([g]).to(device)
            out = model(batch, return_dict=True)
            logits = out["logits"] if isinstance(out, dict) else out
            all_logits.append(logits.cpu())
            all_labels.append(g.emotion_labels.cpu())

            c_final = out.get("c_final") if isinstance(out, dict) else None
            v_act = out.get("v_act_initial") if isinstance(out, dict) else None
            if c_final is not None:
                all_c_finals.append(c_final.cpu())
            if v_act is not None:
                all_v_acts.append(v_act.cpu())

            g_uids = getattr(g["utterance"], "utterance_ids", None)
            if g_uids is not None:
                utt_ids.extend(g_uids)
            else:
                d_id = getattr(g, "dialog_id", "d")
                utt_ids.extend([f"{d_id}_{u}" for u in range(g["utterance"].audio_x.size(0))])

        if not all_logits:
            print("  Warning: No test utterances to save predictions for.")
            return

        logits_cat = torch.cat(all_logits, dim=0)
        labels_cat = torch.cat(all_labels, dim=0)
        c_final_cat = torch.cat(all_c_finals, dim=0) if all_c_finals else None
        v_act_cat = torch.cat(all_v_acts, dim=0) if all_v_acts else None
        ExperimentTracker.save_test_predictions(
            run_dir,
            utt_ids,
            logits_cat,
            labels_cat,
            id2name,
            concept_activations=c_final_cat,
            initial_concept_activations=v_act_cat,
        )
        print(f"  saved test_predictions.csv ({len(labels_cat)} utterances)")


class ConvMambaPipeline:
    """Builds the training loop and experiment orchestration for Conversational Mamba."""

    def train(
        self,
        graphs: Optional[List[HeteroData]] = None,
        **kwargs,
    ) -> Tuple[ConvMamba, Dict[str, list], Dict[str, Any]]:
        hidden_dim: int = kwargs.get("hidden_dim", config.MAMBA_HIDDEN_DIM)
        num_layers: int = kwargs.get("num_layers", config.MAMBA_NUM_LAYERS)
        d_state: int = kwargs.get("mamba_d_state", config.MAMBA_D_STATE)
        d_conv: int = kwargs.get("mamba_d_conv", config.MAMBA_D_CONV)
        expand: int = kwargs.get("mamba_expand", config.MAMBA_EXPAND)
        dropout: float = kwargs.get("dropout", config.MAMBA_DROPOUT)
        bidirectional: bool = kwargs.get("mamba_bidirectional", config.MAMBA_BIDIRECTIONAL)
        epochs: int = kwargs.get("epochs", config.MAMBA_EPOCHS)
        lr: float = kwargs.get("lr", config.MAMBA_LR)
        weight_decay: float = kwargs.get("weight_decay", config.MAMBA_WEIGHT_DECAY)
        batch_size: int = kwargs.get("batch_size", config.MAMBA_BATCH_SIZE)
        patience: int = kwargs.get("early_stopping_patience", config.MAMBA_EARLY_STOPPING_PATIENCE)
        seed: int = kwargs.get("seed", 42)
        device: Optional[str] = kwargs.get("device")
        num_classes: int = kwargs.get("num_classes", config.NUM_CLASSES)
        val_session: Optional[str] = kwargs.get("val_session", config.MAMBA_VAL_SESSION)
        test_session: Optional[str] = kwargs.get("test_session", config.MAMBA_TEST_SESSION)
        skip_test: bool = kwargs.get("skip_test", False)
        run_dir: Optional[Path] = kwargs.get("run_dir")
        verbose: bool = kwargs.get("verbose", True)
        n_concepts: int = kwargs.get("n_concepts", 0)
        id2name: Dict[int, str] = kwargs.get("id2name", config.ID2NAME)
        alpha: float = kwargs.get("alpha", config.JOINT_ALPHA)
        beta: float = kwargs.get("beta", config.JOINT_BETA)
        scheduler_patience: int = kwargs.get("scheduler_patience", config.MAMBA_SCHEDULER_PATIENCE)
        scheduler_factor: float = kwargs.get("scheduler_factor", config.MAMBA_SCHEDULER_FACTOR)
        lr_min: float = kwargs.get("lr_min", config.MAMBA_LR_MIN)

        if not graphs:
            raise ValueError("Training requires nonempty dialogue graphs")

        _device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        seed_everything(seed)
        print(f"ConvMamba Training (Dual-Track Selective SSM with Concept Bottlenecks)")
        print(f"device: {_device}, hidden: {hidden_dim}, layers: {num_layers}, d_state: {d_state}, dropout: {dropout}, epochs: {epochs}")

        print(f"\nTotal graphs: {len(graphs)}")

        d_name = str(kwargs.get("dataset_name", config.DATASET_NAME)).lower()
        default_test_s = "test" if d_name == "meld" else "Session5"
        test_s_name = str(test_session).strip() if test_session and str(test_session).strip().lower() not in {"none", "null", "", "false"} else default_test_s
        train_val, test_g = DialogueSplitter.get_fixed_split(graphs, val_sessions=[test_s_name])

        val_is_none = (val_session is None or str(val_session).strip().lower() in {"none", "null", "", "false"})
        if not val_is_none:
            val_s_name = str(val_session).strip()
            train_g, val_g = DialogueSplitter.get_fixed_split(train_val, val_sessions=[val_s_name])
        else:
            train_g = list(train_val)
            val_g = list(test_g)
            patience = 0  # Pure LOSO: no early stopping on test set

        train_utt = sum(g["utterance"].audio_x.size(0) for g in train_g)
        test_utt = sum(g["utterance"].audio_x.size(0) for g in test_g)
        val_utt = sum(g["utterance"].audio_x.size(0) for g in val_g)
        print(f"Train: {len(train_g)} dialogs / {train_utt} utterances")
        if not val_is_none:
            print(f"Val:   {len(val_g)} dialogs / {val_utt} utterances ({val_session})")
        print(f"Test:  {len(test_g)} dialogs / {test_utt} utterances ({test_s_name})")

        label_smoothing = float(kwargs.get("label_smoothing", 0.1))

        sample = graphs[0]
        node_dims: Dict[str, int] = {
            nt: (sample[nt].x.size(1) if hasattr(sample[nt], "x") and sample[nt].x is not None else hidden_dim)
            for nt in sample.node_types
        }

        use_cbm = bool(kwargs.get("use_cbm", getattr(config, "USE_CBM", True)))

        # Concept anchors for LCG
        concept_embeddings = kwargs.get("concept_embeddings")
        if concept_embeddings is None:
            concept_embeddings = getattr(sample, "concept_embeddings", None)
        if use_cbm:
            if concept_embeddings is None:
                try:
                    concept_embeddings = load_concept_anchor_embeddings(
                        device=device,
                        dataset_name=kwargs.get("dataset_name"),
                    )
                except Exception as e:
                    print(f"Warning: Could not compute concept anchors ({e}), generating random.")
                    concept_embeddings = torch.randn(n_concepts or 40, 768) * 0.02
            n_concepts = int(concept_embeddings.shape[0])
            concept_dim = int(concept_embeddings.shape[1])
        else:
            concept_embeddings = None
            n_concepts = 0
            concept_dim = 768

        utt_store = sample["utterance"]
        audio_dim = int(utt_store.audio_x.size(-1))
        text_dim = int(utt_store.text_x.size(-1))

        num_bottleneck_tokens = int(kwargs.get("num_bottleneck_tokens", getattr(config, "FUSION_NUM_BOTTLENECK_TOKENS", 16)))

        raw_partition = kwargs.get("concept_partition", None)
        concept_partition = resolve_concept_partition(n_concepts, partition=raw_partition) if (use_cbm and n_concepts > 0) else None

        contrast_temp = float(kwargs.get("contrast_temperature", getattr(config, "CONTRAST_TEMPERATURE", 0.3)))
        alpha_emb = kwargs.get("contrast_alpha_emb")
        alpha_act = kwargs.get("contrast_alpha_act")

        common_model_kwargs = dict(
            node_dims=node_dims,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            bidirectional=bidirectional,
            num_classes=num_classes,
            n_concepts=n_concepts,
            concept_embeddings=concept_embeddings,
            concept_dim=concept_dim,
            use_cbm=use_cbm,
            audio_dim=audio_dim,
            text_dim=text_dim,
            fusion_proj_dim=int(kwargs.get("fusion_proj_dim", getattr(config, "FUSION_PROJ_DIM", 256))),
            num_bottleneck_tokens=num_bottleneck_tokens,
            concept_partition=concept_partition,
            ablation=kwargs.get("ablation", "none"),
        )

        model = ConvMamba(**common_model_kwargs)
        model = model.to(_device)

        contrastive_criterion = None
        alpha = float(getattr(config, "JOINT_ALPHA", 0.2) if alpha is None else alpha)
        beta = float(getattr(config, "JOINT_BETA", 0.003) if beta is None else beta)

        if use_cbm and n_concepts > 0:
            contrastive_criterion = GraphCBMContrastiveCriterion(
                hidden_dim=hidden_dim,
                n_concepts=n_concepts,
                temperature=contrast_temp,
            ).to(_device)

        opt_params = list(model.parameters())
        if contrastive_criterion is not None:
            opt_params.extend(list(contrastive_criterion.parameters()))

        n_params = sum(p.numel() for p in opt_params)
        mamba_params = sum(p.numel() for p in model.mamba.parameters())
        print(f"Total parameters: {n_params:,} (Mamba backbone: {mamba_params:,})")

        optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=lr_min,
        )

        history: Dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "train_loss_task": [], "val_loss_task": [],
            "train_acc": [], "val_acc": [],
            "lr": [],
        }
        loss_keys = (
            "loss_emb", "loss_act", "loss_contrast",
            "loss_sparse", "loss_recon", "loss_sep", "loss_inv",
        )
        for lk in loss_keys:
            history[f"train_{lk}"] = []
            history[f"val_{lk}"] = []
        for c in range(num_classes):
            history[f"val_acc_class_{c}"] = []
            history[f"val_f1_class_{c}"] = []

        best_val_loss = float("inf")
        best_val_f1_weighted = -1.0
        best_state = None
        early_stop_counter = 0

        # Compute class weights with square-root smoothing to counter extreme class imbalance
        all_train_labels = torch.cat([g.emotion_labels for g in train_g])
        class_counts = torch.bincount(all_train_labels, minlength=num_classes).float()
        raw_inv_freq = all_train_labels.size(0) / (num_classes * class_counts.clamp(min=1.0))
        class_weights = torch.pow(raw_inv_freq, 0.5)
        class_weights = (class_weights / class_weights.mean()).to(_device)
        print(f"Class distribution (train): {class_counts.tolist()} | Class weights: {[round(w, 3) for w in class_weights.tolist()]}")

        trainer = ConvMambaTrainer(
            model=model,
            device=_device,
            batch_size=batch_size,
            contrastive_criterion=contrastive_criterion,
            alpha=alpha,
            beta=beta,
            alpha_emb=alpha_emb,
            alpha_act=alpha_act,
            num_classes=num_classes,
            label_smoothing=label_smoothing,
            class_weights=class_weights,
        )

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_m = trainer.train_epoch(graphs=train_g, optimizer=optimizer)

            val_m = trainer.evaluate(graphs=val_g)

            scheduler.step(val_m.get("loss_task", val_m["loss"]))

            history["train_loss"].append(train_m["loss"])
            history["val_loss"].append(val_m["loss"])
            history["train_loss_task"].append(train_m.get("loss_task", train_m["loss"]))
            history["val_loss_task"].append(val_m.get("loss_task", val_m["loss"]))
            history["train_acc"].append(train_m["acc"])
            history["val_acc"].append(val_m["acc"])
            history["lr"].append(optimizer.param_groups[0]["lr"])

            for c in range(num_classes):
                history[f"val_acc_class_{c}"].append(val_m.get(f"acc_class_{c}", 0.0))
                history[f"val_f1_class_{c}"].append(val_m.get(f"f1_class_{c}", 0.0))

            for lk in loss_keys:
                history[f"train_{lk}"].append(float(train_m[lk]) if lk in train_m else "")
                history[f"val_{lk}"].append(float(val_m[lk]) if lk in val_m else "")

            lr_now = optimizer.param_groups[0]["lr"]

            if verbose and (epoch == 1 or epoch % 10 == 0):
                train_l = train_m.get("loss_task", train_m["loss"])
                val_l = val_m.get("loss_task", val_m["loss"])
                log_str = (
                    f"Epoch {epoch:3d}/{epochs} "
                    f"| train_loss: {train_l:.4f} train_acc: {train_m['acc']:.4f} "
                    f"| val_loss: {val_l:.4f} val_acc: {val_m['acc']:.4f} "
                    f"| lr: {lr_now:.2e} | {time.time()-t0:.1f}s"
                )
                sub_losses = []
                for k in ["loss_sep", "loss_inv", "loss_recon", "loss_emb", "loss_act", "loss_sparse"]:
                    if k in train_m and float(train_m[k]) > 0.0:
                        short_k = k.replace("loss_", "")
                        sub_losses.append(f"{short_k}:{train_m[k]:.3f}")
                if sub_losses:
                    log_str += f"\n    losses: {', '.join(sub_losses)}"
                print(log_str)

            cur_f1_weighted = val_m.get("f1_weighted", val_m.get("acc", 0.0))
            cur_val_loss = val_m.get("loss_task", val_m["loss"])
            if cur_f1_weighted > best_val_f1_weighted + 1e-4 or (
                abs(cur_f1_weighted - best_val_f1_weighted) <= 1e-4 and cur_val_loss < best_val_loss
            ):
                best_val_f1_weighted = cur_f1_weighted
                best_val_loss = cur_val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            if patience > 0 and early_stop_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        final_val = trainer.evaluate(graphs=val_g)
        best_val_l = final_val.get("loss_task", best_val_loss)
        best_f1_w = final_val.get("f1_weighted", best_val_f1_weighted)
        print(f"\nBest val f1_weighted: {best_f1_w:.4f}  |  Best val loss: {best_val_l:.4f}  |  Final val acc: {final_val['acc']:.4f}")
        for c in range(num_classes):
            v_acc = final_val.get(f"acc_class_{c}", 0.0)
            v_f1 = final_val.get(f"f1_class_{c}", 0.0)
            print(f"  Val class {c} ({id2name.get(c, c)}): acc={v_acc:.4f}, f1={v_f1:.4f}")

        final_metrics: Dict[str, Any] = {}
        for prefix, m in [("val", final_val)]:
            for k, v in m.items():
                final_metrics[f"{prefix}_{k}"] = v

        final_test = None
        if not skip_test:
            final_test = trainer.evaluate(graphs=test_g)
            test_l = final_test.get("loss_task", final_test["loss"])
            print(f"\n--- Held-out Test ---")
            print(f"  Test loss: {test_l:.4f}  |  Test acc: {final_test['acc']:.4f}")
            for c in range(num_classes):
                t_acc = final_test.get(f"acc_class_{c}", 0.0)
                t_f1 = final_test.get(f"f1_class_{c}", 0.0)
                print(f"  Test class {c} ({id2name.get(c, c)}): acc={t_acc:.4f}, f1={t_f1:.4f}")
            for k, v in final_test.items():
                final_metrics[f"test_{k}"] = v

        # Root metrics reflect test evaluation if available, otherwise val
        target_eval = final_test if final_test is not None else final_val
        for k, v in target_eval.items():
            final_metrics[k] = v

        final_metrics["n_params"] = n_params
        final_metrics["mamba_params"] = mamba_params
        final_metrics["n_concepts"] = n_concepts
        final_metrics["n_train_utts"] = train_utt
        final_metrics["n_val_utts"] = val_utt
        final_metrics["n_test_utts"] = test_utt

        if run_dir is not None:
            ExperimentTracker.save_history(run_dir, history)
            if not skip_test:
                trainer.save_test_predictions(test_g, run_dir, id2name)

        return model, history, final_metrics

    def run(self, **kwargs) -> Any:
        """Run ConvMamba training with config defaults overridden by kwargs."""
        from src.models.graphs import ConversationalGraph

        # 1. Load or build dialogue graphs
        graphs = kwargs.pop("graphs", None)
        if graphs is None:
            manifest_path = kwargs.get("audio_manifest") or kwargs.get("text_manifest") or config.AUDIO_MANIFEST
            graphs = ConversationalGraph(
                manifest_path=manifest_path,
                text_manifest=kwargs.get("text_manifest"),
                emotion_map=kwargs.get("emotion_map"),
                audio_raw_path=kwargs.get("audio_raw_path") or kwargs.get("audio_raw"),
                text_raw_path=kwargs.get("text_raw_path") or kwargs.get("text_raw"),
                features_dir=kwargs.get("features_dir"),
                dataset_name=kwargs.get("dataset_name"),
            ).build()
            if not graphs:
                raise SystemExit("Failed to build dialogue data.")

        # 2. Check for LOSO 5-Fold Cross-Validation
        if kwargs.get("loso", False):
            d_name = str(kwargs.get("dataset_name") or config.DATASET_NAME).lower()
            if d_name != "iemocap":
                raise ValueError(f"LOSO is only applicable to IEMOCAP (5 sessions). Given dataset: {d_name}")

            sessions = ["Session1", "Session2", "Session3", "Session4", "Session5"]
            print(f"\n================================================================================")
            print(f" Starting 5-Fold Leave-One-Session-Out (LOSO) Cross-Validation")
            print(f" Dataset: {d_name.upper()} | Folds: {len(sessions)}")
            print(f" Training: 4 full sessions (100% of ~4,300 utterances, 0% val ratio)")
            print(f" Testing: 1 unseen session (~1,100 utterances)")
            print(f" Early stopping: Disabled (pure theoretical LOSO evaluation)")
            print(f"================================================================================\n")
            fold_results = []
            for fold_idx, test_sess in enumerate(sessions, 1):
                print(f"\n>>> [Fold {fold_idx}/5] Test Session: {test_sess} <<<")
                fold_kwargs = dict(kwargs)
                fold_kwargs["loso"] = False
                fold_kwargs["val_session"] = None
                fold_kwargs["test_session"] = test_sess
                model, history, final_metrics = self.run(graphs=graphs, **fold_kwargs)
                fold_results.append({
                    "fold": fold_idx,
                    "session": test_sess,
                    "acc": final_metrics.get("acc", final_metrics.get("test_acc", 0.0)),
                    "f1_weighted": final_metrics.get("f1_weighted", final_metrics.get("test_f1_weighted", 0.0)),
                    "f1_macro": final_metrics.get("f1_macro", final_metrics.get("test_f1_macro", 0.0)),
                    **{k: v for k, v in final_metrics.items() if (k.startswith("test_f1_class_") or k.startswith("f1_class_"))},
                })

            accs = [r["acc"] for r in fold_results]
            w_f1s = [r["f1_weighted"] for r in fold_results]
            m_f1s = [r["f1_macro"] for r in fold_results]

            print(f"\n================================================================================")
            print(f" 5-Fold LOSO Summary Results (IEMOCAP)")
            print(f"--------------------------------------------------------------------------------")
            for r in fold_results:
                print(f"  Fold {r['fold']} ({r['session']}): Acc={r['acc']*100:.2f}%, Weighted-F1={r['f1_weighted']*100:.2f}%, Macro-F1={r['f1_macro']*100:.2f}%")
            print(f"--------------------------------------------------------------------------------")
            print(f"  Mean Accuracy:    {float(np.mean(accs))*100:.2f}% ± {float(np.std(accs))*100:.2f}%")
            print(f"  Mean Weighted-F1: {float(np.mean(w_f1s))*100:.2f}% ± {float(np.std(w_f1s))*100:.2f}%")
            print(f"  Mean Macro-F1:    {float(np.mean(m_f1s))*100:.2f}% ± {float(np.std(m_f1s))*100:.2f}%")
            print(f"================================================================================\n")

            summary_metrics = {
                "loso_mean_acc": float(np.mean(accs)),
                "loso_std_acc": float(np.std(accs)),
                "loso_mean_f1_weighted": float(np.mean(w_f1s)),
                "loso_std_f1_weighted": float(np.std(w_f1s)),
                "loso_mean_f1_macro": float(np.mean(m_f1s)),
                "loso_std_f1_macro": float(np.std(m_f1s)),
                "fold_results": fold_results,
            }
            return None, {}, summary_metrics

        # 3. Setup run directory and experiment configuration
        tracker = ExperimentTracker()
        out_dir = Path(kwargs.get("output_dir") or config.OUTPUTS_DIR) / "checkpoints"
        exp_config = {
            "dataset_name": kwargs.get("dataset_name", config.DATASET_NAME),
            "modalities": "+".join(kwargs.get("modalities", ["text", "audio"])) if isinstance(kwargs.get("modalities"), (list, tuple)) else str(kwargs.get("modalities", "text+audio")),
            "epochs": kwargs.get("epochs", config.MAMBA_EPOCHS),
            "batch_size": kwargs.get("batch_size", config.MAMBA_BATCH_SIZE),
            "hidden_dim": kwargs.get("hidden_dim", config.MAMBA_HIDDEN_DIM),
            "num_layers": kwargs.get("num_layers", config.MAMBA_NUM_LAYERS),
            "d_state": kwargs.get("mamba_d_state", config.MAMBA_D_STATE),
            "d_conv": kwargs.get("mamba_d_conv", config.MAMBA_D_CONV),
            "expand": kwargs.get("mamba_expand", config.MAMBA_EXPAND),
            "lr": kwargs.get("lr", config.MAMBA_LR),
            "weight_decay": kwargs.get("weight_decay", config.MAMBA_WEIGHT_DECAY),
            "dropout": kwargs.get("dropout", config.MAMBA_DROPOUT),
            "use_cbm": kwargs.get("use_cbm", getattr(config, "USE_CBM", True)),
            **{k: v for k, v in kwargs.items() if isinstance(v, (int, float, str, bool)) and k not in {"graphs"}},
        }
        run_dir = tracker.create_run(out_dir, exp_config, dataset_name=exp_config.get("dataset_name"))

        # 3. Train model
        train_kwargs = dict(kwargs)
        train_kwargs.pop("graphs", None)
        train_kwargs["run_dir"] = run_dir
        model, history, final_metrics = self.train(
            graphs=graphs,
            **train_kwargs,
        )

        # 4. Save model and log run metrics
        tracker.save_model(run_dir, model)
        master_csv = out_dir / "runs_master.csv"
        metrics_row = {**exp_config, "timestamp": run_dir.name, **final_metrics}
        tracker.log_to_master(run_dir, metrics_row, master_path=master_csv)
        print(f"[tracker] Saved model to {run_dir / 'model.pt'} and logged to {master_csv}")

        return model, history, final_metrics


def run(**kwargs) -> Any:
    """Run ConvMamba training with config defaults overridden by kwargs."""
    return ConvMambaPipeline().run(**kwargs)