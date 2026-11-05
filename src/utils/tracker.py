import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

from src.config import config

CHECKPOINTS_DIR = config.OUTPUTS_DIR / "checkpoints"
MASTER_CSV = CHECKPOINTS_DIR / "runs_master.csv"


class MetricsCalculator:
    """Utility class for converting predictions/labels and computing classification metrics."""

    @staticmethod
    def to_numpy(
        preds_or_logits: Union[torch.Tensor, np.ndarray, list],
        labels: Union[torch.Tensor, np.ndarray, list],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert input predictions/logits and labels to 1D numpy integer arrays."""
        if torch.is_tensor(preds_or_logits):
            preds = preds_or_logits.argmax(dim=-1) if preds_or_logits.ndim > 1 else preds_or_logits
            preds_np = preds.detach().cpu().numpy()
        elif isinstance(preds_or_logits, np.ndarray):
            preds_np = preds_or_logits.argmax(axis=-1) if preds_or_logits.ndim > 1 else preds_or_logits
        else:
            preds_np = np.asarray(preds_or_logits)
            if preds_np.ndim > 1:
                preds_np = preds_np.argmax(axis=-1)

        if torch.is_tensor(labels):
            labels_np = labels.detach().cpu().numpy()
        else:
            labels_np = np.asarray(labels)

        return preds_np, labels_np

    @classmethod
    def compute_prf(
        cls,
        preds_or_logits: Union[torch.Tensor, np.ndarray, list],
        labels: Union[torch.Tensor, np.ndarray, list],
        average: str = "macro",
    ) -> Dict[str, float]:
        """Compute precision, recall, and F1 with specified averaging strategy."""
        preds, true = cls.to_numpy(preds_or_logits, labels)
        p, r, f, _ = precision_recall_fscore_support(true, preds, average=average, zero_division=0)
        return {
            "f1": float(f),
            "precision": float(p),
            "recall": float(r),
            f"f1_{average}": float(f),
            f"precision_{average}": float(p),
            f"recall_{average}": float(r),
        }


def compute_macro_metrics(
    preds_or_logits: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
) -> Dict[str, float]:
    """Return macro precision, recall, F1 from predictions/logits and ground-truth labels."""
    return MetricsCalculator.compute_prf(preds_or_logits, labels, average="macro")


def compute_weighted_metrics(
    preds_or_logits: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
) -> Dict[str, float]:
    """Return support-weighted precision, recall, F1 from predictions/logits and ground-truth labels."""
    return MetricsCalculator.compute_prf(preds_or_logits, labels, average="weighted")


class ExperimentTracker:
    """Class-based manager for tracking runs, checkpoints, metrics, and predictions."""

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        master_csv: Optional[Path] = None,
    ):
        self.base_dir = Path(base_dir or CHECKPOINTS_DIR)
        self.master_csv = Path(master_csv or MASTER_CSV)

    @staticmethod
    def infer_num_classes(metrics: Dict[str, Any]) -> int:
        """Infer the number of classes from per-class metric keys."""
        idxs = [
            int(k.rsplit("_", 1)[1])
            for k in metrics
            if (k.startswith("val_acc_class_") or k.startswith("test_acc_class_")
                or k.startswith("val_f1_class_") or k.startswith("test_f1_class_"))
        ]
        return max(idxs) + 1 if idxs else config.NUM_CLASSES

    @staticmethod
    def master_header(num_classes: int = 4) -> List[str]:
        """Build canonical CSV column header list for master run tracking."""
        header = [
            "timestamp",
            "hidden_dim", "num_layers", "d_state", "d_conv", "expand",
            "lr", "weight_decay", "epochs",
            "modalities",
            "n_concepts", "n_params",
            "n_train_utts", "n_val_utts", "n_test_utts",
        ]
        for split in ("val", "test"):
            header.extend([f"{split}_loss", f"{split}_acc"])
            header.extend([f"{split}_acc_class_{c}" for c in range(num_classes)])
            header.extend([f"{split}_f1_class_{c}" for c in range(num_classes)])
            header.extend([
                f"{split}_precision_macro",
                f"{split}_recall_macro",
                f"{split}_f1_macro",
                f"{split}_f1_weighted",
            ])
        header.append("run_dir")
        return header

    @classmethod
    def create_run(
        cls,
        base_dir: Optional[Path] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        dataset_name: Optional[str] = None,
    ) -> Path:
        """Create and initialize a run directory with timestamp and optional config dump."""
        target_dir = Path(base_dir or CHECKPOINTS_DIR)
        target_dir.mkdir(parents=True, exist_ok=True)

        dset = dataset_name
        if not dset and config_dict:
            dset = config_dict.get("dataset_name") or config_dict.get("dataset")
        if not dset:
            dset = getattr(config, "DATASET_NAME", None)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{str(dset).lower()}_{timestamp}" if dset else timestamp
        run_dir = target_dir / dir_name
        run_dir.mkdir(parents=True, exist_ok=True)

        if config_dict is not None:
            config_path = run_dir / "config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False, default=str)

        return run_dir

    @staticmethod
    def save_history(run_dir: Path, history: Dict[str, list]) -> Path:
        """Write epoch-level metric history to history.csv."""
        path = run_dir / "history.csv"
        if not history:
            return path
        fieldnames = list(history.keys())
        n_rows = max(len(v) for v in history.values()) if history else 0
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(n_rows):
                writer.writerow({k: (history[k][i] if i < len(history[k]) else "") for k in fieldnames})
        return path

    @staticmethod
    def save_model(run_dir: Path, model: nn.Module, filename: str = "model.pt") -> Path:
        """Save PyTorch model state dict to run directory."""
        path = run_dir / filename
        torch.save(model.state_dict(), path)
        return path

    @classmethod
    def log_to_master(
        cls,
        run_dir: Path,
        metrics: Dict[str, Any],
        master_path: Optional[Path] = None,
    ) -> None:
        """Append run summary metrics to the master CSV and save metrics.json in run_dir."""
        target_csv = Path(master_path or MASTER_CSV)
        target_csv.parent.mkdir(parents=True, exist_ok=True)

        # Save run-specific metrics.json
        try:
            with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
        except Exception:
            pass

        num_classes = cls.infer_num_classes(metrics)
        header = cls.master_header(num_classes=num_classes)

        exists = target_csv.is_file()
        if exists:
            with open(target_csv, "r", newline="", encoding="utf-8") as f:
                existing_header = next(csv.reader(f), None)
            if existing_header:
                header = existing_header

        row = {h: metrics.get(h, "") for h in header}
        if "modalities" in header and not row.get("modalities"):
            mods = metrics.get("modalities")
            row["modalities"] = "+".join(mods) if isinstance(mods, (list, tuple)) else str(mods or "")
        row["run_dir"] = str(run_dir)

        with open(target_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def save_test_predictions(
        run_dir: Path,
        utt_ids: List[str],
        logits: torch.Tensor,
        labels: torch.Tensor,
        id2name: Dict[int, str],
        concept_activations: Optional[torch.Tensor] = None,
        initial_concept_activations: Optional[torch.Tensor] = None,
        concept_names: Optional[List[str]] = None,
    ) -> Path:
        """Save per-utterance predictions, probabilities, and concept activations to test_predictions.csv."""
        path = run_dir / "test_predictions.csv"
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        num_classes = logits.size(1)

        fieldnames = ["utt_id", "true_label", "pred_label", "confidence"]
        fieldnames.extend([f"logit_{id2name[c]}" for c in range(num_classes)])
        fieldnames.extend([f"prob_{id2name[c]}" for c in range(num_classes)])

        # Prepare concept columns once (DRY)
        has_both = concept_activations is not None and initial_concept_activations is not None
        n_concepts = (
            concept_activations.size(1) if concept_activations is not None
            else (initial_concept_activations.size(1) if initial_concept_activations is not None else 0)
        )

        concept_specs: List[Tuple[str, torch.Tensor, int]] = []
        for k in range(n_concepts):
            c_name = concept_names[k] if concept_names and k < len(concept_names) else f"concept_{k:02d}"
            if has_both:
                concept_specs.append((f"c_raw_{c_name}", initial_concept_activations, k))
                concept_specs.append((f"c_final_{c_name}", concept_activations, k))
            elif concept_activations is not None:
                concept_specs.append((f"c_{c_name}", concept_activations, k))
            elif initial_concept_activations is not None:
                concept_specs.append((f"c_{c_name}", initial_concept_activations, k))

        fieldnames.extend([col_name for col_name, _, _ in concept_specs])

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(len(labels)):
                row = {
                    "utt_id": utt_ids[i] if i < len(utt_ids) else f"utt_{i}",
                    "true_label": id2name[int(labels[i].item())],
                    "pred_label": id2name[int(preds[i].item())],
                    "confidence": float(probs[i, preds[i]].item()),
                }
                for c in range(num_classes):
                    row[f"logit_{id2name[c]}"] = float(logits[i, c].item())
                    row[f"prob_{id2name[c]}"] = float(probs[i, c].item())

                for col_name, tensor_ref, k in concept_specs:
                    row[col_name] = float(tensor_ref[i, k].item())

                writer.writerow(row)
        return path
