import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import config, DATASET_PRESETS
from src.pipeline.generate_concepts import run as run_concept_generation
from src.pipeline.multimodal_activations import run as run_extract_features
from src.pipeline.train_mamba import run as run_mamba_train


DATASET_CHOICES = list(DATASET_PRESETS)

SESSION_DEFAULTS: Dict[str, Tuple[Optional[str], str]] = {
    "meld": ("dev", "test"),
    "iemocap": (None, "Session5"),
}


def resolve_sessions(
    dataset_name: str,
    val_session: Optional[str] = None,
    test_session: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """Resolve session split with precedence: CLI args > dataset-compatible config.yml > default value."""
    d_name = str(dataset_name).strip().lower()
    dv, tv = SESSION_DEFAULTS.get(d_name, (None, "Session5"))

    def is_session_compatible(s: Optional[str], ds: str) -> bool:
        if s is None:
            return True
        s_clean = str(s).strip().lower()
        if s_clean in {"none", "null", "", "false"}:
            return True
        if ds == "meld":
            return not s_clean.startswith("session")
        if ds == "iemocap":
            return s_clean.startswith("session")
        return True

    # 1. Resolve val_session: CLI args > config.yml > default value
    if val_session is not None:
        v_s = None if str(val_session).strip().lower() in {"none", "null", "", "false"} else str(val_session).strip()
    elif config.has_config_key("mamba", "val_session") and is_session_compatible(config.MAMBA_VAL_SESSION, d_name):
        v_s = config.MAMBA_VAL_SESSION
    else:
        v_s = dv

    # 2. Resolve test_session: CLI args > config.yml > default value
    if test_session is not None:
        t_s = tv if str(test_session).strip().lower() in {"none", "null", "", "false"} else str(test_session).strip()
    elif config.has_config_key("mamba", "test_session") and is_session_compatible(config.MAMBA_TEST_SESSION, d_name):
        t_s = config.MAMBA_TEST_SESSION
    else:
        t_s = tv

    return v_s, t_s


def add_dataset_arg(parser) -> None:
    parser.add_argument(
        "--dataset", type=str, default=config.DATASET_NAME,
        choices=DATASET_CHOICES,
        help=f"Dataset preset (default: {config.DATASET_NAME}).",
    )


def get_dataset_args(args) -> dict:
    d_name = getattr(args, "dataset", config.DATASET_NAME) or config.DATASET_NAME
    preset = DATASET_PRESETS.get(d_name, DATASET_PRESETS["iemocap"])
    return {
        "dataset_name": d_name,
        "num_classes": preset["num_classes"],
        "id2name": preset["id2name"],
        "emotion_map": preset["emotion_map"],
        "emotion_classes": preset["emotion_names"],
        "modalities": preset["modalities"],
        "audio_manifest": config.get_audio_manifest(d_name),
        "text_manifest": config.get_text_manifest(d_name),
        "visual_manifest": config.get_visual_manifest(d_name),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="concept-gkan",
        description="concept-gkan feature extraction and dynamic graph training utilities.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Concept Generation
    p_concept = subparsers.add_parser(
        "generate-concepts",
        help="Generate and filter a concept pool via LLM.",
    )
    add_dataset_arg(p_concept)
    p_concept.add_argument(
        "--emotion-classes", nargs="*", default=None,
        help="Override emotion class names (e.g. --emotion-classes negative positive).",
    )
    p_concept.add_argument(
        "--output-dir", type=Path, default=config.CONCEPTS_DIR,
        help=f"Directory to write concepts into (default: {config.CONCEPTS_DIR}).",
    )
    p_concept.add_argument(
        "--text-manifest", type=Path, default=None,
        help="Text manifest used for dataset-coverage filtering (default: auto-detected from dataset).",
    )
    p_concept.add_argument(
        "--device", type=str, default=None,
        help="torch device, e.g. 'cpu' or 'cuda' (default: auto).",
    )
    p_concept.add_argument("--target-count", type=int, default=None, help="Target total concept count.")
    p_concept.add_argument("--per-call", type=int, default=None, help="Concepts requested per LLM call.")
    p_concept.add_argument("--max-calls", type=int, default=None, help="Total LLM calls for concept generation.")
    p_concept.add_argument("--max-words", type=int, default=None, help="Max words per concept phrase.")

    # 2. Raw Feature Extraction
    p_act = subparsers.add_parser(
        "extract-features",
        help="Extract raw audio and text features into outputs/features/.",
    )
    add_dataset_arg(p_act)
    p_act.add_argument(
        "--modal", nargs="+", required=True, dest="modalities",
        choices=["audio", "text", "visual"],
        help="Which modalities to compute activations for.",
    )
    p_act.add_argument(
        "--audio-manifest", type=Path, default=None,
        help="Audio manifest (default: auto-detected from dataset).",
    )
    p_act.add_argument(
        "--text-manifest", type=Path, default=None,
        help="Text manifest (default: auto-detected from dataset).",
    )
    p_act.add_argument(
        "--visual-manifest", type=Path, default=None,
        help="Visual (OpenFace AU) manifest (default: auto-detected from dataset).",
    )
    p_act.add_argument(
        "--out-root", type=Path, default=config.FEATURES_DIR,
        help=f"Root for outputs (default: {config.FEATURES_DIR}).",
    )
    p_act.add_argument("--batch-size", type=int, default=None, help="Embedding batch size (audio/text).")
    p_act.add_argument("--device", type=str, default=None, help="torch device, e.g. 'cpu' or 'cuda' (default: auto).")
    p_act.add_argument(
        "--max-frames", type=int, default=getattr(config, "AUDIO_MAX_FRAMES", 200),
        help=f"Max audio frames for Wav2Vec2 (default: {getattr(config, 'AUDIO_MAX_FRAMES', 200)}).",
    )
    p_act.add_argument(
        "--max-duration", type=float, default=getattr(config, "AUDIO_DURATION_SEC", 4.0),
        help=f"Max audio duration in seconds (default: {getattr(config, 'AUDIO_DURATION_SEC', 4.0)}s).",
    )
    p_act.add_argument(
        "--visual-max-frames", type=int, default=64,
        help="Fixed frame count T for resampled visual AU sequences (default: 64).",
    )

    # 3. Train Conversational Mamba (ConvMamba)
    p_train = subparsers.add_parser(
        "train-mamba",
        help="Train Conversational Mamba (ConvMamba) with Dual-Track SSM and Concept Bottlenecks.",
    )
    add_dataset_arg(p_train)
    p_train.add_argument(
        "--epochs", type=int, default=getattr(config, "MAMBA_EPOCHS", 80),
        help=f"Max training epochs (default: {getattr(config, 'MAMBA_EPOCHS', 80)}).",
    )
    p_train.add_argument(
        "--batch-size", type=int, default=getattr(config, "MAMBA_BATCH_SIZE", 16),
        help=f"Number of dialogs per batch (0 = full-batch, default: {getattr(config, 'MAMBA_BATCH_SIZE', 16)}).",
    )
    p_train.add_argument(
        "--val-session", type=str, default=None,
        help="Validation session (e.g. 'dev' for meld, 'Session4' for iemocap). Auto-detected if not set.",
    )
    p_train.add_argument(
        "--test-session", type=str, default=None,
        help="Test session (e.g. 'test' for meld, 'Session5' for iemocap). Auto-detected if not set.",
    )
    p_train.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for train/val split and init (default: 42).",
    )
    p_train.add_argument(
        "--lr", type=float, default=getattr(config, "MAMBA_LR", 5e-4),
        help=f"Learning rate (default: {getattr(config, 'MAMBA_LR', 5e-4)}).",
    )
    p_train.add_argument(
        "--weight-decay", type=float, default=getattr(config, "MAMBA_WEIGHT_DECAY", 1e-4),
        help=f"Weight decay (default: {getattr(config, 'MAMBA_WEIGHT_DECAY', 1e-4)}).",
    )
    p_train.add_argument(
        "--hidden-dim", type=int, default=getattr(config, "MAMBA_HIDDEN_DIM", 128),
        help=f"Hidden dimension (default: {getattr(config, 'MAMBA_HIDDEN_DIM', 128)}).",
    )
    p_train.add_argument(
        "--num-layers", type=int, default=getattr(config, "MAMBA_NUM_LAYERS", 2),
        help=f"Number of Conversational Mamba layers (default: {getattr(config, 'MAMBA_NUM_LAYERS', 2)}).",
    )
    p_train.add_argument(
        "--d-state", "--mamba-d-state", dest="mamba_d_state", type=int, default=getattr(config, "MAMBA_D_STATE", 16),
        help=f"SSM state dimension N (default: {getattr(config, 'MAMBA_D_STATE', 16)}).",
    )
    p_train.add_argument(
        "--d-conv", "--mamba-d-conv", dest="mamba_d_conv", type=int, default=getattr(config, "MAMBA_D_CONV", 4),
        help=f"1D causal convolution kernel size (default: {getattr(config, 'MAMBA_D_CONV', 4)}).",
    )
    p_train.add_argument(
        "--expand", "--mamba-expand", dest="mamba_expand", type=int, default=getattr(config, "MAMBA_EXPAND", 2),
        help=f"Mamba block expansion factor (default: {getattr(config, 'MAMBA_EXPAND', 2)}).",
    )
    p_train.add_argument(
        "--bidirectional", dest="mamba_bidirectional", action="store_true", default=getattr(config, "MAMBA_BIDIRECTIONAL", True),
        help="Enable bidirectional selective scan for dialogue context.",
    )
    p_train.add_argument(
        "--no-bidirectional", dest="mamba_bidirectional", action="store_false",
        help="Disable bidirectional selective scan (causal only).",
    )
    p_train.add_argument(
        "--dropout", type=float, default=getattr(config, "MAMBA_DROPOUT", 0.3),
        help=f"Dropout rate (default: {getattr(config, 'MAMBA_DROPOUT', 0.3)}).",
    )
    p_train.add_argument(
        "--patience", "--early-stopping-patience", dest="early_stopping_patience", type=int,
        default=getattr(config, "MAMBA_EARLY_STOPPING_PATIENCE", 15),
        help=f"Early stopping patience (default: {getattr(config, 'MAMBA_EARLY_STOPPING_PATIENCE', 15)}).",
    )
    p_train.add_argument(
        "--loso", action="store_true", default=False,
        help="Run full 5-fold Leave-One-Session-Out (LOSO) cross-validation (pure session split, no val ratio).",
    )
    p_train.add_argument(
        "--cbm", dest="use_cbm", action="store_true", default=config.USE_CBM,
        help="Enable Graph CBM mode (default: from config).",
    )
    p_train.add_argument(
        "--no-cbm", dest="use_cbm", action="store_false",
        help="Disable Graph CBM mode.",
    )
    p_train.add_argument(
        "--fusion-proj-dim", "--proj-dim", dest="fusion_proj_dim", type=int, default=getattr(config, "FUSION_PROJ_DIM", 256),
        help=f"Common projection dimension in fusion (default: from config, {getattr(config, 'FUSION_PROJ_DIM', 256)}).",
    )
    p_train.add_argument(
        "--num-bottleneck-tokens", dest="num_bottleneck_tokens", type=int, default=getattr(config, "FUSION_NUM_BOTTLENECK_TOKENS", 16),
        help=f"Number of bottleneck latent tokens for cross-modal attention in BCAM (default: {getattr(config, 'FUSION_NUM_BOTTLENECK_TOKENS', 16)}).",
    )
    p_train.add_argument(
        "--lambda-sep", type=float, default=None,
        help=f"Orthogonality separation loss weight (default: from config, {getattr(config, 'FUSION_LAMBDA_SEP', 0.05)}).",
    )
    p_train.add_argument(
        "--lambda-inv", type=float, default=None,
        help=f"Cross-modal invariance loss weight (default: from config, {getattr(config, 'FUSION_LAMBDA_INV', 0.05)}).",
    )
    p_train.add_argument(
        "--lambda-recon", type=float, default=None,
        help=f"Modality reconstruction loss weight (default: from config, {getattr(config, 'FUSION_LAMBDA_RECON', 0.1)}).",
    )
    p_train.add_argument(
        "--features-dir", type=Path, default=config.FEATURES_DIR,
        help=f"Directory containing pre-extracted .npy features and masks (default: {config.FEATURES_DIR}).",
    )
    p_train.add_argument(
        "--data-dir", type=Path, default=None,
        help="Root directory for dataset, pre-extracted features, manifests, or concepts.",
    )
    p_train.add_argument(
        "--output-dir", type=Path, default=None,
        help="Root directory to save outputs, checkpoints, and runs_master.csv (default: outputs/).",
    )
    p_train.add_argument(
        "--device", type=str, default=None,
        help="torch device, e.g. 'cpu' or 'cuda' (default: auto).",
    )
    p_train.add_argument(
        "--ablation", type=str, default="none",
        choices=["none", "audio_only", "text_only"],
        help="Ablation mode for single-modality experiments ('none', 'audio_only', 'text_only').",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "generate-concepts":
        dset = get_dataset_args(args)
        stats = run_concept_generation(
            output_dir=args.output_dir,
            text_manifest=args.text_manifest or dset["text_manifest"],
            device=args.device,
            show_progress_bar=True,
            dataset_name=dset["dataset_name"],
            emotion_classes=args.emotion_classes or dset["emotion_classes"],
            modalities=dset["modalities"],
            target_count=getattr(args, "target_count", None),
            per_call=getattr(args, "per_call", None),
            max_calls=getattr(args, "max_calls", None),
            max_words=getattr(args, "max_words", None),
        )
        print("\n--- Concept generation stats ---")
        for k, v in stats.items():
            print(f"  {k:<18} {v}")
    elif args.command == "extract-features":
        dset = get_dataset_args(args)
        run_extract_features(
            modalities=args.modalities,
            out_root=args.out_root,
            audio_manifest=args.audio_manifest or dset["audio_manifest"],
            text_manifest=args.text_manifest or dset["text_manifest"],
            visual_manifest=args.visual_manifest or dset["visual_manifest"],
            batch_size=args.batch_size,
            device=args.device,
            dataset_name=dset["dataset_name"],
            show_progress_bar=True,
            max_frames=args.max_frames,
            max_duration=args.max_duration,
            visual_max_frames=args.visual_max_frames,
        )
    elif args.command == "train-mamba":
        dset = get_dataset_args(args)
        cli_kwargs = {k: v for k, v in vars(args).items() if k not in {"command", "dataset"}}
        d_name = dset["dataset_name"]

        if getattr(args, "output_dir", None):
            config.set_outputs_dir(args.output_dir)

        if getattr(args, "data_dir", None):
            data_root = Path(args.data_dir)
            if not getattr(args, "features_dir", None) or args.features_dir == config.FEATURES_DIR:
                for cand in [data_root / "outputs" / "features", data_root / "features", data_root]:
                    if cand.is_dir() and list(cand.glob(f"*{d_name}*audio_raw.npy") or cand.glob("*audio_raw.npy")):
                        cli_kwargs["features_dir"] = cand
                        break

        feat_dir = cli_kwargs.get("features_dir") or config.FEATURES_DIR
        cli_kwargs["features_dir"] = feat_dir
        if feat_dir:
            feat_p = Path(feat_dir)
            if feat_p.is_dir():
                for key, filename in [
                    ("audio_raw_path", f"{d_name}_audio_raw.npy"),
                    ("text_raw_path", f"{d_name}_text_raw.npy"),
                    ("audio_mask_path", f"{d_name}_audio_mask.npy"),
                    ("text_mask_path", f"{d_name}_text_mask.npy"),
                ]:
                    cand = feat_p / filename
                    if not cand.is_file():
                        cand = feat_p / filename.replace(f"{d_name}_", "")
                    if cand.is_file():
                        cli_kwargs[key] = cand

        val_session, test_session = resolve_sessions(
            dset["dataset_name"], cli_kwargs.get("val_session"), cli_kwargs.get("test_session"),
        )
        cli_kwargs["val_session"] = val_session
        cli_kwargs["test_session"] = test_session
        cli_kwargs.update(dset)
        run_mamba_train(**cli_kwargs)
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
