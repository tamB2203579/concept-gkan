import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv

# Root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Load environment variables
repo_env = PROJECT_ROOT / ".env"
load_dotenv(repo_env if repo_env.exists() else None, override=True)

# Load repository configuration
CONFIG_FILE = PROJECT_ROOT / "config.yml"
if CONFIG_FILE.exists():
    with CONFIG_FILE.open("r", encoding="utf-8") as config_file:
        yaml_config = yaml.safe_load(config_file) or {}
    if not isinstance(yaml_config, Mapping):
        raise ValueError(f"{CONFIG_FILE} must contain a YAML mapping of setting names to values")
else:
    yaml_config = {}


def resolve_value(name: str, default: Any, section: str = "", nested: Any = None, aliases=()):
    """Resolve .env > nested config.yml > flat config.yml > default."""
    names = (name, *aliases)
    for key in names:
        if key in os.environ:
            return os.environ[key]

    if section:
        values = yaml_config.get(section, {}) or {}
        if not isinstance(values, Mapping):
            raise ValueError(f"{CONFIG_FILE} section {section!r} must be a mapping")

        if nested is not None:
            nested_keys = [nested] if isinstance(nested, str) else list(nested)
            for n_key in nested_keys:
                if isinstance(n_key, str) and "." in n_key:
                    parts = n_key.split(".")
                    cur = values
                    found = True
                    for p in parts:
                        if isinstance(cur, Mapping) and p in cur:
                            cur = cur[p]
                        else:
                            found = False
                            break
                    if found and cur is not None:
                        return cur
                elif n_key in values and values[n_key] is not None:
                    return values[n_key]
        else:
            key = name.lower()
            if key in values and values[key] is not None:
                return values[key]

    for key in names:
        if key in yaml_config and yaml_config[key] is not None:
            return yaml_config[key]
    return default


DATASET_ROOT = Path(PROJECT_ROOT.parent / "MER-Datasets/IEMOCAP")


DATASET_PRESETS = {
    "iemocap": {
        "emotion_map": {"ang": 0, "hap": 1, "sad": 2, "neu": 3},
        "emotion_names": ["ang", "hap", "sad", "neu"],
        "id2name": {0: "ang", 1: "hap", 2: "sad", 3: "neu"},
        "num_classes": 4,
        "modalities": ["text", "audio"],
        "dataset_description": "IEMOCAP speech dataset",
        "dataset_detail": "dyadic conversations between actors in scripted and improvised scenarios",
        "concept_examples": {
            "shared": [
                "hostile confrontational stance",
                "aggressive escalation dynamic",
                "enthusiastic celebratory engagement",
                "harmonious interpersonal rapport",
                "subdued sorrowful withdrawal",
                "resigned defensive vulnerability",
                "deliberate communicative balance",
                "calm cooperative interaction",
            ],
            "audio": [
                "sharp pitch elevation",
                "creaky vocal fry",
                "abrupt staccato delivery",
                "prolonged response hesitation",
                "subdued low-volume monotone",
                "drawn-out vowel elongation",
                "explosive acoustic intensity",
                "tremulous pitch wobble",
            ],
            "text": [
                "confrontational imperative vocabulary",
                "defensive self-justification phrasing",
                "hesitant mid-sentence self-correction",
                "clipped monosyllabic response",
                "rhetorical question construction",
                "excessive negation usage",
                "exclamatory enthusiastic phrasing",
                "hedged agreement phrasing",
            ],
        },
    },
    "meld": {
        "emotion_map": {
            "neutral": 0,
            "surprise": 1,
            "fear": 2,
            "sadness": 3,
            "joy": 4,
            "disgust": 5,
            "anger": 6,
        },
        "emotion_names": ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"],
        "id2name": {
            0: "neutral",
            1: "surprise",
            2: "fear",
            3: "sadness",
            4: "joy",
            5: "disgust",
            6: "anger",
        },
        "num_classes": 7,
        "modalities": ["text", "audio"],
        "dataset_description": "MELD 7-class dataset",
        "dataset_detail": "multi-party dialogues from the TV show Friends with 7 emotions: neutral, surprise, fear, sadness, joy, disgust, anger",
        "concept_examples": {
            "shared": [
                "bantering playful repartee",
                "tense confrontational exchange",
                "alarmed panicked coordination",
                "sympathetic sorrowful consoling",
                "astonished disbelief reaction",
                "scornful contemptuous mockery",
                "casual everyday exchange",
                "frustrated argumentative interruption",
            ],
            "audio": [
                "sarcastic vocal intonation",
                "overlapping fast-paced dialogue",
                "hesitant speech pauses",
                "subdued trailing voice",
                "exaggerated pitch contour",
                "abrupt interrupted speech",
                "explosive volume surge",
                "gasping breath of astonishment",
                "trembling pitch of panic",
                "sneering nasal vocal fry",
            ],
            "text": [
                "playful teasing vocabulary",
                "emphatic word repetition",
                "dismissive rhetorical phrasing",
                "extreme positive adjective",
                "hostile accusatory phrasing",
                "sarcastic question construction",
                "astonished disbelief exclamations",
                "alarmed anxious hesitation phrases",
                "revulsion and contempt terminology",
            ],
        },
    },
}


class Config:
    def __init__(self):
        self._custom_outputs_dir: Optional[Path] = None

    DATASET_NAME = resolve_value("DATASET_NAME", "iemocap", "dataset", "name")

    PROJECT_ROOT = PROJECT_ROOT
    DATASET_ROOT = DATASET_ROOT

    @property
    def OUTPUTS_DIR(self) -> Path:
        if self._custom_outputs_dir:
            return self._custom_outputs_dir
        val = resolve_value("OUTPUTS_DIR", None, "paths", "outputs_dir")
        if val:
            return Path(val)
        return PROJECT_ROOT / "outputs"

    @property
    def MANIFESTS_DIR(self) -> Path:
        val = resolve_value("MANIFESTS_DIR", None, "paths", "manifests_dir")
        if val:
            return Path(val)
        return PROJECT_ROOT / "outputs" / "manifests"

    @property
    def FEATURES_DIR(self) -> Path:
        val = resolve_value("FEATURES_DIR", None, "paths", "features_dir")
        if val:
            return Path(val)
        return self.OUTPUTS_DIR / "features"

    @property
    def CONCEPTS_DIR(self) -> Path:
        val = resolve_value("CONCEPTS_DIR", None, "paths", "concepts_dir")
        if val:
            return Path(val)
        return PROJECT_ROOT / "outputs" / "concepts"

    def set_outputs_dir(self, p: Any) -> None:
        self._custom_outputs_dir = Path(p) if p else None

    LLM_API_KEY = resolve_value("LLM_API_KEY", "", "llm", "api_key")
    LLM_BASE_URL = resolve_value("LLM_BASE_URL", "http://127.0.0.1:8092/v1", "llm", "base_url")
    LLM_MODEL_NAME = resolve_value("LLM_MODEL_NAME", "t4mla0510", "llm", "model_name")
    LLM_TEMPERATURE = float(resolve_value("LLM_TEMPERATURE", 0.7, "llm", "temperature"))

    EMBED_MODEL_NAME = resolve_value("EMBED_MODEL_NAME", "google-bert/bert-base-uncased", "text_embedding", "model_name")
    EMBED_BATCH_SIZE = int(resolve_value("EMBED_BATCH_SIZE", 32, "text_embedding", "batch_size"))
    EMBED_NORMALIZE = bool(resolve_value("EMBED_NORMALIZE", True, "text_embedding", "normalize"))

    AUDIO_EMBED_MODEL_NAME = resolve_value("AUDIO_EMBED_MODEL_NAME", "facebook/wav2vec2-base-960h", "audio_embedding", "model_name")
    AUDIO_EMBED_SR = int(resolve_value("AUDIO_EMBED_SR", 16000, "audio_embedding", "sampling_rate"))
    AUDIO_EMBED_BATCH_SIZE = int(resolve_value("AUDIO_EMBED_BATCH_SIZE", 8, "audio_embedding", "batch_size"))
    AUDIO_EMBED_NORMALIZE = bool(resolve_value("AUDIO_EMBED_NORMALIZE", True, "audio_embedding", "normalize"))

    def get_concepts_path(self, variant: str = "filtered", dataset_name: Optional[str] = None) -> Path:
        d = dataset_name or self.DATASET_NAME
        if variant in {"filtered", ""}:
            name = f"{d}_concepts_filtered.json"
            fallback = "concepts_filtered.json"
        elif variant == "original":
            name = f"{d}_concepts_original.json"
            fallback = "concepts_original.json"
        else:
            name = f"{d}_concepts_filtered_{variant}.json"
            fallback = f"concepts_filtered_{variant}.json"

        p = self.CONCEPTS_DIR / name
        legacy = self.CONCEPTS_DIR / fallback
        return p if p.is_file() else legacy

    # Feature extraction settings (3D [B, T, D])
    AUDIO_DURATION_SEC = float(resolve_value("AUDIO_DURATION_SEC", 4.0, "audio_embedding", ("duration_sec", "duration")))
    AUDIO_MAX_FRAMES = int(resolve_value("AUDIO_MAX_FRAMES", 200, "audio_embedding", ("max_frames", "audio_max_frames")))

    FUSION_NUM_BOTTLENECK_TOKENS = int(resolve_value("FUSION_NUM_BOTTLENECK_TOKENS", 16, "fusion", "num_bottleneck_tokens"))
    FUSION_PROJ_DIM = int(resolve_value("FUSION_PROJ_DIM", 128, "fusion", "proj_dim"))

    FUSION_LAMBDA_SEP = float(resolve_value("FUSION_LAMBDA_SEP", 0.05, "fusion", "lambda_sep"))
    FUSION_LAMBDA_INV = float(resolve_value("FUSION_LAMBDA_INV", 0.05, "fusion", "lambda_inv"))
    FUSION_LAMBDA_RECON = float(resolve_value("FUSION_LAMBDA_RECON", 0.1, "fusion", "lambda_recon"))

    # Conversational Mamba Settings
    MAMBA_HIDDEN_DIM = int(resolve_value("MAMBA_HIDDEN_DIM", 128, "mamba", ("hidden_dim", "dim")))
    MAMBA_NUM_LAYERS = int(resolve_value("MAMBA_NUM_LAYERS", 2, "mamba", "num_layers"))
    MAMBA_D_STATE = int(resolve_value("MAMBA_D_STATE", 16, "mamba", "d_state"))
    MAMBA_D_CONV = int(resolve_value("MAMBA_D_CONV", 4, "mamba", "d_conv"))
    MAMBA_EXPAND = int(resolve_value("MAMBA_EXPAND", 2, "mamba", "expand"))
    MAMBA_DROPOUT = float(resolve_value("MAMBA_DROPOUT", 0.3, "mamba", "dropout"))
    MAMBA_BIDIRECTIONAL = bool(resolve_value("MAMBA_BIDIRECTIONAL", True, "mamba", "bidirectional"))
    MAMBA_LR = float(resolve_value("MAMBA_LR", 5e-4, "mamba", "lr"))
    MAMBA_EPOCHS = int(resolve_value("MAMBA_EPOCHS", 80, "mamba", "epochs"))
    MAMBA_BATCH_SIZE = int(resolve_value("MAMBA_BATCH_SIZE", 16, "mamba", "batch_size"))
    USE_CBM = bool(resolve_value("USE_CBM", True, "mamba", ("use_cbm", "cbm")))

    def has_config_key(self, section: str, key: str) -> bool:
        """Check if a key is explicitly defined in config.yml."""
        if section in yaml_config and isinstance(yaml_config[section], Mapping):
            return key in yaml_config[section]
        return key in yaml_config

    @property
    def MAMBA_VAL_SESSION(self) -> Optional[str]:
        val = None
        if "mamba" in yaml_config and isinstance(yaml_config["mamba"], Mapping) and "val_session" in yaml_config["mamba"]:
            val = yaml_config["mamba"]["val_session"]
        elif "val_session" in yaml_config:
            val = yaml_config["val_session"]

        if val is not None:
            s = str(val).strip()
            if s.lower() in {"none", "null", "", "false"}:
                return None
            if self.DATASET_NAME == "meld" and s.lower().startswith("session"):
                return "dev"
            return s
        return "dev" if self.DATASET_NAME == "meld" else None

    @property
    def MAMBA_TEST_SESSION(self) -> str:
        val = None
        if "mamba" in yaml_config and isinstance(yaml_config["mamba"], Mapping) and "test_session" in yaml_config["mamba"]:
            val = yaml_config["mamba"]["test_session"]
        elif "test_session" in yaml_config:
            val = yaml_config["test_session"]

        if val is not None and str(val).strip().lower() not in {"none", "null", "", "false"}:
            s = str(val).strip()
            if self.DATASET_NAME == "meld" and s.lower().startswith("session"):
                return "test"
            return s
        return "test" if self.DATASET_NAME == "meld" else "Session5"

    MAMBA_WEIGHT_DECAY = float(resolve_value("MAMBA_WEIGHT_DECAY", 1e-3, "mamba", ("weight_decay",)))
    MAMBA_EARLY_STOPPING_PATIENCE = int(resolve_value("MAMBA_EARLY_STOPPING_PATIENCE", 15, "mamba", "early_stopping_patience"))
    MAMBA_SCHEDULER_PATIENCE = int(resolve_value("MAMBA_SCHEDULER_PATIENCE", 7, "mamba", ("scheduler_patience",)))
    MAMBA_SCHEDULER_FACTOR = float(resolve_value("MAMBA_SCHEDULER_FACTOR", 0.5, "mamba", ("factor", "scheduler_factor")))
    MAMBA_LR_MIN = float(resolve_value("MAMBA_LR_MIN", 1e-5, "mamba", "lr_min"))

    JOINT_ALPHA = float(resolve_value("JOINT_ALPHA", 0.2, "joint_training", ("alpha", "alpha_contrast", "alpha_mod")))
    JOINT_BETA = float(resolve_value("JOINT_BETA", 0.003, "joint_training", ("beta", "beta_sparse", "gamma_sparse")))
    CONTRAST_TEMPERATURE = float(resolve_value("CONTRAST_TEMPERATURE", 0.3, "joint_training", "contrast_temperature"))
    CONCEPT_TARGET_COUNT = int(resolve_value("CONCEPT_TARGET_COUNT", 50, "concepts", "target_count"))
    CONCEPT_MAX_WORDS = int(resolve_value("CONCEPT_MAX_WORDS", 5, "concepts", "max_words"))
    CONCEPT_PER_CALL = int(resolve_value("CONCEPT_PER_CALL", 50, "concepts", "per_call"))
    CONCEPT_MAX_CALLS = int(resolve_value("CONCEPT_MAX_CALLS", 10, "concepts", "max_calls"))
    CONCEPT_SUBMODULAR_ALPHA = float(resolve_value("CONCEPT_SUBMODULAR_ALPHA", 1.0, "submodular", "alpha"))
    CONCEPT_SUBMODULAR_BETA = float(resolve_value("CONCEPT_SUBMODULAR_BETA", 1.0, "submodular", "beta"))
    CONCEPT_SUBMODULAR_K_PER_CLASS = int(resolve_value("CONCEPT_SUBMODULAR_K_PER_CLASS", 6, "submodular", "k_per_class"))

    def get_dataset_preset(self, name: Optional[str] = None) -> dict:
        name = name or self.DATASET_NAME
        if name not in DATASET_PRESETS:
            raise KeyError(f"Unknown dataset {name!r}. Available: {list(DATASET_PRESETS)}")
        return dict(DATASET_PRESETS[name])

    @property
    def dataset_preset(self) -> dict: return self.get_dataset_preset()

    @property
    def EMOTION_MAP(self) -> dict: return self.dataset_preset["emotion_map"]

    @property
    def EMOTION_NAMES(self) -> list: return self.dataset_preset["emotion_names"]

    @property
    def ID2NAME(self) -> dict: return self.dataset_preset["id2name"]

    @property
    def NUM_CLASSES(self) -> int: return self.dataset_preset["num_classes"]

    @property
    def dataset_description(self) -> str: return self.dataset_preset["dataset_description"]

    @property
    def dataset_detail(self) -> str: return self.dataset_preset["dataset_detail"]

    def _manifest_path(self, mod: str, dataset_name: Optional[str] = None) -> Path:
        d = dataset_name or self.DATASET_NAME
        p, legacy = self.MANIFESTS_DIR / f"{d}_{mod}_manifest.csv", self.MANIFESTS_DIR / f"{mod}_manifest.csv"
        return legacy if not p.is_file() and legacy.is_file() else p

    def get_audio_manifest(self, dataset_name: Optional[str] = None) -> Path:
        return self._manifest_path("audio", dataset_name)

    def get_text_manifest(self, dataset_name: Optional[str] = None) -> Path:
        return self._manifest_path("text", dataset_name)

    def get_visual_manifest(self, dataset_name: Optional[str] = None) -> Path:
        return self._manifest_path("visual", dataset_name)

    @property
    def AUDIO_MANIFEST(self) -> Path:
        c = resolve_value("AUDIO_MANIFEST", None, "paths", "audio_manifest")
        return Path(c) if c else self.get_audio_manifest()

    @property
    def TEXT_MANIFEST(self) -> Path:
        c = resolve_value("TEXT_MANIFEST", None, "paths", "text_manifest")
        return Path(c) if c else self.get_text_manifest()

    @property
    def VISUAL_MANIFEST(self) -> Path:
        c = resolve_value("VISUAL_MANIFEST", None, "paths", "visual_manifest")
        return Path(c) if c else self.get_visual_manifest()



config = Config()
