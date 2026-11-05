from pathlib import Path
from typing import List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
    logging as hf_logging,
)

hf_logging.set_verbosity_error()

from src.config import config


class TextEncoder:
    """Text Feature Encoder extracting token-level last hidden state representations."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        normalize: Optional[bool] = None,
        freeze_model: bool = True,
    ):
        self.model_name = model_name or config.EMBED_MODEL_NAME
        self.batch_size = batch_size or config.EMBED_BATCH_SIZE
        self.normalize = (
            config.EMBED_NORMALIZE if normalize is None else bool(normalize)
        )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(self.model_name).to(self.device)

        if freeze_model:
            self._freeze()

        self._embedding_dim = getattr(self.model.config, "hidden_size", 768)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _freeze(self) -> None:
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _extract_hidden(self, outputs) -> torch.Tensor:
        """Extract word-level/token-level representations by averaging the last 4 hidden layers [B, S, D]."""
        hidden = outputs.hidden_states if hasattr(outputs, "hidden_states") else outputs
        return torch.stack(hidden[-4:], dim=0).mean(dim=0)

    def encode(
        self,
        sentences: Union[str, List[str]],
        batch_size: Optional[int] = None,
        normalize: Optional[bool] = None,
        return_tensors: bool = False,
        return_mask: bool = False,
        show_progress_bar: bool = False,
        max_length: Optional[int] = None,
        **kwargs,
    ) -> Union[torch.Tensor, np.ndarray, Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]]:
        """Encode text into 3D token representations [N, max_length, D] by averaging the last 4 hidden layers.

        Args:
            sentences: Single string or list of text strings.
            batch_size: Batch size for tokenization and model inference.
            normalize: Whether to L2-normalize representations along embedding dimension.
            return_tensors: If True, returns PyTorch tensors; otherwise NumPy arrays.
            return_mask: If True, returns tuple of (embeddings, attention_mask).
            show_progress_bar: Whether to display a tqdm progress bar.
            max_length: Maximum sequence length; when None the tokenizer's own
                model_max_length is used.

        Returns:
            Representations: 3D tensor/array [N, max_length, D] (or [max_length, D] for single string).
            If return_mask=True, returns (representations, attention_mask).
        """
        single = isinstance(sentences, str)
        items = [sentences] if single else list(sentences)

        if len(items) == 0:
            raise ValueError("No text inputs provided.")

        bs = batch_size or self.batch_size
        norm = self.normalize if normalize is None else normalize
        if kwargs.get("normalize_embeddings") is not None:
            norm = bool(kwargs.get("normalize_embeddings"))

        target_len = max_length

        all_embeddings: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []

        self.model.eval()
        indices = range(0, len(items), bs)
        if show_progress_bar:
            indices = tqdm(indices, total=(len(items) + bs - 1) // bs, desc=f"Text encoder [{self.model_name}]")

        with torch.no_grad():
            for i in indices:
                chunk = items[i : i + bs]
                encoded_inputs = self.tokenizer(
                    chunk,
                    padding="max_length",
                    truncation=True,
                    max_length=target_len,
                    return_tensors="pt",
                )
                input_ids = encoded_inputs["input_ids"].to(self.device)
                attention_mask = encoded_inputs["attention_mask"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                # Average the last 4 hidden layers across layer dimension -> [B, max_length, D]
                last_hidden = self._extract_hidden(outputs)

                if norm:
                    last_hidden = F.normalize(last_hidden, p=2, dim=-1)

                all_embeddings.append(last_hidden.cpu())
                if return_mask:
                    all_masks.append(attention_mask.cpu())

        result = torch.cat(all_embeddings, dim=0)  # [N, max_length, D]
        if single:
            result = result[0]

        out_emb = result if return_tensors else result.numpy().astype(np.float32)
        if return_mask:
            mask_res = torch.cat(all_masks, dim=0)
            if single:
                mask_res = mask_res[0]
            out_mask = mask_res if return_tensors else mask_res.numpy().astype(np.int64)
            return out_emb, out_mask
        return out_emb

    def encode_sentences(
        self,
        sentences: Union[str, List[str]],
        batch_size: Optional[int] = None,
        normalize: Optional[bool] = None,
        return_tensors: bool = False,
        show_progress_bar: bool = False,
        max_length: int = 128,
    ) -> Union[torch.Tensor, np.ndarray]:
        """Encode text into 2D pooled sentence representations [N, D] (or [D] for a single string).

        Uses [CLS] token representation from the last hidden layer, L2 normalized.
        """
        single = isinstance(sentences, str)
        items = [sentences] if single else list(sentences)

        if len(items) == 0:
            raise ValueError("No text inputs provided.")

        bs = batch_size or 128
        norm = self.normalize if normalize is None else bool(normalize)

        all_embeddings: List[torch.Tensor] = []
        self.model.eval()
        indices = range(0, len(items), bs)
        if show_progress_bar:
            indices = tqdm(indices, total=(len(items) + bs - 1) // bs, desc=f"Text encoder [{self.model_name}]")

        with torch.no_grad():
            for i in indices:
                chunk = items[i : i + bs]
                encoded_inputs = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                input_ids = encoded_inputs["input_ids"].to(self.device)
                attention_mask = encoded_inputs["attention_mask"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                # Use [CLS] representation from last hidden layer: [B, D]
                cls_emb = outputs.hidden_states[-1][:, 0]

                if norm:
                    cls_emb = F.normalize(cls_emb, p=2, dim=-1)

                all_embeddings.append(cls_emb.cpu())

        result = torch.cat(all_embeddings, dim=0)  # [N, D]
        if single:
            result = result[0]

        return result if return_tensors else result.numpy().astype(np.float32)


class AudioEncoder(nn.Module):
    """Audio Feature Encoder extracting 2D representations from the last hidden layer of Wav2Vec 2.0."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        audio_sr: Optional[int] = None,
        batch_size: Optional[int] = None,
        normalize: Optional[bool] = None,
        freeze_model: bool = True,
        max_duration: Optional[float] = None,
        max_frames: Optional[int] = None,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name or config.AUDIO_EMBED_MODEL_NAME
        self.audio_sr = audio_sr or config.AUDIO_EMBED_SR
        self.batch_size = batch_size or config.AUDIO_EMBED_BATCH_SIZE
        self.normalize = normalize if normalize is not None else config.AUDIO_EMBED_NORMALIZE
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_duration = float(max_duration if max_duration is not None else getattr(config, "AUDIO_DURATION_SEC", 4.0))
        self.max_frames = int(max_frames if max_frames is not None else getattr(config, "AUDIO_MAX_FRAMES", 200))

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
        self.model = Wav2Vec2Model.from_pretrained(self.model_name)

        self._embedding_dim = getattr(self.model.config, "hidden_size", 768)

        if freeze_model:
            self._freeze()

        self.to(self.device)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _freeze(self) -> None:
        """Freeze pre-trained Wav2Vec2 backbone."""
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_wav(self, path: Union[str, Path], max_duration: Optional[float] = None) -> np.ndarray:
        """Load 16kHz mono audio waveform as float32 array, with fallback to silence on error."""
        dur = max_duration if max_duration is not None else self.max_duration
        p = Path(path)
        if not p.is_file():
            return np.zeros(int(self.audio_sr * 0.5), dtype=np.float32)
        try:
            wav, _ = librosa.load(str(p), sr=self.audio_sr, mono=True, duration=dur)
            if wav is None or len(wav) == 0:
                return np.zeros(int(self.audio_sr * 0.5), dtype=np.float32)
            max_samples = int(self.audio_sr * dur)
            if len(wav) > max_samples:
                wav = wav[:max_samples]
            return wav.astype(np.float32)
        except Exception:
            return np.zeros(int(self.audio_sr * 0.5), dtype=np.float32)

    def _load_single_wav(self, w: Union[str, Path, np.ndarray], max_duration: Optional[float] = None) -> np.ndarray:
        """Helper to load a single audio item as 1D float32 array."""
        dur = max_duration if max_duration is not None else self.max_duration
        if isinstance(w, (str, Path)):
            return self._load_wav(w, max_duration=dur)
        arr = np.asarray(w, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        max_samples = int(self.audio_sr * dur)
        if len(arr) > max_samples:
            arr = arr[:max_samples]
        return arr

    def _get_frame_attention_mask(
        self, num_frames: int, raw_attention_mask: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Convert raw audio sample attention mask to frame-level attention mask [B, T]."""
        return self.model._get_feature_vector_attention_mask(num_frames, raw_attention_mask)

    def _fix_num_frames(
        self,
        features: torch.Tensor,
        frame_mask: torch.Tensor,
        max_frames: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        target = max_frames or self.max_frames
        current = features.size(1)

        if current < target:
            pad_amount = target - current
            features = F.pad(
                features,
                (0, 0, 0, pad_amount),
                mode="constant",
                value=0.0,
            )

            frame_mask = F.pad(
                frame_mask,
                (0, pad_amount),
                mode="constant",
                value=0,
            )
        elif current > target:
            features = features[:, :target, :]
            frame_mask = frame_mask[:, :target]

        return features, frame_mask

    def encode(
        self,
        wavs: Union[str, Path, np.ndarray, List[Union[str, Path, np.ndarray]]],
        batch_size: Optional[int] = None,
        normalize: Optional[bool] = None,
        return_tensors: bool = False,
        return_mask: bool = False,
        show_progress_bar: bool = False,
        max_frames: Optional[int] = None,
        **kwargs,
    ) -> Union[torch.Tensor, np.ndarray, Tuple[Union[torch.Tensor, np.ndarray], Optional[Union[torch.Tensor, np.ndarray]]]]:
        """Encode audio waveforms into 3D frame representations [N, max_frames, D] from the last hidden layer.

        Args:
            wavs: Audio path(s) or raw waveforms.
            batch_size: Batch size for feature extraction and model inference.
            normalize: Whether to L2-normalize representations along embedding dimension.
            return_tensors: If True, returns PyTorch tensors; otherwise NumPy arrays.
            return_mask: If True, returns tuple of (embeddings, frame_mask).
            show_progress_bar: Whether to display a tqdm progress bar.
            max_frames: Target number of frames (default: self.max_frames or 200).

        Returns:
            Representations: 3D tensor/array [N, max_frames, D] (or [max_frames, D] for single item).
            If return_mask=True, returns (representations, frame_mask).
        """
        single = isinstance(wavs, (str, Path, np.ndarray)) and not isinstance(wavs, list)
        items = [wavs] if single else list(wavs)

        if len(items) == 0:
            raise ValueError("No audio inputs provided.")

        bs = batch_size or self.batch_size
        norm = self.normalize if normalize is None else normalize
        if kwargs.get("normalize_embeddings") is not None:
            norm = bool(kwargs.get("normalize_embeddings"))

        target_frames = max_frames or kwargs.get("max_frames") or self.max_frames

        all_embeddings: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []

        self.model.eval()
        iterator = range(0, len(items), bs)
        if show_progress_bar:
            iterator = tqdm(iterator, total=(len(items) + bs - 1) // bs, desc=f"Audio encoder [{self.model_name}]")

        max_dur = kwargs.get("max_duration", self.max_duration)

        with torch.inference_mode():
            for start in iterator:
                batch_items = items[start : start + bs]
                batch_wavs = [self._load_single_wav(item, max_duration=max_dur) for item in batch_items]
                inputs = self.feature_extractor(
                    batch_wavs,
                    sampling_rate=self.audio_sr,
                    return_tensors="pt",
                    padding=True,
                    return_attention_mask=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                outputs = self.model(**inputs, output_hidden_states=True)
                last_hidden = outputs.last_hidden_state

                raw_mask = inputs.get("attention_mask")
                num_frames = last_hidden.size(1)
                frame_mask = self._get_frame_attention_mask(num_frames=num_frames, raw_attention_mask=raw_mask)

                # Fix number of frames to target frames
                features, frame_mask = self._fix_num_frames(last_hidden, frame_mask, max_frames=target_frames)

                if norm:
                    features = F.normalize(features, p=2, dim=-1)

                all_embeddings.append(features.cpu())
                if return_mask:
                    all_masks.append(frame_mask.cpu())

        result = torch.cat(all_embeddings, dim=0)  # [N, max_frames, D]
        if single:
            result = result[0]

        out_emb = result if return_tensors else result.numpy().astype(np.float32)
        if return_mask:
            mask_res = torch.cat(all_masks, dim=0) if all_masks else None
            if mask_res is not None and single:
                mask_res = mask_res[0]
            out_mask = (mask_res if return_tensors else mask_res.numpy().astype(np.int64)) if mask_res is not None else None
            return out_emb, out_mask
        return out_emb
