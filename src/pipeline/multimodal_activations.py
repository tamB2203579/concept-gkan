import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import config
from src.utils.data_io import read_manifest
from src.utils.encoder import AudioEncoder, TextEncoder


class OpenFaceAU:
    """Reads and resamples OpenFace Action Unit trajectories from per-utterance CSVs."""

    AU_COL_RE = re.compile(r"^AU\d+_[rc]$")

    @staticmethod
    def csv_from_manifest_path(au_path: str) -> Path:
        """Map a visual manifest au_path (…/au/<sub>/<utt>.npy) to its OpenFace CSV (…/csv/<sub>/<utt>.csv)."""
        return Path(*(("csv" if part.lower() == "au" else part) for part in Path(au_path).parts)).with_suffix(".csv")

    @classmethod
    def read_sequence(cls, csv_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[str]]:
        """Read main-face, success==1 OpenFace AU rows; returns (sequence [t, D], timestamps [t], AU names).

        sequence is None when no valid frame is available.
        """
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = [h.strip() for h in next(reader, [])]
            au = [i for i, h in enumerate(header) if cls.AU_COL_RE.match(h)]
            names = [header[i] for i in au]
            col = {h: i for i, h in enumerate(header)}
            rows = [r for r in reader if len(r) >= len(header)]
        if not rows or not au:
            return None, None, names

        main = Counter(r[col["face_id"]].strip() for r in rows).most_common(1)[0][0] if "face_id" in col else None
        feats, times = [], []
        for r in rows:
            if main is not None and r[col["face_id"]].strip() != main:
                continue
            try:
                if "success" in col and int(float(r[col["success"]])) != 1:
                    continue
                feats.append([float(r[i]) for i in au])
            except ValueError:
                continue
            times.append(float(r[col["timestamp"]]) if "timestamp" in col else len(times))

        if not feats:
            return None, None, names
        seq, ts = np.asarray(feats, np.float32), np.asarray(times, np.float32)
        if ts.size != seq.shape[0] or not np.all(np.diff(ts) > 0):
            ts = np.arange(seq.shape[0], dtype=np.float32)
        return seq, ts, names

    @staticmethod
    def resample(seq: np.ndarray, times: np.ndarray, target_frames: int) -> np.ndarray:
        """Linearly resample a [t, D] sequence to a fixed [target_frames, D] grid over its duration."""
        T = max(1, int(target_frames))
        if seq.shape[0] == 1 or times[-1] - times[0] <= 1e-6:
            return np.repeat(seq[:1], T, axis=0)
        grid = np.linspace(times[0], times[-1], T, dtype=np.float32)
        return np.stack([np.interp(grid, times, seq[:, d]) for d in range(seq.shape[1])], axis=1).astype(np.float32)


class AudioFeatureExtractor:
    """Extracts Wav2Vec 2.0 / WavLM 3D features [N, max_frames, D] (50 Hz, 4s)."""

    def __init__(
        self,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        dataset_name: Optional[str] = None,
        normalize: Optional[bool] = None,
        max_frames: Optional[int] = None,
        max_duration: Optional[float] = None,
        show_progress_bar: bool = True,
    ):
        self.device = device
        self.batch_size = batch_size
        self.dataset_name = dataset_name or config.DATASET_NAME
        self.normalize = normalize
        self.max_frames = max_frames
        self.max_duration = max_duration
        self.show_progress_bar = show_progress_bar

    def extract(self, manifest: Path, raw_dir: Optional[Path] = None, **kwargs) -> None:
        from tqdm import tqdm

        target_duration = float(self.max_duration if self.max_duration is not None else getattr(config, "AUDIO_DURATION_SEC", 4.0))
        target_frames = int(self.max_frames if self.max_frames is not None else getattr(config, "AUDIO_MAX_FRAMES", 200))
        rows = read_manifest(manifest)
        encoder = AudioEncoder(
            device=self.device,
            normalize=self.normalize,
            max_duration=target_duration,
            max_frames=target_frames,
        )
        bs = self.batch_size or encoder.batch_size
        N = len(rows)

        d_name = self.dataset_name
        shape = (N, target_frames, encoder.embedding_dim)

        print(f"[audio] [{d_name}] Audio encoder: {encoder.model_name} | device: {encoder.device} | "
              f"sr: {encoder.audio_sr} | normalize: {encoder.normalize} | "
              f"duration: {encoder.max_duration}s | frames: {target_frames} | "
              f"shape: {shape} | batch_size: {bs}")

        audio_paths = []
        for r in rows:
            path_str = r.get("wav_path", "") or r.get("audio_path", "") or r.get("path", "")
            p = Path(path_str)
            if not p.is_absolute():
                p = config.DATASET_ROOT / p
            audio_paths.append(p)

        save_dir = raw_dir or config.FEATURES_DIR
        save_dir.mkdir(parents=True, exist_ok=True)
        raw_path = save_dir / f"{d_name}_audio_raw.npy"
        mask_path = save_dir / f"{d_name}_audio_mask.npy"

        # Pre-allocate memory-mapped files directly on disk (streaming writes, low RAM)
        mmap_arr = np.lib.format.open_memmap(
            raw_path,
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
        mmap_mask = np.lib.format.open_memmap(
            mask_path,
            mode="w+",
            dtype=np.uint8,
            shape=(N, target_frames),
        )

        indices = range(0, N, bs)
        if self.show_progress_bar:
            indices = tqdm(indices, total=(N + bs - 1) // bs, desc=f"Audio extraction [{encoder.model_name}]")

        encode_kwargs = {k: v for k, v in kwargs.items() if k not in ("max_frames", "max_duration")}
        for i in indices:
            chunk_paths = audio_paths[i : i + bs]
            chunk_emb, chunk_mask = encoder.encode(
                chunk_paths,
                batch_size=bs,
                normalize=encoder.normalize,
                show_progress_bar=False,
                max_frames=target_frames,
                return_mask=True,
                **encode_kwargs,
            )

            mmap_arr[i : i + len(chunk_paths)] = np.asarray(chunk_emb, dtype=np.float32)
            mmap_arr.flush()
            if chunk_mask is not None:
                mmap_mask[i : i + len(chunk_paths)] = np.asarray(chunk_mask, dtype=np.uint8)
                mmap_mask.flush()

        file_mb = raw_path.stat().st_size / (1024 * 1024)
        print(f"[audio] saved audio features {mmap_arr.shape} ({file_mb:.2f} MB) -> {raw_path}")
        print(f"[audio] saved audio mask {mmap_mask.shape} -> {mask_path}")


class TextFeatureExtractor:
    """Extracts BERT/RoBERTa 3D sequence tokens [N, max_length, D]."""

    def __init__(
        self,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        dataset_name: Optional[str] = None,
        show_progress_bar: bool = True,
    ):
        self.device = device
        self.batch_size = batch_size
        self.dataset_name = dataset_name or config.DATASET_NAME
        self.show_progress_bar = show_progress_bar

    def extract(self, manifest: Path, raw_dir: Optional[Path] = None, max_length: int = 64, **kwargs) -> None:
        from tqdm import tqdm

        rows = read_manifest(manifest)
        encoder = TextEncoder(device=self.device)
        bs = self.batch_size or encoder.batch_size
        N = len(rows)
        d_name = self.dataset_name
        target_len = max_length
        shape = (N, target_len, encoder.embedding_dim)
        mode_str = f"3D sequence [T={target_len} tokens]"

        print(f"[text] [{d_name}] BERT encoder: {encoder.model_name} | device: {encoder.device} | utterances: {N} | shape: {shape} [{mode_str}]")

        transcripts = [r.get("transcript", "") or "" for r in rows]

        save_dir = raw_dir or config.FEATURES_DIR
        save_dir.mkdir(parents=True, exist_ok=True)
        raw_path = save_dir / f"{d_name}_text_raw.npy"
        mask_path = save_dir / f"{d_name}_text_mask.npy"

        # Pre-allocate memory-mapped files directly on disk (streaming writes, low RAM)
        mmap_arr = np.lib.format.open_memmap(
            raw_path,
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
        mmap_mask = np.lib.format.open_memmap(
            mask_path,
            mode="w+",
            dtype=np.uint8,
            shape=(N, target_len),
        )

        indices = range(0, N, bs)
        if self.show_progress_bar:
            indices = tqdm(indices, total=(N + bs - 1) // bs, desc=f"Text extraction [{encoder.model_name}]")

        encode_kwargs = {k: v for k, v in kwargs.items() if k not in ("max_length",)}
        for i in indices:
            chunk_transcripts = transcripts[i : i + bs]
            chunk_emb, chunk_mask = encoder.encode(
                chunk_transcripts,
                batch_size=bs,
                normalize=True,
                show_progress_bar=False,
                max_length=target_len,
                return_mask=True,
                **encode_kwargs,
            )
            mmap_arr[i : i + len(chunk_transcripts)] = np.asarray(chunk_emb, dtype=np.float32)
            mmap_arr.flush()
            if chunk_mask is not None:
                mmap_mask[i : i + len(chunk_transcripts)] = np.asarray(chunk_mask, dtype=np.uint8)
                mmap_mask.flush()

        file_mb = raw_path.stat().st_size / (1024 * 1024)
        print(f"[text] saved {mode_str} text features {mmap_arr.shape} ({file_mb:.2f} MB) -> {raw_path}")
        print(f"[text] saved text mask {mmap_mask.shape} -> {mask_path}")


class VisualFeatureExtractor:
    """Stacks per-frame OpenFace Action Units into 3D sequence features [N, T, D]."""

    def __init__(
        self,
        dataset_name: Optional[str] = None,
        target_frames: Optional[int] = None,
        align_manifest: Optional[Path] = None,
        show_progress_bar: bool = True,
    ):
        self.dataset_name = dataset_name or config.DATASET_NAME
        self.target_frames = target_frames
        self.align_manifest = align_manifest
        self.show_progress_bar = show_progress_bar

    def extract(self, manifest: Path, raw_dir: Optional[Path] = None, **kwargs) -> None:
        """Read per-utterance OpenFace CSVs referenced by ``manifest`` (column ``au_path``).

        The main-face AU trajectory is linearly resampled to a fixed frame count, producing
        ``{dataset}_visual_raw.npy [N, T, D]`` and ``{dataset}_visual_mask.npy [N, T]``.

        When ``align_manifest`` is set (the audio/text manifest), rows follow its ``utt_id``
        order so the visual array indexes identically to the audio/text feature arrays.
        """
        from tqdm import tqdm

        d_name = self.dataset_name
        n_frames = int(self.target_frames if self.target_frames is not None else 64)

        rows = read_manifest(manifest)
        by_id: Dict[str, dict] = {r.get("utt_id", ""): r for r in rows}
        if self.align_manifest is not None:
            ref_ids = [r.get("utt_id", "") for r in read_manifest(self.align_manifest)]
        else:
            ref_ids = [r.get("utt_id", "") for r in rows]
        N = len(ref_ids)

        au_dim = 0
        for r in rows:
            try:
                au_dim = int(r.get("au_dim", 0))
            except (TypeError, ValueError):
                au_dim = 0
            if au_dim > 0:
                break
        if au_dim <= 0:
            au_dim = 35

        save_dir = raw_dir or config.FEATURES_DIR
        save_dir.mkdir(parents=True, exist_ok=True)
        raw_path = save_dir / f"{d_name}_visual_raw.npy"
        mask_path = save_dir / f"{d_name}_visual_mask.npy"

        print(f"[visual] [{d_name}] OpenFace AU sequences: utterances={N} | frames(T)={n_frames} | "
              f"dim(D)={au_dim} | shape=({N}, {n_frames}, {au_dim})")

        mmap_arr = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32, shape=(N, n_frames, au_dim))
        mmap_mask = np.lib.format.open_memmap(mask_path, mode="w+", dtype=np.uint8, shape=(N, n_frames))

        au_names: List[str] = []
        n_missing = 0
        indices: object = range(N)
        if self.show_progress_bar:
            indices = tqdm(indices, total=N, desc="Visual AU sequence extraction")

        for i in indices:
            r = by_id.get(ref_ids[i])
            seq = None
            if r is not None:
                csv_p = OpenFaceAU.csv_from_manifest_path(r.get("au_path", ""))
                if csv_p.is_file():
                    seq, ts, names = OpenFaceAU.read_sequence(csv_p)
                    if names and not au_names:
                        au_names = names
            if seq is None:
                mmap_mask[i] = 0
                n_missing += 1
                continue
            seq = OpenFaceAU.resample(seq, ts, n_frames)
            if seq.shape[1] != au_dim:
                seq = np.pad(seq, ((0, 0), (0, max(0, au_dim - seq.shape[1]))))[:, :au_dim]
            mmap_arr[i] = seq
            mmap_mask[i] = 1
            mmap_arr.flush()
            mmap_mask.flush()

        if not au_names:
            au_names = [f"AU{i:02d}" for i in range(au_dim)]

        file_mb = raw_path.stat().st_size / (1024 * 1024)
        print(f"[visual] saved AU sequences {mmap_arr.shape} ({file_mb:.2f} MB) -> {raw_path}")
        print(f"[visual] saved mask {mmap_mask.shape} -> {mask_path}")
        if n_missing:
            print(f"[visual] warning: {n_missing} utterances had no valid AU frames (mask=0)")


class FeatureExtractionPipeline:
    """Extracts 3D acoustic [N, 200, D], text [N, 64, D] and visual [N, T, D] features into outputs/features."""

    _RESERVED_KWARGS = ("max_frames", "max_duration", "max_length", "audio_normalize")

    def __init__(
        self,
        out_root: Optional[Path] = None,
        dataset_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        show_progress_bar: bool = True,
        max_frames: Optional[int] = None,
        max_duration: Optional[float] = None,
        max_length: Optional[int] = None,
        visual_max_frames: Optional[int] = None,
    ):
        self.d_name = dataset_name or config.DATASET_NAME
        self.feat_dir = out_root or config.FEATURES_DIR
        self.device = device
        self.batch_size = batch_size
        self.show_progress_bar = show_progress_bar
        self.max_frames = max_frames
        self.max_duration = max_duration
        self.max_length = max_length
        self.visual_max_frames = visual_max_frames

    def run(
        self,
        modalities: List[str],
        audio_manifest: Optional[Path] = None,
        text_manifest: Optional[Path] = None,
        visual_manifest: Optional[Path] = None,
        **kwargs,
    ) -> None:
        d_name = self.d_name
        feat_dir = self.feat_dir
        audio_manifest = audio_manifest or config.get_audio_manifest(d_name)
        text_manifest = text_manifest or config.get_text_manifest(d_name)
        visual_manifest = visual_manifest or config.get_visual_manifest(d_name)
        feat_dir.mkdir(parents=True, exist_ok=True)

        target_frames = int(self.max_frames if self.max_frames is not None else getattr(config, "AUDIO_MAX_FRAMES", 200))
        target_duration = float(self.max_duration if self.max_duration is not None else getattr(config, "AUDIO_DURATION_SEC", 4.0))
        target_len = int(self.max_length if self.max_length is not None else 64)

        audio_norm = kwargs.pop("audio_normalize", None)
        clean_kwargs = {k: v for k, v in kwargs.items() if k not in self._RESERVED_KWARGS}

        if "audio" in modalities:
            AudioFeatureExtractor(
                device=self.device,
                batch_size=self.batch_size,
                dataset_name=d_name,
                normalize=audio_norm,
                max_frames=target_frames,
                max_duration=target_duration,
                show_progress_bar=self.show_progress_bar,
            ).extract(manifest=audio_manifest, raw_dir=feat_dir, **clean_kwargs)

        if "text" in modalities:
            print(f"\n=== text ({d_name} 3D sequence token features [T={target_len} tokens]) ===")
            TextFeatureExtractor(
                device=self.device,
                batch_size=self.batch_size,
                dataset_name=d_name,
                show_progress_bar=self.show_progress_bar,
            ).extract(manifest=text_manifest, raw_dir=feat_dir, max_length=target_len, **clean_kwargs)

        if "visual" in modalities:
            target_visual_frames = int(
                self.visual_max_frames if self.visual_max_frames is not None else 64
            )
            print(f"\n=== visual ({d_name} OpenFace AU sequences [T={target_visual_frames} frames]) ===")
            VisualFeatureExtractor(
                dataset_name=d_name,
                target_frames=target_visual_frames,
                align_manifest=audio_manifest,
                show_progress_bar=self.show_progress_bar,
            ).extract(manifest=visual_manifest, raw_dir=feat_dir)


def run(
    modalities: List[str],
    out_root: Optional[Path] = None,
    audio_manifest: Optional[Path] = None,
    text_manifest: Optional[Path] = None,
    visual_manifest: Optional[Path] = None,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
    dataset_name: Optional[str] = None,
    show_progress_bar: bool = True,
    max_frames: Optional[int] = None,
    max_duration: Optional[float] = None,
    max_length: Optional[int] = None,
    visual_max_frames: Optional[int] = None,
    **kwargs,
) -> None:
    """Extract 3D acoustic [N, 200, D], text [N, 64, D] and visual [N, T, D] features directly into outputs/features."""
    pipeline = FeatureExtractionPipeline(
        out_root=out_root,
        dataset_name=dataset_name,
        device=device,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        max_frames=max_frames,
        max_duration=max_duration,
        max_length=max_length,
        visual_max_frames=visual_max_frames,
    )
    return pipeline.run(
        modalities=modalities,
        audio_manifest=audio_manifest,
        text_manifest=text_manifest,
        visual_manifest=visual_manifest,
        **kwargs,
    )
