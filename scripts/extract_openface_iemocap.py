"""Extract OpenFace facial Action Units (35-dim) for IEMOCAP with MediaPipe face crop.

Pipeline:
  1. ffmpeg speaker-panel crop: crop split-screen dialogs to speaker half.
  2. MediaPipe crop: detect face bbox, crop/scale to 512x512.
  3. OpenFace: run FeatureExtraction.exe on faces, pool 35 AUs into .npy.

Usage:
  python scripts/extract_openface_iemocap.py --jobs 8 --batch-size 32
"""


from __future__ import annotations
import os
os.environ.update(GLOG_minloglevel="3", TF_CPP_MIN_LOG_LEVEL="3", MEDIAPIPE_DISABLE_GPU="1")


import argparse, csv, json, re, subprocess, sys, threading, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import cv2, mediapipe as mp, numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision.face_detector import FaceDetector

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
for dir_path in (REPO_ROOT, SCRIPTS_DIR):
    if str(dir_path) not in sys.path:
        sys.path.insert(0, str(dir_path))

try:
    from src.config import config as app_config
    DEFAULT_DATASET_ROOT = Path(app_config.DATASET_ROOT)
except Exception:
    DEFAULT_DATASET_ROOT = Path(r"E:\MER-Datasets\IEMOCAP")

DEFAULT_OPENFACE_EXE = Path(r"C:\OpenFace\FeatureExtraction.exe")
DEFAULT_MEDIAPIPE_MODEL = Path("outputs/models/blaze_face_full_range.tflite")
MEDIAPIPE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite"

DEFAULT_PANEL_MAP: Dict[str, Dict[str, str]] = {
    "Ses01F": {"F": "left", "M": "right"},
    "Ses01M": {"M": "left", "F": "right"},
    "Ses02F": {"F": "left", "M": "right"},
    "Ses02M": {"M": "left", "F": "right"},
    "Ses03F": {"F": "left", "M": "right"},
    "Ses03M": {"M": "left", "F": "right"},
    "Ses04F": {"F": "left", "M": "right"},
    "Ses04M": {"M": "left", "F": "right"},
    "Ses05F": {"F": "left", "M": "right"},
    "Ses05M": {"M": "left", "F": "right"},
}

KEEP_EMOTIONS = {"ang", "hap", "sad", "neu"}
MERGE_RULES = {"exc": "hap"}
EMOTION_NAMES = {"ang": "anger", "hap": "happiness", "sad": "sadness", "neu": "neutral"}
SHARED_FIELDS = ["session", "dialog", "utt_id", "speaker", "emotion", "emotion_name", "valence", "activation", "dominance"]
FACE_FIELDS = ["au_path", "num_frames", "valid_frames", "au_dim"]

EMO_LINE_RE = re.compile(r"^\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s+(\S+)\s+(\S+)\s+\[([\d.,\s-]+)\]")
AU_COL_RE = re.compile(r"^AU\d+_[rc]$")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".mpg", ".mpeg", ".wmv"}


# Helper: Subprocess Execution
def cmd_ok(cmd: List[str], timeout: float = 300) -> bool:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout).returncode == 0
    except Exception:
        return False


# Metadata & Clip Management
def speaker_from_utt(utt_id: str) -> str:
    m = re.search(r"_([FM])\d+$", utt_id)
    return m.group(1) if m else "?"


def parse_emo_evaluation(emo_path: Path) -> List[Dict]:
    entries = []
    with emo_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = EMO_LINE_RE.match(line.strip())
            if not m:
                continue
            s, e, uid, emo, vad = m.groups()
            try:
                v, a, d = [float(x.strip()) for x in vad.split(",")[:3]]
            except ValueError:
                v = a = d = -1.0
            entries.append({"start": float(s), "end": float(e), "utt_id": uid,
                            "emotion": emo, "valence": v, "activation": a, "dominance": d})
    return entries


def discover_utterances(dataset_root: Path) -> List[Dict]:
    utts = []
    for s_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("Session")):
        emo_dir = s_dir / "dialog" / "EmoEvaluation"
        if not emo_dir.is_dir():
            continue
        for emo_file in sorted(emo_dir.glob("Ses*.txt")):
            for entry in parse_emo_evaluation(emo_file):
                emo = MERGE_RULES.get(entry["emotion"], entry["emotion"])
                if emo not in KEEP_EMOTIONS:
                    continue
                uid = entry["utt_id"]
                utts.append({
                    "session": s_dir.name, "dialog": emo_file.stem, "utt_id": uid,
                    "speaker": speaker_from_utt(uid), "emotion": emo,
                    "emotion_name": EMOTION_NAMES.get(emo, emo),
                    **{k: entry[k] for k in ("valence", "activation", "dominance", "start", "end")},
                })
    return utts


def find_clip(clips_root: Path, utt: Dict) -> Optional[Path]:
    dialog_dir = clips_root / utt["session"] / utt["dialog"]
    if not dialog_dir.is_dir():
        return None
    for cand in sorted(dialog_dir.glob(f"{utt['utt_id']}.*")):
        if cand.suffix.lower() in VIDEO_SUFFIXES:
            return cand
    return None


def crop_panel(clip: Path, panel: str, clip_out: Path) -> bool:
    clip_out.parent.mkdir(parents=True, exist_ok=True)
    x = "0" if panel == "left" else "iw/2"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip),
           "-vf", f"crop=iw/2:ih:{x}:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(clip_out)]
    return cmd_ok(cmd, 600) and clip_out.is_file() and clip_out.stat().st_size > 0


def dialog_prefix(dialog: str) -> str:
    return dialog.split("_", 1)[0]


def read_extraction_mode(out_root: Path) -> Optional[Dict]:
    path = out_root / "extraction_mode.json"
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def speaker_panel(panel_map: Dict[str, Dict[str, str]], utt: Dict) -> Optional[str]:
    prefix = dialog_prefix(utt["dialog"])
    actors = panel_map.get(prefix)
    if not actors and prefix and prefix[-1].upper() in ("F", "M"):
        marker = prefix[-1].upper()
        partner = "M" if marker == "F" else "F"
        actors = {marker: "left", partner: "right"}
    if not actors:
        return None
    p = actors.get(str(utt["speaker"]).upper())
    return p if p in ("left", "right") else None


# MediaPipe Face Cropping
local_detector = threading.local()


def ensure_mediapipe_model(model_path: Path) -> Path:
    model_path = model_path.resolve()
    if not model_path.is_file() or model_path.stat().st_size == 0:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading MediaPipe face detector model (~230 KB) ...")
        urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, model_path)
    return model_path


def select_face_detection(detections, frame_h: Optional[int] = None):
    if not detections:
        return None
    valid = detections
    if frame_h is not None:
        valid = [d for d in detections if d.bounding_box.origin_y < frame_h * 0.65]
        if not valid:
            valid = detections
    return min(valid, key=lambda d: d.bounding_box.origin_y)


c_stderr_lock = threading.Lock()


@contextmanager
def suppress_c_stderr():
    """Suppress C/C++ level stderr messages (such as TFLite / abseil warnings)."""
    null_fd = None
    save_fd = None
    try:
        null_fd = os.open(os.devnull, os.O_RDWR)
        save_fd = os.dup(2)
        os.dup2(null_fd, 2)
        yield
    except Exception:
        yield
    finally:
        try:
            if save_fd is not None:
                os.dup2(save_fd, 2)
                os.close(save_fd)
            if null_fd is not None:
                os.close(null_fd)
        except Exception:
            pass


def get_thread_face_detector(model_path: Path) -> "FaceDetector":
    if not hasattr(local_detector, "detector"):
        with c_stderr_lock:
            with suppress_c_stderr():
                base_options = python.BaseOptions(model_asset_path=str(model_path.resolve()))
                options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.20)
                local_detector.detector = vision.FaceDetector.create_from_options(options)
    return local_detector.detector


def crop_face_mediapipe(clip: Path, out_path: Path, model_path: Path, size: int = 512) -> bool:
    """Detect face using MediaPipe and crop/scale video to 512x512 with ffmpeg."""
    cap = cv2.VideoCapture(str(clip.resolve()))
    if not cap.isOpened():
        return False
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0 or W <= 0 or H <= 0:
        cap.release()
        return False

    sample_indices = set(np.linspace(0, max(0, total - 1), min(20, max(1, total)), dtype=int))
    boxes = []
    idx = 0
    detector = get_thread_face_detector(model_path)
    while cap.isOpened() and len(boxes) < 20:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in sample_indices:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            det = select_face_detection(res.detections, H)
            if det is not None:
                b = det.bounding_box
                boxes.append((b.origin_x, b.origin_y, b.width, b.height))
        idx += 1
    cap.release()

    if not boxes:
        return False

    med = np.median(boxes, axis=0)
    x, y, w, h = med
    cx, cy = x + w / 2.0, y + h / 2.0
    multiplier = 3.0 if "full" in str(model_path).lower() else 2.0
    span = max(w, h) * multiplier
    x0 = max(0, int(cx - span / 2.0))
    y0 = max(0, int(cy - span / 2.0))
    w0 = min(W - x0, int(span))
    h0 = min(H - y0, int(span))
    w0 -= (w0 % 2)
    h0 -= (h0 % 2)
    if w0 <= 10 or h0 <= 10:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"crop={w0}:{h0}:{x0}:{y0},scale={size}:{size}"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip.resolve()),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(out_path.resolve())]
    ok = cmd_ok(cmd, 600) and out_path.is_file() and out_path.stat().st_size > 1024
    if not ok and out_path.is_file():
        out_path.unlink(missing_ok=True)
    return ok


# OpenFace Execution & AU Pooling
def run_openface(exe: Path, clips: List[Path], out_dir: Path) -> Tuple[bool, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe)]
    for c in clips:
        cmd += ["-f", str(c.resolve())]
    cmd += ["-out_dir", str(out_dir.resolve()), "-aus", "-q"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(exe.parent))
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or "").strip().splitlines()[-2:]
            return False, f"exit {res.returncode}: {' / '.join(tail)}"
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def pool_au_csv(csv_path: Path) -> Tuple[np.ndarray, int, int, List[str]]:
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader, [])]
        au_idx = [i for i, h in enumerate(header) if AU_COL_RE.match(h)]
        if not au_idx:
            raise ValueError("no AU columns in OpenFace CSV")
        au_names = [header[i] for i in au_idx]
        col = {name: i for i, name in enumerate(header)}
        rows = [r for r in reader if len(r) >= len(header)]

    main_face = None
    if "face_id" in col and rows:
        counts = Counter(r[col["face_id"]].strip() for r in rows)
        main_face = counts.most_common(1)[0][0] if counts else None

    total = valid = 0
    acc = np.zeros(len(au_idx), dtype=np.float64)
    for r in rows:
        if main_face is not None and r[col["face_id"]].strip() != main_face:
            continue
        total += 1
        if "success" in col and int(float(r[col["success"]])) != 1:
            continue
        try:
            acc += np.array([float(r[i]) for i in au_idx], dtype=np.float64)
            valid += 1
        except ValueError:
            pass
    feat = acc / valid if valid else np.zeros(len(au_idx), dtype=np.float64)
    return feat, total, valid, au_names


def pool_task(task: Dict) -> Dict:
    res = {"utt": task["utt"], "csv_path": task["csv_path"], "npy_path": task["npy_path"],
           "ok": False, "num_frames": 0, "valid_frames": 0, "au_names": None, "error": ""}
    csv_p = task["csv_path"]
    if not csv_p.is_file():
        res["error"] = task.get("err") or "no OpenFace CSV produced"
        return res
    try:
        feat, tot, val, names = pool_au_csv(csv_p)
        task["npy_path"].parent.mkdir(parents=True, exist_ok=True)
        np.save(task["npy_path"], feat)
        res.update({"ok": True, "num_frames": tot, "valid_frames": val, "au_names": names})
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    return res


def process_batch(batch: List[Dict], exe: Path, overwrite: bool) -> List[Dict]:
    todo = [t for t in batch if overwrite or not t["csv_path"].is_file()]
    if todo:
        out_dir = todo[0]["csv_path"].parent
        ok, msg = run_openface(exe, [t["clip"] for t in todo], out_dir)
        if not ok:
            todo[0]["err"] = msg
        missing = [t for t in todo if not t["csv_path"].is_file()]
        if missing and len(todo) > 1:
            for task in missing:
                ok, msg = run_openface(exe, [task["clip"]], out_dir)
                if not ok:
                    task["err"] = msg

        # Fallback to speaker_clip if face clip failed OpenFace extraction
        still_missing = [
            t for t in todo
            if not t["csv_path"].is_file()
            and t.get("speaker_clip")
            and t["clip"] != t["speaker_clip"]
            and t["speaker_clip"].is_file()
            and t["speaker_clip"].stat().st_size > 1024
        ]
        if still_missing:
            for task in still_missing:
                ok, msg = run_openface(exe, [task["speaker_clip"]], out_dir)
                if not ok:
                    task["err"] = msg
    return [pool_task(t) for t in batch]


def make_batches(tasks: List[Dict], batch_size: int) -> List[List[Dict]]:
    batches: List[List[Dict]] = []
    for t in tasks:
        key = t["csv_path"].parent
        if batches and batches[-1] and batches[-1][0]["csv_path"].parent == key and len(batches[-1]) < batch_size:
            batches[-1].append(t)
        else:
            batches.append([t])
    return batches


# Main CLI Arguments & Runner
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python scripts/extract_openface_iemocap.py",
        description="Extract OpenFace 35-AU features for IEMOCAP with MediaPipe face crop.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT, help="IEMOCAP dataset root.")
    p.add_argument("--clips-root", type=Path, default=None, help="Clips root (default: <dataset-root>/Raw).")
    p.add_argument("--out-root", type=Path, default=Path("outputs/features/iemocap_openface"), help="Feature output directory.")
    p.add_argument("--exe", type=Path, default=DEFAULT_OPENFACE_EXE, help="Path to FeatureExtraction.exe.")
    p.add_argument("--jobs", type=int, default=8, help="Parallel worker threads.")
    p.add_argument("--batch-size", type=int, default=32, help="Clips per OpenFace batch.")
    p.add_argument("--no-mediapipe", action="store_true", help="Skip MediaPipe face cropping.")
    p.add_argument("--overwrite", action="store_true", help="Re-run OpenFace even if CSV already exists.")
    p.add_argument("--limit", type=int, default=0, help="Max utterances to process (0 = all).")
    p.add_argument("--utt-ids", type=str, default="", help="Comma-separated utterance IDs to process.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    out_root, manifest_dir = args.out_root.resolve(), Path("outputs/manifests").resolve()
    dataset_root = args.dataset_root.resolve()
    clips_root = (args.clips_root or (dataset_root / "Raw")).resolve()
    exe = args.exe.resolve()

    if not dataset_root.is_dir():
        raise SystemExit(f"Dataset root not found: {dataset_root}")
    if not clips_root.is_dir():
        raise SystemExit(f"Clips root not found: {clips_root}")
    if not exe.is_file():
        raise SystemExit(f"OpenFace binary not found: {exe}")

    utterances = discover_utterances(dataset_root)
    if args.utt_ids.strip():
        wanted = {u.strip() for u in args.utt_ids.split(",") if u.strip()}
        utterances = [u for u in utterances if u["utt_id"] in wanted]
    if args.limit > 0:
        utterances = utterances[:args.limit]
    if not utterances:
        raise SystemExit("No utterances to process.")

    # 1. Locate raw utterance clips
    tasks = [{"utt": u, "clip": find_clip(clips_root, u)} for u in utterances]
    tasks = [t for t in tasks if t["clip"] is not None]
    if not tasks:
        raise SystemExit(f"No video clips found in {clips_root}")

    # 2. ffmpeg speaker-panel half cropping
    panel_map = DEFAULT_PANEL_MAP
    crop_dir = (clips_root.parent / f"{clips_root.name}_speaker").resolve()
    if panel_map:
        crop_tasks = []
        for t in tasks:
            panel = speaker_panel(panel_map, t["utt"])
            if panel:
                out = crop_dir / t["utt"]["session"] / t["utt"]["dialog"] / f"{t['utt']['utt_id']}.mp4"
                if out.is_file() and out.stat().st_size > 0:
                    t["clip"] = out
                else:
                    crop_tasks.append((t, out, panel))
        if crop_tasks:
            print(f"Cropping {len(crop_tasks)} speaker panels ({args.jobs} workers) ...")
            c_done = 0
            c_start = time.time()
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                futures = {pool.submit(crop_panel, t["clip"], p, o): (t, o) for t, o, p in crop_tasks}
                for fut in as_completed(futures):
                    t, o = futures[fut]
                    if fut.result():
                        t["clip"] = o
                    c_done += 1
                    if c_done % 10 == 0 or c_done == len(crop_tasks):
                        c_rate = c_done / max(0.001, time.time() - c_start)
                        print(f"  [crop panel: {c_done}/{len(crop_tasks)}] {c_rate:5.1f} clips/s", end="\r", flush=True)
            print(f"\n[ok] speaker panels ready.")

    for t in tasks:
        t["speaker_clip"] = t["clip"]

    # 3. MediaPipe face detection & cropping (scaled to 512x512)
    face_dir = (clips_root.parent / f"{clips_root.name}_face").resolve()
    face_size = 512
    if not args.no_mediapipe:
        model_file = ensure_mediapipe_model(DEFAULT_MEDIAPIPE_MODEL)
        face_tasks = []
        for t in tasks:
            out = face_dir / t["utt"]["session"] / t["utt"]["dialog"] / f"{t['utt']['utt_id']}.mp4"
            if out.is_file() and out.stat().st_size > 1024:
                t["clip"] = out
            else:
                if out.is_file():
                    out.unlink(missing_ok=True)
                face_tasks.append((t, out))
        if face_tasks:
            print(f"Cropping {len(face_tasks)} faces with MediaPipe ({args.jobs} workers) ...")
            f_done = 0
            f_start = time.time()
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                futures = {
                    pool.submit(crop_face_mediapipe, t["clip"], o, model_file, face_size): (t, o)
                    for t, o in face_tasks
                }
                for fut in as_completed(futures):
                    t, o = futures[fut]
                    if fut.result() and o.is_file() and o.stat().st_size > 1024:
                        t["clip"] = o
                    else:
                        if o.is_file():
                            o.unlink(missing_ok=True)
                        t["clip"] = t.get("speaker_clip") or t["clip"]
                    f_done += 1
                    if f_done % 5 == 0 or f_done == 1 or f_done == len(face_tasks):
                        f_rate = f_done / max(0.001, time.time() - f_start)
                        print(f"  [mediapipe face crop: {f_done}/{len(face_tasks)}] {f_rate:5.1f} clips/s", end="\r", flush=True)
            print(f"\n[ok] MediaPipe face crops ready.")

    for t in tasks:
        t["face_clip"] = t["clip"]

    # 4. OpenFace Action Unit (AU) extraction
    csv_root, au_root = out_root / "csv", out_root / "au"
    for t in tasks:
        u = t["utt"]
        sub = Path(u["session"]) / u["dialog"]
        t["csv_path"] = csv_root / sub / f"{u['utt_id']}.csv"
        t["npy_path"] = au_root / sub / f"{u['utt_id']}.npy"

    prev = read_extraction_mode(out_root)
    crop_on = bool(panel_map)
    mediapipe_on = not args.no_mediapipe
    prev_crop = prev.get("panel_cropped", prev.get("cropped")) if prev else None
    prev_mp = prev.get("mediapipe_face_cropped") if prev else None
    mode_changed = (prev is not None and (prev_crop != crop_on or prev_mp != mediapipe_on))
    overwrite = args.overwrite or mode_changed
    batches = make_batches(tasks, args.batch_size)

    print(f"Running OpenFace on {len(tasks)} clips ({len(batches)} batches, {args.jobs} jobs) ...")
    start_ts = time.time()
    rows, failures = [], []
    au_names = None
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(process_batch, b, exe, overwrite): b for b in batches}
        for fut in as_completed(futures):
            for res in fut.result():
                u = res["utt"]
                if res["ok"]:
                    if au_names is None and res["au_names"]:
                        au_names = res["au_names"]
                    rows.append({**{k: u[k] for k in SHARED_FIELDS}, "au_path": str(res["npy_path"]),
                                 "num_frames": res["num_frames"], "valid_frames": res["valid_frames"],
                                 "au_dim": len(res["au_names"] or [])})
                else:
                    failures.append(res)
            done = len(rows) + len(failures)
            rate = done / (time.time() - start_ts)
            print(f"  [{done}/{len(tasks)}] {rate:5.1f} clips/s | failed {len(failures)}", end="\r", flush=True)

    print(f"\n[ok] processed {len(rows)}/{len(tasks)} clips in {(time.time() - start_ts)/60:.1f} min")

    out_root.mkdir(parents=True, exist_ok=True)
    if au_names:
        with (out_root / "au_columns.json").open("w", encoding="utf-8") as f:
            json.dump({"au_dim": len(au_names), "columns": au_names,
                       "pooling": "mean over frames with success==1"}, f, indent=2)
        with (out_root / "extraction_mode.json").open("w", encoding="utf-8") as f:
            json.dump({
                "panel_cropped": crop_on,
                "mediapipe_face_cropped": not args.no_mediapipe,
                "face_dir": str(face_dir) if not args.no_mediapipe else None,
                "face_size": face_size if not args.no_mediapipe else None,
                "au_dim": len(au_names),
            }, f, indent=2)

    if rows:
        rows.sort(key=lambda r: (r["session"], r["dialog"], r["utt_id"]))
        manifest_dir.mkdir(parents=True, exist_ok=True)
        man_path = manifest_dir / "iemocap_visual_manifest.csv"
        with man_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SHARED_FIELDS + FACE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[ok] wrote manifest ({len(rows)} rows) -> {man_path}")


if __name__ == "__main__":
    main()
