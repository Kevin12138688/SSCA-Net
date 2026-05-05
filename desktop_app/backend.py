from __future__ import annotations

import base64
import csv
import io
import json
import os
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

def _yolo_config_dir() -> Path:
    """Get Ultralytics config dir (where Arial.ttf etc. are cached)."""
    try:
        from ultralytics.utils import USER_CONFIG_DIR
        return USER_CONFIG_DIR
    except Exception:
        return Path(os.getenv("APPDATA", "")) / "yolov13"

def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[1]


def runtime_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


ROOT = app_root()
RUNTIME_ROOT = runtime_root()
CONFIG_PATH = ROOT / "config" / "project_config.json"
DATA_DIR = RUNTIME_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
JOB_PATH = DATA_DIR / "train_jobs.json"
MODEL_REGISTRY_PATH = DATA_DIR / "model_registry.json"
MODEL_PACKAGE_DIR = DATA_DIR / "model_packages"

HOST = "127.0.0.1"
PORT = int(os.environ.get("SSCA_PORT", "8124"))

MODEL_CACHE = {"model": None, "error": None, "weights": None}
EXTERNAL_RUNTIME_READY = False


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    MODEL_PACKAGE_DIR.mkdir(exist_ok=True)
    if not JOB_PATH.exists():
        JOB_PATH.write_text("[]", encoding="utf-8")
    if not MODEL_REGISTRY_PATH.exists():
        MODEL_REGISTRY_PATH.write_text("[]", encoding="utf-8")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))


def add_external_runtime_paths(config: dict) -> None:
    """Allow the packaged exe to reuse an existing PyTorch Python environment."""
    global EXTERNAL_RUNTIME_READY
    if EXTERNAL_RUNTIME_READY:
        return
    candidates: list[Path] = []
    env_python = os.environ.get("SSCA_PYTHON")
    if env_python:
        candidates.append(Path(env_python))
    if config.get("python"):
        candidates.append(resolve_path(config["python"]))
    if config.get("fallback_python"):
        candidates.append(resolve_path(config["fallback_python"]))

    for python_path in candidates:
        if not python_path.exists():
            continue
        env_root = python_path.parent.parent
        site_packages = env_root / "Lib" / "site-packages"
        if site_packages.exists() and str(site_packages) not in sys.path:
            sys.path.insert(0, str(site_packages))
        for dll_dir in [
            env_root,
            env_root / "DLLs",
            env_root / "Library" / "bin",
            site_packages / "torch" / "lib",
        ]:
            if dll_dir.exists():
                try:
                    os.add_dll_directory(str(dll_dir))
                except Exception:
                    pass
    EXTERNAL_RUNTIME_READY = True


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidate = ROOT / path
    if candidate.exists():
        return candidate
    return RUNTIME_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


def read_yaml_basic(path: Path) -> dict:
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data or {}
    except Exception:
        data: dict = {}
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("#"):
                i += 1
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                if value:
                    data[key] = value.strip("'\"")
                    i += 1
                else:
                    values = []
                    i += 1
                    while i < len(lines) and lines[i].lstrip().startswith("-"):
                        values.append(lines[i].split("-", 1)[1].strip().strip("'\""))
                        i += 1
                    data[key] = values
            else:
                i += 1
        return data


def path_status(path_text: str) -> dict:
    path = resolve_path(path_text)
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2) if path.exists() and path.is_file() else None,
    }


def resolve_dataset_path(data_yaml: str | Path) -> tuple[Path, dict, Path]:
    yaml_path = resolve_path(str(data_yaml)) if not isinstance(data_yaml, Path) else data_yaml
    meta = read_yaml_basic(yaml_path)
    root_value = str(meta.get("path") or yaml_path.parent)
    root = Path(root_value)
    if not root.is_absolute():
        yaml_relative = yaml_path.parent / root_value
        root = yaml_relative if yaml_relative.exists() else ROOT / root_value
    return yaml_path, meta, root


def class_names_from_meta(meta: dict) -> list[str]:
    names = meta.get("names", [])
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda item: int(item) if str(item).isdigit() else str(item))]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


def label_image_path(label_path: Path, dataset_root: Path) -> Path | None:
    parts = list(label_path.parts)
    if "labels" not in parts:
        return None
    idx = parts.index("labels")
    relative = Path(*parts[idx + 1 :])
    image_base = dataset_root / "images" / relative
    for suffix in [".jpg", ".jpeg", ".png", ".bmp"]:
        candidate = image_base.with_suffix(suffix)
        if candidate.exists():
            return candidate
    return None


def image_label_path(image_path: Path, dataset_root: Path) -> Path | None:
    parts = list(image_path.parts)
    if "images" not in parts:
        return None
    idx = parts.index("images")
    relative = Path(*parts[idx + 1 :]).with_suffix(".txt")
    return dataset_root / "labels" / relative


def analyze_dataset(data_yaml: str) -> dict:
    yaml_path, meta, dataset_root = resolve_dataset_path(data_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {yaml_path}")
    class_names = class_names_from_meta(meta)
    nc = int(meta.get("nc") or len(class_names) or 0)
    splits = {}
    total_images = 0
    total_labels = 0
    total_missing_labels = 0
    total_empty_labels = 0
    total_invalid_rows = 0
    class_image_sets = {idx: set() for idx in range(nc)}
    class_box_counts = {idx: 0 for idx in range(nc)}

    for split in ["train", "val", "test"]:
        split_value = meta.get(split)
        if not split_value:
            continue
        image_dir = Path(str(split_value))
        if not image_dir.is_absolute():
            image_dir = dataset_root / image_dir
        images = [p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}] if image_dir.exists() else []
        label_dir = Path(str(image_dir).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"))
        labels = [p for p in label_dir.rglob("*.txt")] if label_dir.exists() else []
        missing_labels = 0
        empty_labels = 0
        invalid_rows = 0
        for image_path in images:
            label_path = image_label_path(image_path, dataset_root)
            if label_path is None or not label_path.exists():
                missing_labels += 1
        splits[split] = {
            "image_dir": display_path(image_dir),
            "label_dir": display_path(label_dir),
            "images": len(images),
            "labels": len(labels),
            "missing_labels": missing_labels,
            "empty_labels": 0,
            "invalid_rows": 0,
        }
        total_images += len(images)
        total_labels += len(labels)
        total_missing_labels += missing_labels
        for label in labels:
            image_path = label_image_path(label, dataset_root)
            image_key = str(image_path or label.with_suffix(""))
            lines = label.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not any(line.strip() for line in lines):
                empty_labels += 1
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                except ValueError:
                    invalid_rows += 1
                    continue
                if 0 <= cls_id < nc:
                    class_box_counts[cls_id] += 1
                    class_image_sets[cls_id].add(image_key)
                else:
                    invalid_rows += 1
        splits[split]["empty_labels"] = empty_labels
        splits[split]["invalid_rows"] = invalid_rows
        total_empty_labels += empty_labels
        total_invalid_rows += invalid_rows

    classes = []
    for idx in range(nc):
        classes.append(
            {
                "id": idx,
                "name": class_names[idx] if idx < len(class_names) else str(idx),
                "images": len(class_image_sets[idx]),
                "boxes": class_box_counts[idx],
            }
        )

    nonzero_images = [item["images"] for item in classes if item["images"] > 0]
    imbalance_ratio = round(max(nonzero_images) / min(nonzero_images), 2) if nonzero_images else None
    issues = []
    if total_missing_labels:
        issues.append(f"{total_missing_labels} images have no matching label file")
    if total_empty_labels:
        issues.append(f"{total_empty_labels} label files are empty")
    if total_invalid_rows:
        issues.append(f"{total_invalid_rows} label rows are invalid or out of class range")
    if imbalance_ratio and imbalance_ratio >= 3:
        issues.append(f"class image imbalance ratio is {imbalance_ratio}:1")

    return {
        "yaml": display_path(yaml_path),
        "root": display_path(dataset_root),
        "nc": nc,
        "names": class_names,
        "splits": splits,
        "total_images": total_images,
        "total_labels": total_labels,
        "health": {
            "missing_labels": total_missing_labels,
            "empty_labels": total_empty_labels,
            "invalid_rows": total_invalid_rows,
            "class_imbalance_ratio": imbalance_ratio,
            "issues": issues,
            "status": "pass" if not issues else "warning",
        },
        "classes": classes,
    }


def dataset_status(config: dict) -> dict:
    datasets = config.get("datasets", {})
    status = {}
    for key, value in datasets.items():
        if not value or not str(value).strip():
            status[key] = {"path": "", "exists": False, "is_file": False, "image_count": 0, "label_count": 0}
            continue
        path = resolve_path(value)
        files = list(path.rglob("*")) if path.exists() and path.is_dir() else []
        image_count = sum(1 for item in files if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        label_count = sum(1 for item in files if item.is_file() and item.suffix.lower() == ".txt")
        status[key] = {
            "path": str(path),
            "exists": path.exists(),
            "is_file": path.is_file(),
            "image_count": image_count,
            "label_count": label_count,
        }
    return status


def sample_images(config: dict, limit: int = 36) -> list[dict]:
    roots = []
    for profile in config.get("model_profiles", []):
        sample_root = profile.get("sample_images") or profile.get("benchmark_images")
        if sample_root:
            roots.append((profile.get("name", profile.get("id", "model")), resolve_path(sample_root)))
    roots.extend(
        [
            ("target", resolve_path(config.get("datasets", {}).get("target_images", ""))),
            ("source", resolve_path(config.get("datasets", {}).get("source_samples", "")).parent / "images" / "test"),
            ("extension", resolve_path(config.get("datasets", {}).get("extension_samples", ""))),
        ]
    )
    samples: list[dict] = []
    per_group = max(1, limit // max(1, len(roots)))
    seen: set[str] = set()
    for group, root in roots:
        if not root.exists():
            continue
        group_count = 0
        for image in sorted(root.rglob("*")):
            if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                key = display_path(image)
                if key in seen:
                    continue
                seen.add(key)
                samples.append({"group": group, "name": image.name, "path": str(image)})
                group_count += 1
                if group_count >= per_group:
                    break
                if len(samples) >= limit:
                    return samples
    return samples


def profile_samples(profile: dict, limit: int = 80) -> list[dict]:
    preferred_names = {
        "patches_245.jpg",
        "patches_148.jpg",
        "patches_123.jpg",
        "patches_105.jpg",
        "inclusion_152.jpg",
        "inclusion_81.jpg",
        "e42311f08_05_01_04_10.jpg",
        "dcd1ff127_06_01_04_25.jpg",
        "ddf1692c2_05_01_04_20.jpg",
        "cdf669a1f_06_01_04_15.jpg",
        "6181b0a92_02_01_02_25.jpg",
        "1c1ca0221_02_01_02_20.jpg",
    }
    roots = []
    if profile.get("sample_images"):
        roots.append(("matched", resolve_path(profile["sample_images"])))
    if profile.get("dataset"):
        try:
            _yaml, meta, dataset_root = resolve_dataset_path(profile["dataset"])
            for split in ["test", "val", "train"]:
                if meta.get(split):
                    split_dir = Path(str(meta[split]))
                    if not split_dir.is_absolute():
                        split_dir = dataset_root / split_dir
                    roots.append((split, split_dir))
        except Exception:
            pass
    samples = []
    seen: set[str] = set()
    for group, root in roots:
        if not root.exists():
            continue
        images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        images.sort(key=lambda p: (0 if p.name in preferred_names else 1, p.name))
        for image in images:
            key = display_path(image)
            if key in seen:
                continue
            seen.add(key)
            samples.append({"group": group, "name": image.name, "path": key})
            if len(samples) >= limit:
                return samples
    return samples


def environment_status(config: dict) -> dict:
    workspace = resolve_path(config["workspace"])
    return {
        "workspace": path_status(config["workspace"]),
        "python": path_status(config["python"]),
        "fallback_python": path_status(config.get("fallback_python", "")) if config.get("fallback_python") else None,
        "weights": path_status(config["model"]["weights"]),
        "source_weights": path_status(config["model"]["source_weights"]),
        "architecture": path_status(config["model"]["architecture"]),
        "can_try_real_inference": workspace.exists() and resolve_path(config["model"]["weights"]).exists(),
    }


def python_executable(config: dict) -> Path:
    preferred = resolve_path(config["python"])
    if preferred.exists():
        return preferred
    fallback = config.get("fallback_python")
    if fallback:
        fallback_path = resolve_path(fallback)
        if fallback_path.exists():
            return fallback_path
    return preferred


def decode_data_url(value: str) -> bytes:
    if "," in value:
        value = value.split(",", 1)[1]
    return base64.b64decode(value)


def encode_png(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_real_model(config: dict):
    add_external_runtime_paths(config)
    weights = resolve_path(config["model"]["weights"])
    weights_key = display_path(weights)
    if MODEL_CACHE["model"] is not None and MODEL_CACHE.get("weights") == weights_key:
        return MODEL_CACHE["model"]
    if MODEL_CACHE["error"] is not None and MODEL_CACHE.get("weights") == weights_key:
        raise RuntimeError(MODEL_CACHE["error"])

    workspace = resolve_path(config["workspace"])
    if not workspace.exists() or not weights.exists():
        raise RuntimeError("workspace or weights path is missing")

    try:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / "yolo_config"))
        sys.path.insert(0, str(workspace))
        from ultralytics import YOLO

        MODEL_CACHE["model"] = YOLO(str(weights))
        MODEL_CACHE["weights"] = weights_key
        MODEL_CACHE["error"] = None
        return MODEL_CACHE["model"]
    except Exception as exc:
        MODEL_CACHE["error"] = f"{type(exc).__name__}: {exc}"
        MODEL_CACHE["weights"] = weights_key
        raise


def model_for_weights(weights_text: str | None = None):
    config = load_config()
    if weights_text:
        config = json.loads(json.dumps(config))
        config["model"]["weights"] = weights_text
    return load_real_model(config), config


def draw_detections(image, detections: list[dict]):
    from PIL import ImageDraw, ImageFont

    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    colors = ["#22c55e", "#38bdf8", "#f97316", "#e11d48", "#a855f7", "#eab308"]
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        color = colors[idx % len(colors)]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text_box = draw.textbbox((x1, y1), label, font=font)
        tw = text_box[2] - text_box[0]
        th = text_box[3] - text_box[1]
        label_y = max(0, y1 - th - 8)
        draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=color)
        draw.text((x1 + 4, label_y + 3), label, fill="#0f172a", font=font)
    return output


def run_detection(payload: dict) -> dict:
    from PIL import Image

    config = load_config()
    selected_weights = str(payload.get("weights") or config["model"]["weights"])
    if selected_weights != config["model"]["weights"]:
        config = json.loads(json.dumps(config))
        config["model"]["weights"] = selected_weights
    classes = config["model"]["classes"]
    conf = float(payload.get("conf", 0.25))
    iou = float(payload.get("iou", 0.45))
    image_bytes = decode_data_url(payload["image"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = image.size

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    original_path = UPLOAD_DIR / f"{timestamp}_{payload.get('filename', 'upload.png')}"
    original_path.write_bytes(image_bytes)

    mode = "real"
    error = None
    start = time.perf_counter()
    detections: list[dict]

    try:
        model = load_real_model(config)
        # Pass the saved image path to Ultralytics so its own loader handles
        # color order and letterbox preprocessing. Supplying a PIL-derived RGB
        # ndarray here can be interpreted as OpenCV/BGR input and produce
        # visibly displaced detections.
        results = model(str(original_path), conf=conf, iou=iou, verbose=False)
        detections = []
        names = getattr(model, "names", {})
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                xyxy = [round(float(v), 2) for v in box.xyxy[0].detach().cpu().tolist()]
                detections.append(
                    {
                        "bbox": xyxy,
                        "confidence": round(float(box.conf[0]), 3),
                        "class_id": cls_id,
                        "class_name": names.get(cls_id, classes[cls_id] if cls_id < len(classes) else str(cls_id)),
                    }
                )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(
            "real model inference failed; refusing to draw synthetic boxes. "
            f"Check selected weights, algorithm workspace, and runtime dependencies. Detail: {error}"
        ) from exc

    inference_time = time.perf_counter() - start
    annotated = draw_detections(image, detections)
    annotated_path = UPLOAD_DIR / f"{timestamp}_annotated.png"
    annotated.save(annotated_path)

    return {
        "success": True,
        "mode": mode,
        "model": config["model"]["name"],
        "inference_time_ms": round(inference_time * 1000, 1),
        "detections": detections,
        "num_detections": len(detections),
        "image_info": {"width": width, "height": height},
        "annotated_image": encode_png(annotated),
        "saved": {"original": str(original_path), "annotated": str(annotated_path)},
        "fallback_reason": error,
    }


def benchmark_images(payload: dict) -> dict:
    from PIL import Image

    config = load_config()
    image_root = resolve_path(str(payload.get("image_dir") or config.get("datasets", {}).get("target_images", ".")))
    if not image_root.exists():
        raise FileNotFoundError(f"benchmark image directory not found: {image_root}")
    limit = int(payload.get("limit", 30))
    conf = float(payload.get("conf", 0.25))
    iou = float(payload.get("iou", 0.45))
    weights = str(payload.get("weights") or config["model"]["weights"])
    images = [p for p in sorted(image_root.rglob("*")) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}][:limit]
    if not images:
        raise FileNotFoundError(f"no images found in {image_root}")

    timings = []
    total_detections = 0
    mode = "real"
    error = None

    try:
        model, _model_config = model_for_weights(weights)
        if int(payload.get("warmup", 1)) and images:
            model(str(images[0]), conf=conf, iou=iou, verbose=False)

        for image_path in images:
            start = time.perf_counter()
            results = model(str(image_path), conf=conf, iou=iou, verbose=False)
            elapsed = (time.perf_counter() - start) * 1000
            timings.append(elapsed)
            if results and results[0].boxes is not None:
                total_detections += len(results[0].boxes)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(
            "real model benchmark failed; refusing to use synthetic benchmark boxes. "
            f"Check selected weights, benchmark images, and runtime dependencies. Detail: {error}"
        ) from exc

    timings_sorted = sorted(timings)
    avg_ms = sum(timings) / len(timings)
    p50 = timings_sorted[len(timings_sorted) // 2]
    p95 = timings_sorted[min(len(timings_sorted) - 1, int(len(timings_sorted) * 0.95))]
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0
    return {
        "image_dir": display_path(image_root),
        "images": len(images),
        "avg_ms": round(avg_ms, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "fps": round(fps, 2),
        "total_detections": total_detections,
        "mode": mode,
        "fallback_reason": error,
    }


def read_jobs() -> list[dict]:
    ensure_dirs()
    return json.loads(JOB_PATH.read_text(encoding="utf-8-sig"))


def write_jobs(jobs: list[dict]) -> None:
    JOB_PATH.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")


def read_model_registry() -> list[dict]:
    ensure_dirs()
    registered = json.loads(MODEL_REGISTRY_PATH.read_text(encoding="utf-8-sig"))
    # Enrich registered models with their metadata.json if available
    enriched = []
    for m in registered:
        enriched_model = dict(m)
        pkg_dir = m.get("package_dir") or m.get("package_dir")
        if pkg_dir:
            meta_path = Path(pkg_dir) / "metadata.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    enriched_model.setdefault("training_config", meta.get("training_config", {}))
                    enriched_model.setdefault("dataset_info", meta.get("dataset_info", {}))
                    enriched_model.setdefault("metrics_summary", meta.get("metrics_summary", {}))
                    enriched_model.setdefault("metrics_history", meta.get("metrics_history", []))
                    enriched_model.setdefault("num_classes", meta.get("num_classes", len(m.get("classes", []))))
                    enriched_model.setdefault("architecture", meta.get("architecture", ""))
                except Exception:
                    pass
        enriched.append(enriched_model)
    config = load_config()
    builtins = []
    for profile in config.get("model_profiles", []):
        weights = profile.get("weights")
        builtins.append(
                {
                    "id": profile["id"],
                    "name": profile["name"],
                    "domain": profile.get("domain", ""),
                    "weights": display_path(resolve_path(weights)) if weights else "",
                    "dataset": display_path(resolve_path(profile["dataset"])) if profile.get("dataset") else "",
                    "sample_images": display_path(resolve_path(profile["sample_images"])) if profile.get("sample_images") else "",
                    "benchmark_images": display_path(resolve_path(profile["benchmark_images"])) if profile.get("benchmark_images") else "",
                    "classes": profile.get("classes", []),
                    "samples": profile_samples(profile, limit=80),
                    "source": "built-in",
                    "status": profile.get("status", "ready" if weights else "train_required"),
                }
        )
    return builtins + enriched


def register_model(payload: dict) -> dict:
    weights = str(payload.get("weights", "")).strip()
    name = str(payload.get("name", "")).strip() or Path(weights).stem
    if not weights:
        raise ValueError("weights is required")
    weight_path = resolve_path(weights)
    if not weight_path.exists():
        raise FileNotFoundError(f"weights not found: {weight_path}")
    classes = [item.strip() for item in str(payload.get("classes", "")).split(",") if item.strip()]
    model_id = datetime.now().strftime("model_%Y%m%d_%H%M%S")
    model = {
        "id": model_id,
        "name": name,
        "domain": str(payload.get("domain", "")).strip(),
        "weights": display_path(weight_path),
        "classes": classes,
        "num_classes": len(classes),
        "source": "registered",
        "strategy": str(payload.get("strategy", "")).strip(),
        "run_dir": str(payload.get("run_dir", "")).strip(),
        "metrics": payload.get("metrics", {}),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if bool(payload.get("package", True)):
        package_dir = MODEL_PACKAGE_DIR / model_id
        package_dir.mkdir(parents=True, exist_ok=True)
        packaged_weight = package_dir / weight_path.name
        if not packaged_weight.exists():
            shutil.copy2(weight_path, packaged_weight)
        model["package_dir"] = display_path(package_dir)
        model["packaged_weights"] = display_path(packaged_weight)
        # Build comprehensive metadata
        meta = dict(model)
        meta["architecture"] = payload.get("architecture", "yolov13-ShuffleNetV2_CAA")
        meta["training_config"] = payload.get("training_config", {})
        meta["dataset_info"] = payload.get("dataset_info", {})
        meta["metrics_summary"] = payload.get("metrics_summary", payload.get("metrics", {}))
        meta["metrics_history"] = payload.get("metrics_history", [])
        (package_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    models = json.loads(MODEL_REGISTRY_PATH.read_text(encoding="utf-8-sig")) if MODEL_REGISTRY_PATH.exists() else []
    models.insert(0, model)
    MODEL_REGISTRY_PATH.write_text(json.dumps(models, ensure_ascii=False, indent=2), encoding="utf-8")
    return model


def promote_training_run(payload: dict) -> dict:
    run_dir = str(payload.get("run_dir", "")).strip()
    if not run_dir:
        raise ValueError("run_dir is required")
    metrics = latest_training_metrics(run_dir)
    best_weights = metrics.get("best_weights")
    if not best_weights:
        raise FileNotFoundError(f"best.pt not found under run_dir: {run_dir}")
    name = str(payload.get("name", "")).strip() or f"fine-tuned-{Path(run_dir).name}"
    classes = str(payload.get("classes", "")).strip()
    if not classes:
        config = load_config()
        classes = ", ".join(config["model"]["classes"])
    return register_model(
        {
            "weights": best_weights,
            "name": name,
            "domain": str(payload.get("domain", "fine-tuned defect model")).strip(),
            "classes": classes,
            "strategy": str(payload.get("strategy", "fine_tune")).strip(),
            "run_dir": run_dir,
            "metrics": metrics,
            "package": True,
        }
    )


def save_trained_model(payload: dict) -> dict:
    """Save a completed training run as an independent model package with full metadata."""
    run_dir = str(payload.get("run_dir", "")).strip()
    name = str(payload.get("name", "")).strip() or f"trained-{Path(run_dir).name}"
    domain = str(payload.get("domain", "")).strip()
    classes = [item.strip() for item in str(payload.get("classes", "")).split(",") if item.strip()]

    if not run_dir:
        raise ValueError("run_dir is required")

    metrics = latest_training_metrics(run_dir)
    best_weights = metrics.get("best_weights")
    if not best_weights:
        raise FileNotFoundError(f"best.pt not found under run_dir: {run_dir}")

    # Try to recover training config from the matching job
    jobs = read_jobs()
    job = next(
        (
            j
            for j in jobs
            if j.get("run_dir") and str(Path(j["run_dir"]).resolve()) == str(Path(run_dir).resolve())
        ),
        None,
    )

    training_config = {}
    dataset_info = {}
    if job:
        training_config = {
            "epochs": job.get("epochs"),
            "batch": job.get("batch"),
            "imgsz": job.get("imgsz"),
            "lr0": job.get("lr0"),
            "optimizer": job.get("optimizer"),
            "freeze": job.get("freeze"),
            "patience": job.get("patience"),
            "cos_lr": job.get("cos_lr"),
            "strategy": job.get("strategy"),
            "base_weights": job.get("base_weights", ""),
        }
        ds_analysis = job.get("dataset_analysis", {})
        dataset_info = {
            "path": job.get("dataset_path", ""),
            "num_images": ds_analysis.get("total_images", 0),
            "num_classes": ds_analysis.get("nc", len(classes)),
            "class_names": job.get("class_names", classes),
            "splits": {k: v.get("images", 0) for k, v in ds_analysis.get("splits", {}).items()},
        }

    model_id = datetime.now().strftime("model_%Y%m%d_%H%M%S")
    package_dir = MODEL_PACKAGE_DIR / model_id
    package_dir.mkdir(parents=True, exist_ok=True)

    # Copy weights
    best_path = Path(best_weights)
    packaged_best = package_dir / "best.pt"
    if best_path.exists() and not packaged_best.exists():
        shutil.copy2(best_path, packaged_best)

    last_weights = metrics.get("last_weights")
    if last_weights:
        last_path = Path(last_weights)
        packaged_last = package_dir / "last.pt"
        if last_path.exists() and not packaged_last.exists():
            shutil.copy2(last_path, packaged_last)

    # Copy results.csv history into the package for independence
    history = []
    csv_path = Path(run_dir) / "results.csv"
    if csv_path.exists():
        history = list(csv.DictReader(csv_path.open("r", encoding="utf-8", errors="ignore")))

    model_meta = {
        "id": model_id,
        "name": name,
        "domain": domain or (job.get("strategy", "trained model") if job else "trained model"),
        "classes": classes,
        "num_classes": len(classes),
        "architecture": "yolov13-ShuffleNetV2_CAA",
        "source": "trained",
        "status": "ready",
        "training_config": training_config,
        "dataset_info": dataset_info,
        "metrics_summary": {
            "best_map50": metrics.get("best", {}).get("metrics/mAP50(B)", {}).get("value"),
            "best_map50_epoch": metrics.get("best", {}).get("metrics/mAP50(B)", {}).get("epoch"),
            "best_precision": metrics.get("best", {}).get("metrics/precision(B)", {}).get("value"),
            "best_recall": metrics.get("best", {}).get("metrics/recall(B)", {}).get("value"),
            "best_map50_95": metrics.get("best", {}).get("metrics/mAP50-95(B)", {}).get("value"),
            "final_map50": metrics.get("metrics", {}).get("metrics/mAP50(B)"),
            "final_precision": metrics.get("metrics", {}).get("metrics/precision(B)"),
            "final_recall": metrics.get("metrics", {}).get("metrics/recall(B)"),
            "last_epoch": metrics.get("last_epoch"),
            "elapsed_s": metrics.get("elapsed_s"),
        },
        "metrics_history": history,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "packaged_weights": display_path(packaged_best),
        "package_dir": display_path(package_dir),
        "run_dir": display_path(run_dir),
    }

    (package_dir / "metadata.json").write_text(json.dumps(model_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write to registry
    registry_entry = {
        "id": model_id,
        "name": name,
        "domain": model_meta["domain"],
        "weights": display_path(packaged_best),
        "packaged_weights": display_path(packaged_best),
        "package_dir": display_path(package_dir),
        "classes": classes,
        "source": "trained",
        "status": "ready",
        "strategy": training_config.get("strategy", ""),
        "run_dir": display_path(run_dir),
        "dataset": dataset_info.get("path", ""),
        "metrics": model_meta["metrics_summary"],
        "created_at": model_meta["created_at"],
    }

    models = json.loads(MODEL_REGISTRY_PATH.read_text(encoding="utf-8-sig")) if MODEL_REGISTRY_PATH.exists() else []
    models.insert(0, registry_entry)
    MODEL_REGISTRY_PATH.write_text(json.dumps(models, ensure_ascii=False, indent=2), encoding="utf-8")

    return model_meta


def latest_training_metrics(run_dir: str | Path) -> dict:
    run_path = Path(run_dir)
    if not run_path.exists():
        return {"exists": False}
    csv_path = run_path / "results.csv"
    weights_dir = run_path / "weights"
    best = weights_dir / "best.pt"
    last = weights_dir / "last.pt"
    result = {
        "exists": True,
        "run_dir": display_path(run_path),
        "results_csv": display_path(csv_path) if csv_path.exists() else "",
        "best_weights": display_path(best) if best.exists() else "",
        "last_weights": display_path(last) if last.exists() else "",
        "last_epoch": None,
        "elapsed_s": None,
        "metrics": {},
        "best": {},
    }
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", errors="ignore")))
        if rows:
            row = rows[-1]
            result["last_epoch"] = row.get("epoch")
            result["elapsed_s"] = row.get("time")
            for key, value in row.items():
                if key:
                    result["metrics"][key.strip()] = value
            # Compute best metrics across history
            best_keys = [
                "metrics/precision(B)", "metrics/recall(B)",
                "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            ]
            for bk in best_keys:
                vals = []
                for r in rows:
                    v = r.get(bk)
                    if v is not None:
                        try:
                            vals.append(float(v))
                        except Exception:
                            pass
                if vals:
                    best_val = max(vals)
                    best_idx = vals.index(best_val)
                    result["best"][bk] = {
                        "value": round(best_val, 4),
                        "epoch": rows[best_idx].get("epoch"),
                    }
    return result


def batch_detect(payload: dict) -> dict:
    """Batch image detection with statistics and FPS."""
    config = load_config()
    selected_weights = str(payload.get("weights") or config["model"]["weights"])
    if selected_weights != config["model"]["weights"]:
        config = json.loads(json.dumps(config))
        config["model"]["weights"] = selected_weights
    conf = float(payload.get("conf", 0.25))
    iou = float(payload.get("iou", 0.45))
    image_paths = payload.get("image_paths", [])
    if not image_paths:
        image_dir = str(payload.get("image_dir", ""))
        if image_dir:
            root = resolve_path(image_dir)
            image_paths = [str(p) for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    if not image_paths:
        raise ValueError("No images provided")
    limit = int(payload.get("limit", 200))
    image_paths = image_paths[:limit]

    results_list = []
    total_detections = 0
    class_counts: dict[str, int] = {}
    timings = []
    mode = "real"
    error = None

    try:
        model, _model_config = model_for_weights(selected_weights)
        # warmup
        if image_paths:
            model(str(image_paths[0]), conf=conf, iou=iou, verbose=False)

        for path_str in image_paths:
            path = Path(path_str)
            if not path.exists():
                continue
            start = time.perf_counter()
            result = model(str(path), conf=conf, iou=iou, verbose=False)
            elapsed = (time.perf_counter() - start) * 1000
            timings.append(elapsed)
            detections = []
            names = getattr(model, "names", {})
            num = 0
            if result and result[0].boxes is not None:
                num = len(result[0].boxes)
                for box in result[0].boxes:
                    cls_id = int(box.cls[0])
                    cls_name = names.get(cls_id, str(cls_id))
                    detections.append({
                        "bbox": [round(float(v), 2) for v in box.xyxy[0].detach().cpu().tolist()],
                        "confidence": round(float(box.conf[0]), 3),
                        "class_id": cls_id,
                        "class_name": cls_name,
                    })
                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            total_detections += num
            results_list.append({
                "path": str(path),
                "filename": path.name,
                "num_detections": num,
                "detections": detections,
                "inference_time_ms": round(elapsed, 2),
            })
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(f"Batch detection failed: {error}") from exc

    avg_ms = sum(timings) / len(timings) if timings else 0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0
    return {
        "success": True,
        "mode": mode,
        "model": config["model"]["name"],
        "images": len(results_list),
        "avg_ms": round(avg_ms, 2),
        "fps": round(fps, 2),
        "total_detections": total_detections,
        "class_counts": class_counts,
        "results": results_list,
        "fallback_reason": error,
    }


# Global in-memory training job tracker (resets on server restart)
TRAINING_JOBS: dict[str, dict] = {}


def _generate_train_script(run_dir: Path, config: dict, payload: dict) -> Path:
    """Generate a standalone Python training script for subprocess execution."""
    dataset_path = str(payload.get("dataset_path", "")).strip()
    epochs = int(payload.get("epochs", 100))
    imgsz = int(payload.get("imgsz", 640))
    batch = int(payload.get("batch", 16))
    strategy = str(payload.get("strategy", "source")).strip()
    base_weights = str(payload.get("base_weights", "")).strip()
    lr0 = float(payload.get("lr0", 0.01))
    lrf = float(payload.get("lrf", 0.01))
    freeze = str(payload.get("freeze", "")).strip()
    optimizer = str(payload.get("optimizer", "auto")).strip() or "auto"
    patience = str(payload.get("patience", "")).strip()
    cos_lr = bool(payload.get("cos_lr", False))
    workers = int(payload.get("workers", 8))
    device = str(payload.get("device", "0")).strip()

    architecture = resolve_path(config["training"]["default_architecture"])
    source_weights = resolve_path(base_weights) if base_weights else resolve_path(config["model"]["source_weights"])
    workspace = resolve_path(config["workspace"])

    dataset_path_abs = resolve_path(dataset_path)

    if strategy == "source":
        model_expr = f"YOLO(r'{architecture}')"
    else:
        model_expr = f"YOLO(r'{source_weights}')"

    optional_args = f"lr0={lr0}, lrf={lrf}, optimizer='{optimizer}', workers={workers}, device='{device}'"
    if freeze:
        optional_args += f", freeze={freeze}"
    if patience:
        optional_args += f", patience={int(patience)}"
    if cos_lr:
        optional_args += ", cos_lr=True"

    script_content = f'''# Auto-generated SSCA-Net training script
import sys
import os
import multiprocessing
sys.path.insert(0, r'{workspace}')
os.environ["YOLO_CONFIG_DIR"] = r'{_yolo_config_dir()}'
from ultralytics import YOLO

if __name__ == "__main__":
    multiprocessing.freeze_support()
    model = {model_expr}
    model.train(
        data=r'{dataset_path_abs}',
        epochs={epochs},
        imgsz={imgsz},
        batch={batch},
        project=r'{run_dir.parent}',
        name='{run_dir.name}',
        exist_ok=True,
        {optional_args}
    )
'''
    script_path = run_dir / "train_script.py"
    script_path.write_text(script_content, encoding="utf-8")
    return script_path


def start_real_training(payload: dict) -> dict:
    """Launch a real training subprocess and track it."""
    import subprocess
    config = load_config()
    dataset_path = str(payload.get("dataset_path", "")).strip()
    if not dataset_path:
        raise ValueError("dataset_path is required")
    analysis = analyze_dataset(dataset_path)
    class_names = [item.strip() for item in str(payload.get("class_names", "")).split(",") if item.strip()] or analysis["names"]

    strategy = str(payload.get("strategy", "source")).strip()
    job_id = datetime.now().strftime(f"{strategy}_%Y%m%d_%H%M%S")
    runs_dir = RUNTIME_ROOT / "runs"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Generate standalone training script
    script_path = _generate_train_script(run_dir, config, payload)

    # Determine python executable
    python_exe = python_executable(config)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(resolve_path(config["workspace"]))

    # Start subprocess
    log_path = run_dir / "train_log.txt"
    with open(log_path, "a", encoding="utf-8") as log_file:
        log_file.write(f"\n--- Training started at {datetime.now().isoformat()} ---\n")
        log_file.flush()
        process = subprocess.Popen(
            [str(python_exe), str(script_path)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=str(run_dir),
            env=env,
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else 0,
        )

    epochs = int(payload.get("epochs", 100))
    job = {
        "id": job_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": strategy,
        "dataset_path": dataset_path,
        "class_names": class_names,
        "epochs": epochs,
        "imgsz": payload.get("imgsz", 640),
        "batch": payload.get("batch", 16),
        "lr0": payload.get("lr0", 0.01),
        "freeze": payload.get("freeze", ""),
        "optimizer": payload.get("optimizer", "auto"),
        "status": "running",
        "run_dir": display_path(run_dir),
        "script_path": display_path(script_path),
        "log_path": display_path(log_path),
        "pid": process.pid,
        "note": "Training is running in background. Use /api/train-status to query progress.",
    }
    TRAINING_JOBS[job_id] = {
        "process": process,
        "run_dir": run_dir,
        "start_time": time.time(),
        "epochs": epochs,
        "job": job,
    }
    # Also persist to JSON list
    jobs = read_jobs()
    jobs.insert(0, job)
    write_jobs(jobs)
    return job


def get_training_status(job_id: str) -> dict:
    """Query training progress, ETA, and latest metrics."""
    job_info = TRAINING_JOBS.get(job_id)
    run_dir = Path(job_info["run_dir"]) if job_info else None
    if not run_dir or not run_dir.exists():
        # Try to infer from persisted jobs
        jobs = read_jobs()
        persisted = next((j for j in jobs if j["id"] == job_id), None)
        if persisted and persisted.get("run_dir"):
            run_dir = Path(persisted["run_dir"])
        else:
            return {"exists": False, "error": "Job not found"}

    csv_path = run_dir / "results.csv"
    log_path = run_dir / "train_log.txt"
    weights_dir = run_dir / "weights"
    best_pt = weights_dir / "best.pt"

    persisted_epochs = None
    if not job_info:
        jobs = read_jobs()
        persisted = next((j for j in jobs if j["id"] == job_id), None)
        if persisted:
            persisted_epochs = persisted.get("epochs")

    result = {
        "job_id": job_id,
        "run_dir": display_path(run_dir),
        "exists": True,
        "status": "unknown",
        "current_epoch": 0,
        "total_epochs": job_info["epochs"] if job_info else (persisted_epochs or 100),
        "best_pt_exists": best_pt.exists(),
        "eta_seconds": None,
        "eta_text": "--",
        "latest_metrics": {},
    }

    # Check process status
    if job_info and job_info.get("process"):
        proc = job_info["process"]
        if proc.poll() is None:
            result["status"] = "running"
        else:
            result["status"] = "finished" if proc.returncode == 0 else "failed"
            result["returncode"] = proc.returncode
    else:
        # No live process info; infer from files
        result["status"] = "finished" if best_pt.exists() else "unknown"

    # Parse results.csv for metrics and ETA
    if csv_path.exists():
        try:
            rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", errors="ignore")))
            if rows:
                last_row = rows[-1]
                epoch_str = last_row.get("epoch", "0")
                try:
                    current_epoch = int(float(epoch_str))
                except ValueError:
                    current_epoch = 0
                result["current_epoch"] = current_epoch
                result["total_epochs"] = job_info["epochs"] if job_info else max(current_epoch, 100)
                result["latest_metrics"] = {k.strip(): v for k, v in last_row.items() if k}

                # Estimate ETA based on elapsed time per epoch
                if len(rows) >= 2 and result["status"] == "running":
                    try:
                        time_vals = [float(r.get("time", "0")) for r in rows if r.get("time")]
                        if len(time_vals) >= 2:
                            avg_time_per_epoch = (time_vals[-1] - time_vals[0]) / max(1, len(time_vals) - 1)
                            remaining_epochs = result["total_epochs"] - current_epoch
                            eta_seconds = remaining_epochs * avg_time_per_epoch
                            result["eta_seconds"] = round(eta_seconds, 1)
                            # Format ETA text
                            hours = int(eta_seconds // 3600)
                            minutes = int((eta_seconds % 3600) // 60)
                            result["eta_text"] = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"
                    except Exception:
                        pass
        except Exception:
            pass

    # Read tail of log
    if log_path.exists():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            result["log_tail"] = lines[-30:]
        except Exception:
            result["log_tail"] = []
    else:
        result["log_tail"] = []

    return result


def stop_real_training(job_id: str) -> dict:
    """Terminate a running training job."""
    job_info = TRAINING_JOBS.get(job_id)
    if not job_info:
        return {"success": False, "error": "Job not found or already completed"}
    proc = job_info.get("process")
    if proc and proc.poll() is None:
        try:
            if sys.platform == "win32":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        # Update persisted status
        jobs = read_jobs()
        for j in jobs:
            if j["id"] == job_id:
                j["status"] = "stopped"
                break
        write_jobs(jobs)
        return {"success": True, "job_id": job_id, "status": "stopped"}
    return {"success": False, "error": "Process is not running"}


