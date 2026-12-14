"""Portable Windows road-defect training workflow. Paths are relative to this kit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "work" / "yolo_config")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["WANDB_MODE"] = "disabled"
CLASSES = {"坑槽": 0, "裂缝": 1, "路框差-井盖": 2, "井盖": 2, "路框差-下水篦子": 3}
NAMES = ["pothole", "crack", "manhole", "grate"]
UNAUDITED_TRAIN_PROFILES = {"local_smoke", "labeled_rtx5090"}


def full_training_scope(summary, allow_unaudited=False, authorization=''):
    if summary.get('synthetic') is not False:
        raise ValueError('Full training requires real data')
    if summary.get('formal_ready') is True:
        return 'audited_training'
    if allow_unaudited and str(authorization).strip():
        return 'explicitly_authorized_unaudited_experiment'
    raise ValueError('Human audit must pass before full training; unaudited experiments require explicit user authorization')


def profile_resource_key(profile):
  return "rtx5090" if profile == "labeled_rtx5090" else profile

def model_registry():
    return read(ROOT / "configs" / "models.json")


def resolve_model(args):
    registry = model_registry()
    custom = getattr(args, "weights", None)
    if custom:
        if getattr(args, "model", None):
            raise ValueError("Choose --model or --weights, not both")
        return "custom", {"initialization": "explicit custom weights", "overrides": {}}, Path(custom).resolve()
    name = getattr(args, "model", None) or registry["default"]
    if name not in registry["models"]:
        raise ValueError(f"Unknown model: {name}")
    spec = registry["models"][name]
    return name, spec, ROOT / "weights" / spec["file"]


def check_finite_model(model, *, fp16_finite: bool = True):
    import torch
    invalid = []
    for name, value in model.model.state_dict().items():
        if not value.is_floating_point():
            continue
        if not torch.isfinite(value).all():
            invalid.append(name)
        elif fp16_finite and not torch.isfinite(value.half()).all():
            invalid.append(name)
    if invalid:
        raise ValueError(
            "Checkpoint has nonfinite"
            + ("/FP16-overflow" if fp16_finite else "")
            + " tensors; do not train or silently repair: "
            + ", ".join(invalid)
        )


def patch_frdc_fp32_ema_checkpoints():
    """Ultralytics saves EMA as FP16; FRDC adapted 10x overflows and skips every checkpoint."""
    from copy import deepcopy
    import io
    from datetime import datetime

    import torch
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils import GIT, LOGGER, __version__
    from ultralytics.utils.torch_utils import convert_optimizer_state_dict_to_fp16, unwrap_model

    if getattr(BaseTrainer, "_frdc_fp32_ckpt_patch", False):
        return

    def _finite(sd):
        return all(torch.isfinite(v).all() for v in sd.values() if isinstance(v, torch.Tensor))

    def save_model(self):
        ema_fp32 = deepcopy(unwrap_model(self.ema.ema))
        ema_half = ema_fp32.half()
        ema = ema_half if _finite(ema_half.state_dict()) else ema_fp32
        if not _finite(ema.state_dict()):
            ema = deepcopy(unwrap_model(self.model)).eval()
        if not _finite(ema.state_dict()):
            LOGGER.warning(f"Skipping checkpoint save at epoch {self.epoch}: EMA and live model contain NaN/Inf")
            return False
        buffer = io.BytesIO()
        torch.save(
            {
                "epoch": self.epoch,
                "best_fitness": self.best_fitness,
                "model": None,
                "ema": ema,
                "updates": self.ema.updates,
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "scaler": self.scaler.state_dict(),
                "train_args": vars(self.args),
                "train_metrics": {**self.metrics, **{"fitness": self.fitness}},
                "train_results": self.read_results_csv(),
                "date": datetime.now().isoformat(),
                "version": __version__,
                "git": {
                    "root": str(GIT.root),
                    "branch": GIT.branch,
                    "commit": GIT.commit,
                    "origin": GIT.origin,
                },
                "license": "AGPL-3.0 (https://ultralytics.com/license)",
                "docs": "https://docs.ultralytics.com",
            },
            buffer,
        )
        serialized_ckpt = buffer.getvalue()
        self.wdir.mkdir(parents=True, exist_ok=True)
        self.last.write_bytes(serialized_ckpt)
        if self.best_fitness == self.fitness:
            self.best.write_bytes(serialized_ckpt)
        if (self.save_period > 0) and (self.epoch % self.save_period == 0):
            (self.wdir / f"epoch{self.epoch}.pt").write_bytes(serialized_ckpt)
        return True

    BaseTrainer.save_model = save_model
    BaseTrainer._frdc_fp32_ckpt_patch = True


def experiment_overrides(path):
    if not path:
        return {}, None
    path = Path(path).resolve()
    raw = path.read_bytes()
    values = json.loads(raw.decode("utf-8-sig"))
    numeric = {"lr0", "lrf", "weight_decay", "warmup_epochs", "mosaic", "mixup", "fliplr", "flipud", "scale"}
    integers = {"epochs", "patience", "batch", "imgsz", "workers", "close_mosaic", "nbs", "seed"}
    allowed = numeric | integers | {"optimizer", "amp", "plots"}
    if not isinstance(values, dict) or set(values) - allowed:
        raise ValueError("Overrides must be a JSON object of training hyperparameters; data/output paths cannot be overridden")
    for key, value in values.items():
        if key in numeric and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid numeric override: {key}")
        if key in integers and (type(value) is not int or value < 0 or (key in {"epochs", "batch", "imgsz", "nbs"} and value == 0)):
            raise ValueError(f"Invalid integer override: {key}")
        if key in {"amp", "plots"} and type(value) is not bool:
            raise ValueError(f"Expected boolean override: {key}")
        if key in {"mosaic", "mixup", "fliplr", "flipud", "lrf", "scale"} and value > 1:
            raise ValueError(f"Expected fraction in [0,1]: {key}")
    if "optimizer" in values and (type(values["optimizer"]) is not str or values["optimizer"] not in {"AdamW", "SGD", "Adam", "auto"}):
        raise ValueError("Unsupported optimizer in experiment override")
    if values.get("optimizer") == "auto" and "lr0" in values:
        raise ValueError("optimizer=auto ignores lr0; choose an explicit optimizer for learning-rate experiments")
    return values, {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "values": values}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_image(base, name):
    """Do not accidentally read arbitrary absolute paths embedded in exported JSON."""
    name = str(name).replace("\\", "/")
    if not name or ":" in name or name.startswith("/"):
        raise ValueError(f"Image must have a relative path: {name}")
    base = Path(base).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"Image missing or outside image root: {name}")
    return path


def merge_reviews(paths):
    merged = {}
    for path in paths:
        rows = read(path)
        if not isinstance(rows, dict):
            raise ValueError("Expected workbench export: {sample_id: review}")
        for sid, review in rows.items():
            if not isinstance(review, dict) or review.get("sample_id") != sid:
                raise ValueError(f"Invalid review ID: {sid}")
            if sid in merged and merged[sid] != review:
                raise ValueError(f"Conflicting reviews; resolve explicitly before merging: {sid}")
            merged[sid] = review
    return merged


def load_records(args):
    from PIL import Image
    reviews = merge_reviews(args.reviews)
    task = read(args.task) if args.task else None
    if task and (not isinstance(task, dict) or task.get("format") != "road-defect-review-task-v1"):
        raise ValueError("Expected review_task.json, not a result JSON")
    rows = {}
    for row in task["rows"] if task else []:
        if row["sample_id"] in rows:
            raise ValueError("Duplicate sample_id in task")
        rows[row["sample_id"]] = row
    audits = read(args.audit) if args.audit else {}
    records, skipped = [], Counter()
    for sid, review in sorted(reviews.items()):
        decision = review.get("decision")
        if decision not in {"确认", "修改", "排除", "不确定"}:
            raise ValueError(f"Invalid decision: {sid}")
        if decision == "不确定":
            skipped["uncertain"] += 1
            continue
        boxes = review.get("boxes")
        if not isinstance(boxes, list) or len(boxes) > 200:
            raise ValueError(f"Invalid boxes: {sid}")
        if (decision == "排除" and boxes) or (decision != "排除" and not boxes):
            raise ValueError(f"Decision/boxes mismatch: {sid}")
        if any(b.get("class_name") not in CLASSES for b in boxes):
            # Dropping just an unsupported box would create false background labels.
            skipped["unsupported_class_whole_image"] += 1
            continue
        row = rows.get(sid) if task else review
        if row is None:
            raise ValueError(f"Unknown ID in task: {sid}")
        if not task and not sid.startswith("folder:"):
            raise ValueError(f"This review requires its original review_task.json: {sid}")
        source = safe_image(args.images, row.get("source_image", ""))
        source_hash = sha(source)
        if row.get("source_sha256") and source_hash != row["source_sha256"]:
            raise ValueError(f"Source image hash differs from task: {sid}")
        if row.get("source_bytes") and source.stat().st_size != row["source_bytes"]:
            raise ValueError(f"Source bytes differ from task: {sid}")
        audit = audits.get(sid, {})
        chosen = safe_image(args.images, audit.get("image", row["source_image"]))
        chosen_hash = sha(chosen)
        with Image.open(source) as im:
            source_size = im.size
        with Image.open(chosen) as im:
            size = im.size
            im.load()
            # Workbench paints stored pixel axes. Refuse EXIF ambiguity instead of rotating labels.
            if im.getexif().get(274, 1) != 1:
                raise ValueError(f"EXIF rotation requires normalizing image and rechecking boxes: {sid}")
        if size != source_size or size != (row.get("image_width"), row.get("image_height")):
            raise ValueError(f"Image size differs from annotation: {sid}")
        width, height = size
        lines = []
        for b in boxes:
            xy = b.get("bbox_xyxy", [])
            if len(xy) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in xy):
                raise ValueError(f"Invalid coordinates: {sid}")
            x1, y1, x2, y2 = xy
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Box outside image: {sid}")
            lines.append(f"{CLASSES[b['class_name']]} {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
        group = audit.get("group_id") or row.get("group_key") or row.get("case_id") or sid
        reserved = row.get("gold_reservation") == "gold_candidate" or audit.get("reserved_test") is True
        approved = (audit.get("approved_image") is True and audit.get("group_reviewed") is True
                    and audit.get("image_sha256") == chosen_hash and bool(audit.get("group_id")))
        if audit.get("approved_image") is True and audit.get("image_sha256") != chosen_hash:
            raise ValueError(f"Approved image hash missing or stale: {sid}")
        records.append({"sample_id": sid, "source_image": row["source_image"],
                        "source_sha256": source_hash, "image_sha256": chosen_hash,
                        "image_path": chosen, "group_id": str(group), "reserved_test": reserved,
                        "approved": approved, "lines": sorted(set(lines)),
                        "boxes": boxes, "surface_material": review.get("surface_material"),
                        "reviewer": review.get("reviewer"), "decision": decision})
    if not records:
        raise ValueError("No eligible reviewed images; pending tasks/developer examples cannot train")
    return records, skipped


def plan(args):
    records, skipped = load_records(args)
    output = Path(args.output)
    if output.exists():
        raise ValueError("Audit output exists; choose a new file to preserve decisions")
    write(output, {r["sample_id"]: {"image": r["source_image"], "image_sha256": r["image_sha256"],
                                  "approved_image": False, "group_id": r["group_id"],
                                  "group_reviewed": False, "reserved_test": r["reserved_test"]}
                   for r in records})
    print(json.dumps({"audit_template": str(output), "eligible": len(records), "skipped": skipped}, ensure_ascii=False))


def convert(args):
    from PIL import Image
    records, skipped = load_records(args)
    out = Path(args.output).resolve()
    if out.exists():
        raise ValueError("Output must not exist. Use a new dataset version.")
    # Union by case/location AND exact original/chosen image hashes, including cross-case aliases.
    parents = list(range(len(records)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, row in enumerate(records):
        for key in [("group", row["group_id"]), ("hash", row["source_sha256"]), ("hash", row["image_sha256"])]:
            if key in seen:
                parents[find(i)] = find(seen[key])
            seen[key] = i
    units = defaultdict(list)
    for i, row in enumerate(records):
        units[find(i)].append(row)
    groups = list(units.values())
    groups.sort(key=lambda rs: hashlib.sha256((str(args.seed) + min(r["sample_id"] for r in rs)).encode()).hexdigest())
    reserved = [g for g in groups if any(r["reserved_test"] for r in g)]
    available = [g for g in groups if not any(r["reserved_test"] for r in g)]
    if len(available) < 2:
        raise ValueError("Need at least 2 independent non-reserved groups for train/val")
    test_n = 0 if reserved or len(available) < 3 else max(1, round(len(groups) * 0.15))
    val_n = max(1, round(len(groups) * 0.15))
    val_n = min(val_n, len(available) - test_n - 1)
    assignments = [(g, "test") for g in reserved + available[:test_n]]
    assignments += [(g, "val") for g in available[test_n:test_n+val_n]]
    assignments += [(g, "train") for g in available[test_n+val_n:]]
    # Detect duplicate-image label conflicts BEFORE creating output, including case aliases.
    label_by_hash = {}
    for r in records:
        for digest in (r["source_sha256"], r["image_sha256"]):
            if digest in label_by_hash and label_by_hash[digest] != r["lines"]:
                raise ValueError(f"Same image has conflicting annotations: {r['sample_id']}")
            label_by_hash[digest] = r["lines"]
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish atomically; failed conversion leaves no apparently ready dataset.
    with tempfile.TemporaryDirectory(prefix="dataset-build-", dir=out.parent) as temp:
        staging = Path(temp) / "dataset"
        manifest, counts, class_counts, files = [], Counter(), defaultdict(Counter), {}
        emitted = set()
        emitted_rows = {}
        for unit, split in assignments:
            unit_id = hashlib.sha256("\n".join(sorted(r["sample_id"] for r in unit)).encode()).hexdigest()[:24]
            for r in unit:
                # A source image repeated across cases contributes only one training sample.
                alias_keys = {r["source_sha256"], r["image_sha256"]}
                if emitted.intersection(alias_keys):
                    skipped["exact_duplicate"] += 1
                    canonical = emitted_rows[min(emitted.intersection(alias_keys))]
                    canonical["aliases"].append(r["sample_id"])
                    for key in alias_keys:
                        emitted_rows[key] = canonical
                    emitted.update(alias_keys)
                    continue
                emitted.update(alias_keys)
                name = r["image_sha256"]
                ip = Path("images") / split / (name + ".png")
                lp = Path("labels") / split / (name + ".txt")
                (staging / ip).parent.mkdir(parents=True, exist_ok=True)
                (staging / lp).parent.mkdir(parents=True, exist_ok=True)
                with Image.open(r["image_path"]) as im:
                    im.convert("RGB").save(staging / ip)
                (staging / lp).write_text("\n".join(r["lines"]) + ("\n" if r["lines"] else ""), encoding="ascii")
                files[ip.as_posix()] = sha(staging / ip)
                files[lp.as_posix()] = sha(staging / lp)
                counts[split] += 1
                class_counts[split].update(NAMES[int(line.split()[0])] for line in r["lines"])
                entry = {k: v for k, v in r.items() if k not in {"image_path", "lines"}} | {
                    "image": ip.as_posix(), "label": lp.as_posix(), "split": split, "unit_id": unit_id, "aliases": []}
                manifest.append(entry)
                for key in alias_keys:
                    emitted_rows[key] = entry
        formal_ready = (all(r["approved"] for r in records) and counts["test"] > 0
                        and sum(class_counts["train"].values()) > 0 and sum(class_counts["val"].values()) > 0)
        summary = {"format": "road-training-dataset-v1", "synthetic": False,
                   "formal_ready": formal_ready, "seed": args.seed, "images": counts,
                   "boxes": dict(class_counts), "groups": len(groups), "skipped": skipped,
                   "classes": NAMES, "reviews_sha256": [sha(p) for p in args.reviews],
                   "audit_sha256": sha(args.audit) if args.audit else None,
                   "task_sha256": sha(args.task) if args.task else None,
                   "missing_classes": {split: [n for n in NAMES if not class_counts[split][n]] for split in ("train", "val", "test")},
                   "warnings": ["Historical data validation does not establish clean vehicle-camera accuracy.",
                                "Review near-duplicates/location groups and inspect class coverage before full training."]}
        write(staging / "manifest.json", manifest)
        write(staging / "summary.json", summary)
        # No absolute machine path in portable YAML. Trainer writes a runtime absolute path.
        (staging / "data.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\nnames: " + json.dumps(NAMES) + "\n", encoding="utf-8")
        for name in ("manifest.json", "summary.json", "data.yaml"):
            files[name] = sha(staging / name)
        write(staging / "checksums.json", files)
        staging.rename(out)
    print(json.dumps(summary | {"dataset": str(out)}, ensure_ascii=False, indent=2))


def verify_dataset(path):
    path = Path(path).resolve()
    for name, digest in read(path / "checksums.json").items():
        target = safe_image(path, name)
        if sha(target) != digest:
            raise ValueError(f"Dataset changed after conversion: {name}")
    return read(path / "summary.json")


def doctor(args):
    import torch
    import torchvision
    from torchvision.ops import nms
    versions = {n: importlib.metadata.version(n) for n in
                ("torch", "torchvision", "ultralytics", "numpy", "Pillow", "opencv-python", "PyYAML")}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Exercise both CUDA kernels and compiled torchvision operators.
    x = torch.randn(32, 32, device=device)
    _ = x @ x
    _ = nms(torch.tensor([[0., 0., 2., 2.]], device=device), torch.tensor([0.9], device=device), 0.5)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    info = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable,
            "versions": versions, "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if torch.cuda.is_available() else None}
    write(ROOT / "work" / "environment.json", info)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    if freeze.returncode == 0:
        (ROOT / "work" / "environment.freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: check NVIDIA driver and CUDA torch; CPU fallback is forbidden")
    if args.check_pins:
        baseline = (ROOT / "work" / "hardware_baseline.txt").read_text(encoding="utf-8-sig").strip() if (ROOT / "work" / "hardware_baseline.txt").is_file() else "rtx2060"
        req = ROOT / ("requirements-rtx5090.txt" if baseline == "rtx5090" else "requirements.txt")
        expected = {line.split("==")[0]: line.split("==")[1] for line in
                    req.read_text(encoding="utf-8").splitlines() if "==" in line and not line.startswith("#")}
        if any(versions.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Installed packages differ from pinned {baseline} environment ({req.name})")


def fetch_weights(args):
    registry = model_registry()
    names = getattr(args, "models", None) or registry["comparison"]
    for name in names:
        if name not in registry["models"]:
            raise ValueError(f"Unknown model: {name}")
        spec = registry["models"][name]
        path = ROOT / "weights" / spec["file"]
        record = path.with_suffix(".source.json")
        if path.exists():
            expected = spec.get("sha256") or (read(record)["sha256"] if record.exists() else None)
            if not expected or expected != sha(path):
                raise ValueError(f"Existing weights have no matching source record: {name}")
        else:
            if not spec["url"]:
                raise ValueError(f"Local model {name}: copy {spec['file']} to weights first; no download source")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".download")
            try:
                with urllib.request.urlopen(spec["url"], timeout=60) as response, temp.open("wb") as target:
                    shutil.copyfileobj(response, target)
                if temp.stat().st_size < 1000000:
                    raise ValueError("Weight download is unexpectedly small")
                temp.replace(path)
                write(record, {"url": spec["url"], "sha256": sha(path), "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            finally:
                temp.unlink(missing_ok=True)
        print(json.dumps({"model": name, "weights": str(path), "sha256": sha(path)}))


def train(args):
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    import torch
    import yaml
    from ultralytics import YOLO
    dataset = Path(args.dataset).resolve()
    summary = verify_dataset(dataset)
    profiles = read(ROOT / "configs" / "profiles.json")
    config = dict(profiles[args.profile])
    model_id, model_spec, weight = resolve_model(args)
    if not args.synthetic:
        model_overrides = dict(model_spec.get("overrides", {}))
        model_overrides.update(model_spec.get("profile_overrides", {}).get(profile_resource_key(args.profile), {}))
        config.update(model_overrides)
    overrides, override_record = experiment_overrides(getattr(args, "overrides", None))
    config.update(overrides)
    scope = 'smoke_or_legacy_experiment'
    if args.profile not in UNAUDITED_TRAIN_PROFILES:
        scope = full_training_scope(summary, getattr(args, 'allow_unaudited_experiment', False),
                                    getattr(args, 'unaudited_authorization', ''))
    if args.profile == "labeled_rtx5090" and (summary.get("synthetic") or sum(summary.get("images", {}).values()) < 3):
        raise ValueError("labeled_rtx5090 requires a converted real dataset with train/val/test splits")
    for key in ("device", "batch", "imgsz", "epochs", "workers"):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if any(config[key] <= 0 for key in ("epochs", "batch", "imgsz")) or config["workers"] < 0:
        raise ValueError("epochs/batch/imgsz must be positive; workers must be nonnegative")
    if args.profile == "local_smoke" and config["epochs"] > 2:
        raise ValueError("local_smoke is limited to 2 epochs; full training uses rtx2060 or rtx5090 profile")
    if config["device"] != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; no silent CPU fallback")
    if args.profile != "local_smoke" and config["device"] == "cpu":
        raise ValueError("Full profile requires CUDA")
    torch.set_num_threads({"local_smoke": 2, "rtx2060": 6, "rtx4080": 6, "rtx5090": 12, "labeled_rtx5090": 12}.get(args.profile, 6))
    run = (Path(args.run_dir).resolve() if getattr(args, 'run_dir', None) else
           ROOT / "work" / "runs" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]))
    if not run.resolve().is_relative_to((ROOT/'work').resolve()):
        raise ValueError('Explicit run directory must stay inside training/work')
    run.mkdir(parents=True)
    if override_record:
        write(run / "overrides.json", overrides)
        override_record["snapshot_sha256"] = sha(run / "overrides.json")
    data = {"path": dataset.as_posix(), "train": "images/train", "val": "images/val", "names": NAMES}
    if args.profile == "local_smoke":
        for split in ("train", "val"):
            images = sorted((dataset / "images" / split).glob("*.png"))[:8]
            if not images:
                raise ValueError(f"No {split} images")
            listing = run / (split + ".txt")
            listing.write_text("\n".join(p.as_posix() for p in images) + "\n", encoding="utf-8")
            data[split] = listing.as_posix()
    runtime_yaml = run / "data.runtime.yaml"
    runtime_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")
    config.update({"data": str(runtime_yaml), "project": str(run), "name": "fit", "exist_ok": False,
                   "seed": config.get("seed", 20261123), "deterministic": True, "cache": False, "plots": config.get("plots", False),
                   "save": True, "val": True, "verbose": False})
    if args.synthetic:
        if args.profile != "local_smoke" or not summary.get("synthetic"):
            raise ValueError("Random architecture is reserved for synthetic smoke")
        model = YOLO("yolo11n.yaml")
        config.update({"pretrained": False, "amp": False, "mosaic": 0.0})
        weight_hash = None
    else:
        if not weight.is_file():
            raise ValueError("Weights missing. Run fetch-weights or provide --weights")
        weight_hash = sha(weight)
        if model_spec.get("sha256") and weight_hash != model_spec["sha256"]:
            raise ValueError("Registered local weight hash mismatch")
        model = YOLO(str(weight))
        check_finite_model(model, fp16_finite=bool(config.get("amp", True)))
        if model_id == "yolov10x_frdc_adapted":
            patch_frdc_fp32_ema_checkpoints()
    provenance = {"dataset": str(dataset), "dataset_checksums_sha256": sha(dataset / "checksums.json"),
                  "dataset_summary": summary, "profile": args.profile, "config": config,
                  "weights": str(weight), "weights_sha256": weight_hash,
                  "model_id": model_id if not args.synthetic else "synthetic_yolo11n",
                  "initialization": model_spec.get("initialization") if not args.synthetic else "random",
                  "experiment_overrides": override_record,
                  "source_classes": model.names,
                  "repair_metadata": (model.ckpt or {}).get("repair_metadata") if not args.synthetic else None,
                  "tools_sha256": sha(__file__), "python": sys.version,
                  "versions": {n: importlib.metadata.version(n) for n in ("torch", "torchvision", "ultralytics", "numpy")},
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "status": "running", "synthetic": bool(summary.get("synthetic")),
                  "random_initialization": args.synthetic}
    provenance.update(training_scope=scope, unaudited_authorization=getattr(args, 'unaudited_authorization', ''),
                      resumable=bool(getattr(args, 'resumable', False)))
    if provenance['resumable']:
        from checkpoint_support import save_resume_checkpoint
        model.add_callback('on_model_save', save_resume_checkpoint)
    write(run / "provenance.json", provenance)
    start = time.monotonic()
    try:
        model.train(**config)
        best = run / "fit" / "weights" / "best.pt"
        if not best.is_file():
            raise RuntimeError("Training returned without best.pt")
        provenance.update({"status": "completed", "seconds": round(time.monotonic()-start, 2), "best_sha256": sha(best)})
        provenance["trained_classes"] = model.names
    except BaseException as exc:
        provenance.update({"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error": str(exc), "seconds": round(time.monotonic()-start, 2)})
        raise
    finally:
        write(run / "provenance.json", provenance)
    print(json.dumps({"run": str(run), "best": str(best), "seconds": provenance["seconds"]}, ensure_ascii=False))


def resume_train(args):
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    import torch
    from ultralytics import YOLO

    weight = Path(args.weights).resolve()
    if not weight.is_file():
        raise ValueError(f"Checkpoint not found: {weight}")
    if weight.name not in ("last.pt", "best.pt", "last_complete.pt", "previous_complete.pt"):
        raise ValueError("Resume expects fit/weights/last.pt or best.pt")
    fit_weights = weight.parent
    last = fit_weights / "last.pt"
    if weight.name == "last.pt" and last.stat().st_size < 1024:
        best = fit_weights / "best.pt"
        if best.is_file() and best.stat().st_size > 1024:
            shutil.copy2(best, last)
            provenance_note = "last.pt was empty; copied best.pt before resume"
        else:
            raise ValueError(f"last.pt is corrupt ({last.stat().st_size} bytes) and no valid best.pt")
    elif weight.name == "best.pt":
        shutil.copy2(weight, last)
        weight = last
        provenance_note = "resumed via best.pt copied to last.pt"
    else:
        provenance_note = None
    run = weight.parent.parent.parent
    provenance_path = run / "provenance.json"
    provenance = read(provenance_path) if provenance_path.is_file() else {}
    device = getattr(args, "device", None)
    if device and device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; no silent CPU fallback")
    model = YOLO(str(weight))
    ckpt = torch.load(weight, map_location="cpu", weights_only=False)
    if ckpt.get('optimizer') is None or ckpt.get('epoch', -1) < 0:
        raise ValueError('Checkpoint has no resumable optimizer state; do not silently restart completed training')
    amp = bool((ckpt.get("train_args") or {}).get("amp", True))
    check_finite_model(model, fp16_finite=amp)
    if provenance.get("model_id") == "yolov10x_frdc_adapted":
        patch_frdc_fp32_ema_checkpoints()
    if provenance.get('resumable'):
        from checkpoint_support import save_resume_checkpoint
        model.add_callback('on_model_save', save_resume_checkpoint)
    provenance["status"] = "running"
    provenance["resume_checkpoint"] = str(weight)
    if provenance_note:
        provenance["resume_repair"] = provenance_note
    write(provenance_path, provenance)
    start = time.monotonic()
    try:
        kwargs = {"resume": True}
        if device:
            kwargs["device"] = device
        if getattr(args, "patience", None) is not None:
            kwargs["patience"] = args.patience
        if getattr(args, "epochs", None) is not None:
            kwargs["epochs"] = args.epochs
        model.train(**kwargs)
        best = run / "fit" / "weights" / "best.pt"
        if not best.is_file():
            raise RuntimeError("Training returned without best.pt")
        prior = provenance.get("seconds") or 0
        elapsed = round(time.monotonic() - start, 2)
        provenance.update({
            "status": "completed",
            "seconds": round(prior + elapsed, 2),
            "resume_seconds": elapsed,
            "best_sha256": sha(best),
            "trained_classes": model.names,
        })
    except BaseException as exc:
        provenance.update({
            "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            "error": str(exc),
            "resume_seconds": round(time.monotonic() - start, 2),
        })
        raise
    finally:
        write(provenance_path, provenance)
    suite = getattr(args, "comparison_suite", None)
    if suite:
        suite = Path(suite).resolve()
        comp_path = suite / "comparison.json"
        if comp_path.is_file():
            comp = read(comp_path)
            model_id = provenance.get("model_id", "unknown")
            comp.setdefault("results", [])
            if not any(r.get("model") == model_id and r.get("returncode") == 0 for r in comp["results"]):
                comp["results"].append({"model": model_id, "returncode": 0, "log": f"{model_id}_resume.log", "run": str(run)})
            pending = [m for m in comp.get("models", []) if m not in {r.get("model") for r in comp["results"] if r.get("returncode") == 0}]
            comp["status"] = "completed" if not pending else "running"
            write(comp_path, comp)
    print(json.dumps({"run": str(run), "best": str(best), "seconds": provenance.get("seconds")}, ensure_ascii=False))


def compare(args):
    dataset = Path(args.dataset).resolve()
    summary = verify_dataset(dataset)
    if args.profile not in UNAUDITED_TRAIN_PROFILES and (not summary["formal_ready"] or summary.get("synthetic")):
        raise ValueError("Comparison full training requires approved real data")
    if args.profile == "labeled_rtx5090" and summary.get("synthetic"):
        raise ValueError("labeled_rtx5090 comparison requires real data")
    registry = model_registry()
    names = args.models or registry["comparison"]
    if len(set(names)) != len(names):
        raise ValueError("Comparison models must be unique")
    overrides, override_record = experiment_overrides(getattr(args, "overrides", None))
    suite = ROOT / "work" / "comparisons" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    suite.mkdir(parents=True)
    if override_record:
        write(suite / "overrides.json", overrides)
        override_record["snapshot_sha256"] = sha(suite / "overrides.json")
    commands = []
    for name in names:
        if name not in registry["models"]:
            raise ValueError(f"Unknown model: {name}")
        command = [sys.executable, str(ROOT / "tools.py"), "train", "--dataset", str(dataset),
                   "--profile", args.profile, "--model", name]
        if args.device:
            command += ["--device", args.device]
        if override_record:
            command += ["--overrides", str(suite / "overrides.json")]
        commands.append(command)
    report = {"dataset_checksums_sha256": sha(dataset / "checksums.json"), "models": names,
              "profile": args.profile, "commands": commands, "status": "planned", "results": [],
              "experiment_overrides": override_record}
    write(suite / "comparison.json", report)
    if args.dry_run:
        print(json.dumps(report | {"suite": str(suite)}, ensure_ascii=False, indent=2))
        return
    report["status"] = "running"
    write(suite / "comparison.json", report)
    for name, command in zip(names, commands):
        if sha(dataset / "checksums.json") != report["dataset_checksums_sha256"]:
            report["status"] = "failed_dataset_changed"
            write(suite / "comparison.json", report)
            raise ValueError("Dataset checksum list changed between experiments")
        print(f"Training {name}; log: {suite / (name + '.log')}", flush=True)
        with (suite / (name + ".log")).open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        report["results"].append({"model": name, "returncode": result.returncode, "log": name + ".log"})
        write(suite / "comparison.json", report)
    report["status"] = "completed" if all(r["returncode"] == 0 for r in report["results"]) else "failed"
    write(suite / "comparison.json", report)
    print(json.dumps(report | {"suite": str(suite)}, ensure_ascii=False))
    if report["status"] != "completed":
        raise RuntimeError("Some comparisons failed; inspect individual logs, no model was silently replaced")


def evaluate(args):
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    import torch
    import yaml
    from ultralytics import YOLO
    dataset, weight = Path(args.dataset).resolve(), Path(args.weights).resolve()
    summary = verify_dataset(dataset)
    if args.split == "test" and (not summary["formal_ready"] or summary.get("synthetic")):
        raise ValueError("Final test requires approved real data; tune on val instead")
    if not 0 <= args.conf <= 1 or not 0 < args.iou <= 1 or args.batch < 1 or args.imgsz < 32:
        raise ValueError("Invalid evaluation settings")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable")
    torch.set_num_threads(2)
    model = YOLO(str(weight))
    if list(model.names.values()) != NAMES:
        raise ValueError("Evaluation requires a trained four-class checkpoint in this project's exact class order")
    check_finite_model(model, fp16_finite=bool(getattr(args, "half", False)))
    out = ROOT / "work" / "evaluations" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    runtime = out / "data.runtime.yaml"
    runtime.write_text(yaml.safe_dump({"path": dataset.as_posix(), "train": "images/train", "val": "images/val",
                                       "test": "images/test", "names": NAMES}), encoding="utf-8")
    protocol = {"split": args.split, "imgsz": args.imgsz, "batch": args.batch, "device": args.device,
                "conf": args.conf, "iou": args.iou, "max_det": 300, "half": False,
                "plots": not args.no_plots, "workers": 0}
    report = {"status": "running", "weights_sha256": sha(weight), "weights": str(weight),
              "dataset_checksums_sha256": sha(dataset / "checksums.json"), "dataset_summary": summary,
              "protocol": protocol, "code_sha256": sha(__file__), "synthetic": bool(summary.get("synthetic")),
              "ultralytics": importlib.metadata.version("ultralytics"), "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if args.device != "cpu" else None,
              "metric_note": "AP summary; reported P/R is Ultralytics' selected PR point, not an audited deployment-threshold P/R. iou here controls NMS, not the AP matching IoU thresholds."}
    write(out / "evaluation.json", report)
    try:
        metrics = model.val(data=str(runtime), project=str(out), name="validation", **protocol)
        present = {int(cid) for cid in metrics.box.ap_class_index}
        report.update(status="completed", metrics={k: float(v) for k, v in metrics.results_dict.items()},
                      speed_ms_per_image={k: float(v) for k, v in metrics.speed.items()},
                      missing_target_classes=[NAMES[i] for i in range(len(NAMES)) if i not in present],
                      per_class=[{"class_id": int(cid), "class_name": NAMES[int(cid)],
                                  "precision_reported": float(metrics.box.p[i]), "recall_reported": float(metrics.box.r[i]),
                                  "AP50": float(metrics.box.ap50[i]), "AP50_95": float(metrics.box.ap[i])}
                                 for i, cid in enumerate(metrics.box.ap_class_index)])
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        write(out / "evaluation.json", report)
    print(json.dumps({"evaluation": str(out / "evaluation.json"), "status": report["status"]}, ensure_ascii=False))


def smoke(args):
    from PIL import Image, ImageDraw
    folder = ROOT / "work" / ("synthetic_" + uuid.uuid4().hex[:8])
    files = {}
    rng = random.Random(42)
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        for i in range(count):
            ip, lp = f"images/{split}/{i}.png", f"labels/{split}/{i}.txt"
            (folder / ip).parent.mkdir(parents=True, exist_ok=True)
            (folder / lp).parent.mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (320, 320), (rng.randrange(60, 160), 90, 90))
            ImageDraw.Draw(im).rectangle((80, 80, 200, 200), fill=(30, 30, 30))
            im.save(folder / ip)
            (folder / lp).write_text("0 0.4375 0.4375 0.375 0.375\n", encoding="ascii")
            files[ip], files[lp] = sha(folder / ip), sha(folder / lp)
    write(folder / "summary.json", {"formal_ready": False, "synthetic": True})
    files["summary.json"] = sha(folder / "summary.json")
    write(folder / "checksums.json", files)
    train(argparse.Namespace(dataset=folder, profile="local_smoke", device=args.device,
                             imgsz=320, batch=2, epochs=1, workers=0, weights=None, synthetic=True))


def pack(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("Package exists; choose a new path")
    files = {}
    for name in ("tools.py", "repair_frdc.py", "setup.ps1", "prepare.cmd", "AGENTS.md", "README.md", "requirements.txt", ".gitignore",
                 "configs/profiles.json", "configs/models.json", "configs/experiments/lr_00003.json",
                 "configs/experiments/resolution_768.json", "configs/experiments/mosaic_off.json",
                 "configs/experiments/seed_repeat.json", "docs/training_handbook.md",
                 "docs/handover_checklist.md", "docs/experiment_record_template.md",
                 ".trae/rules/training.md", "tests/test_workflow.py"):
        files[name] = ROOT / name
    for name in ("VALIDATION.md", "requirements-rtx5090.txt", "export_experiments.py",
                 "configs/experiments/resolution_768_rtx5090.json", "docs/sync_guide.md",
                 "tests/test_export_experiments.py", "review_round1.py", "review_round1.html",
                 "打开第一轮审阅.cmd", "docs/round1_asset_map.md", "docs/error_review_guide.md",
                 "tests/test_round1_review.py", "tests/test_round1_review_ui.cjs",
                 "round2_dataset.py", "finalize_round2_dataset.py", "run_round2_comparison.py", "checkpoint_support.py",
                 "round2_audit_server.py", "round2_audit.html", "打开第二轮数据审计.cmd",
                 "docs/round2_audit_guide.md", "tests/test_round2_dataset.py", "tests/test_round2_audit_ui.cjs",
                 "tests/validate_resume_cuda.py", "继续第二轮训练.cmd", "evaluate_round2_regression.py",
                 "round2_tiles.py", "round2_tiles_eval.py", "run_round2_tiles.py", "继续第二轮切片训练.cmd",
                 "docs/round2_tiles_experiment.md", "tests/test_round2_tiles.py"):
        if (ROOT / name).is_file():
            files[name] = ROOT / name
    if args.dataset:
        dataset = Path(args.dataset).resolve()
        verify_dataset(dataset)
        for name in ["checksums.json", *read(dataset / "checksums.json")]:
            files["work/dataset/" + name] = safe_image(dataset, name)
    if args.include_weights:
        registry = model_registry()
        for name in (getattr(args, "models", None) or registry["comparison"]):
            if name not in registry["models"]:
                raise ValueError(f"Unknown model: {name}")
            spec = registry["models"][name]
            weight = ROOT / "weights" / spec["file"]
            record = weight.with_suffix(".source.json")
            if not weight.is_file():
                raise ValueError(f"Missing package weights: {name}")
            expected = spec.get("sha256") or (read(record)["sha256"] if record.is_file() else None)
            if expected != sha(weight):
                raise ValueError(f"Weights/source record missing or changed: {name}")
            files["weights/" + weight.name] = weight
            if record.is_file():
                files["weights/" + record.name] = record
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
            checks = {}
            for name, path in files.items():
                z.write(path, "training/" + name)
                checks[name] = sha(path)
            z.writestr("training/package_checksums.json", json.dumps(checks, indent=2))
    except Exception:
        output.unlink(missing_ok=True)
        raise
    with zipfile.ZipFile(output) as z:
        if z.testzip():
            raise ValueError("ZIP integrity check failed")
    print(json.dumps({"package": str(output), "sha256": sha(output), "files": len(files), "bytes": output.stat().st_size}))


def verify_package(args):
    for name, digest in read(ROOT / "package_checksums.json").items():
        if sha(safe_image(ROOT, name)) != digest:
            raise ValueError(f"Package file changed: {name}")
    print("Package SHA256 checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor")
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--check-pins", action="store_true")
    p.set_defaults(func=doctor)
    p = sub.add_parser("fetch-weights")
    p.add_argument("--models", nargs="+")
    p.set_defaults(func=fetch_weights)
    for command, func in (("plan", plan), ("convert", convert)):
        p = sub.add_parser(command)
        p.add_argument("--reviews", nargs="+", required=True, type=Path)
        p.add_argument("--images", required=True, type=Path)
        p.add_argument("--task", type=Path)
        p.add_argument("--audit", type=Path)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--seed", type=int, default=20261123)
        p.set_defaults(func=func)
    p = sub.add_parser("train")
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--profile", choices=["local_smoke", "rtx2060", "rtx4080", "rtx5090", "labeled_rtx5090"], default="local_smoke")
    p.add_argument("--weights", type=Path)
    p.add_argument("--model", help="Model key in configs/models.json; default yolo11s_coco")
    p.add_argument("--device")
    p.add_argument("--overrides", type=Path, help="Versioned JSON hyperparameter experiment; paths cannot be overridden")
    p.add_argument('--allow-unaudited-experiment', action='store_true')
    p.add_argument('--unaudited-authorization', default='')
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--resumable', action='store_true', help='Atomic completed-epoch checkpoint plus previous fallback')
    for key in ("batch", "imgsz", "epochs", "workers"):
        p.add_argument("--" + key, type=int)
    p.set_defaults(func=train, synthetic=False)
    p = sub.add_parser("resume")
    p.add_argument("--weights", required=True, type=Path, help="fit/weights/last.pt from an interrupted run")
    p.add_argument("--device")
    p.add_argument("--comparison-suite", type=Path, help="Update comparison.json when resume completes")
    p.add_argument("--patience", type=int, help="Override Ultralytics early-stop patience (0 disables)")
    p.add_argument("--epochs", type=int, help="Override total epochs when resuming")
    p.set_defaults(func=resume_train)
    p = sub.add_parser("compare")
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--models", nargs="+")
    p.add_argument("--profile", choices=["local_smoke", "rtx2060", "rtx4080", "rtx5090", "labeled_rtx5090"], default="local_smoke")
    p.add_argument("--device")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overrides", type=Path)
    p.set_defaults(func=compare)
    p = sub.add_parser("evaluate")
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=evaluate)
    p = sub.add_parser("smoke")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=smoke)
    p = sub.add_parser("pack")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--include-weights", action="store_true")
    p.add_argument("--models", nargs="+")
    p.set_defaults(func=pack)
    sub.add_parser("verify-package").set_defaults(func=verify_package)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
