"""Automatic Multi-Stage Training Pipeline for RF-DETR (Segmentation & Detection).

Features:
- User-selectable RF-DETR model (via interactive menu, CLI `--model`, or YAML `model:`).
- Automatic dataset extraction & COCO validation via `prepare_dataset.py`.
- Automatic multi-stage chaining (e.g., Stage 1: 100 epochs -> Stage 2: 50 epochs -> ...):
    * `fresh`    : Start from official pretrained weights (or custom `pretrain_weights`).
    * `finetune` : Automatically load previous stage's best weights (`checkpoint_best_total.pth`)
                   via `pretrain_weights` and start a new stage with new LR / hyperparameters.
    * `resume`   : Automatically load previous stage's full checkpoint (`last.ckpt` / `checkpoint.pth`)
                   via `resume` to continue optimizer, scheduler, and epoch count.
- Pipeline state tracking (`pipeline_state.json`) for crash recovery and adding new stages later
  via `--resume-pipeline <run_dir>`.
- `--dry-run` mode to preview and validate the full multi-stage plan without starting training.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from prepare_dataset import DEFAULT_EXTRACT_DIR, DEFAULT_ZIP_PATH, find_coco_root, prepare_dataset


@dataclass(frozen=True)
class ModelSpec:
    key: str
    class_name: str
    task: str  # "segmentation" or "detection"
    default_resolution: Optional[int]
    description: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    # Instance Segmentation models (recommended for polygon COCO datasets)
    "seg-nano": ModelSpec(
        key="seg-nano",
        class_name="RFDETRSegNano",
        task="segmentation",
        default_resolution=312,
        description="Instance Segmentation - paling ringan & cepat (312px)",
    ),
    "seg-small": ModelSpec(
        key="seg-small",
        class_name="RFDETRSegSmall",
        task="segmentation",
        default_resolution=384,
        description="Instance Segmentation - ringan & cepat (384px)",
    ),
    "seg-medium": ModelSpec(
        key="seg-medium",
        class_name="RFDETRSegMedium",
        task="segmentation",
        default_resolution=432,
        description="Instance Segmentation - seimbang akurasi & kecepatan (432px) [Rekomendasi]",
    ),
    "seg-large": ModelSpec(
        key="seg-large",
        class_name="RFDETRSegLarge",
        task="segmentation",
        default_resolution=504,
        description="Instance Segmentation - akurasi tinggi (504px)",
    ),
    "seg-xlarge": ModelSpec(
        key="seg-xlarge",
        class_name="RFDETRSegXLarge",
        task="segmentation",
        default_resolution=624,
        description="Instance Segmentation - akurasi sangat tinggi (624px)",
    ),
    "seg-2xlarge": ModelSpec(
        key="seg-2xlarge",
        class_name="RFDETRSeg2XLarge",
        task="segmentation",
        default_resolution=768,
        description="Instance Segmentation - akurasi maksimal, VRAM besar (768px)",
    ),
    "seg-preview": ModelSpec(
        key="seg-preview",
        class_name="RFDETRSegPreview",
        task="segmentation",
        default_resolution=432,
        description="Instance Segmentation - legacy alias (untuk versi rfdetr lama)",
    ),
    # Object Detection models (optional if you only want bounding boxes)
    "nano": ModelSpec(
        key="nano",
        class_name="RFDETRNano",
        task="detection",
        default_resolution=384,
        description="Object Detection - paling ringan & cepat",
    ),
    "small": ModelSpec(
        key="small",
        class_name="RFDETRSmall",
        task="detection",
        default_resolution=512,
        description="Object Detection - ringan & cepat",
    ),
    "medium": ModelSpec(
        key="medium",
        class_name="RFDETRMedium",
        task="detection",
        default_resolution=576,
        description="Object Detection - seimbang",
    ),
    "base": ModelSpec(
        key="base",
        class_name="RFDETRBase",
        task="detection",
        default_resolution=560,
        description="Object Detection - standar RF-DETR Base",
    ),
    "large": ModelSpec(
        key="large",
        class_name="RFDETRLarge",
        task="detection",
        default_resolution=560,
        description="Object Detection - akurasi tinggi",
    ),
}

# Parameters belonging to RF-DETR ModelConfig (passed to `ModelClass(...)`, NOT `.train(...)`)
MODEL_INIT_KEYS = (
    "resolution",
    "gradient_checkpointing",
    "device",
)

# Parameters recognized as standard RF-DETR TrainConfig / SegmentationTrainConfig `.train(...)` options
STANDARD_TRAIN_KEYS = (
    "accelerator",
    "devices",
    "amp_dtype",
    "batch_size",
    "grad_accum_steps",
    "lr",
    "lr_encoder",
    "lr_scheduler",
    "lr_scheduler_kwargs",
    "weight_decay",
    "warmup_epochs",
    "drop_path",
    "early_stopping",
    "early_stopping_patience",
    "early_stopping_min_delta",
    "early_stopping_use_ema",
    "checkpoint_interval",
    "eval_interval",
    "run_test",
    "use_ema",
    "ema_decay",
    "num_workers",
    "pin_memory",
    "persistent_workers",
    "prefetch_factor",
    "multi_scale",
    "expanded_scales",
    "tensorboard",
    "wandb",
    "project",
    "run",
    "seed",
)

BEST_CHECKPOINT_CANDIDATES = (
    "checkpoint_best_total.pth",
    "checkpoint_best_ema.pth",
    "checkpoint_best_regular.pth",
    "checkpoint.pth",
    "last.ckpt",
)

RESUME_CHECKPOINT_CANDIDATES = (
    "last.ckpt",
    "checkpoint.pth",
    "checkpoint_best_total.pth",
)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Isi konfigurasi YAML harus berupa mapping/dictionary: {path}")
    return data


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def prompt_model_selection() -> str:
    """Interactive terminal prompt letting the user pick any RF-DETR model."""
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Model belum ditentukan dan terminal tidak interaktif. "
            "Gunakan flag `--model <nama>` (contoh: `--model seg-medium`) "
            "atau isi `model:` di file konfigurasi YAML."
        )

    seg_specs = [s for s in MODEL_REGISTRY.values() if s.task == "segmentation" and s.key != "seg-preview"]
    det_specs = [s for s in MODEL_REGISTRY.values() if s.task == "detection"]

    print("\n" + "=" * 72)
    print("PILIH MODEL RF-DETR")
    print("=" * 72)
    print("Instance Segmentation (cocok untuk dataset polygon Anda):")
    for idx, spec in enumerate(seg_specs, start=1):
        print(f"  [{idx}] {spec.key:<12} ({spec.class_name:<18}) - {spec.description}")

    print("\nObject Detection (opsional, hanya bounding box):")
    offset = len(seg_specs)
    for idx, spec in enumerate(det_specs, start=offset + 1):
        print(f"  [{idx}] {spec.key:<12} ({spec.class_name:<18}) - {spec.description}")

    all_specs = seg_specs + det_specs
    print("=" * 72)

    while True:
        choice = input(f"Masukkan nomor [1-{len(all_specs)}] atau nama model (misal seg-medium): ").strip().lower()
        if not choice:
            continue
        if choice in MODEL_REGISTRY:
            return choice
        if choice.isdigit():
            num = int(choice)
            if 1 <= num <= len(all_specs):
                return all_specs[num - 1].key
        print(f"Pilihan tidak valid: {choice!r}. Silakan coba lagi.")


def resolve_model_spec(model_key: str) -> ModelSpec:
    normalized = model_key.strip().lower()
    if normalized not in MODEL_REGISTRY:
        valid = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Model {model_key!r} tidak dikenal. Pilihan valid: {valid}")
    return MODEL_REGISTRY[normalized]


def import_rfdetr_model_class(spec: ModelSpec):
    try:
        import rfdetr
    except ImportError as exc:
        raise ImportError(
            "Package `rfdetr` belum terpasang di environment Python ini.\n"
            "Silakan install terlebih dahulu dengan perintah:\n"
            '    pip install "rfdetr[train]"'
        ) from exc

    model_cls = getattr(rfdetr, spec.class_name, None)
    if model_cls is None:
        available = [name for name in dir(rfdetr) if name.startswith("RFDETR")]
        raise AttributeError(
            f"Class `{spec.class_name}` tidak ditemukan di versi `rfdetr` yang terpasang.\n"
            f"Class yang tersedia: {available}\n"
            'Tip: jalankan `pip install -U "rfdetr[train]"` untuk mendapatkan versi terbaru.'
        )
    return model_cls


def find_checkpoint(stage_dir: Path, mode: str) -> Optional[Path]:
    """Locate the best or latest resumable checkpoint inside `stage_dir`."""
    if not stage_dir.is_dir():
        return None

    candidates = BEST_CHECKPOINT_CANDIDATES if mode == "finetune" else RESUME_CHECKPOINT_CANDIDATES
    for filename in candidates:
        candidate = stage_dir / filename
        if candidate.is_file():
            return candidate

    # Fallback: search newest periodic checkpoint (`checkpoint_*.ckpt` / `checkpoint*.pth`)
    patterns = ("*.ckpt", "*.pth") if mode == "resume" else ("*.pth", "*.ckpt")
    found: List[Path] = []
    for pattern in patterns:
        found.extend(stage_dir.rglob(pattern))

    if not found:
        return None

    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0]


def inspect_checkpoint_completed_epochs(ckpt_path: Path) -> Optional[int]:
    """Best-effort read of completed epochs stored inside a `.ckpt` or `.pth` file."""
    try:
        import torch

        data = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(data, dict) and "epoch" in data and isinstance(data["epoch"], int):
            raw_epoch = data["epoch"]
            # PyTorch Lightning `.ckpt` saves completed epoch count (e.g. 100 after 100 epochs),
            # whereas legacy PyTorch `.pth` checkpoints save 0-indexed last epoch (e.g. 99).
            if ckpt_path.suffix == ".pth" and "pytorch-lightning_version" not in data:
                return raw_epoch + 1
            return raw_epoch
    except Exception:
        return None
    return None


def print_environment_info() -> None:
    print("\n" + "-" * 72)
    print("ENVIRONMENT DIAGNOSTICS")
    print("-" * 72)
    print(f"Python  : {sys.version.split()[0]}")
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"PyTorch : {torch.__version__}")
        print(f"CUDA    : {'Tersedia' if cuda_ok else 'TIDAK tersedia (akan berjalan di CPU)'}")
        if cuda_ok:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / (1024**3)
                print(f"  GPU {idx} : {props.name} ({vram_gb:.1f} GB VRAM)")
        else:
            print("  [PERINGATAN] Training RF-DETR sangat disarankan menggunakan GPU NVIDIA (CUDA).")
    except ImportError:
        print("PyTorch : Belum terpasang!")

    try:
        import rfdetr

        version = getattr(rfdetr, "__version__", "unknown")
        print(f"rfdetr  : {version}")
    except ImportError:
        print('rfdetr  : Belum terpasang (install via: pip install "rfdetr[train,loggers]")')

    try:
        import wandb

        w_ver = getattr(wandb, "__version__", "unknown")
        has_key = _has_wandb_credentials(wandb)
        auth_status = "sudah login" if has_key else "belum login (jalankan `wandb login`)"
        print(f"wandb   : {w_ver} ({auth_status})")
    except ImportError:
        print("wandb   : Belum terpasang (install via: pip install wandb)")
    print("-" * 72)


def _has_wandb_credentials(wandb_module: Any) -> bool:
    """Check whether W&B credentials are already configured without triggering prompts."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return bool(wandb_module.login(prompt=False))
    except TypeError:
        return bool(getattr(getattr(wandb_module, "api", None), "api_key", None))
    except Exception:
        return False


def cleanup_wandb_run() -> None:
    """Ensure any active W&B run is cleanly finalized before moving to the next stage."""
    try:
        import wandb

        if getattr(wandb, "run", None) is not None:
            wandb.finish()
    except Exception:
        pass


def ensure_wandb_ready(wandb_cfg: Dict[str, Any], cli_api_key: Optional[str] = None) -> None:
    """Validate that `wandb` is installed and authenticated when enabled."""
    if not wandb_cfg.get("enabled"):
        return

    mode = str(wandb_cfg.get("mode", "online")).strip().lower()
    if mode == "disabled":
        return

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "W&B diaktifkan, tetapi package `wandb` belum terpasang.\n"
            "Install dengan perintah:\n"
            '    pip install wandb "rfdetr[loggers]"'
        ) from exc

    if cli_api_key:
        os.environ["WANDB_API_KEY"] = cli_api_key

    if mode == "offline":
        print("[W&B] Mode offline aktif (log disimpan lokal di folder `wandb/`).")
        return

    if _has_wandb_credentials(wandb):
        if cli_api_key:
            wandb.login(key=cli_api_key, relogin=True)
        print("[W&B] Autentikasi W&B terdeteksi dan siap digunakan.")
        return

    if sys.stdin.isatty():
        print("\n[W&B] Anda belum login ke Weights & Biases.")
        print("      Dapatkan API key di: https://wandb.ai/authorize")
        wandb.login()
    else:
        raise RuntimeError(
            "W&B aktif dalam mode online, tetapi Anda belum login.\n"
            "Jalankan `wandb login` terlebih dahulu atau set environment variable `WANDB_API_KEY` "
            "(atau gunakan `--wandb-mode offline` / `--no-wandb`)."
        )


def configure_wandb_env_for_stage(
    wandb_cfg: Dict[str, Any],
    model_spec: ModelSpec,
    stage_cfg: Dict[str, Any],
) -> None:
    """Propagate W&B group, entity, mode, and tags via standard W&B environment variables."""
    if not wandb_cfg.get("enabled"):
        return

    mode = str(wandb_cfg.get("mode", "online")).strip().lower()
    os.environ["WANDB_MODE"] = mode

    if wandb_cfg.get("entity"):
        os.environ["WANDB_ENTITY"] = str(wandb_cfg["entity"])

    if wandb_cfg.get("group"):
        os.environ["WANDB_RUN_GROUP"] = str(wandb_cfg["group"])

    tags: List[str] = []
    for t in wandb_cfg.get("tags") or []:
        t_str = str(t).strip()
        if t_str and t_str not in tags:
            tags.append(t_str)
    for auto_tag in (model_spec.key, model_spec.task, stage_cfg["mode"]):
        if auto_tag not in tags:
            tags.append(auto_tag)
    if tags:
        os.environ["WANDB_TAGS"] = ",".join(tags)


def resolve_wandb_config(
    config: Dict[str, Any],
    args: argparse.Namespace,
    run_name: str,
) -> Dict[str, Any]:
    """Merge YAML `wandb:` section with CLI overrides."""
    raw = copy.deepcopy(config.get("wandb") or {})

    # Backwards-compatible fallback if user set `wandb: true` inside `defaults.extra_train_args`
    default_extra = (config.get("defaults") or {}).get("extra_train_args") or {}
    enabled_default = bool(raw.get("enabled", default_extra.get("wandb", True)))

    if args.wandb is True:
        enabled = True
    elif args.wandb is False:
        enabled = False
    else:
        enabled = enabled_default

    mode = str(args.wandb_mode or raw.get("mode") or "online").strip().lower()
    if mode == "disabled":
        enabled = False

    project = args.wandb_project or raw.get("project") or "rfdetr-bnn-seg"
    entity = args.wandb_entity or raw.get("entity")
    group = args.wandb_group or raw.get("group") or run_name
    tags = list(raw.get("tags") or [])

    return {
        "enabled": enabled,
        "project": project,
        "entity": entity,
        "group": group,
        "tags": tags,
        "mode": mode,
    }


def cleanup_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def build_stages_from_cli(
    epochs_csv: str,
    transition_mode: str,
    base_defaults: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Convert `--stages 100,50,30` into a list of stage configurations."""
    parts = [p.strip() for p in epochs_csv.split(",") if p.strip()]
    if not parts:
        raise ValueError("`--stages` tidak boleh kosong. Contoh: `--stages 100,50`")

    base_lr = float(base_defaults.get("lr", 1e-4))
    base_lr_encoder = base_defaults.get("lr_encoder")
    stages: List[Dict[str, Any]] = []

    for idx, raw_epoch in enumerate(parts, start=1):
        try:
            epochs_val = int(raw_epoch)
        except ValueError as exc:
            raise ValueError(f"Nilai epoch tidak valid pada `--stages`: {raw_epoch!r}") from exc
        if epochs_val <= 0:
            raise ValueError(f"Jumlah epoch harus > 0, ditemukan: {epochs_val}")

        if transition_mode == "fresh":
            stage_cfg: Dict[str, Any] = {
                "name": f"stage{idx}_fresh_{epochs_val}ep",
                "mode": "fresh",
                "epochs": epochs_val,
            }
        elif idx == 1:
            stage_cfg = {
                "name": f"stage{idx}_initial_{epochs_val}ep",
                "mode": "fresh",
                "epochs": epochs_val,
            }
        else:
            stage_cfg = {
                "name": f"stage{idx}_{transition_mode}_{epochs_val}ep",
                "mode": transition_mode,
                "epochs": epochs_val,
            }
            if transition_mode == "finetune":
                decay = 0.5 ** (idx - 1)
                stage_cfg["lr"] = base_lr * decay
                if base_lr_encoder is not None:
                    stage_cfg["lr_encoder"] = float(base_lr_encoder) * decay
            elif transition_mode == "resume":
                stage_cfg["epochs_mode"] = "additional"

        stages.append(stage_cfg)

    return stages


def normalize_stage_config(
    raw_stage: Dict[str, Any],
    stage_idx: int,
    defaults: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge default settings with a single stage's overrides and validate fields."""
    merged = copy.deepcopy(defaults)
    extra_defaults = copy.deepcopy(merged.pop("extra_train_args", {}) or {})

    stage = copy.deepcopy(raw_stage)
    extra_stage = copy.deepcopy(stage.pop("extra_train_args", {}) or {})

    merged.update(stage)
    merged["extra_train_args"] = {**extra_defaults, **extra_stage}

    merged.setdefault("name", f"stage{stage_idx}")
    default_mode = "fresh" if stage_idx == 1 else "finetune"
    mode = str(merged.get("mode", default_mode)).strip().lower()
    if mode not in ("fresh", "finetune", "resume"):
        raise ValueError(
            f"Stage {stage_idx} ({merged['name']}): mode={mode!r} tidak valid. "
            "Gunakan 'fresh', 'finetune', atau 'resume'."
        )
    merged["mode"] = mode

    if "epochs" not in merged or int(merged["epochs"]) <= 0:
        raise ValueError(f"Stage {stage_idx} ({merged['name']}): wajib memiliki `epochs` > 0.")
    merged["epochs"] = int(merged["epochs"])

    # For `resume` mode, default to treating `epochs` as additional epochs on top of previous stage.
    if mode == "resume":
        epochs_mode = str(merged.get("epochs_mode", "additional")).strip().lower()
        if epochs_mode not in ("additional", "total"):
            raise ValueError(
                f"Stage {stage_idx} ({merged['name']}): `epochs_mode` harus 'additional' atau 'total'."
            )
        merged["epochs_mode"] = epochs_mode

    return merged


def resolve_source_stage_record(
    stage_cfg: Dict[str, Any],
    stage_idx: int,
    stage_records: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Find the source stage record for chaining (`finetune` or `resume`)."""
    source_name = stage_cfg.get("source_stage")
    if source_name:
        for rec in stage_records:
            if rec["name"] == source_name:
                return rec
        raise ValueError(
            f"Stage '{stage_cfg['name']}' merujuk ke `source_stage: {source_name!r}` yang tidak ditemukan."
        )

    if stage_idx > 1 and len(stage_records) >= stage_idx - 1:
        return stage_records[stage_idx - 2]
    return None


def build_train_kwargs(
    stage_cfg: Dict[str, Any],
    dataset_dir: Path,
    stage_output_dir: Path,
    target_epochs: int,
    resume_ckpt: Optional[Path],
    wandb_cfg: Dict[str, Any],
    stage_idx: int,
    run_name: str,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "epochs": int(target_epochs),
        "output_dir": str(stage_output_dir),
    }

    for key in STANDARD_TRAIN_KEYS:
        val = stage_cfg.get(key)
        if val is not None:
            kwargs[key] = val

    extra = stage_cfg.get("extra_train_args") or {}
    for key, val in extra.items():
        if val is not None:
            kwargs[key] = val

    # Apply centralized W&B settings (per-stage `run` or `project` still allowed to override)
    if wandb_cfg.get("enabled"):
        kwargs["wandb"] = True
        kwargs.setdefault("project", wandb_cfg["project"])
        kwargs.setdefault("run", f"{run_name}_s{stage_idx:02d}_{stage_cfg['name']}")
    else:
        kwargs["wandb"] = False
        kwargs.pop("project", None)
        kwargs.pop("run", None)

    if resume_ckpt is not None:
        kwargs["resume"] = str(resume_ckpt)

    return kwargs


def resolve_stage_dataset_spec(
    stage_cfg: Dict[str, Any],
    global_ds_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve dataset settings for a single stage, falling back to global dataset config.

    Supported stage overrides:
      - `dataset: "path/to/data_B.zip"` (auto-extracts to `datasets/<zip_stem>`)
      - `dataset: "path/to/extracted_data_B"`
      - `dataset_dir: "path/to/extracted_data_B"`
      - `dataset: { zip_path: "...", extract_dir: "dataset_B", ensure_test_split: "mirror_valid" }`
    """
    ensure_default = global_ds_spec["ensure_test_split"]
    force_default = global_ds_spec["force_extract"]

    if stage_cfg.get("dataset") is None and stage_cfg.get("dataset_dir") is None:
        return dict(global_ds_spec)

    if stage_cfg.get("dataset") is not None:
        ds = stage_cfg["dataset"]
        if isinstance(ds, str):
            ds_path = Path(ds)
            if ds.lower().endswith(".zip"):
                return {
                    "zip_path": str(ds_path),
                    "extract_dir": (Path("datasets") / ds_path.stem).resolve(),
                    "ensure_test_split": ensure_default,
                    "force_extract": force_default,
                }
            return {
                "zip_path": None,
                "extract_dir": ds_path.resolve(),
                "ensure_test_split": ensure_default,
                "force_extract": False,
            }

        if isinstance(ds, dict):
            zip_p = ds.get("zip_path")
            raw_ext = ds.get("extract_dir") or ds.get("dataset_dir")
            if raw_ext is not None:
                ext_dir = Path(raw_ext).resolve()
            elif zip_p:
                ext_dir = (Path("datasets") / Path(zip_p).stem).resolve()
            else:
                ext_dir = global_ds_spec["extract_dir"]
            return {
                "zip_path": str(zip_p) if zip_p else None,
                "extract_dir": ext_dir,
                "ensure_test_split": ds.get("ensure_test_split", ensure_default),
                "force_extract": bool(ds.get("force_extract", force_default)),
            }

        raise ValueError(
            f"Stage '{stage_cfg['name']}': format `dataset` tidak valid (harus string path atau dict)."
        )

    # Fallback: explicit `dataset_dir` string on stage
    return {
        "zip_path": None,
        "extract_dir": Path(str(stage_cfg["dataset_dir"])).resolve(),
        "ensure_test_split": ensure_default,
        "force_extract": False,
    }


def prepare_or_describe_dataset(
    ds_spec: Dict[str, Any],
    model_spec: ModelSpec,
    dry_run: bool,
    extract_on_dry_run: bool,
    cache: Dict[Tuple[str, str, str, bool], Tuple[Path, str]],
) -> Tuple[Path, str]:
    """Prepare (or validate in dry-run) a dataset once per unique spec using `cache`."""
    zip_path = ds_spec.get("zip_path")
    extract_dir: Path = ds_spec["extract_dir"]
    ensure_test_mode: str = ds_spec["ensure_test_split"]
    force_extract: bool = bool(ds_spec["force_extract"])

    cache_key = (str(zip_path or ""), str(extract_dir), ensure_test_mode, force_extract)
    if cache_key in cache:
        return cache[cache_key]

    if dry_run and not extract_on_dry_run:
        existing_root = find_coco_root(extract_dir)
        if existing_root is not None:
            result = (existing_root, f"{existing_root} (sudah diekstrak)")
        elif zip_path:
            zip_file = Path(zip_path)
            if not zip_file.is_file():
                raise FileNotFoundError(f"File zip dataset tidak ditemukan: {zip_file}")
            result = (extract_dir, f"{zip_file} -> akan diekstrak ke {extract_dir}")
        else:
            raise FileNotFoundError(
                f"Dataset COCO (`train/_annotations.coco.json`) tidak ditemukan di: {extract_dir}"
            )
    else:
        dataset_root, summary = prepare_dataset(
            zip_path=zip_path,
            extract_dir=extract_dir,
            force_extract=force_extract,
            ensure_test_split_mode=ensure_test_mode,
        )
        train_info = summary.get("train", {})
        if model_spec.task == "segmentation" and not train_info.get("has_segmentation", False):
            print(
                f"[PERINGATAN] Anda memilih model Instance Segmentation, tetapi anotasi `segmentation` "
                f"tidak ditemukan pada split train di {dataset_root}!"
            )
        result = (dataset_root, str(dataset_root))

    cache[cache_key] = result
    return result


def print_pipeline_plan(
    run_dir: Path,
    model_spec: ModelSpec,
    stages: List[Dict[str, Any]],
    stage_dataset_descs: List[str],
    wandb_cfg: Dict[str, Any],
) -> None:
    print("\n" + "=" * 72)
    print("RENCANA STAGED TRAINING RF-DETR")
    print("=" * 72)
    print(f"Run Directory : {run_dir}")
    print(f"Model         : {model_spec.key} ({model_spec.class_name}, task={model_spec.task})")
    unique_datasets = list(dict.fromkeys(stage_dataset_descs))
    if len(unique_datasets) == 1:
        print(f"Dataset       : {unique_datasets[0]}")
    else:
        print(f"Dataset       : Multi-dataset ({len(unique_datasets)} dataset berbeda antar stage)")
    if wandb_cfg.get("enabled"):
        entity_part = f", entity={wandb_cfg['entity']}" if wandb_cfg.get("entity") else ""
        print(
            f"W&B Logging   : AKTIF (project={wandb_cfg['project']}{entity_part}, "
            f"group={wandb_cfg['group']}, mode={wandb_cfg['mode']})"
        )
    else:
        print("W&B Logging   : NONAKTIF")
    print(f"Total Stages  : {len(stages)}")
    print("-" * 72)

    simulated_total_epochs: Dict[str, int] = {}
    prev_name: Optional[str] = None

    for idx, (st, ds_desc) in enumerate(zip(stages, stage_dataset_descs), start=1):
        mode = st["mode"]
        epochs = st["epochs"]
        lr = st.get("lr", "default")
        lr_enc = st.get("lr_encoder", "default")
        bs = st.get("batch_size", "default")
        ga = st.get("grad_accum_steps", "default")
        res = st.get("resolution") or f"default ({model_spec.default_resolution})"

        src_name = st.get("source_stage") or prev_name
        if mode == "fresh":
            source_desc = st.get("pretrain_weights") or "official COCO pretrained"
            effective_epochs = epochs
            epoch_desc = f"{epochs} epoch (baru)"
        elif mode == "finetune":
            source_desc = st.get("checkpoint_path") or f"best weights dari '{src_name}'"
            effective_epochs = epochs
            epoch_desc = f"{epochs} epoch (fine-tuning baru)"
        else:  # resume
            source_desc = st.get("checkpoint_path") or f"last checkpoint dari '{src_name}'"
            prev_ep = simulated_total_epochs.get(src_name or "", 0)
            if st.get("epochs_mode", "additional") == "additional":
                effective_epochs = prev_ep + epochs
                epoch_desc = f"+{epochs} epoch (resume {prev_ep} -> total {effective_epochs})"
            else:
                effective_epochs = epochs
                epoch_desc = f"target total {epochs} epoch (resume dari {prev_ep})"

        simulated_total_epochs[st["name"]] = effective_epochs
        prev_name = st["name"]

        print(f"  Stage {idx}: {st['name']}")
        print(f"    Mode       : {mode}")
        print(f"    Dataset    : {ds_desc}")
        print(f"    Sumber     : {source_desc}")
        print(f"    Epochs     : {epoch_desc}")
        print(f"    Hyperparam : batch_size={bs}, grad_accum={ga}, lr={lr}, lr_encoder={lr_enc}, res={res}")
        if wandb_cfg.get("enabled"):
            wb_run = st.get("run") or f"{run_dir.name}_s{idx:02d}_{st['name']}"
            wb_proj = st.get("project") or wandb_cfg["project"]
            print(f"    W&B Run    : project={wb_proj}, run={wb_run}")
    print("=" * 72)


def run_pipeline(args: argparse.Namespace) -> int:
    print_environment_info()

    config_path = Path(args.config)
    config = load_yaml(config_path)

    # Handle resuming an existing pipeline run directory
    resume_state: Optional[Dict[str, Any]] = None
    if args.resume_pipeline:
        run_dir = Path(args.resume_pipeline).resolve()
        state_file = run_dir / "pipeline_state.json"
        if not state_file.is_file():
            raise FileNotFoundError(
                f"File `pipeline_state.json` tidak ditemukan di {run_dir}. "
                "Pastikan path `--resume-pipeline` mengarah ke folder run yang valid."
            )
        resume_state = load_json(state_file)
        print(f"[Pipeline] Melanjutkan pipeline dari: {run_dir}")
    else:
        run_dir = None

    # 1. Resolve model selection (CLI > resume_state > YAML > Interactive prompt)
    chosen_model_key = (
        args.model
        or (resume_state.get("model") if resume_state else None)
        or config.get("model")
    )
    if not chosen_model_key:
        chosen_model_key = prompt_model_selection()

    model_spec = resolve_model_spec(str(chosen_model_key))
    print(f"[Model] Dipilih: {model_spec.key} -> {model_spec.class_name} ({model_spec.task})")

    # 2. Resolve stages first so per-stage datasets can be validated & prepared cleanly
    defaults = config.get("defaults") or {}
    if args.stages:
        raw_stages = build_stages_from_cli(args.stages, args.transition, defaults)
    else:
        raw_stages = config.get("stages") or []

    if not raw_stages:
        raise ValueError(
            "Daftar `stages` kosong! Definisikan minimal 1 stage di `config_stages.yaml` "
            "atau gunakan flag `--stages 100,50`."
        )

    stages = [
        normalize_stage_config(raw_st, idx, defaults)
        for idx, raw_st in enumerate(raw_stages, start=1)
    ]

    # 3. Resolve global & per-stage datasets (supports Data A in stage 1 -> Data B in stage 2!)
    ds_cfg = config.get("dataset") or {}
    global_ds_spec: Dict[str, Any] = {
        "zip_path": args.zip_path or ds_cfg.get("zip_path") or DEFAULT_ZIP_PATH,
        "extract_dir": Path(args.dataset_dir or ds_cfg.get("extract_dir") or DEFAULT_EXTRACT_DIR).resolve(),
        "ensure_test_split": ds_cfg.get("ensure_test_split", "mirror_valid"),
        "force_extract": bool(args.force_extract or ds_cfg.get("force_extract", False)),
    }

    dataset_cache: Dict[Tuple[str, str, str, bool], Tuple[Path, str]] = {}
    stage_dataset_roots: List[Path] = []
    stage_dataset_descs: List[str] = []

    for st in stages:
        st_ds_spec = resolve_stage_dataset_spec(st, global_ds_spec)
        st_root, st_desc = prepare_or_describe_dataset(
            ds_spec=st_ds_spec,
            model_spec=model_spec,
            dry_run=args.dry_run,
            extract_on_dry_run=args.extract_on_dry_run,
            cache=dataset_cache,
        )
        stage_dataset_roots.append(st_root)
        stage_dataset_descs.append(st_desc)

    # 4. Prepare run directory & W&B configuration
    if run_dir is None:
        base_runs_dir = Path(args.runs_dir or config.get("runs_dir") or "runs").resolve()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = args.run_name or config.get("run_name") or f"rfdetr_{model_spec.key}_{timestamp}"
        run_dir = base_runs_dir / run_name
    else:
        run_name = run_dir.name

    wandb_cfg = resolve_wandb_config(config, args, run_name=run_name)

    print_pipeline_plan(run_dir, model_spec, stages, stage_dataset_descs, wandb_cfg)

    if args.dry_run:
        print("\n[DRY-RUN] Validasi selesai! Tidak ada training yang dijalankan.")
        print("Jalankan kembali tanpa `--dry-run` untuk memulai training otomatis.")
        return 0

    # Validate W&B and RF-DETR before creating run artifacts
    ensure_wandb_ready(wandb_cfg, cli_api_key=args.wandb_key)
    model_cls = import_rfdetr_model_class(model_spec)

    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "pipeline_state.json"

    # Save resolved config snapshot for reproducibility (never stores secrets/API keys)
    resolved_snapshot = {
        "model": model_spec.key,
        "model_class": model_spec.class_name,
        "wandb": wandb_cfg,
        "dataset_default": {
            "zip_path": str(global_ds_spec["zip_path"]) if global_ds_spec["zip_path"] else None,
            "extract_dir": str(global_ds_spec["extract_dir"]),
            "ensure_test_split": global_ds_spec["ensure_test_split"],
        },
        "stage_datasets": [
            {"stage": st["name"], "dataset_root": str(root)}
            for st, root in zip(stages, stage_dataset_roots)
        ],
        "stages": stages,
    }
    with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_snapshot, f, sort_keys=False, allow_unicode=True)

    # Initialize or merge pipeline state
    if resume_state is not None:
        state = resume_state
        existing_by_name = {rec["name"]: rec for rec in state.get("stages", [])}
    else:
        state = {
            "created_at": now_iso(),
            "model": model_spec.key,
            "model_class": model_spec.class_name,
            "dataset_root": str(stage_dataset_roots[0]),
            "stages": [],
        }
        existing_by_name = {}

    # Build aligned stage state records
    stage_records: List[Dict[str, Any]] = []
    for idx, (st, st_ds_root) in enumerate(zip(stages, stage_dataset_roots), start=1):
        stage_dir = run_dir / f"stage_{idx:02d}_{st['name']}"
        prev_rec = existing_by_name.get(st["name"])
        if prev_rec is not None:
            rec = prev_rec
            rec["output_dir"] = str(stage_dir)
            rec["dataset_root"] = str(st_ds_root)
        else:
            rec = {
                "index": idx,
                "name": st["name"],
                "mode": st["mode"],
                "dataset_root": str(st_ds_root),
                "status": "pending",
                "output_dir": str(stage_dir),
                "best_checkpoint": None,
                "last_checkpoint": None,
                "target_total_epochs": None,
                "completed_epochs": None,
                "started_at": None,
                "finished_at": None,
                "duration_seconds": None,
            }
        stage_records.append(rec)

    state["stages"] = stage_records
    state["updated_at"] = now_iso()
    save_json(state_path, state)

    # 5. Execute stages sequentially
    for idx, (st, rec, stage_dataset_root) in enumerate(
        zip(stages, stage_records, stage_dataset_roots), start=1
    ):
        stage_dir = Path(rec["output_dir"])
        stage_dir.mkdir(parents=True, exist_ok=True)

        if rec["status"] == "completed":
            print(f"\n[Stage {idx}/{len(stages)}: {st['name']}] Sudah selesai sebelumnya -> dilewati.")
            continue

        print("\n" + "#" * 72)
        print(f"# MULAI STAGE {idx}/{len(stages)}: {st['name']} (mode={st['mode']})")
        print("#" * 72)

        mode = st["mode"]
        pretrain_weights: Optional[str] = None
        resume_ckpt: Optional[Path] = None
        target_epochs = st["epochs"]

        # Check if THIS stage was interrupted earlier and already has its own checkpoint
        own_resume_ckpt = find_checkpoint(stage_dir, mode="resume") if rec["status"] in ("running", "failed") else None

        if own_resume_ckpt is not None:
            print(
                f"[Recovery] Menemukan checkpoint yang sempat terhenti di stage ini: {own_resume_ckpt}\n"
                f"           Melanjutkan stage '{st['name']}' secara otomatis..."
            )
            resume_ckpt = own_resume_ckpt
            if rec.get("target_total_epochs"):
                target_epochs = int(rec["target_total_epochs"])
        elif mode == "fresh":
            if st.get("pretrain_weights"):
                pretrain_weights = str(Path(st["pretrain_weights"]).resolve())
                if not Path(pretrain_weights).is_file():
                    raise FileNotFoundError(f"File `pretrain_weights` tidak ditemukan: {pretrain_weights}")
            target_epochs = st["epochs"]
        elif mode == "finetune":
            explicit_ckpt = st.get("checkpoint_path")
            if explicit_ckpt:
                ckpt_path = Path(explicit_ckpt).resolve()
                if not ckpt_path.is_file():
                    raise FileNotFoundError(f"File `checkpoint_path` tidak ditemukan: {ckpt_path}")
            else:
                src_rec = resolve_source_stage_record(st, idx, stage_records)
                if src_rec is None:
                    raise RuntimeError(
                        f"Stage '{st['name']}' menggunakan mode 'finetune', tetapi tidak ada stage sebelumnya "
                        "dan `checkpoint_path` tidak diisi."
                    )
                src_dir = Path(src_rec["output_dir"])
                ckpt_path = (
                    Path(src_rec["best_checkpoint"])
                    if src_rec.get("best_checkpoint") and Path(src_rec["best_checkpoint"]).is_file()
                    else find_checkpoint(src_dir, mode="finetune")
                )
                if ckpt_path is None:
                    raise FileNotFoundError(
                        f"Tidak menemukan file checkpoint bobot terbaik di folder stage sebelumnya: {src_dir}"
                    )

            pretrain_weights = str(ckpt_path)
            target_epochs = st["epochs"]
            print(f"[Staging -> Finetune] Memuat bobot terbaik: {pretrain_weights}")
        elif mode == "resume":
            explicit_ckpt = st.get("checkpoint_path")
            src_rec = None
            if explicit_ckpt:
                ckpt_path = Path(explicit_ckpt).resolve()
                if not ckpt_path.is_file():
                    raise FileNotFoundError(f"File `checkpoint_path` tidak ditemukan: {ckpt_path}")
            else:
                src_rec = resolve_source_stage_record(st, idx, stage_records)
                if src_rec is None:
                    raise RuntimeError(
                        f"Stage '{st['name']}' menggunakan mode 'resume', tetapi tidak ada stage sebelumnya "
                        "dan `checkpoint_path` tidak diisi."
                    )
                src_dir = Path(src_rec["output_dir"])
                ckpt_path = (
                    Path(src_rec["last_checkpoint"])
                    if src_rec.get("last_checkpoint") and Path(src_rec["last_checkpoint"]).is_file()
                    else find_checkpoint(src_dir, mode="resume")
                )
                if ckpt_path is None:
                    raise FileNotFoundError(
                        f"Tidak menemukan file checkpoint untuk resume di folder stage sebelumnya: {src_dir}"
                    )

            resume_ckpt = ckpt_path
            prev_completed = inspect_checkpoint_completed_epochs(resume_ckpt)
            if prev_completed is None and src_rec is not None:
                prev_completed = src_rec.get("completed_epochs") or src_rec.get("target_total_epochs")
            prev_completed = int(prev_completed or 0)

            if st.get("epochs_mode", "additional") == "additional":
                target_epochs = prev_completed + st["epochs"]
                print(
                    f"[Staging -> Resume] Checkpoint: {resume_ckpt}\n"
                    f"                    Epoch sebelumnya={prev_completed} + tambahan={st['epochs']} "
                    f"-> target total={target_epochs} epoch"
                )
            else:
                target_epochs = st["epochs"]
                if target_epochs <= prev_completed:
                    print(
                        f"[PERINGATAN] Target total epoch ({target_epochs}) <= epoch di checkpoint "
                        f"({prev_completed}). RF-DETR mungkin langsung berhenti."
                    )
                print(
                    f"[Staging -> Resume] Checkpoint: {resume_ckpt} -> target total={target_epochs} epoch"
                )

        # Instantiate model (ModelConfig keys go here, NOT into `.train(...)`)
        init_kwargs: Dict[str, Any] = {}
        if pretrain_weights is not None:
            init_kwargs["pretrain_weights"] = pretrain_weights
        for init_key in MODEL_INIT_KEYS:
            val = st.get(init_key)
            if val is not None:
                init_kwargs[init_key] = val

        train_kwargs = build_train_kwargs(
            stage_cfg=st,
            dataset_dir=stage_dataset_root,
            stage_output_dir=stage_dir,
            target_epochs=target_epochs,
            resume_ckpt=resume_ckpt,
            wandb_cfg=wandb_cfg,
            stage_idx=idx,
            run_name=run_name,
        )

        configure_wandb_env_for_stage(wandb_cfg, model_spec, st)

        print(f"[Init]  {model_spec.class_name}({init_kwargs})")
        print(f"[Train] Parameter: {json.dumps(train_kwargs, indent=2)}")

        rec["status"] = "running"
        rec["started_at"] = now_iso()
        rec["target_total_epochs"] = target_epochs
        if wandb_cfg.get("enabled"):
            rec["wandb_project"] = train_kwargs.get("project")
            rec["wandb_run"] = train_kwargs.get("run")
            rec["wandb_group"] = wandb_cfg.get("group")
        state["updated_at"] = now_iso()
        save_json(state_path, state)

        t0 = time.time()
        model = None
        try:
            model = model_cls(**init_kwargs)
            model.train(**train_kwargs)
        except Exception as exc:
            rec["status"] = "failed"
            rec["error"] = str(exc)
            rec["last_checkpoint"] = str(find_checkpoint(stage_dir, mode="resume") or "") or None
            state["updated_at"] = now_iso()
            save_json(state_path, state)
            print(
                f"\n[ERROR] Stage {idx} ({st['name']}) gagal: {exc}\n"
                f"Anda dapat melanjutkan dari titik terakhir dengan:\n"
                f'    python train_staged.py --resume-pipeline "{run_dir}"',
                file=sys.stderr,
            )
            return 1
        finally:
            cleanup_wandb_run()
            if model is not None:
                del model
            cleanup_gpu_memory()

        elapsed = round(time.time() - t0, 2)
        best_ckpt = find_checkpoint(stage_dir, mode="finetune")
        last_ckpt = find_checkpoint(stage_dir, mode="resume")
        detected_epochs = inspect_checkpoint_completed_epochs(last_ckpt) if last_ckpt else None

        rec["status"] = "completed"
        rec["finished_at"] = now_iso()
        rec["duration_seconds"] = elapsed
        rec["best_checkpoint"] = str(best_ckpt) if best_ckpt else None
        rec["last_checkpoint"] = str(last_ckpt) if last_ckpt else None
        rec["completed_epochs"] = detected_epochs if detected_epochs is not None else target_epochs
        rec.pop("error", None)
        state["updated_at"] = now_iso()
        save_json(state_path, state)

        print(
            f"\n[SELESAI] Stage {idx}/{len(stages)} ({st['name']}) selesai dalam {elapsed:.1f} detik.\n"
            f"          Best checkpoint : {rec['best_checkpoint']}\n"
            f"          Last checkpoint : {rec['last_checkpoint']}"
        )

    print("\n" + "=" * 72)
    print("SEMUA STAGE TRAINING SELESAI!")
    print("=" * 72)
    for rec in stage_records:
        print(
            f"  - Stage {rec['index']} ({rec['name']}): {rec['status']} | "
            f"best={rec['best_checkpoint']}"
        )
    print(f"\nRingkasan state tersimpan di: {state_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training otomatis multi-stage RF-DETR (Instance Segmentation & Object Detection)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_stages.yaml",
        help="Path file konfigurasi YAML (default: config_stages.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=sorted(MODEL_REGISTRY.keys()),
        help="Pilih ukuran model RF-DETR langsung via CLI (jika kosong & di YAML null, akan tampil menu interaktif).",
    )
    parser.add_argument(
        "--zip-path",
        type=str,
        default=None,
        help=f"Override path file zip dataset (default dari YAML / {DEFAULT_ZIP_PATH}).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Override folder dataset hasil ekstrak (default dari YAML / ./dataset).",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Paksa ekstrak ulang file zip meskipun folder dataset sudah ada.",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        help="Shortcut definisi epoch per stage dipisahkan koma (contoh: `100,50` atau `100,50,30`).",
    )
    parser.add_argument(
        "--transition",
        type=str,
        choices=("finetune", "resume", "fresh"),
        default="finetune",
        help="Mode antar stage saat memakai `--stages`: finetune, resume, atau fresh (semua mulai dari awal).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Nama folder eksperimen di dalam `runs/` (default: otomatis dengan timestamp).",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help="Folder induk penyimpanan output training (default: runs).",
    )
    parser.add_argument(
        "--resume-pipeline",
        type=str,
        default=None,
        help="Path ke folder run sebelumnya (misal `runs/exp1`) untuk melanjutkan stage yang belum selesai.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tampilkan rencana seluruh stage & validasi konfigurasi tanpa menjalankan training.",
    )
    parser.add_argument(
        "--extract-on-dry-run",
        action="store_true",
        help="Ikut mengekstrak dataset saat menjalankan `--dry-run`.",
    )
    parser.add_argument(
        "--wandb",
        dest="wandb",
        action="store_true",
        default=None,
        help="Aktifkan logging Weights & Biases (override YAML).",
    )
    parser.add_argument(
        "--no-wandb",
        dest="wandb",
        action="store_false",
        help="Nonaktifkan logging Weights & Biases (override YAML).",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Nama project Weights & Biases (default dari YAML / rfdetr-bnn-seg).",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="Nama entity/team Weights & Biases (opsional).",
    )
    parser.add_argument(
        "--wandb-group",
        type=str,
        default=None,
        help="Nama group W&B untuk mengelompokkan semua stage dalam satu eksperimen.",
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        choices=("online", "offline", "disabled"),
        default=None,
        help="Mode W&B: online (sync real-time), offline (lokal), atau disabled.",
    )
    parser.add_argument(
        "--wandb-key",
        type=str,
        default=None,
        help="API key W&B opsional untuk login langsung (tidak disimpan ke file config/state).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        raise SystemExit(run_pipeline(parse_args()))
    except KeyboardInterrupt:
        print("\n[INFO] Training dihentikan oleh user (Ctrl+C).", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
