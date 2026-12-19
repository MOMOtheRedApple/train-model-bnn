"""Dataset preparation utility for RF-DETR COCO Instance Segmentation / Detection.

Handles:
1. Extracting a Roboflow / COCO zip archive into a workspace folder (skips if already extracted).
2. Auto-detecting the dataset root folder containing `train/_annotations.coco.json` and `valid/_annotations.coco.json`.
3. Ensuring a `test/` split exists (RF-DETR dataloaders may require `test/_annotations.coco.json`).
   When `test/` is missing, creates a zero-copy directory junction (Windows) or symlink (POSIX)
   pointing to `valid/`, falling back to a copy if linking is unavailable.
4. Validating COCO annotations and printing dataset statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple


DEFAULT_ZIP_PATH = r"C:\Users\62896\Downloads\OneDrive_2026-12-18.zip"
DEFAULT_EXTRACT_DIR = Path("dataset")


def find_coco_root(base_dir: Path) -> Optional[Path]:
    """Locate the directory containing `train/_annotations.coco.json`."""
    if not base_dir.exists():
        return None

    direct_train = base_dir / "train" / "_annotations.coco.json"
    if direct_train.is_file():
        return base_dir

    # Search nested directories (e.g. dataset/Annotated 20261216/train/_annotations.coco.json)
    for ann_file in sorted(base_dir.rglob("_annotations.coco.json")):
        if ann_file.parent.name == "train":
            return ann_file.parent.parent

    return None


def _create_dir_link_or_copy(src: Path, dst: Path) -> str:
    """Link `dst` -> `src` using a junction (Windows) or symlink (POSIX), fallback to copy."""
    src_resolved = src.resolve()

    if platform.system() == "Windows":
        # Directory junctions (/J) do not require admin privileges on Windows.
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dst), str(src_resolved)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and dst.exists():
            return "junction"
    else:
        try:
            os.symlink(src_resolved, dst, target_is_directory=True)
            return "symlink"
        except OSError:
            pass

    shutil.copytree(src_resolved, dst)
    return "copy"


def ensure_test_split(dataset_root: Path, mode: str = "mirror_valid") -> None:
    """Ensure `dataset_root/test/_annotations.coco.json` exists if requested."""
    test_dir = dataset_root / "test"
    test_ann = test_dir / "_annotations.coco.json"

    if test_ann.is_file():
        print(f"[Dataset] Folder 'test/' sudah tersedia: {test_dir}")
        return

    if mode == "skip":
        print("[Dataset] Peringatan: Folder 'test/' tidak ditemukan (mode=skip).")
        return

    if mode != "mirror_valid":
        raise ValueError(f"Unsupported ensure_test_split mode: {mode!r}. Use 'mirror_valid' or 'skip'.")

    valid_dir = dataset_root / "valid"
    if not (valid_dir / "_annotations.coco.json").is_file():
        raise FileNotFoundError(
            f"Tidak menemukan 'valid/_annotations.coco.json' di {dataset_root} untuk mirroring folder 'test/'."
        )

    if test_dir.exists() or test_dir.is_symlink():
        if test_dir.is_symlink():
            test_dir.unlink()
        elif test_dir.is_dir():
            shutil.rmtree(test_dir)

    method = _create_dir_link_or_copy(valid_dir, test_dir)
    print(
        f"[Dataset] Folder 'test/' tidak ada di arsip. "
        f"Berhasil dibuat dari 'valid/' via {method}: {test_dir}"
    )


def inspect_coco_split(split_dir: Path) -> Dict[str, object]:
    """Read summary statistics from a COCO split directory."""
    ann_path = split_dir / "_annotations.coco.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"File anotasi tidak ditemukan: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])
    has_segmentation = any(bool(a.get("segmentation")) for a in annotations)

    return {
        "num_images": len(images),
        "num_annotations": len(annotations),
        "categories": categories,
        "has_segmentation": has_segmentation,
    }


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Extract a zip archive with progress feedback."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"File zip dataset tidak ditemukan: {zip_path}")

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Dataset] Mengekstrak {zip_path} -> {extract_dir} ...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total = len(members)

        try:
            from tqdm import tqdm

            iterator = tqdm(members, total=total, desc="Extracting", unit="file")
            use_tqdm = True
        except ImportError:
            iterator = members
            use_tqdm = False

        for idx, member in enumerate(iterator, start=1):
            zf.extract(member, extract_dir)
            if not use_tqdm and (idx % 500 == 0 or idx == total):
                pct = (idx / total) * 100 if total else 100.0
                print(f"  -> {idx}/{total} file ({pct:.1f}%)")

    print("[Dataset] Ekstraksi selesai.")


def prepare_dataset(
    zip_path: Optional[str | Path] = DEFAULT_ZIP_PATH,
    extract_dir: str | Path = DEFAULT_EXTRACT_DIR,
    force_extract: bool = False,
    ensure_test_split_mode: str = "mirror_valid",
) -> Tuple[Path, Dict[str, Dict[str, object]]]:
    """Prepare and validate a COCO dataset from zip or existing directory.

    Returns:
        (dataset_root_path, summary_by_split)
    """
    extract_path = Path(extract_dir).resolve()
    existing_root = find_coco_root(extract_path)

    if existing_root is not None and not force_extract:
        print(f"[Dataset] Dataset sudah diekstrak di: {existing_root} (lewati ekstraksi)")
        dataset_root = existing_root
    else:
        if not zip_path:
            raise FileNotFoundError(
                f"Dataset COCO tidak ditemukan di {extract_path} dan `zip_path` tidak diberikan."
            )
        if force_extract and extract_path.exists():
            print(f"[Dataset] --force-extract aktif, membersihkan {extract_path} ...")
            shutil.rmtree(extract_path)

        extract_zip(Path(zip_path), extract_path)
        dataset_root = find_coco_root(extract_path)
        if dataset_root is None:
            raise FileNotFoundError(
                f"Setelah ekstraksi ke {extract_path}, struktur `train/_annotations.coco.json` tidak ditemukan."
            )

    ensure_test_split(dataset_root, mode=ensure_test_split_mode)

    summary: Dict[str, Dict[str, object]] = {}
    for split_name in ("train", "valid", "test"):
        split_dir = dataset_root / split_name
        if (split_dir / "_annotations.coco.json").is_file():
            info = inspect_coco_split(split_dir)
            summary[split_name] = info
            cat_names = [c["name"] for c in info["categories"]]  # type: ignore[index]
            seg_label = "polygon+bbox" if info["has_segmentation"] else "bbox-only"
            print(
                f"[Dataset] Split '{split_name}': {info['num_images']} gambar, "
                f"{info['num_annotations']} anotasi ({seg_label}), kelas={cat_names}"
            )

    if "train" not in summary or "valid" not in summary:
        raise RuntimeError(
            f"Dataset di {dataset_root} harus memiliki minimal folder 'train/' dan 'valid/' "
            f"dengan '_annotations.coco.json'."
        )

    return dataset_root, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ekstrak & siapkan dataset COCO untuk training RF-DETR."
    )
    parser.add_argument(
        "--zip-path",
        type=str,
        default=DEFAULT_ZIP_PATH,
        help=f"Path ke file zip dataset (default: {DEFAULT_ZIP_PATH})",
    )
    parser.add_argument(
        "--extract-dir",
        type=str,
        default=str(DEFAULT_EXTRACT_DIR),
        help=f"Folder tujuan ekstraksi (default: {DEFAULT_EXTRACT_DIR})",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Ekstrak ulang meskipun dataset sudah ada di folder tujuan.",
    )
    parser.add_argument(
        "--test-split-mode",
        choices=("mirror_valid", "skip"),
        default="mirror_valid",
        help="Perlakuan jika folder test/ tidak ada di zip (default: mirror_valid).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        dataset_root, _ = prepare_dataset(
            zip_path=args.zip_path,
            extract_dir=args.extract_dir,
            force_extract=args.force_extract,
            ensure_test_split_mode=args.test_split_mode,
        )
        print(f"\nDataset siap digunakan untuk RF-DETR: {dataset_root}")
        return 0
    except Exception as exc:
        print(f"\n[ERROR] Gagal menyiapkan dataset: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
