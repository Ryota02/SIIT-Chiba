"""Combine saved prediction images from fold00..fold07 into PDFs.

Usage:
    python scripts/combine_images.py --config configs/experimentC.yaml

This script only reads existing prediction images; it never trains or predicts.
"""

import argparse
import copy
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.iris_segmentation.config import load_config
from src.iris_segmentation.experiment_runner import build_model_config
from src.iris_segmentation.prediction_report import generate_prediction_report

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FALLBACK_PREDICTION_DIRS = (
    "all_postprocessing_methods",
    "predictions_region_growing",
    "predictions_gvf",
    "predictions",
)


def list_sample_directories(prediction_root, categories):
    result = {}
    for category in categories:
        category_root = prediction_root / category
        if not category_root.is_dir():
            continue
        image_dirs = []
        for image_dir in sorted(category_root.iterdir()):
            if not image_dir.is_dir():
                continue
            if any(
                item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
                for item in image_dir.iterdir()
            ):
                image_dirs.append(image_dir)
        if image_dirs:
            result[category] = image_dirs
    return result


def find_saved_prediction_root(fold_output_dir, preferred_name, split, categories):
    choices = list(dict.fromkeys([preferred_name, *FALLBACK_PREDICTION_DIRS]))
    found = []
    for name in choices:
        candidate = fold_output_dir / name / split
        if candidate.is_dir():
            samples = list_sample_directories(candidate, categories)
            if samples:
                found.append((name, candidate, samples))

    if not found:
        return None

    # Prefer the directory calculated by the existing experiment runner.
    preferred = next((entry for entry in found if entry[0] == preferred_name), None)
    if preferred is not None:
        return preferred
    if len(found) == 1:
        print(
            f"[WARNING] {fold_output_dir.name}: expected {preferred_name!r}, "
            f"using saved folder {found[0][0]!r} instead."
        )
        return found[0]

    raise RuntimeError(
        f"More than one saved prediction folder exists under {fold_output_dir}. "
        f"Candidates: {[item[0] for item in found]}. "
        "Choose one by setting output.prediction_dir in the YAML."
    )


def get_methods(prediction_root):
    # Use the method identifiers actually saved by predictor.py.
    for filename in ("prediction_metrics.csv", "summary.csv"):
        csv_path = prediction_root / filename
        if not csv_path.is_file():
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"[WARNING] Cannot read {csv_path}: {exc}")
            continue
        if "method" in df.columns:
            methods = {
                str(value).strip()
                for value in df["method"].dropna().unique()
                if str(value).strip()
            }
            if methods:
                return methods

    # An older prediction run may contain images but no metrics CSV.
    print(f"[WARNING] No method list CSV at {prediction_root}; assuming baseline only.")
    return {"baseline"}


def build_fold_sources(base_cfg, model_key, model_settings, folds, split, categories):
    fold_sources = {}
    model_experiment_root = None
    missing = []

    for fold in folds:
        fold_cfg = copy.deepcopy(base_cfg)
        fold_cfg.setdefault("data", {})["fold"] = fold
        model_cfg, output_name, _ = build_model_config(
            base_cfg=fold_cfg,
            model_key=model_key,
            model_settings=model_settings,
        )
        fold_dir = Path(model_cfg["output"]["dir"])
        expected_prediction_name = model_cfg["output"]["prediction_dir"]
        model_experiment_root = fold_dir.parent

        found = find_saved_prediction_root(
            fold_output_dir=fold_dir,
            preferred_name=expected_prediction_name,
            split=split,
            categories=categories,
        )
        if found is None:
            missing.append(fold)
            print(
                f"[MISSING] {output_name}, fold{fold:02d}: "
                f"{fold_dir / expected_prediction_name / split}"
            )
            continue

        actual_name, prediction_root, sample_dirs = found
        count = sum(len(dirs) for dirs in sample_dirs.values())
        methods = get_methods(prediction_root)
        print(
            f"[FOUND]   {output_name}, fold{fold:02d}: "
            f"{count} image(s); dir={actual_name}; "
            f"methods={','.join(sorted(methods))}"
        )
        fold_sources[fold] = {
            "root": prediction_root,
            "sample_dirs": sample_dirs,
            "methods": methods,
        }

    return model_experiment_root, fold_sources, missing


def stage_saved_images(fold_sources, included_folds, stage_prediction_root):
    """Hardlink images into a standard report folder, without changing originals."""
    total = 0
    for fold in included_folds:
        source = fold_sources[fold]
        for category, image_dirs in source["sample_dirs"].items():
            for image_dir in image_dirs:
                # Keep folds distinguishable even when image stems are reused.
                target_image_dir = (
                    stage_prediction_root
                    / category
                    / f"fold{fold:02d}__{image_dir.name}"
                )
                target_image_dir.mkdir(parents=True, exist_ok=True)
                for image_path in image_dir.iterdir():
                    if not image_path.is_file():
                        continue
                    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    destination = target_image_dir / image_path.name
                    try:
                        os.link(image_path, destination)
                    except OSError:
                        shutil.copy2(image_path, destination)
                total += 1
    return total


def main():
    parser = argparse.ArgumentParser(
        description="Create combined prediction-image PDFs across K folds."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold-start", type=int, default=0)
    parser.add_argument("--fold-end", type=int, default=7)
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="YAML model keys. Default: every enabled model.",
    )
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help="Exact method names in prediction_metrics.csv. Default: all found methods.",
    )
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Include the available folds when some prediction outputs are missing.",
    )
    args = parser.parse_args()

    if args.fold_end < args.fold_start:
        parser.error("--fold-end must be greater than or equal to --fold-start")

    cfg = load_config(args.config)
    categories = cfg.get("data", {}).get("categories", ["Geometry", "Tissue", "Healthy"])
    split = args.split or cfg.get("report", {}).get("split", "test")
    rows_per_page = int(cfg.get("report", {}).get("rows_per_page", 4))
    folds = list(range(args.fold_start, args.fold_end + 1))
    models = cfg.get("models", {})
    selected_models = args.models or [
        key for key, model_cfg in models.items()
        if model_cfg.get("enabled", False)
    ]
    if not selected_models:
        raise RuntimeError("No enabled models found in the YAML.")

    print(f"[INFO] Fold range: {folds}")
    print(f"[INFO] Split: {split}")
    print(f"[INFO] Models: {selected_models}")
    print(f"[INFO] Config: {args.config}")
    written = []

    for model_key in selected_models:
        if model_key not in models:
            raise KeyError(f"Unknown model key: {model_key}")
        model_settings = models[model_key]
        model_output_name = model_settings.get("output_name", model_key)
        print("\n" + "=" * 78)
        print(f"MODEL: {model_output_name}")
        print("=" * 78)

        experiment_root, sources, missing_folds = build_fold_sources(
            base_cfg=cfg,
            model_key=model_key,
            model_settings=model_settings,
            folds=folds,
            split=split,
            categories=categories,
        )
        if not sources:
            print(f"[SKIP] No saved prediction images: {model_output_name}")
            continue
        if missing_folds and not args.allow_partial:
            print(
                f"[SKIP] {model_output_name}: missing folds {missing_folds}. "
                "Re-run with --allow-partial to build an incomplete report."
            )
            continue

        report_dir = experiment_root / "kfold_combined_reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        all_methods = set().union(*(entry["methods"] for entry in sources.values()))
        selected_methods = args.methods or sorted(all_methods)

        for method in selected_methods:
            method_folds = [
                fold for fold in folds
                if fold in sources and method in sources[fold]["methods"]
            ]
            unavailable = sorted(set(folds) - set(method_folds))
            if not method_folds:
                print(f"[SKIP] {model_output_name}, method={method}: no saved images")
                continue
            if unavailable and not args.allow_partial:
                print(
                    f"[SKIP] {model_output_name}, method={method}: "
                    f"missing method data for folds {unavailable}."
                )
                continue
            if unavailable:
                print(
                    f"[WARNING] Partial PDF for {model_output_name}, {method}: "
                    f"missing folds {unavailable}"
                )

            safe_method = re.sub(r"[^A-Za-z0-9_.+-]", "_", str(method))
            first, last = min(method_folds), max(method_folds)
            partial_mark = "partial_" if unavailable else ""
            pdf_path = (
                report_dir
                / f"{split}_results_{partial_mark}{safe_method}_fold{first:02d}-fold{last:02d}.pdf"
            )

            # This temporary tree has the exact category/image-folder layout
            # expected by generate_prediction_report(). It is deleted afterward.
            with tempfile.TemporaryDirectory(
                prefix="_report_stage_", dir=report_dir
            ) as tempdir:
                stage_prediction_root = Path(tempdir) / split
                count = stage_saved_images(
                    fold_sources=sources,
                    included_folds=method_folds,
                    stage_prediction_root=stage_prediction_root,
                )
                print(
                    f"[REPORT] {model_output_name} | {method} | "
                    f"folds={method_folds} | samples={count}"
                )
                generate_prediction_report(
                    prediction_root=stage_prediction_root,
                    output_pdf=pdf_path,
                    categories=categories,
                    rows_per_page=rows_per_page,
                    method=method,
                )
            print(f"[SAVE] {pdf_path}")
            written.append(pdf_path)

    if not written:
        raise RuntimeError(
            "No combined PDF was created. Review the [MISSING]/[SKIP] messages."
        )
    print("\nCombined reports:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
