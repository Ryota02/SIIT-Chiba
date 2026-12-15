import argparse
import copy
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.iris_segmentation.config import load_config
from src.iris_segmentation.experiment_runner import run_all_models


METRICS = [
    "dice",
    "iou",
    "precision",
    "recall",
]


def get_fold(path):
    match = re.search(r"fold_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Invalid fold filename: {path.name}")
    return int(match.group(1))


def get_test_subject(manifest):
    df = pd.read_csv(manifest, dtype={"subject_id": str})
    subjects = df.loc[df["split"] == "test", "subject_id"].unique()
    if len(subjects) != 1:
        raise RuntimeError(f"{manifest.name}: test must contain one patient.")
    return subjects[0]

def summarize_prediction(
    prediction,
    ddof=1,
):
    if (
        not prediction
        or not prediction.get("records")
    ):
        return []

    df = pd.DataFrame(
        prediction["records"]
    )

    required_columns = {
        "method",
        *METRICS,
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Missing columns in prediction records: "
            f"{sorted(missing_columns)}\n"
            f"Available columns: {list(df.columns)}"
        )

    results = []

    for method, group in df.groupby(
        "method",
        sort=False,
    ):
        row = {
            "method": method,
            "num_images": len(group),
        }

        for metric in METRICS:

            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            ).dropna()

            if values.empty:
                row[f"{metric}_mean"] = np.nan
                row[f"{metric}_std"] = np.nan
                continue

            row[f"{metric}_mean"] = float(
                values.mean()
            )

            if len(values) > ddof:
                row[f"{metric}_std"] = float(
                    values.std(
                        ddof=ddof
                    )
                )
            else:
                row[f"{metric}_std"] = np.nan

        results.append(
            row
        )

    return results


def format_mean_std(
    mean,
    std,
):
    if pd.isna(mean):
        return ""

    if pd.isna(std):
        return f"{mean:.4f}"

    return (
        f"{mean:.4f} ± "
        f"{std:.4f}"
    )


def save_results(
    records,
    output_dir,
    ddof=1,
):
    if not records:
        print(
            "[INFO] No K-fold records to summarize."
        )
        return pd.DataFrame()

    df = pd.DataFrame(
        records
    )

    required_columns = {
        "model",
        "method",
        "fold",
    }

    for metric in METRICS:
        required_columns.add(
            f"{metric}_mean"
        )
        required_columns.add(
            f"{metric}_std"
        )

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Missing columns in K-fold records: "
            f"{sorted(missing_columns)}\n"
            f"Available columns: "
            f"{list(df.columns)}"
        )

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Sort
    # ========================================================

    df = (
        df
        .sort_values(
            [
                "model",
                "method",
                "fold",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ========================================================
    # Fold-level mean ± std strings
    # ========================================================

    for metric in METRICS:

        df[
            f"{metric}_mean_std"
        ] = df.apply(
            lambda row:
                format_mean_std(
                    row[
                        f"{metric}_mean"
                    ],
                    row[
                        f"{metric}_std"
                    ],
                ),
            axis=1,
        )

    # ========================================================
    # Save fold-level results
    # ========================================================

    fold_output_path = (
        output_dir
        / "kfold_fold_results.csv"
    )

    df.to_csv(
        fold_output_path,
        index=False,
    )

    # ========================================================
    # Across-fold summary
    #
    # 各foldの metric_mean を1データとして
    # K-fold全体の mean / std を計算
    # ========================================================

    summary_rows = []

    for (
        model,
        method,
    ), group in df.groupby(
        [
            "model",
            "method",
        ],
        sort=False,
    ):

        row = {
            "model": model,
            "method": method,
            "n_folds": int(
                group["fold"].nunique()
            ),
        }

        for metric in METRICS:

            values = pd.to_numeric(
                group[
                    f"{metric}_mean"
                ],
                errors="coerce",
            ).dropna()

            if values.empty:

                mean_value = np.nan
                std_value = np.nan

            else:

                mean_value = float(
                    values.mean()
                )

                if len(values) > ddof:
                    std_value = float(
                        values.std(
                            ddof=ddof
                        )
                    )
                else:
                    std_value = np.nan

            row[
                f"{metric}_mean"
            ] = mean_value

            row[
                f"{metric}_std"
            ] = std_value

            row[
                f"{metric}_mean_std"
            ] = format_mean_std(
                mean_value,
                std_value,
            )

        summary_rows.append(
            row
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary = (
        summary
        .sort_values(
            [
                "method",
                "model",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ========================================================
    # Save overall K-fold summary
    # ========================================================

    summary_output_path = (
        output_dir
        / "kfold_summary.csv"
    )

    summary.to_csv(
        summary_output_path,
        index=False,
    )

    print(
        f"[SAVE] {fold_output_path}"
    )

    print(
        f"[SAVE] {summary_output_path}"
    )

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    kfold_cfg = base_cfg["kfold"]

    manifests_dir = Path(kfold_cfg["manifests_dir"])
    manifests = sorted(manifests_dir.glob(kfold_cfg.get("pattern", "fold_*.csv")), key=get_fold)

    if not manifests:
        raise RuntimeError(f"No fold manifests found: {manifests_dir}")

    output_dir = Path(kfold_cfg.get("summary_dir", "outputs/kfold_summary"))
    ddof = int(kfold_cfg.get("std_ddof", 1))
    records = []

    for manifest in manifests:
        fold = get_fold(manifest)
        test_subject = get_test_subject(manifest)

        print(f"\n{'=' * 60}")
        print(f"FOLD {fold:02d} | TEST PATIENT: {test_subject}")
        print(f"{'=' * 60}")

        cfg = copy.deepcopy(base_cfg)
        cfg["data"]["manifest"] = str(manifest)
        cfg["data"]["fold"] = fold

        results = run_all_models(cfg)
        
        for result in results:
            model_name = result.get("model")
        
            if model_name is None:
                raise RuntimeError(
                    f"'model' is missing from run_all_models() result: {result.keys()}"
                )
        
            prediction_results = summarize_prediction(
                prediction=result.get("prediction"), 
                ddof=ddof,
            )
        
            if not prediction_results:
                print(
                    "[WARNING] "
                    f"No prediction metrics: "
                    f"fold={fold:02d}, "
                    f"model={model_name}"
                )
            
                continue
            for values in prediction_results:
                records.append({
                    "fold": fold,
                    "test_subject": test_subject,
                    "model": model_name,
                    **values,
                })

        save_results(records, output_dir, ddof)

    summary = save_results(records, output_dir, ddof)

    print(f"\n{'=' * 60}")
    print("K-FOLD FINAL RESULT")
    print(f"{'=' * 60}")

    for _, row in summary.iterrows():
        print(
            f"{row['model']} | {row['method']} | "
            f"Dice={row['dice_mean_std']} | IoU={row['iou_mean_std']}"
        )


if __name__ == "__main__":
    main()