import csv
from pathlib import Path

import numpy as np


METRIC_NAMES = [
    "dice",
    "iou",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
    "false_positive_rate",
    "predicted_positive_fraction",
]


def nanmean(
    values,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.size == 0:
        return np.nan

    if np.all(
        np.isnan(values)
    ):
        return np.nan

    return float(
        np.nanmean(
            values
        )
    )


def save_csv(
    records,
    output_path,
):
    """
    Save a list of dictionaries to CSV.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not records:

        print(
            f"[WARNING] "
            f"No records to save: "
            f"{output_path}"
        )

        return

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                records[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            records
        )


def build_summary_records(
    records,
    categories,
):
    """
    Build summary metrics for:

        Overall
        Geometry
        Tissue
        Healthy

    Only categories defined in config
    are included.
    """

    summary_records = []

    groups = [
        (
            "Overall",
            records,
        ),
    ]

    for category in categories:

        category_records = [
            record
            for record in records
            if (
                record[
                    "category"
                ]
                == category
            )
        ]

        groups.append(
            (
                category,
                category_records,
            )
        )

    # ========================================================
    # Calculate summary
    # ========================================================

    for name, group in groups:

        if len(
            group
        ) == 0:
            continue

        summary_record = {
            "category": name,
            "n": len(
                group
            ),
        }

        for metric_name in METRIC_NAMES:

            values = [
                record[
                    metric_name
                ]
                for record in group
            ]

            summary_record[
                metric_name
            ] = nanmean(
                values
            )

        summary_records.append(
            summary_record
        )

    return summary_records


def print_summary(
    summary_records,
):
    """
    Print summary metrics.
    """

    print(
        "\n"
        "============================="
    )

    print(
        "Evaluation results"
    )

    print(
        "============================="
    )

    for record in summary_records:

        print(
            f"\n"
            f"{record['category']} "
            f"(n={record['n']})"
        )

        for metric_name in METRIC_NAMES:

            value = record[
                metric_name
            ]

            print(
                f"  "
                f"{metric_name:<27}: "
                f"{value:.4f}"
            )


def save_evaluation_results(
    result,
    cfg,
):
    """
    Save evaluation results.

    Files:
        per_image_metrics.csv
        summary_metrics.csv
    """

    output_cfg = cfg[
        "output"
    ]

    data_cfg = cfg[
        "data"
    ]

    records = result[
        "records"
    ]

    categories = data_cfg.get(
        "categories",
        [],
    )

    # ========================================================
    # Output directory
    # ========================================================

    output_path = Path(
        output_cfg[
            "dir"
        ]
    )

    evaluation_folder = (
        output_cfg.get(
            "evaluation_dir",
            "evaluation",
        )
    )

    evaluation_dir = (
        output_path
        / evaluation_folder
    )

    evaluation_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Per-image metrics
    # ========================================================

    per_image_csv_path = (
        evaluation_dir
        / "per_image_metrics.csv"
    )

    save_csv(
        records=records,
        output_path=per_image_csv_path,
    )

    # ========================================================
    # Summary metrics
    # ========================================================

    summary_records = (
        build_summary_records(
            records=records,
            categories=categories,
        )
    )

    summary_csv_path = (
        evaluation_dir
        / "summary_metrics.csv"
    )

    save_csv(
        records=summary_records,
        output_path=summary_csv_path,
    )

    # ========================================================
    # Print
    # ========================================================

    print_summary(summary_records)

    # ========================================================
    # Output
    # ========================================================

    print("\nSaved:")
    print(per_image_csv_path)
    print(summary_csv_path)

    return {
        "per_image_csv": per_image_csv_path,
        "summary_csv": summary_csv_path,
        "summary_records": summary_records,
    }