import csv
from pathlib import Path

import cv2
import numpy as np


METHOD_ORDER = [
    "baseline",
    "region_growing",
    "gvf",
    "region_growing_gvf",
]


METHOD_LABELS = {
    "baseline": "Baseline",
    "region_growing": "Region Growing",
    "gvf": "GVF",
    "region_growing_gvf": "Region Growing + GVF",
}


def save_binary_image(
    path,
    mask,
):
    mask = (mask > 0).astype(np.uint8) * 255
    cv2.imwrite(str(path), mask)


def save_prediction_results(
    output_dir,
    contrast_cfg,
    original_image,
    gt,
    processed_image,
    prediction,
    error_map,
    probability_heatmap,
    refined_results,
    refined_error_maps,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(output_dir / "original.png"),
        original_image,
    )

    cv2.imwrite(
        str(output_dir / "processed.png"),
        processed_image,
    )

    save_binary_image(
        output_dir / "ground_truth.png",
        gt,
    )

    cv2.imwrite(
        str(output_dir / "probability_heatmap.png"),
        probability_heatmap,
    )

    for method_name, method_prediction in refined_results.items():
        segmentation_path = (
            output_dir
            / f"segmentation_{method_name}.png"
        )

        save_binary_image(
            segmentation_path,
            method_prediction,
        )

        if method_name == "baseline":
            save_binary_image(
                output_dir / "segmentation.png",
                method_prediction,
            )

            method_error_map = error_map

        else:
            method_error_map = refined_error_maps.get(
                method_name,
                None,
            )

        if method_error_map is not None:
            cv2.imwrite(
                str(
                    output_dir
                    / f"error_map_{method_name}.png"
                ),
                method_error_map,
            )

            cv2.imwrite(
                str(
                    output_dir
                    / f"color_map_{method_name}.png"
                ),
                method_error_map,
            )

            if method_name == "baseline":
                cv2.imwrite(
                    str(output_dir / "error_map.png"),
                    method_error_map,
                )

                cv2.imwrite(
                    str(output_dir / "color_map.png"),
                    method_error_map,
                )


def save_prediction_metrics(records, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not records:
        print("[WARNING] No prediction metrics to save.")
        return None

    output_path = output_dir / "prediction_metrics.csv"

    preferred_order = [
        "filename",
        "category",
        "method",
        "dice",
        "iou",
        "precision",
        "recall",
        "f1",
        "specificity",
        "pixel_accuracy",
        "false_positive_rate",
        "gt_ratio",
        "pred_ratio",
        "probability_max",
        "probability_mean",
    ]

    all_keys = set()
    for record in records:
        all_keys.update(record.keys())

    fieldnames = [
        key for key in preferred_order
        if key in all_keys
    ]

    fieldnames += sorted(
        key for key in all_keys
        if key not in fieldnames
    )

    numeric_keys = {
        "dice",
        "iou",
        "precision",
        "recall",
        "f1",
        "specificity",
        "pixel_accuracy",
        "false_positive_rate",
        "gt_ratio",
        "pred_ratio",
        "probability_max",
        "probability_mean",
    }

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for record in records:
            row = dict(record)

            for key in numeric_keys:
                if key in row and row[key] is not None:
                    row[key] = f"{float(row[key]):.4f}"

            writer.writerow(row)

    print(f"[SAVE] {output_path}")

    return output_path