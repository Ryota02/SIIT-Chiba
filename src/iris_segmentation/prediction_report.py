import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.backends.backend_pdf import PdfPages


METHOD_LABELS = {
    "baseline": "Baseline",
    "region_growing_from_probability": "Region Growing from Probability",
    "region_growing_from_intensity": "Region Growing from Intensity",
    "gvf": "GVF",
    "region_probability_gvf": "Region Growing from Probability + GVF",
    "region_intensity_gvf": "Region Growing from Intensity + GVF",
}


def load_metrics(
    prediction_root,
):
    csv_path = (
        Path(prediction_root)
        / "per_image_metrics.csv"
    )

    metrics = {}

    if not csv_path.exists():
        return metrics

    with csv_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            key = (
                row["category"],
                Path(row["filename"]).stem,
                row["method"],
            )

            metrics[key] = {
                "dice": float(row["dice"]),
                "iou": float(row["iou"]),
            }

    return metrics


def load_method_summary(
    prediction_root,
    method,
    category="Tissue",
):
    csv_path = (
        Path(prediction_root)
        / "summary_metrics.csv"
    )

    if not csv_path.exists():
        return None

    with csv_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            if (
                row["category"] == category
                and row["method"] == method
            ):
                return {
                    "dice_mean_std": row[
                        "dice_mean_std"
                    ],
                    "iou_mean_std": row[
                        "iou_mean_std"
                    ],
                }

    return None


def read_image(
    path,
):
    path = Path(path)

    if not path.exists():
        return None

    return plt.imread(path)


def show_image(
    axis,
    image,
    title,
):
    axis.axis("off")
    axis.set_title(
        title,
        fontsize=8,
    )

    if image is None:
        axis.text(
            0.5,
            0.5,
            "Not found",
            ha="center",
            va="center",
        )

        return

    if image.ndim == 2:
        axis.imshow(
            image,
            cmap="gray",
        )

    else:
        axis.imshow(
            image
        )


def collect_samples(
    prediction_root,
    categories,
):
    prediction_root = Path(
        prediction_root
    )

    samples = []

    for category in categories:
        category_dir = (
            prediction_root
            / category
        )

        if not category_dir.exists():
            continue

        image_dirs = sorted(
            [
                path
                for path in category_dir.iterdir()
                if path.is_dir()
            ]
        )

        for image_dir in image_dirs:
            samples.append(
                (
                    category,
                    image_dir.name,
                    image_dir,
                )
            )

    return samples


def generate_prediction_report(
    prediction_root,
    output_pdf,
    categories,
    rows_per_page=4,
    method="baseline",
):
    prediction_root = Path(prediction_root)

    output_pdf = Path(output_pdf)

    output_pdf.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    method_label = METHOD_LABELS.get(
        method,
        method,
    )

    metrics = load_metrics(prediction_root)

    summary = load_method_summary(
        prediction_root=prediction_root,
        method=method,
        category="Tissue",
    )

    samples = collect_samples(
        prediction_root=prediction_root,
        categories=categories,
    )

    if len(samples) == 0:
        raise RuntimeError(
            f"No prediction images found: "
            f"{prediction_root}"
        )

    columns = [
        "Original",
        "Ground Truth",
        method_label,
        "Error Map",
        "Probability",
    ]

    with PdfPages(output_pdf) as pdf:
        for start in range(
            0,
            len(samples),
            rows_per_page,
        ):
            page_samples = samples[
                start:start + rows_per_page
            ]

            fig, axes = plt.subplots(
                nrows=len(page_samples),
                ncols=len(columns),
                figsize=(
                    15,
                    3.2 * len(page_samples),
                ),
            )

            axes = np.asarray(
                axes,
                dtype=object,
            )

            if len(page_samples) == 1:
                axes = axes.reshape(
                    1,
                    -1,
                )

            for row_index, (
                category,
                image_name,
                image_dir,
            ) in enumerate(page_samples):

                metric = metrics.get(
                    (
                        category,
                        image_name,
                        method,
                    ),
                    None,
                )

                original = read_image(
                    image_dir
                    / "original.png"
                )

                gt = read_image(
                    image_dir
                    / "ground_truth.png"
                )

                prediction = read_image(
                    image_dir
                    / f"segmentation_{method}.png"
                )

                error_map = read_image(
                    image_dir
                    / f"error_map_{method}.png"
                )

                probability = read_image(
                    image_dir
                    / "probability_heatmap.png"
                )

                images = [
                    original,
                    gt,
                    prediction,
                    error_map,
                    probability,
                ]

                for col_index, (
                    image,
                    title,
                ) in enumerate(
                    zip(
                        images,
                        columns,
                    )
                ):
                    show_image(
                        axis=axes[
                            row_index,
                            col_index,
                        ],
                        image=image,
                        title=title,
                    )

                if metric is None:
                    metric_text = (
                        f"{category} | "
                        f"{image_name}"
                    )

                else:
                    metric_text = (
                        f"{category} | "
                        f"{image_name}\n"
                        f"Dice="
                        f"{metric['dice']:.4f} | "
                        f"IoU="
                        f"{metric['iou']:.4f}"
                    )

                axes[
                    row_index,
                    0
                ].set_ylabel(
                    metric_text,
                    fontsize=8,
                )

            if summary is None:
                title = (
                    f"{method_label}"
                )

            else:
                title = (
                    f"{method_label} | "
                    f"Tissue Dice="
                    f"{summary['dice_mean_std']} | "
                    f"IoU="
                    f"{summary['iou_mean_std']}"
                )

            fig.suptitle(
                title,
                fontsize=12,
            )

            plt.tight_layout(
                rect=[
                    0,
                    0,
                    1,
                    0.96,
                ]
            )

            pdf.savefig(
                fig,
                bbox_inches="tight",
            )

            plt.close(fig)

    print(
        f"[INFO] PDF saved: "
        f"{output_pdf}"
    )