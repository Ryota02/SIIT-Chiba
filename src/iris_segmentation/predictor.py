from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from src.iris_segmentation.inference import (
    load_model,
    predict_image,
)
from src.iris_segmentation.metrics import (
    calculate_dice,
    calculate_iou,
    calculate_pixel_metrics, 
)
from src.iris_segmentation.prediction_io import (
    save_prediction_results,
    save_prediction_metrics,
)
from src.iris_segmentation.visualization import (
    create_probability_heatmap,
    create_segmentation_error_map,
)
from src.iris_segmentation.postprocessing import refine_prediction
from src.iris_segmentation.preprocessing import (
    apply_contrast_enhancement,
    create_dark_region_prior,
)
from src.iris_segmentation.pupil_removal import (
    remove_pupil_from_image,
)



IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}


def process_one_image(
    model,
    cfg,
    image_path,
    gt_path,
    pupil_mask_path,
    output_dir,
    image_size,
    threshold,
    device,
):
    # ========================================================
    # Load image
    # ========================================================

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise RuntimeError(
            f"Cannot read image: "
            f"{image_path}"
        )

    # ========================================================
    # Load GT
    # ========================================================

    gt = cv2.imread(
        str(gt_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if gt is None:
        raise RuntimeError(
            f"Cannot read GT: "
            f"{gt_path}"
        )

    if gt.shape != image.shape:

        print(
            f"[WARNING] "
            f"GT shape differs: "
            f"{image_path.name}"
        )

        gt = cv2.resize(
            gt,
            (
                image.shape[1],
                image.shape[0],
            ),
            interpolation=cv2.INTER_NEAREST,
        )

    gt_binary = (gt > 0).astype(np.uint8)

    # ========================================================
    # Preprocessing
    # ========================================================
    
    preprocessing_cfg = cfg.get(
        "preprocessing",
        {},
    )
    
    contrast_cfg = (
        preprocessing_cfg.get(
            "contrast",
            {},
        )
    )
    
    pupil_removal_cfg = (
        preprocessing_cfg.get(
            "pupil_removal",
            {},
        )
    )
    
    
    # ========================================================
    # Pupil removal
    # ========================================================
    
    pupil_removed_image, pupil_mask, resolved_pupil_mask_path = (
        remove_pupil_from_image(
            image=image,
            image_path=image_path,
    
            pupil_mask_path=
                pupil_mask_path,
    
            config=
                pupil_removal_cfg,
        )
    )
    
    
    # ========================================================
    # Early Fusion
    # ========================================================
    
    early_fusion_cfg = cfg.get(
        "early_fusion",
        {},
    )
    
    early_fusion_enabled = bool(
        early_fusion_cfg.get(
            "enabled",
            False,
        )
    )
    
    prior = None
    
    
    if early_fusion_enabled:
    
        # ----------------------------------------------------
        # Channel 0:
        # pupil-removed grayscale image
        # ----------------------------------------------------
    
        processed_image = (
            pupil_removed_image.copy()
        )
    
        # ----------------------------------------------------
        # Channel 1:
        # pupil-removed dark-region prior
        # ----------------------------------------------------
    
        prior = (
            create_dark_region_prior(
                image=
                    pupil_removed_image,
                config=
                    early_fusion_cfg,
            )
        )
    
    else:
    
        # ----------------------------------------------------
        # Standard 1ch input
        # ----------------------------------------------------
    
        processed_image = (
            apply_contrast_enhancement(
                image=
                    pupil_removed_image,
    
                contrast_config=
                    contrast_cfg,
            )
        )

    # ========================================================
    # Inference
    # ========================================================
    expected_channels = int(
        cfg[
            "model"
        ].get(
            "in_channels",
            1,
        )
    )
    probability, prediction = (
        predict_image(
            model=model,
            image=processed_image,
            image_size=image_size,
            threshold=threshold,
            device=device,
            prior=prior,
            expected_channels=expected_channels,
        )
    )

    suppress_output = bool(
        pupil_removal_cfg.get(
            "suppress_output",
            False,
        )
    )
    
    
    if suppress_output:
    
        mask_for_prediction = (
            pupil_mask
        )
    
        if (
            mask_for_prediction.shape
            != probability.shape
        ):
    
            mask_for_prediction = (
                cv2.resize(
                    mask_for_prediction,
                    (
                        probability.shape[1],
                        probability.shape[0],
                    ),
                    interpolation=
                        cv2.INTER_NEAREST,
                )
            )
    
        probability = (
            probability.copy()
        )
    
        probability[
            mask_for_prediction > 0
        ] = 0.0
    
        prediction = (
            probability
            >= threshold
        ).astype(
            np.uint8
        )
    

    # ============================================================
    # Post-processing
    # ============================================================

    postprocessing_cfg=cfg.get("postprocessing", {})
    refined_results = (
        refine_prediction(
            probability=probability,
            baseline_prediction=prediction,
            image=processed_image,
            config=postprocessing_cfg or {},
        )
    )

    if "baseline" not in refined_results:  
        refined_results["baseline"] = prediction

    # ========================================================
    # Visualization
    # ========================================================

    error_map = (
        create_segmentation_error_map(
            gt=gt_binary,
            prediction=prediction,
        )
    )

    probability_heatmap = (
        create_probability_heatmap(
            probability
        )
    )

    refined_error_maps = {}
    for method_name, method_prediction in refined_results.items():
        if method_name == "baseline": 
            continue
        refined_error_maps[method_name] = (
            create_segmentation_error_map(
                gt=gt_binary,
                prediction=method_prediction,
            )
        )

    # ========================================================
    # Save
    # ========================================================

    save_prediction_results(
        output_dir=output_dir,
        contrast_cfg=contrast_cfg,
        original_image=image,
        gt=gt_binary,
        processed_image=processed_image,
        prediction=prediction,
        error_map=error_map,
        probability_heatmap=probability_heatmap,
        refined_results=refined_results,
        refined_error_maps=refined_error_maps,
    )

    if bool(
        pupil_removal_cfg.get(
            "save_debug",
            True,
        )
    ):
    
        output_dir = Path(
            output_dir
        )
    
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
    
        cv2.imwrite(
            str(
                output_dir
                / "pupil_mask.png"
            ),
            (
                pupil_mask
                * 255
            ).astype(
                np.uint8
            ),
        )
    
        cv2.imwrite(
            str(
                output_dir
                / "pupil_removed.png"
            ),
            pupil_removed_image,
        )

    # ========================================================
    # Metrics
    # ========================================================

    method_metrics = {}
    
    for method_name, method_prediction in refined_results.items():
        method_prediction = (method_prediction > 0).astype(np.uint8)
    
        dice = calculate_dice(method_prediction, gt_binary)
        iou = calculate_iou(method_prediction, gt_binary)
        pixel_metrics = calculate_pixel_metrics(method_prediction, gt_binary)
    
        precision = float(pixel_metrics.get("precision", 0.0))
        recall = float(pixel_metrics.get("recall", 0.0))
    
        if precision + recall > 0:
            f1 = 2.0 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
    
        method_metrics[method_name] = {
            "dice": float(dice),
            "iou": float(iou),
            "precision": precision,
            "recall": recall,
            "f1": float(f1),
            "specificity": float(pixel_metrics.get("specificity", 0.0)),
            "pixel_accuracy": float(pixel_metrics.get("pixel_accuracy", 0.0)),
            "false_positive_rate": float(pixel_metrics.get("false_positive_rate", 0.0)),
            "pred_ratio": float(method_prediction.mean()),
        }

    # ========================================================
    # Return
    # ========================================================

    return {
        "methods": method_metrics,
        "gt_ratio": float(gt_binary.mean()),
        "probability_max": float(probability.max()),
        "probability_mean": float(probability.mean()),
    }


def load_manifest_samples(
    root,
    manifest_path,
    split,
    categories,
):
    """
    Load prediction targets from manifest.

    Supports:
        image_path
        mask_path
        pupil_mask_path
    """

    manifest_path = Path(
        manifest_path
    )

    if not manifest_path.exists():

        raise FileNotFoundError(
            f"Manifest not found: "
            f"{manifest_path}"
        )


    dataframe = pd.read_csv(
        manifest_path,
        dtype={
            "subject_id": str,
        },
    )


    required_columns = {
        "category",
        "image_path",
        "mask_path",
        "split",
    }


    missing_columns = (
        required_columns
        - set(
            dataframe.columns
        )
    )


    if missing_columns:

        raise KeyError(
            f"Missing manifest columns: "
            f"{missing_columns}"
        )


    dataframe = dataframe[
        dataframe[
            "split"
        ] == split
    ]


    dataframe = dataframe[
        dataframe[
            "category"
        ].isin(
            categories
        )
    ]


    samples = {
        category: []
        for category
        in categories
    }


    for _, row in dataframe.iterrows():

        category = str(
            row[
                "category"
            ]
        )


        # ====================================================
        # Image
        # ====================================================

        image_path = Path(
            str(
                row[
                    "image_path"
                ]
            )
        )


        # ====================================================
        # GT
        # ====================================================

        gt_path = Path(
            str(
                row[
                    "mask_path"
                ]
            )
        )


        # ====================================================
        # Pupil mask
        # ====================================================

        pupil_mask_path = None

        if (
            "pupil_mask_path"
            in dataframe.columns
            and
            pd.notna(
                row[
                    "pupil_mask_path"
                ]
            )
        ):

            pupil_mask_path = Path(
                str(
                    row[
                        "pupil_mask_path"
                    ]
                )
            )


        # ====================================================
        # Resolve relative paths
        # ====================================================

        if not image_path.is_absolute():

            image_path = (
                root
                / image_path
            )


        if not gt_path.is_absolute():

            gt_path = (
                root
                / gt_path
            )


        if (
            pupil_mask_path is not None
            and
            not pupil_mask_path.is_absolute()
        ):

            pupil_mask_path = (
                root
                / pupil_mask_path
            )


        # ====================================================
        # Checks
        # ====================================================

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found: "
                f"{image_path}"
            )


        if not gt_path.exists():

            raise FileNotFoundError(
                f"GT not found: "
                f"{gt_path}"
            )


        # ====================================================
        # Append
        # ====================================================

        samples[
            category
        ].append(
            (
                image_path,
                gt_path,
                pupil_mask_path,
            )
        )


    return samples


def load_folder_samples(
    root,
    split,
    categories,
):
    """
    Previous folder-based behavior.
    """

    samples = {
        category: []
        for category
        in categories
    }

    for category in categories:
        image_dir = (
            root
            / category
            / split
            / "images"
        )

        gt_dir = (
            root
            / category
            / split
            / "masks"
        )

        if not image_dir.exists():
            print(
                f"[WARNING] "
                f"Image directory not found: "
                f"{image_dir}"
            )

            continue

        if not gt_dir.exists():

            print(
                f"[WARNING] "
                f"GT directory not found: "
                f"{gt_dir}"
            )

            continue

        image_paths = sorted([
            path
            for path in image_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ])

        for image_path in image_paths:
            gt_path = (
                gt_dir
                / f"{image_path.stem}.png"
            )

            if not gt_path.exists():

                tqdm.write(
                    f"[WARNING] "
                    f"GT not found: "
                    f"{gt_path}"
                )

                continue

            samples[
                category
            ].append(
                (
                    image_path,
                    gt_path,
                    None, 
                )
            )

    return samples


def run_prediction(
    cfg,
    split="test",
):
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    output_cfg = cfg["output"]
    categories = data_cfg.get(
        "categories",
        [
            "Geometry",
            "Tissue",
            "Healthy",
        ],
    )

    # ========================================================
    # Device
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    # ========================================================
    # Model
    # ========================================================

    model = load_model(cfg, device)

    # ========================================================
    # Paths / settings
    # ========================================================

    prepared_root = Path(
        data_cfg["root"]
    )

    manifest_path = data_cfg.get(
        "manifest",
        None,
    )

    # ========================================================
    # Prediction output
    # ========================================================

    output_root = Path(output_cfg["dir"])

    prediction_folder = (
        output_cfg.get(
            "prediction_dir",
            "predictions",
        )
    )

    prediction_root = (
        output_root
        / prediction_folder
        / split
    )

    prediction_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_size = int(
        train_cfg[
            "image_size"
        ]
    )

    threshold = float(
        train_cfg["threshold"]
    )

    print(f"Split: {split}")
    print(f"Threshold: {threshold}")

    # ========================================================
    # Samples
    #
    # Manifest mode:
    #   split is determined by the manifest.
    #
    # Folder mode:
    #   keep the previous directory-based behavior.
    # ========================================================

    if manifest_path is not None:
        print(
            f"Manifest: "
            f"{manifest_path}"
        )

        samples_by_category = (
            load_manifest_samples(
                root=prepared_root,
                manifest_path=manifest_path,
                split=split,
                categories=categories,
            )
        )

    else:
        samples_by_category = (
            load_folder_samples(
                root=prepared_root,
                split=split,
                categories=categories,
            )
        )

    total_images = 0
    metric_records = []

    # ========================================================
    # Categories
    # ========================================================

    for category in categories:
        samples = (
            samples_by_category.get(
                category,
                [],
            )
        )

        print(
            f"\n{category}: "
            f"{len(samples)} images"
        )

        for (
            image_path,
            gt_path,
            pupil_mask_path,
        ) in tqdm(
            samples,
            desc=category,
        ):

            image_output_dir = (
                prediction_root
                / category
                / image_path.stem
            )

            metrics = process_one_image(
                model=model,
                cfg=cfg,
                image_path=image_path,
                gt_path=gt_path,
                pupil_mask_path=
                    pupil_mask_path,
                output_dir=
                    image_output_dir,
                image_size=
                    image_size,
                threshold=
                    threshold,
                device=
                    device,
            )
            total_images += 1

            for method_name, values in metrics["methods"].items():
                metric_records.append({
                    "filename": image_path.name,
                    "category": category,
                    "method": method_name,
                    **values,
                    "gt_ratio": metrics["gt_ratio"],
                    "probability_max": metrics["probability_max"],
                    "probability_mean": metrics["probability_mean"],
                })

            method_metrics = metrics["methods"]

            message = (
                f"{category:<8} | "
                f"{image_path.name}"
            )

            for method_name, values in method_metrics.items():
                message += (
                    f" | {method_name}: "
                    f"Dice={values['dice']:.4f}, "
                    f"IoU={values['iou']:.4f}, "
                    f"Precision={values['precision']:.4f}, "
                    f"Recall={values['recall']:.4f}, "
                    f"F1={values['f1']:.4f}"
                )

            message += (
                f" | GT="
                f"{metrics['gt_ratio']:.4f}"
                f" | Pmax="
                f"{metrics['probability_max']:.4f}"
            )

            tqdm.write(
                message
            )

    # ========================================================
    # Save metrics
    # ========================================================

    save_prediction_metrics(
        records=metric_records,
        output_dir=prediction_root,
    )

    print(
        f"Processed images: "
        f"{total_images}"
    )

    print(
        f"Results saved to:"
        f"\n{prediction_root}"
    )

    print("\n==================================")
    print("Prediction finished")
    print("==================================")

    print(
        f"Processed images: "
        f"{total_images}"
    )

    print(
        f"Results saved to:"
        f"\n{prediction_root}"
    )
    return {
        "records": metric_records,
        "num_images": total_images,
        "prediction_root": str(prediction_root),
    }
