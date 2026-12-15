from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.iris_segmentation.dataset import (
    IrisSegmentationDataset,
)
from src.iris_segmentation.metrics import (
    calculate_dice,
    calculate_iou,
    calculate_pixel_metrics,
)
from src.iris_segmentation.model import (
    build_model,
)


def get_available_categories(
    root,
    categories,
    split,
    manifest_path=None,
):
    """
    Manifest mode:
        Use categories that exist in the requested
        split of the manifest.

    Folder mode:
        Keep the previous directory-based behavior.
    """

    if manifest_path is not None:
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

        split_categories = set(
            dataframe[
                dataframe[
                    "split"
                ] == split
            ][
                "category"
            ].astype(
                str
            )
        )

        return [
            category
            for category
            in categories
            if category
            in split_categories
        ]

    available = []

    for category in categories:

        image_dir = (
            root
            / category
            / split
            / "images"
        )

        mask_dir = (
            root
            / category
            / split
            / "masks"
        )

        if (
            image_dir.exists()
            and mask_dir.exists()
        ):

            available.append(
                category
            )

        else:

            print(
                f"[WARNING] "
                f"Skipping {category} "
                f"for split={split}: "
                f"directory not found."
            )

    return available


def load_checkpoint_model(
    cfg,
    device,
):
    """
    Load the best checkpoint produced
    by train_from_config().
    """

    model_cfg = cfg[
        "model"
    ]

    output_cfg = cfg[
        "output"
    ]

    checkpoint_path = (
        Path(
            output_cfg[
                "dir"
            ]
        )
        / output_cfg[
            "checkpoint"
        ]
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{checkpoint_path}"
        )

    print(
        f"Loading checkpoint: "
        f"{checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = build_model(
        model_cfg
    ).to(
        device
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    return (
        model,
        checkpoint,
    )


def evaluate_model_from_config(
    cfg,
    split="test",
):
    """
    Evaluate the best checkpoint.

    This function performs:

        model inference
        Dice / IoU
        pixel metrics

    It does NOT save CSV files.
    """

    data_cfg = cfg["data"]

    train_cfg = cfg["training"]

    preprocessing_cfg = cfg.get("preprocessing", {})

    early_fusion_cfg = cfg.get("early_fusion", {})

    # ========================================================
    # Dataset root
    # ========================================================

    root = Path(data_cfg["root"])

    manifest_path = data_cfg.get(
        "manifest",
        None,
    )

    categories = data_cfg.get(
        "categories",
        [
            "Geometry",
            "Tissue",
            "Healthy",
        ],
    )

    available_categories = (
        get_available_categories(
            root=root,
            categories=categories,
            split=split,
            manifest_path=manifest_path,
        )
    )

    if not available_categories:

        raise RuntimeError(
            f"No categories available "
            f"for split='{split}'."
        )

    # ========================================================
    # Dataset
    #
    # augmentation_config=None:
    # evaluation never receives augmentation.
    #
    # preprocessing_config:
    # CLAHE etc. are still applied.
    # ========================================================

    dataset = IrisSegmentationDataset(
        root=root,
        split=split,
        image_size=int(train_cfg["image_size"]),
        categories=available_categories,
        manifest_path=manifest_path,
        augmentation_config=None,
        preprocessing_config=preprocessing_cfg,
        early_fusion_config=early_fusion_cfg,
    )

    if len(dataset) == 0:

        raise RuntimeError(
            f"No images found "
            f"for split='{split}'."
        )

    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

    # ========================================================
    # Device
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: "
        f"{device}"
    )

    # ========================================================
    # Model
    # ========================================================

    model, checkpoint = (
        load_checkpoint_model(
            cfg=cfg,
            device=device,
        )
    )

    threshold = float(
        train_cfg.get(
            "threshold",
            0.5,
        )
    )

    print(
        f"Split: "
        f"{split}"
    )

    print(
        f"Threshold: "
        f"{threshold}"
    )

    # ========================================================
    # Metrics
    # ========================================================

    records = []

    all_dice = []
    all_iou = []

    category_dice = defaultdict(list)
    category_iou = defaultdict(list)
    category_count = defaultdict(int)

    model.eval()

    # ========================================================
    # Evaluation
    # ========================================================

    with torch.no_grad():

        for batch in tqdm(
            loader,
            desc="Evaluating",
        ):

            images = batch["image"].to(device,non_blocking=True,)
            masks = batch["mask"].to(device, non_blocking=True,)

            categories_batch = batch["category"]
            filenames_batch = batch["filename"]

            # =================================================
            # Channels check
            # =================================================

            expected_channels = int(cfg["model"].get("in_channels", 1))
            
            actual_channels = int(images.shape[1])
            
            if actual_channels != expected_channels:
            
                raise RuntimeError(
                    "\n"
                    "Evaluation input channel mismatch.\n"
                    f"Model expects : "
                    f"{expected_channels}\n"
                    f"Dataset gives : "
                    f"{actual_channels}\n"
                    f"Image shape   : "
                    f"{tuple(images.shape)}\n"
                    f"Early fusion : "
                    f"{cfg.get('early_fusion', {})}"
                )

            # =================================================
            # Model
            # =================================================

            logits = model(images)

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities
                >= threshold
            ).float()

            batch_size = images.size(0)

            # =================================================
            # Per image
            # =================================================

            for i in range(
                batch_size
            ):

                prediction = (
                    predictions[
                        i,
                        0,
                    ]
                    .cpu()
                    .numpy()
                    .astype(
                        np.uint8
                    )
                )

                target = (
                    masks[
                        i,
                        0,
                    ]
                    .cpu()
                    .numpy()
                    .astype(
                        np.uint8
                    )
                )

                category = (
                    categories_batch[
                        i
                    ]
                )

                filename = (
                    filenames_batch[
                        i
                    ]
                )

                # =============================================
                # Dice / IoU
                # =============================================

                dice = calculate_dice(
                    prediction,
                    target,
                )

                iou = calculate_iou(
                    prediction,
                    target,
                )

                # =============================================
                # Pixel metrics
                # =============================================

                pixel_metrics = (
                    calculate_pixel_metrics(
                        prediction,
                        target,
                    )
                )

                # =============================================
                # Record
                # =============================================

                record = {
                    "filename":
                        filename,

                    "category":
                        category,

                    "dice":
                        float(
                            dice
                        ),

                    "iou":
                        float(
                            iou
                        ),

                    **pixel_metrics,

                    "predicted_positive_fraction":
                        float(
                            prediction.mean()
                        ),
                }

                records.append(
                    record
                )

                # =============================================
                # Aggregate metrics
                # =============================================

                all_dice.append(
                    dice
                )

                all_iou.append(
                    iou
                )

                category_dice[
                    category
                ].append(
                    dice
                )

                category_iou[
                    category
                ].append(
                    iou
                )

                category_count[
                    category
                ] += 1

    # ========================================================
    # Result
    # ========================================================

    result = {
        "split": split,
        "checkpoint_epoch": checkpoint.get("epoch",None,),
        "dice": float(np.mean(all_dice)),
        "iou": float(np.mean(all_iou)),
        "num_images": len(all_dice),
        "categories": {},
        "records": records,
    }

    # ========================================================
    # Category-wise
    # ========================================================

    for category in categories:

        if (
            category
            not in category_dice
        ):

            result["categories"][category] = {
                "count": 0,
                "dice": None,
                "iou": None,
            }

            continue

        result["categories"][category] = {
            "count": category_count[category],
            "dice": float(np.mean(category_dice[category])),
            "iou": float(np.mean(category_iou[category])),
        }

    return result