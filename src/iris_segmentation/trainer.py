import csv
import random
from pathlib import Path

import numpy as np
import torch

from tqdm import tqdm

from src.iris_segmentation.data import build_dataloaders
from src.iris_segmentation.losses import build_loss
from src.iris_segmentation.metrics import (
    calculate_dice,
    calculate_iou,
)
from src.iris_segmentation.model import build_model
from src.iris_segmentation.plots import (
    plot_training_history,
)
from src.iris_segmentation.utils import set_seed

def print_training_config(cfg, device):
    """Print important experiment settings before training."""

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    output_cfg = cfg.get("output", {})
    preprocessing_cfg = cfg.get("preprocessing", {})
    augmentation_cfg = cfg.get("augmentation", {})

    # CLAHE
    clahe_cfg = preprocessing_cfg.get("clahe")

    if clahe_cfg is None:
        contrast_cfg = preprocessing_cfg.get("contrast", {})
        if contrast_cfg.get("method", "").lower() == "clahe":
            clahe_cfg = contrast_cfg

    clahe_cfg = clahe_cfg or {}
    clahe_enabled = bool(clahe_cfg.get("enabled", False))

    # Scheduler / Loss
    scheduler_cfg = train_cfg.get("scheduler", {})
    scheduler_enabled = bool(scheduler_cfg.get("enabled", False))
    loss_cfg = train_cfg.get("loss", {})

    print("\n============================================================")
    print("TRAINING CONFIGURATION")
    print("============================================================")

    # General
    print(f"Device                  : {device}")
    print(f"Seed                    : {cfg.get('seed', 42)}")
    
    # Preprocessing
    print("\n[Preprocessing]")
    print(f"CLAHE enabled           : {clahe_enabled}")

    if clahe_enabled:
        print(f"CLAHE clip limit        : {clahe_cfg.get('clip_limit', 2.0)}")
        print(f"CLAHE tile grid size    : {clahe_cfg.get('tile_grid_size', 8)}")

    print("============================================================\n")

def validate(
    model,
    loader,
    criterion,
    device,
    threshold,
):

    model.eval()

    losses = []
    dices = []
    ious = []

    with torch.no_grad():

        for batch in loader:

            images = (
                batch["image"]
                .to(device)
            )

            masks = (
                batch["mask"]
                .to(device)
            )

            logits = model(
                images
            )

            loss = criterion(
                logits,
                masks,
            )

            probs = torch.sigmoid(
                logits
            )

            preds = (
                probs
                >= threshold
            ).float()

            losses.append(
                loss.item()
            )

            for i in range(
                images.size(0)
            ):

                pred = (
                    preds[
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

                dices.append(
                    calculate_dice(
                        pred,
                        target,
                    )
                )

                ious.append(
                    calculate_iou(
                        pred,
                        target,
                    )
                )

    return {
        "loss": float(np.mean(losses)),
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
    }


def save_history(
    history,
    path,
):

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    keys = list(
        history.keys()
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow(
            ["epoch"]
            + keys
        )

        for epoch in range(len(history[keys[0]])):

            writer.writerow(
                [epoch + 1]
                + [
                    history[key][epoch]
                    for key
                    in keys
                ]
            )


def train_from_config(cfg):

    seed = int(cfg.get("seed",42))

    set_seed(seed)

    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    output_cfg = cfg["output"]

    # ========================================================
    # Device
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print_training_config(
        cfg=cfg, 
        device=device,
    )

    # ========================================================
    # Data
    # ========================================================

    train_loader, val_loader = build_dataloaders(cfg)

    # ========================================================
    # Model
    # ========================================================

    model = build_model(model_cfg).to(device)

    # ========================================================
    # Loss
    # ========================================================
    
    loss_cfg = train_cfg["loss"] 
    criterion = build_loss(loss_cfg)
    loss_name = loss_cfg["name"]
    print("\n============================================================")  
    print(f"Loss: {loss_name}")
    
    if (loss_name.lower() in {
            "tversky",
            "bce_tversky",
        }
    ):
        print(f"Tversky alpha: {loss_cfg.get('alpha', 0.3)}")
        print(f"Tversky beta : {loss_cfg.get('beta', 0.7)}")
    
    print("============================================================")

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )
    )

    # ========================================================
    # Scheduler
    # ========================================================

    scheduler_cfg = (
        train_cfg.get(
            "scheduler",
            {},
        )
    )

    scheduler = None

    if scheduler_cfg.get(
        "enabled",
        False,
    ):

        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=float(scheduler_cfg["factor"]),
                patience=int(scheduler_cfg["patience"]),
            )
        )

    # ========================================================
    # Output
    # ========================================================

    output_dir = Path(output_cfg["dir"])

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        output_dir
        / output_cfg[
            "checkpoint"
        ]
    )

    history_path = (
        output_dir
        / output_cfg[
            "history_csv"
        ]
    )

    loss_curve_path = (
        output_dir
        / output_cfg[
            "loss_curve"
        ]
    )

    metric_curve_path = (
        output_dir
        / output_cfg[
            "metric_curve"
        ]
    )

    # ========================================================
    # History
    # ========================================================

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
        "lr": [],
    }

    best_dice = -1.0
    best_iou = -1.0
    best_epoch = -1

    epochs = int(train_cfg["epochs"])

    threshold = float(train_cfg["threshold"])

    # ========================================================
    # Early stopping
    # ========================================================
    
    early_stopping_cfg = train_cfg.get("early_stopping", {})   
    early_stopping_enabled = bool(early_stopping_cfg.get("enabled", False))
    early_stopping_patience = int(early_stopping_cfg.get("patience", 15))  
    early_stopping_min_delta = float(early_stopping_cfg.get("min_delta", 0.001)) 
    early_stopping_min_epochs = int(early_stopping_cfg.get("min_epochs", 0))
    
    early_stopping_best_dice = -1.0
    early_stopping_counter = 0

    # ========================================================
    # Epoch
    # ========================================================

    for epoch in range(1, epochs + 1):

        model.train()

        train_losses = []

        progress = tqdm(train_loader, desc=(f"Epoch {epoch}/{epochs}"))

        for batch in progress:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            
            logits = model(images)
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

            progress.set_postfix(loss=(f"{loss.item():.4f}"))

        train_loss = float(
            np.mean(
                train_losses
            )
        )

        # ====================================================
        # Validation
        # ====================================================

        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
        )

        # ====================================================
        # Scheduler
        # ====================================================

        if scheduler is not None:

            scheduler.step(
                val_metrics[
                    "dice"
                ]
            )

        current_lr = float(
            optimizer.param_groups[
                0
            ]["lr"]
        )

        # ====================================================
        # History
        # ====================================================

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_iou"].append(val_metrics["iou"])
        history["lr"].append(current_lr)

        print(
            f"Train Loss: "
            f"{train_loss:.4f} | "
            f"Val Loss: "
            f"{val_metrics['loss']:.4f} | "
            f"Val Dice: "
            f"{val_metrics['dice']:.4f} | "
            f"Val IoU: "
            f"{val_metrics['iou']:.4f} | "
            f"LR: "
            f"{current_lr:.6g}\n"
        )

        # ====================================================
        # Best model
        # ====================================================

        if (val_metrics["dice"] > best_dice):
            best_dice = (val_metrics["dice"])
            best_iou = val_metrics["iou"]
            best_epoch = epoch

            torch.save(
                {
                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "val_dice":
                        best_dice,

                    "val_iou": 
                        best_iou,

                    "config":
                        cfg,
                },

                checkpoint_path,
            )

            print(
                f"Saved best model: "
                f"{checkpoint_path}"
            )

        save_history(
            history,
            history_path,
        )

        plot_training_history(
            history,
            loss_curve_path,
            metric_curve_path,
        )

        # ========================================================
        # Early stopping
        # ========================================================
        
        if early_stopping_enabled:
            current_val_dice = float(val_metrics["dice"])    
            if (current_val_dice > early_stopping_best_dice + early_stopping_min_delta):
                early_stopping_best_dice = (current_val_dice)
                early_stopping_counter = 0
        
                print(f"[EarlyStopping] Improved Val Dice: {early_stopping_best_dice:.4f}")
                
            elif epoch <= early_stopping_min_epochs:
                early_stopping_counter = 0
        
            else:
                early_stopping_counter += 1
        
                print(
                    "[EarlyStopping] "
                    f"No improvement: "
                    f"{early_stopping_counter}/"
                    f"{early_stopping_patience}"
                )
        
            if (
                epoch >= early_stopping_min_epochs
                and early_stopping_counter
                >= early_stopping_patience
            ):
                print("\n========================================")  
                print(
                    "[EarlyStopping] "
                    f"Stopped at epoch {epoch}"
                )
        
                print(
                    f"[EarlyStopping] "
                    f"Best epoch: {best_epoch}"
                )
        
                print(
                    f"[EarlyStopping] "
                    f"Best Val Dice: {best_dice:.4f}"
                )
        
                print("========================================\n")
        
                break

    print("\nTraining completed.")

    print(
        f"Best Val Dice: "
        f"{best_dice:.4f}"
    )
    print(f"Save checkpoint: {checkpoint_path}")
    return {
        "best_epoch":
            best_epoch,
    
        "best_val_dice":
            best_dice,
    
        "best_val_iou":
            best_iou,
    }