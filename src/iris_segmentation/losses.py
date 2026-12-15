import torch
import torch.nn as nn


# ============================================================
# Dice Loss
# ============================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()

        probs = probs.reshape(probs.size(0), -1)
        targets = targets.reshape(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probs.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        return 1.0 - dice.mean()

class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
    ):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

# ============================================================
# Tversky Loss
#
# Tversky Index:
#
#                 TP + smooth
# ------------------------------------------------
# TP + alpha * FP + beta * FN + smooth
#
#
# alpha:
#     penalty for False Positive
#
# beta:
#     penalty for False Negative
# False Negative is penalized more strongly.
# ============================================================

class TverskyLoss(nn.Module):
    def __init__(
        self,
        alpha=0.3,
        beta=0.7,
        smooth=1e-6,
    ):
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(
        self,
        logits,
        targets,
    ):
        # ----------------------------------------------------
        # logits -> probability
        # ----------------------------------------------------

        targets = targets.float()
        probs = torch.sigmoid(logits)

        # ----------------------------------------------------
        # Same calculation style as DiceLoss:
        #
        # Calculate one Tversky score per image.
        # ----------------------------------------------------

        probs = probs.reshape(
            probs.size(0),
            -1,
        )

        targets = targets.reshape(
            targets.size(0),
            -1,
        )

        # ----------------------------------------------------
        # True Positive
        # ----------------------------------------------------

        true_positive = (probs * targets).sum(dim=1)

        # ----------------------------------------------------
        # False Positive
        #
        # prediction = lesion
        # GT         = background
        # ----------------------------------------------------

        false_positive = (probs * (1.0 - targets)).sum(dim=1)

        # ----------------------------------------------------
        # False Negative
        #
        # prediction = background
        # GT         = lesion
        # ----------------------------------------------------

        false_negative = ((1.0 - probs) * targets).sum(dim=1)

        # ----------------------------------------------------
        # Tversky Index
        # ----------------------------------------------------

        tversky = (true_positive + self.smooth) / (
            true_positive
            +
            self.alpha * false_positive
            +
            self.beta * false_negative
            +
            self.smooth
        )

        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        return 1.0 - tversky.mean()


# ============================================================
# BCE + Tversky Loss
#
# Recommended for the current Iris dataset.
#
# BCE:
#     helps suppress false positives,
#     especially for Healthy images.
#
# Tversky:
#     increases the penalty for False Negative,
#     encouraging the model to cover more of the lesion.
# ============================================================

class BCETverskyLoss(nn.Module):
    def __init__(
        self,
        bce_weight=0.5,
        tversky_weight=0.5,
        alpha=0.3,
        beta=0.7,
        smooth=1e-6,
    ):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.tversky = TverskyLoss(
                alpha=alpha,
                beta=beta,
                smooth=smooth,
            )
        self.bce_weight = bce_weight
        self.tversky_weight = tversky_weight

    def forward(
        self,
        logits,
        targets,
    ):
        bce_loss = self.bce(
            logits,
            targets,
        )

        tversky_loss = (
            self.tversky(
                logits,
                targets,
            )
        )

        return self.bce_weight*bce_loss + self.tversky_weight*tversky_loss


# ============================================================
# Loss builder
#
# Allows switching loss from YAML.
# ============================================================

def build_loss(
    loss_cfg,
):

    loss_name = str(
        loss_cfg.get(
            "name",
            "bce_dice",
        )
    ).lower()

    # ========================================================
    # BCE + Dice
    # ========================================================

    if loss_name == "bce_dice":

        return BCEDiceLoss(
            bce_weight=float(loss_cfg.get("bce_weight", 0.5)),
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
        )

    # ========================================================
    # Tversky
    # ========================================================

    if loss_name == "tversky":

        return TverskyLoss(
            alpha=float(loss_cfg.get("alpha", 0.3)),
            beta=float(loss_cfg.get("beta", 0.7)),
            smooth=float(loss_cfg.get("smooth", 1e-6))
        )

    # ========================================================
    # BCE + Tversky
    # ========================================================

    if loss_name == "bce_tversky":

        return BCETverskyLoss(
            bce_weight=float(loss_cfg.get("bce_weight", 0.5)),
            tversky_weight=float(loss_cfg.get("tversky_weight", 0.5)),
            alpha=float(loss_cfg.get("alpha", 0.3)),
            beta=float(loss_cfg.get("beta", 0.7)),
            smooth=float(loss_cfg.get("smooth", 1e-6)),
        )

    raise ValueError(
        f"Unknown loss: "
        f"{loss_name}"
    )