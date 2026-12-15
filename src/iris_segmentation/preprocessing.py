import cv2
import numpy as np

# ============================================================
# Dark-region prior for Early Fusion
# ============================================================

def create_dark_region_prior(
    image,
    config,
):
    """
    Create binary dark-region prior using CLAHE.

    Parameters
    ----------
    image:
        Grayscale uint8 image.
        Shape = [H, W]

    config:
        early_fusion config.

    Returns
    -------
    prior:
        Binary uint8 image.

        dark candidate = 1
        other region   = 0
    """

    if image.ndim != 2:
        raise ValueError(
            f"Expected grayscale image [H, W], "
            f"but got shape={image.shape}"
        )

    if image.dtype != np.uint8:
        image = np.clip(
            image,
            0,
            255,
        ).astype(
            np.uint8
        )

    # ========================================================
    # Config
    # ========================================================

    threshold = int(
        config.get("threshold", 30.6)
    )

    clahe_cfg = config.get("clahe", {})

    clip_limit = float(
        clahe_cfg.get(
            "clip_limit",
            2.0,
        )
    )

    tile_grid_size = (
        clahe_cfg.get(
            "tile_grid_size",
            [8, 8],
        )
    )

    tile_grid_size = (
        int(tile_grid_size[0]),
        int(tile_grid_size[1]),
    )

    # ========================================================
    # CLAHE
    # ========================================================

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )

    clahe_image = clahe.apply(image)

    # ========================================================
    # Dark-region prior
    #
    # CLAHE pixel <= threshold
    #         ↓
    # dark candidate = 1
    #
    # otherwise = 0
    # ========================================================

    prior = (
        clahe_image
        <= threshold
    ).astype(np.uint8)

    return prior

def apply_contrast_enhancement(
    image,
    contrast_config,
):
    if contrast_config is None:
        return image

    if not contrast_config.get(
        "enabled",
        False,
    ):
        return image

    method = (
        contrast_config.get(
            "method",
            "clahe",
        )
        .lower()
    )

    # ========================================================
    # CLAHE
    # ========================================================

    if method == "clahe":
        clip_limit = float(
            contrast_config.get(
                "clip_limit",
                2.0,
            )
        )

        tile_grid_size = (
            contrast_config.get(
                "tile_grid_size",
                [
                    8,
                    8,
                ],
            )
        )

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(
                int(
                    tile_grid_size[0]
                ),
                int(
                    tile_grid_size[1]
                ),
            ),
        )

        image = (
            clahe.apply(
                image.astype(
                    np.uint8
                )
            )
        )

        return image

    # ========================================================
    # Global linear contrast
    # ========================================================

    elif method == "linear":

        alpha = float(
            contrast_config.get(
                "alpha",
                1.5,
            )
        )

        image = cv2.convertScaleAbs(
            image,
            alpha=alpha,
            beta=0,
        )

        return image

    else:

        raise ValueError(
            "Unknown contrast enhancement method: "
            f"{method}"
        )
