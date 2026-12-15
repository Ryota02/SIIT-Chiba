from pathlib import Path

import cv2
import numpy as np


# ============================================================
# Find pupil mask
# ============================================================

def get_pupil_mask_path(
    image_path,
    config,
):
    """
    Example:

    Tissue/images/image001.png

        ->

    Tissue/pupil_masks_ellseg/image001.png
    """

    image_path = Path(
        image_path
    )

    mask_dirname = config.get(
        "mask_dirname",
        "pupil_masks_ellseg",
    )

    if (
        image_path.parent.name
        != "images"
    ):

        raise ValueError(
            "Expected image path under "
            f"'images/' directory, "
            f"but got: {image_path}"
        )

    pupil_mask_dir = (
        image_path
        .parent
        .parent
        / mask_dirname
    )

    pupil_mask_path = (
        pupil_mask_dir
        / f"{image_path.stem}.png"
    )

    return pupil_mask_path


# ============================================================
# Load pupil mask
# ============================================================

def load_pupil_mask(
    image_path,
    image_shape,
    config,
    pupil_mask_path=None,
):
    """
    Load pupil mask.

    Priority:
        1. explicit pupil_mask_path
           from manifest

        2. automatically derived path
           for folder-based datasets
    """

    # ========================================================
    # Manifest mode
    # ========================================================

    if pupil_mask_path is not None:

        pupil_mask_path = Path(
            pupil_mask_path
        )

    # ========================================================
    # Folder mode
    # ========================================================

    else:

        pupil_mask_path = (
            get_pupil_mask_path(
                image_path=
                    image_path,
                config=
                    config,
            )
        )


    strict = bool(
        config.get(
            "strict",
            True,
        )
    )


    # ========================================================
    # Missing
    # ========================================================

    if not pupil_mask_path.exists():

        if strict:

            raise FileNotFoundError(
                "Pupil mask not found: "
                f"{pupil_mask_path}"
            )

        return (
            np.zeros(
                image_shape,
                dtype=np.uint8,
            ),
            pupil_mask_path,
        )


    # ========================================================
    # Read
    # ========================================================

    pupil_mask = cv2.imread(
        str(
            pupil_mask_path
        ),
        cv2.IMREAD_GRAYSCALE,
    )

    if pupil_mask is None:

        raise RuntimeError(
            "Cannot read pupil mask: "
            f"{pupil_mask_path}"
        )


    # ========================================================
    # Resize
    # ========================================================

    if (
        pupil_mask.shape
        != tuple(
            image_shape
        )
    ):

        pupil_mask = cv2.resize(
            pupil_mask,
            (
                image_shape[1],
                image_shape[0],
            ),
            interpolation=
                cv2.INTER_NEAREST,
        )


    pupil_mask = (
        pupil_mask > 0
    ).astype(
        np.uint8
    )


    return (
        pupil_mask,
        pupil_mask_path,
    )


# ============================================================
# Optional dilation
# ============================================================

def dilate_pupil_mask(
    pupil_mask,
    config,
):
    """
    Slightly enlarge the pupil mask.

    dilation_kernel <= 1:
        disabled
    """

    kernel_size = int(
        config.get(
            "dilation_kernel",
            0,
        )
    )

    iterations = int(
        config.get(
            "dilation_iterations",
            1,
        )
    )

    if (
        kernel_size <= 1
        or
        iterations <= 0
    ):

        return (
            pupil_mask.copy()
        )

    if (
        kernel_size % 2
        == 0
    ):

        kernel_size += 1

    kernel = np.ones(
        (
            kernel_size,
            kernel_size,
        ),
        dtype=np.uint8,
    )

    pupil_mask = cv2.dilate(
        pupil_mask,
        kernel,
        iterations=iterations,
    )

    return (
        pupil_mask > 0
    ).astype(
        np.uint8
    )


# ============================================================
# Inpainting
# ============================================================

def inpaint_pupil(
    image,
    pupil_mask,
    config,
):
    """
    Remove pupil from grayscale image
    by image inpainting.

    Important:
    Do NOT fill pupil with zero because
    zero becomes an artificial dark region.
    """

    if image.ndim != 2:

        raise ValueError(
            "Expected grayscale image, "
            f"got shape={image.shape}"
        )

    image = image.astype(
        np.uint8
    )

    pupil_mask = (
        pupil_mask > 0
    ).astype(
        np.uint8
    )

    if (
        pupil_mask.sum()
        == 0
    ):

        return (
            image.copy()
        )

    radius = float(
        config.get(
            "inpaint_radius",
            5.0,
        )
    )

    method_name = str(
        config.get(
            "method",
            "telea",
        )
    ).lower()

    if method_name == "telea":

        method = (
            cv2.INPAINT_TELEA
        )

    elif method_name in {
        "ns",
        "navier_stokes",
    }:

        method = (
            cv2.INPAINT_NS
        )

    else:

        raise ValueError(
            "Unknown pupil inpainting "
            f"method: {method_name}"
        )

    inpaint_mask = (
        pupil_mask
        * 255
    ).astype(
        np.uint8
    )

    output = cv2.inpaint(
        image,
        inpaint_mask,
        radius,
        method,
    )

    return output


# ============================================================
# Main interface
# ============================================================

def remove_pupil_from_image(
    image,
    image_path,
    config=None,
    pupil_mask_path=None,
):
    """
    Remove pupil from image.

    pupil_mask_path:
        explicit path supplied by manifest.

        If None, fallback to the old
        folder-based path inference.
    """

    config = (
        config
        if config is not None
        else {}
    )


    enabled = bool(
        config.get(
            "enabled",
            False,
        )
    )


    if not enabled:

        return (
            image.copy(),
            np.zeros_like(
                image,
                dtype=np.uint8,
            ),
            None,
        )


    # ========================================================
    # Load pupil mask
    # ========================================================

    pupil_mask, resolved_path = (
        load_pupil_mask(
            image_path=
                image_path,

            image_shape=
                image.shape,

            config=
                config,

            pupil_mask_path=
                pupil_mask_path,
        )
    )


    # ========================================================
    # Optional dilation
    # ========================================================

    pupil_mask = (
        dilate_pupil_mask(
            pupil_mask=
                pupil_mask,
            config=
                config,
        )
    )


    # ========================================================
    # Inpainting
    # ========================================================

    processed_image = (
        inpaint_pupil(
            image=image,
            pupil_mask=
                pupil_mask,
            config=
                config,
        )
    )


    return (
        processed_image,
        pupil_mask,
        resolved_path,
    )