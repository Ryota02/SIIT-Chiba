from pathlib import Path

import cv2
import numpy as np
import torch

from src.iris_segmentation.model import build_model

def load_model(
    cfg,
    device,
):
    model_cfg = cfg["model"]
    output_cfg = cfg["output"]

    checkpoint_path = (
        Path(output_cfg["dir"])
        / output_cfg["checkpoint"]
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
    ).to(device)

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    return model


def predict_image(
    model,
    image,
    image_size,
    threshold,
    device,
    prior=None,
    expected_channels=None,
):
    """
    Predict one grayscale iris image.

    Returns
    -------
    probability : np.ndarray
        Pixel-wise abnormal probability [0, 1].

    prediction : np.ndarray
        Binary segmentation mask {0, 1}.
    """

    original_height, original_width = (
        image.shape
    )
   
    resized = cv2.resize(
        image,
        (
            image_size,
            image_size,
        ),
        interpolation=cv2.INTER_LINEAR,
    )

    # ========================================================
    # Normalize main image
    # ========================================================
    
    resized_image = (
        resized.astype(
            np.float32
        )
        / 255.0
    )

    # ========================================================
    # Early Fusion
    # ========================================================

    if prior is not None:

        # ----------------------------------------------------
        # Resize prior
        #
        # Binary map -> nearest neighbor
        # ----------------------------------------------------

        resized_prior = cv2.resize(
            prior,
            (
                image_size,
                image_size,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        resized_prior = (
            resized_prior > 0
        ).astype(
            np.float32
        )

        # ----------------------------------------------------
        # channel 0 = original grayscale
        # channel 1 = dark-region prior
        #
        # [2, H, W]
        # ----------------------------------------------------

        input_array = np.stack(
            [
                resized_image,
                resized_prior,
            ],
            axis=0,
        )

    else:

        # ----------------------------------------------------
        # Previous 1-channel behavior
        #
        # [1, H, W]
        # ----------------------------------------------------

        input_array = np.expand_dims(
            resized_image,
            axis=0,
        )

    # ========================================================
    # Tensor
    #
    # [C, H, W]
    # ->
    # [1, C, H, W]
    # ========================================================


    tensor = (
        torch.from_numpy(
            input_array
        )
        .unsqueeze(0)
        .to(device)
    )

    # ========================================================
    # Channel validation
    # ========================================================
    if (
        expected_channels is not None
        and tensor.shape[1]
        != expected_channels
    ):

        raise RuntimeError(
            "\n"
            "Inference input channel mismatch.\n"
            f"Model expects : "
            f"{expected_channels}\n"
            f"Input gives   : "
            f"{tensor.shape[1]}\n"
            f"Tensor shape  : "
            f"{tuple(tensor.shape)}\n"
            f"Prior exists  : "
            f"{prior is not None}"
        )

    # ========================================================
    # Inference
    # ========================================================

    with torch.no_grad():
        logits = model(tensor)
        probability = torch.sigmoid(logits)

    probability = probability[0, 0].cpu().numpy()

    # ========================================================
    # Restore original size
    # ========================================================

    probability = cv2.resize(
        probability,
        (
            original_width,
            original_height,
        ),
        interpolation=cv2.INTER_LINEAR,
    )
    
    # ========================================================
    # Segmentation threshold
    # ========================================================

    prediction = (
        probability
        >= threshold
    ).astype(
        np.uint8
    )

    return (
        probability,
        prediction,
    )