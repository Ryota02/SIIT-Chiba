import random

import cv2
import numpy as np
import torch



from src.iris_segmentation.preprocessing import create_dark_region_prior


class SegmentationAugmentation:
    def __init__(
        self,
        image_size,
        augmentation_config=None,
        early_fusion_config=None,
        train=False,
    ):
        self.image_size = int(
            image_size
        )

        self.augmentation_config = (
            augmentation_config or {}
        )

        self.early_fusion_config = (
            early_fusion_config
            if early_fusion_config is not None
            else {}
        )
        
        self.early_fusion_enabled = bool(
            self.early_fusion_config.get(
                "enabled",
                False,
            )
        )

        self.train = train

        self.enabled = (
            self.augmentation_config.get(
                "enabled",
                False,
            )
        )

    # ========================================================
    # Probability
    # ========================================================

    @staticmethod
    def _apply(probability):

        return (
            random.random()
            < float(probability)
        )

    # ========================================================
    # Horizontal flip
    # ========================================================

    def _horizontal_flip(
        self,
        image,
        mask,
        prior=None,
    ):

        image = np.fliplr(
            image
        ).copy()

        mask = np.fliplr(
            mask
        ).copy()

        if prior is not None:
            prior = np.fliplr(
                prior
            ).copy()

        return image, mask, prior

    # ========================================================
    # Rotation
    # ========================================================

    def _rotation(
        self,
        image,
        mask,
        limit,
        prior, 
    ):

        angle = random.uniform(
            -float(limit),
            float(limit),
        )

        height, width = (
            image.shape
        )

        center = (
            width / 2.0,
            height / 2.0,
        )

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0,
        )

        image = cv2.warpAffine(
            image,
            matrix,
            (
                width,
                height,
            ),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        mask = cv2.warpAffine(
            mask,
            matrix,
            (
                width,
                height,
            ),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if prior is not None:
    
            prior = cv2.warpAffine(
                prior,
                matrix,
                (
                    width,
                    height,
                ),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
    
        return (
            image,
            mask,
            prior,
        )

    # ========================================================
    # Brightness
    # ========================================================

    def _brightness(
        self,
        image,
        limit,
    ):

        factor = random.uniform(
            -float(limit),
            float(limit),
        )

        image = image.astype(
            np.float32
        )

        image = (
            image
            + factor * 255.0
        )

        image = np.clip(
            image,
            0,
            255,
        )

        return image.astype(
            np.uint8
        )

    # ========================================================
    # Contrast
    # ========================================================

    def _contrast(
        self,
        image,
        limit,
    ):

        factor = random.uniform(
            1.0 - float(limit),
            1.0 + float(limit),
        )

        image = image.astype(
            np.float32
        )

        mean = image.mean()

        image = (
            (image - mean)
            * factor
            + mean
        )

        image = np.clip(
            image,
            0,
            255,
        )

        return image.astype(
            np.uint8
        )

    # ========================================================
    # Gamma
    # ========================================================

    def _gamma(
        self,
        image,
        limit,
    ):

        gamma = random.uniform(
            1.0 - float(limit),
            1.0 + float(limit),
        )

        image_float = (
            image.astype(
                np.float32
            )
            / 255.0
        )

        image_float = np.power(
            image_float,
            gamma,
        )

        image = np.clip(
            image_float * 255.0,
            0,
            255,
        )

        return image.astype(
            np.uint8
        )

    # ========================================================
    # Gaussian noise
    # ========================================================

    def _gaussian_noise(
        self,
        image,
        sigma,
    ):

        image_float = (
            image.astype(
                np.float32
            )
            / 255.0
        )

        noise = np.random.normal(
            loc=0.0,
            scale=float(sigma),
            size=image.shape,
        ).astype(
            np.float32
        )

        image_float = (
            image_float
            + noise
        )

        image_float = np.clip(
            image_float,
            0.0,
            1.0,
        )

        return (
            image_float
            * 255.0
        ).astype(
            np.uint8
        )

    # ========================================================
    # Gaussian blur
    # ========================================================

    @staticmethod
    def _gaussian_blur(
        image,
    ):

        return cv2.GaussianBlur(
            image,
            (3, 3),
            0,
        )

    # ========================================================
    # Category-specific augmentation
    # ========================================================

    def _augment(
        self,
        image,
        mask,
        category,
        prior,
    ):

        if (
            not self.train
            or not self.enabled
        ):
            return image, mask, prior

        category_cfg = (
            self.augmentation_config.get(
                category,
                {},
            )
        )

        # ----------------------------------------------------
        # Horizontal flip
        # image + mask
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "horizontal_flip",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.5,
                )
            )
        ):

            image, mask, prior = (
                self._horizontal_flip(
                    image,
                    mask,
                    prior=prior,
                )
            )

        # ----------------------------------------------------
        # Rotation
        # image + mask
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "rotation",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.5,
                )
            )
        ):

            image, mask, prior = (
                self._rotation(
                    image,
                    mask,
                    cfg.get(
                        "limit",
                        10,
                    ),
                    prior=prior,
                )
            )

        # ----------------------------------------------------
        # Brightness
        # image only
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "brightness",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.3,
                )
            )
        ):

            image = self._brightness(
                image,
                cfg.get(
                    "limit",
                    0.1,
                ),
            )

        # ----------------------------------------------------
        # Contrast
        # image only
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "contrast",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.3,
                )
            )
        ):

            image = self._contrast(
                image,
                cfg.get(
                    "limit",
                    0.1,
                ),
            )

        # ----------------------------------------------------
        # Gamma
        # image only
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "gamma",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.2,
                )
            )
        ):

            image = self._gamma(
                image,
                cfg.get(
                    "limit",
                    0.1,
                ),
            )

        # ----------------------------------------------------
        # Gaussian noise
        # image only
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "gaussian_noise",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.2,
                )
            )
        ):

            image = (
                self._gaussian_noise(
                    image,
                    cfg.get(
                        "sigma",
                        0.01,
                    ),
                )
            )

        # ----------------------------------------------------
        # Gaussian blur
        # image only
        # ----------------------------------------------------

        cfg = category_cfg.get(
            "gaussian_blur",
            {},
        )

        if (
            cfg.get(
                "enabled",
                False,
            )
            and self._apply(
                cfg.get(
                    "probability",
                    0.1,
                )
            )
        ):

            image = (
                self._gaussian_blur(
                    image
                )
            )

        return image, mask, prior

    # ========================================================
    # Main
    # ========================================================

    def __call__(
        self,
        image,
        mask,
        category,
        prior=None,
    ):

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            (
                self.image_size,
                self.image_size,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        mask = cv2.resize(
            mask,
            (
                self.image_size,
                self.image_size,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        if prior is not None: 
            prior = cv2.resize(
                prior,
                (
                    self.image_size,
                    self.image_size,
                ),
                interpolation=cv2.INTER_NEAREST,
            )

        # ----------------------------------------------------
        # Augmentation
        # ----------------------------------------------------

        image, mask, prior = self._augment(
            image,
            mask,
            category,
            prior=prior,
        )
        
        # ----------------------------------------------------
        # Normalize image
        # ----------------------------------------------------

        image = (
            image.astype(
                np.float32
            )
            / 255.0
        )

        # ----------------------------------------------------
        # Binary GT
        # ----------------------------------------------------

        mask = (
            mask > 0
        ).astype(
            np.float32
        )

        # ========================================================
        # Early Fusion
        # ========================================================
    
        if prior is not None:
    
            prior = (
                prior > 0
            ).astype(
                np.float32
            )
    
            # ---------------------------------------------
            # channel 0 = original grayscale
            # channel 1 = dark-region prior
            #
            # [H, W] + [H, W] -> [2, H, W]
            # ---------------------------------------------
    
            image = np.stack(
                [
                    image,
                    prior,
                ],
                axis=0,
            )
    
            image = torch.from_numpy(
                image
            )
    
        else:
            # 1-channel behavior
            image = (
                torch.from_numpy(
                    image
                )
                .unsqueeze(0)
            )


        # ----------------------------------------------------
        # Tensor
        # ----------------------------------------------------
        mask = (
            torch.from_numpy(
                mask
            )
            .unsqueeze(0)
        )

        return image, mask