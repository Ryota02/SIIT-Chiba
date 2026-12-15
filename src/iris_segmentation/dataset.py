from pathlib import Path
import random
import cv2
import numpy as np
import pandas as pd

from torch.utils.data import Dataset

from src.iris_segmentation.augmentation import (
    SegmentationAugmentation,
)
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

def find_mask_path(
    mask_dir,
    image_path,
):
    """
    Support:

        image.png -> image.png

    and:

        image.png -> image_mask.png
    """

    mask_dir = Path(
        mask_dir
    )

    candidates = [
        mask_dir
        / f"{image_path.stem}.png",

        mask_dir
        / f"{image_path.stem}_mask.png",
    ]

    for path in candidates:

        if path.exists():
            return path

    return None


class IrisSegmentationDataset(
    Dataset
):

    def __init__(
        self,
        root,
        split,
        image_size,
        categories,
        manifest_path=None,
        augmentation_config=None,
        synthetic_config=None,
        preprocessing_config=None,
        early_fusion_config=None,
    ):

        self.root = Path(root)
        self.split = split
        self.categories = (categories)
        self.manifest_path = (
            Path(manifest_path)
            if manifest_path is not None
            else None
        )
        self.samples = []
        
        # ====================================================
        # Early Fusion
        # ====================================================
        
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

        # ====================================================
        # Real dataset
        # ====================================================
        if self.manifest_path is not None:
            self._add_manifest_samples(
                manifest_path=self.manifest_path,
                synthetic_config=synthetic_config,
            )
        else:
            self._add_real_samples(
                synthetic_config=synthetic_config,
            )

        self.real_count = len(self.samples)

        # ====================================================
        # Synthetic Tissue
        #
        # ONLY TRAIN
        # ====================================================

        if (
            split == "train"
            and synthetic_config is not None
            and synthetic_config.get(
                "enabled",
                False,
            )
        ):

            self._add_synthetic_tissue(synthetic_config)

        # ====================================================
        # Transform
        # ====================================================

        self.transform = (
            SegmentationAugmentation(
                image_size=image_size,
                augmentation_config=augmentation_config,
                early_fusion_config=early_fusion_config,
                train=(split == "train"),
            )
        )

        # ====================================================
        # Preprocessing
        # ====================================================

        self.preprocessing_config = (
            preprocessing_config
            if preprocessing_config is not None
            else {}
        )

        self.pupil_removal_config = (
            self.preprocessing_config.get(
                "pupil_removal",
                {},
            )
        )
        
        self.contrast_config = (
            self.preprocessing_config.get(
                "contrast",
                {},
            )
        )

        # ====================================================
        # Summary
        # ====================================================

        self._print_summary()

    # ====================================================
    # Summary
    # ====================================================
    
    def _add_manifest_samples(
        self,
        manifest_path,
        synthetic_config=None,
    ):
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
            "subject_id",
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
            ] == self.split
        ]
    
        dataframe = dataframe[
            dataframe[
                "category"
            ].isin(
                self.categories
            )
        ]
    
        include_real_tissue = True
    
        if (
            self.split == "train"
            and synthetic_config is not None
            and synthetic_config.get(
                "enabled",
                False,
            )
        ):
            include_real_tissue = bool(
                synthetic_config.get(
                    "include_real_tissue",
                    True,
                )
            )
    
        for _, row in dataframe.iterrows():
        
            category = str(
                row[
                    "category"
                ]
            )
        
            if (
                self.split == "train"
                and category == "Tissue"
                and not include_real_tissue
            ):
                continue
        
        
            # ========================================================
            # Image
            # ========================================================
        
            image_path = Path(
                str(
                    row[
                        "image_path"
                    ]
                )
            )
        
        
            # ========================================================
            # GT
            # ========================================================
        
            mask_path = Path(
                str(
                    row[
                        "mask_path"
                    ]
                )
            )
        
        
            # ========================================================
            # Pupil mask
            # ========================================================
        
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
        
        
            # ========================================================
            # Resolve relative paths
            # ========================================================
        
            if not image_path.is_absolute():
        
                image_path = (
                    self.root
                    / image_path
                )
        
        
            if not mask_path.is_absolute():
        
                mask_path = (
                    self.root
                    / mask_path
                )
        
        
            if (
                pupil_mask_path is not None
                and
                not pupil_mask_path.is_absolute()
            ):
        
                pupil_mask_path = (
                    self.root
                    / pupil_mask_path
                )
        
        
            # ========================================================
            # Check files
            # ========================================================
        
            if not image_path.exists():
        
                raise FileNotFoundError(
                    f"Image not found: "
                    f"{image_path}"
                )
        
        
            if not mask_path.exists():
        
                raise FileNotFoundError(
                    f"Mask not found: "
                    f"{mask_path}"
                )
        
        
            # pupil mask existence is checked
            # when pupil removal is enabled.
        
        
            # ========================================================
            # Sample
            # ========================================================
        
            self.samples.append(
                {
                    "image_path":
                        image_path,
        
                    "mask_path":
                        mask_path,
        
                    "pupil_mask_path":
                        pupil_mask_path,
        
                    "category":
                        category,
        
                    "subject_id":
                        str(
                            row[
                                "subject_id"
                            ]
                        ),
        
                    "is_synthetic":
                        False,
                }
            )

    # ========================================================
    # Real data
    # ========================================================

    def _add_real_samples(
        self,
        synthetic_config=None,
    ):
    
        # ========================================================
        # Whether Real Tissue should be included
        #
        # IMPORTANT:
        # This affects TRAIN only.
        # Val/Test always use real data.
        # ========================================================
    
        include_real_tissue = True
        if (
            self.split == "train"
            and synthetic_config is not None
            and synthetic_config.get(
                "enabled",
                False,
            )
        ):
        
            include_real_tissue = bool(
                synthetic_config.get(
                    "include_real_tissue",
                    True,
                )
            )
    
        # ========================================================
        # Categories
        # ========================================================
    
        for category in (
            self.categories
        ):
    
            # ----------------------------------------------------
            # Synthetic-only experiment:
            # exclude REAL Tissue from TRAIN
            # ----------------------------------------------------
    
            if (
                self.split == "train"
                and category == "Tissue"
                and not include_real_tissue
            ):
    
                print(
                    "[INFO] "
                    "Real Tissue excluded "
                    "from training."
                )
    
                continue
                
            elif category == "Healthy" and self.split == "test": 
                continue
    
            image_dir = (
                self.root
                / category
                / self.split
                / "images"
            )
    
            mask_dir = (
                self.root
                / category
                / self.split
                / "masks"
            )
    
            if not image_dir.exists():
    
                raise FileNotFoundError(
                    f"Image directory "
                    f"not found: "
                    f"{image_dir}"
                )
    
            if not mask_dir.exists():
    
                raise FileNotFoundError(
                    f"Mask directory "
                    f"not found: "
                    f"{mask_dir}"
                )
    
            image_paths = sorted([
                path
                for path
                in image_dir.iterdir()
    
                if (
                    path.is_file()
                    and
                    path.suffix.lower()
                    in IMAGE_EXTENSIONS
                )
            ])
    
            for image_path in (
                image_paths
            ):
    
                mask_path = (
                    find_mask_path(
                        mask_dir,
                        image_path,
                    )
                )
    
                if mask_path is None:
    
                    raise FileNotFoundError(
                        f"Mask not found for: "
                        f"{image_path}"
                    )
    
                self.samples.append(
                    {
                        "image_path":
                            image_path,
    
                        "mask_path":
                            mask_path,
    
                        "category":
                            category,
    
                        "is_synthetic":
                            False,
                    }
                )

    # ========================================================
    # Synthetic Tissue
    # ========================================================

    def _add_synthetic_tissue(
        self,
        synthetic_config,
    ):

        if (
            "Tissue"
            not in self.categories
        ):

            print(
                "[WARNING] "
                "Synthetic Tissue enabled, "
                "but Tissue is not included "
                "in data.categories."
            )

            return

        image_dir = Path(
            synthetic_config[
                "image_dir"
            ]
        )

        mask_dir = Path(
            synthetic_config[
                "mask_dir"
            ]
        )

        if not image_dir.exists():

            raise FileNotFoundError(
                f"Synthetic image directory "
                f"not found: "
                f"{image_dir}"
            )

        if not mask_dir.exists():

            raise FileNotFoundError(
                f"Synthetic mask directory "
                f"not found: "
                f"{mask_dir}"
            )

        image_paths = sorted([
            path
            for path
            in image_dir.iterdir()

            if (
                path.is_file()
                and
                path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ])

        # ----------------------------------------------------
        # Deterministic shuffle
        #
        # 10枚 experiment:
        #   synthetic 1-10
        #
        # 20枚 experiment:
        #   same 1-10 + additional 10
        #
        # とするための固定seed
        # ----------------------------------------------------

        shuffle_seed = int(
            synthetic_config.get(
                "shuffle_seed",
                42,
            )
        )

        rng = random.Random(
            shuffle_seed
        )

        rng.shuffle(
            image_paths
        )

        use_num = int(
            synthetic_config.get(
                "use_num",
                len(image_paths),
            )
        )

        if use_num > len(
            image_paths
        ):

            raise ValueError(
                f"Requested "
                f"{use_num} synthetic images, "
                f"but only "
                f"{len(image_paths)} "
                f"are available."
            )

        selected_paths = (
            image_paths[
                :use_num
            ]
        )

        for image_path in (
            selected_paths
        ):

            mask_path = (
                find_mask_path(
                    mask_dir,
                    image_path,
                )
            )

            if mask_path is None:

                raise FileNotFoundError(
                    f"Synthetic mask "
                    f"not found for: "
                    f"{image_path}"
                )

            self.samples.append(
                {
                    "image_path":
                        image_path,

                    "mask_path":
                        mask_path,

                    "category":
                        "Tissue",

                    "is_synthetic":
                        True,
                }
            )

    # ========================================================
    # Summary
    # ========================================================

    def _print_summary(
        self,
    ):

        print(
            f"\n"
            f"Dataset: "
            f"{self.split}"
        )

        for category in (
            self.categories
        ):

            real_count = sum(
                (
                    sample[
                        "category"
                    ]
                    == category

                    and
                    not sample[
                        "is_synthetic"
                    ]
                )

                for sample
                in self.samples
            )

            synthetic_count = sum(
                (
                    sample[
                        "category"
                    ]
                    == category

                    and
                    sample[
                        "is_synthetic"
                    ]
                )

                for sample
                in self.samples
            )

            total = (
                real_count
                + synthetic_count
            )

            print(
                f"{category:<10} "
                f"Real={real_count:<3} "
                f"Synthetic="
                f"{synthetic_count:<3} "
                f"Total={total:<3}"
            )

        print(
            f"Total: "
            f"{len(self.samples)}"
        )

    # ========================================================
    # Dataset
    # ========================================================

    def __len__(self):
        return len(
            self.samples
        )

    def __getitem__(
        self,
        index,
    ):

        sample = self.samples[index]

        image_path = sample["image_path"]
        mask_path = sample["mask_path"]
        pupil_mask_path = sample.get("pupil_mask_path", None)

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            raise RuntimeError(
                f"Cannot read image: "
                f"{image_path}"
            )

        # ============================================================
        # Pupil removal
        # ============================================================
        
        image, pupil_mask, pupil_mask_path = (
            remove_pupil_from_image(
                image=image,
                image_path=image_path,
                config=self.pupil_removal_config,
            )
        )

        # ============================================================
        # Binary mask
        # ============================================================
        
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise RuntimeError(
                f"Cannot read mask: "
                f"{mask_path}"
            )

        mask = (
            mask > 0
        ).astype(
            np.uint8
        )

        # ============================================================
        # Early Fusion prior
        # ============================================================
        
        prior = None
        if self.early_fusion_enabled:
        
            # --------------------------------------------------------
            # Create prior from ORIGINAL grayscale image.
            #
            # CLAHE is used only for prior generation.
            # --------------------------------------------------------
        
            prior = create_dark_region_prior(
                image=image,
                config=self.early_fusion_config,
            )
        
        else:
        
            # --------------------------------------------------------
            # Previous preprocessing behavior
            # --------------------------------------------------------
        
            image = apply_contrast_enhancement(
                image=image,
                contrast_config=self.contrast_config,
            )
        
        # ============================================================
        # Transform
        # ============================================================
        
        image, mask = self.transform(
            image,
            mask,
            sample["category"],
            prior=prior,
        )
        

        return {
            "image": image,
            "mask": mask,
            "category": sample["category"],
            "filename": image_path.name,
            "is_synthetic": sample["is_synthetic"],
        }