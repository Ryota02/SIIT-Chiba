# Iris Abnormality Segmentation — EllSeg Preprocessing

This repository contains a preprocessing workflow for iris abnormality segmentation using the pretrained [EllSeg](https://github.com/RSKothari/EllSeg) model. It prepares Healthy and Tissue eye images and their corresponding ground-truth (GT) masks, then updates existing patient-level cross-validation manifests to reference the processed dataset.

The notebooks perform preprocessing and manifest generation only. Training, evaluation, and prediction of the abnormality segmentation models are handled by the existing Iris Abnormality Segmentation project.

## Workflow

```mermaid
flowchart TD
    A[Original Healthy and Tissue eye images] --> B[EllSeg iris localization and pupil detection]
    B --> C[Iris bounding box and crop]
    C --> D[Optional pupil masking]
    D --> E[Aspect-ratio-preserving resize and zero padding]
    C --> F[Healthy: generate zero mask]
    C --> G[Tissue: crop original GT mask]
    F --> H[Apply corresponding image geometry]
    G --> H
    E --> I[512 x 512 image and GT pairs]
    H --> I
    I --> J[Review and save dataset]
    J --> K[Update existing master and eight fold manifests]
    K --> L[Existing segmentation training and evaluation pipeline]
```

## Repository structure

```text
SIIT-Chiba/
├── .gitignore
├── README.md
├── requirements.txt
└── notebook/
    ├── ellseg_bbox_512mask_generate.ipynb
    └── make_patient_level_manifest.ipynb
```

The English versions may also be named `ellseg_bbox_512mask_generate_EN.ipynb` and `make_patient_level_manifest_EN.ipynb`. Use the corresponding filenames when opening or running the notebooks. Datasets, generated manifests, pretrained weights, and experimental outputs are kept outside Git version control.

## 1. Environment setup

Install the dependencies in the Python environment used by JupyterLab:

```bash
python -m pip install -r requirements.txt
```

For GPU inference, use a PyTorch build compatible with the installed CUDA environment. If a working CUDA-enabled PyTorch installation is already available, retain it rather than replacing it. The requirements file specifies minimum or unpinned dependencies; it is not an exact environment lock file. The dependencies of the separate segmentation training project are not included.

Launch JupyterLab:

```bash
jupyter lab
```

### EllSeg pretrained assets

The preprocessing notebook uses the official EllSeg source and `all.git_ok` checkpoint from commit `8f1ea13336fa9c662403bd5823ac13cc6a6dd632`. It verifies the SHA-256 hashes of the four required assets before loading the model.

For an offline environment, place the assets in the following directory, relative to the notebook kernel's current working directory (or specify an absolute `ASSET_DIR`):

```text
ellseg_offline/
└── ellseg_assets_8f1ea133/
    ├── models/
    │   └── RITnet_v3.py
    ├── weights/
    │   └── all.git_ok
    ├── utils.py
    └── License.md
```

In the settings cell, use:

```python
ASSET_DIR = Path("./ellseg_offline/ellseg_assets_8f1ea133")
ALLOW_DOWNLOAD = False
AUTO_INSTALL_MISSING = False
```

The required packages and assets must already be available when both options are disabled. On a machine with Internet access, setting `ALLOW_DOWNLOAD = True` allows the notebook to obtain the pinned official assets. Alternatively, obtain the assets from the [pinned EllSeg repository](https://github.com/RSKothari/EllSeg/tree/8f1ea13336fa9c662403bd5823ac13cc6a6dd632) on a connected machine and transfer them to the offline environment, preserving the directory structure above.

## 2. Iris cropping and GT mask generation

Notebook: `notebook/ellseg_bbox_512mask_generate.ipynb`

### Input dataset

Set `DATA_ROOT` to the directory containing the original eye images and Tissue annotations:

```text
iris_segmentation/
├── Healthy/
│   └── images/
│       ├── image_001.png
│       └── ...
└── Tissue/
    ├── images/
    │   ├── image_002.png
    │   └── ...
    └── masks/
        ├── image_002.png
        └── ...
```

Original Healthy masks are not required. Tissue masks must match their corresponding images in spatial dimensions. The notebook supports Tissue mask names with the original image stem or the `_mask` suffix. If images are organized in subdirectories, the matching Tissue mask directory must have the same relative structure. For the downstream manifest notebook, use flat `images/` and `masks/` directories, since its filename matching is not recursive.

### Configuration

Edit the settings cell before running the notebook. Replace the example paths with paths on your own machine:

```python
DATA_ROOT = Path("/path/to/datasets/iris_segmentation")
OUTPUT_ROOT = Path("/path/to/datasets/ellseg_iris_bbox")
CATEGORIES = ("Healthy", "Tissue")
DEVICE = "auto"
MAX_IMAGES = None
PREPROCESS_MODE = "letterbox"
PAD_RATIO = 0.05
SQUARE_CROP = False
PUPIL_FILL_MODE = "black"
PUPIL_MASK_DILATE_PX = 0
OUTPUT_IMAGE_VARIANT = "pupil_removed"
TARGET_SIZE = 512
MASK_BINARIZE = True
RUN_BATCH = True
```

| Setting | Description |
| --- | --- |
| `DEVICE` | Automatically select an available CUDA device or CPU. |
| `MAX_IMAGES` | `None` processes all image pairs; a positive integer limits the number of pairs. |
| `PREPROCESS_MODE` | `letterbox` preserves the full image for EllSeg inference; `official_width` is an alternative preprocessing mode. |
| `PAD_RATIO` | Extra margin around the iris bounding box, expressed as a fraction of its width and height on each side. |
| `SQUARE_CROP` | Whether to request a square crop before clipping it to the original image. |
| `PUPIL_FILL_MODE` | Replace the detected pupil with black (`black`) or a median intensity (`median`). |
| `PUPIL_MASK_DILATE_PX` | Optional dilation of the detected pupil mask in original-image pixels. |
| `OUTPUT_IMAGE_VARIANT` | `pupil_removed` saves pupil-masked crops; `original_crop` saves crops without pupil masking. |
| `TARGET_SIZE` | Output spatial dimensions (512 x 512 by default). Keep this consistent with the manifest notebook's `IMAGE_SIZE`. |
| `MASK_BINARIZE` | Convert nonzero Tissue GT pixels to 255; Healthy GT masks remain zero. |

### Preprocessing steps

1. Convert the image to grayscale for EllSeg inference at 240 x 320 pixels (height x width).
2. Estimate the iris ellipse and derive its bounding box in the original image coordinates. Apply the configured margin and clip the crop to the image boundaries.
3. Extract the iris crop at the original image resolution. Optionally mask the pupil using the predicted anatomical segmentation (label 2).
4. Generate the GT mask:
   - **Healthy:** create a new all-zero mask; no original Healthy annotation is loaded.
   - **Tissue:** crop the original abnormality annotation using exactly the same rectangle as the image. Pupil masking does not alter the GT labels.
5. Preserve the aspect ratio and downscale only when the crop exceeds the target size. Use area interpolation for images and nearest-neighbor interpolation for masks. Do not upscale smaller crops.
6. Apply identical centered zero padding to the image and GT mask to obtain 512 x 512 spatial dimensions.

The EllSeg inference input size (240 x 320) is distinct from the dataset output size (512 x 512). The default letterbox inference preprocessing differs from the original width-based EllSeg preprocessing.

### Preview and save

Run the cells in order. With `RUN_BATCH = True` and `MAX_IMAGES = None`, the full dataset is displayed before saving. Each preview contains the original image, iris bounding box and pupil overlay, crops before and after pupil removal, the final image, and its GT mask.

Review all samples, especially any with `review` or `failed` status. A `review` flag does not automatically exclude a sample, and an `ok` status does not guarantee anatomically correct detection. Resolve failed previews before continuing.

After inspection, set the final save cell to:

```python
CONFIRM_SAVE = True
```

Run that cell to save the dataset. The notebook performs inference again during saving. Check `iris_pupil_results.csv` afterwards for any failed saves or flagged samples.

### Output dataset

Each save creates a new timestamped run directory:

```text
ellseg_iris_bbox/
└── run_YYYYMMDD_HHMMSS_ffffff/
    ├── Healthy/
    │   ├── images/
    │   └── masks/
    ├── Tissue/
    │   ├── images/
    │   └── masks/
    ├── iris_pupil_results.csv
    └── run_info.json
```

Both images and GT masks are saved as PNG files with matching filenames. A PNG input retains its stem and receives the `.png` extension; non-PNG input names retain their original extension before the new `.png` extension (for example, `eye.jpg.png`).

`iris_pupil_results.csv` records source and output paths, crop coordinates, resizing/padding metadata, processing status, and flags. `run_info.json` records the run configuration, including `output_variant` and `pupil_fill_mode`. Use separate runs to compare pupil-masked and unmasked crops. Original images and annotations are not overwritten.

## 3. Patient-level manifest generation

Notebook: `notebook/make_patient_level_manifest.ipynb`

This notebook updates the existing master manifest and eight fold manifests to reference the EllSeg-preprocessed image/GT pairs. It does not create a new patient split or shuffle samples. The existing `subject_id`, `sample_id` (if present), `category`, `split`, and fold information are preserved for the retained categories.

### Required source manifests

```text
original_dataset/
└── manifests/
    ├── master_manifest.csv
    └── folds/
        ├── fold_00.csv
        ├── fold_01.csv
        ├── ...
        └── fold_07.csv
```

Required master columns: `subject_id`, `category`, `image_path`, and `mask_path`.

Required fold columns: the master columns plus `split` (`train`, `val`, or `test`). Existing additional columns are preserved. Fold filenames must follow `fold_<number>.csv`; the default expected fold numbers are 0 through 7.

### Configuration

```python
OLD_MANIFEST_DIR = Path("/path/to/original_dataset/manifests/folds")
OLD_MASTER_MANIFEST = OLD_MANIFEST_DIR.parent / "master_manifest.csv"

# Select the specific saved run, not the parent containing multiple runs.
CROPPED_ROOT = Path("/path/to/ellseg_iris_bbox/run_YYYYMMDD_HHMMSS_ffffff")
NEW_MANIFEST_DIR = CROPPED_ROOT / "manifests" / "folds"
NEW_MASTER_MANIFEST = CROPPED_ROOT / "manifests" / "master_manifest.csv"

CATEGORIES = ("Healthy", "Tissue")
EXPECTED_FOLDS = tuple(range(8))
IMAGE_SIZE = 512
REQUIRE_ONE_TEST_SUBJECT_PER_FOLD = True
CHECK_HEALTHY_MASK_PIXELS = True
SAVE_MANIFESTS = False
```

Set `SAVE_MANIFESTS = False` explicitly for the first run; the current notebook may already have this setting enabled. Select the run with the intended `output_variant` in `run_info.json`. The manifest notebook itself does not perform pupil removal.

### Validation and saving

The notebook matches files by their original filenames within each category and checks:

- Existence and uniqueness of filename matches and the corresponding GT masks.
- Image and single-channel GT mask dimensions of 512 x 512.
- All-zero Healthy masks when `CHECK_HEALTHY_MASK_PIXELS` is enabled.
- The expected eight fold numbers and valid split labels.
- Exactly one test subject per fold when the corresponding validation is enabled.
- No identical `subject_id` appearing across multiple splits within a fold.
- Duplicate sample identification keys and consistency between the master and fold records.

The subject-level checks use the identifiers already present in the source CSV files; they do not independently identify patients or detect leakage between different identifiers assigned to the same person.

Geometry and other excluded categories are omitted. If this invalidates the original fold structure, or if a required Healthy/Tissue file is missing, the notebook reports a validation error instead of reassigning patients. All original master records belonging to the selected categories are retained, including samples intentionally omitted from individual folds.

After reviewing the tables and resolving all errors, set `SAVE_MANIFESTS = True` and run the save cell. The source master and fold CSV files are not overwritten. New manifests contain absolute paths to the processed images and masks.

### Generated manifests

```text
run_YYYYMMDD_HHMMSS_ffffff/
├── Healthy/
├── Tissue/
├── iris_pupil_results.csv
├── run_info.json
└── manifests/
    ├── master_manifest.csv
    └── folds/
        ├── fold_00.csv
        ├── fold_01.csv
        ├── ...
        └── fold_07.csv
```

The output fold filenames follow the original source filenames.

## 4. Integration with the existing segmentation experiments

Use a separate configuration for the EllSeg-preprocessed dataset. For example, update the following fields in a copy of the existing experiment YAML while retaining the required model, training, augmentation, loss, preprocessing, and pipeline settings:

```yaml
data:
  root: /path/to/ellseg_run
  manifest: null
  fold: null
  categories:
    - Healthy
    - Tissue

kfold:
  master_manifest: /path/to/ellseg_run/manifests/master_manifest.csv
  manifests_dir: /path/to/ellseg_run/manifests/folds
  pattern: "fold_*.csv"
  summary_dir: outputs/experiment_ellseg_crop
  std_ddof: 1

output:
  dir: experiment_ellseg_crop
```

The existing K-fold runner assigns `data.manifest` and `data.fold` for each fold before calling `run_all_models(cfg)`. Use a distinct output directory for each preprocessing variant to avoid overwriting earlier experiments. Check that the current segmentation project consumes the manifest paths for training, evaluation, and prediction, and that its runner returns the prediction records required for metric aggregation.

When training is enabled in the existing pipeline, the models are retrained on the processed dataset. When training is disabled, make sure the intended checkpoints are available and compatible with the inference configuration. No abnormality segmentation architecture, checkpoint, or training implementation is supplied by these two preprocessing notebooks.

For a fair comparison, keep the source fold assignments, model settings, and evaluation protocol fixed. Report the preprocessing variant, including pupil masking, with the segmentation results.

## 5. Limitations and quality control

- EllSeg is used for anatomical iris/pupil localization, not abnormality segmentation. It may misidentify dark lesions as pupil or produce inaccurate bounding boxes on abnormal eyes.
- Pupil masking can remove genuine lesion pixels while the corresponding Tissue GT remains positive. Review the pupil overlay and the image/GT correspondence before training.
- A crop can truncate a lesion near the iris boundary. Check that the retained crop covers the annotated region; the generated manifests alone cannot guarantee this.
- The existing source subject identifiers and split assignments are assumed to be correct. The notebook does not generate a new cross-validation protocol.
- Absolute manifest paths must be regenerated or updated if the processed dataset is moved to another machine or directory.

## 6. Git and data privacy

Keep patient images, annotations, generated CSV manifests, pretrained checkpoints, and experiment outputs out of the repository. The supplied `.gitignore` excludes common generated paths and files but does not inspect the contents of notebooks or files already tracked by Git.

Before publishing, save any needed local results separately and clear notebook execution outputs from a working copy to remove embedded patient images and logs:

```bash
jupyter nbconvert --clear-output --inplace \
    notebook/ellseg_bbox_512mask_generate.ipynb \
    notebook/make_patient_level_manifest.ipynb
```

Adjust the filenames if using the `_EN.ipynb` versions. Review all notebook source cells and metadata for private paths, identifiers, or credentials. Inspect staged changes before committing. Do not publish patient data or identifying information without the necessary authorization.

## References and third-party code

- Kothari et al., *EllSeg: An Ellipse Segmentation Framework for Robust Gaze Tracking*. [Paper](https://arxiv.org/abs/2007.09600).
- [Official EllSeg implementation](https://github.com/RSKothari/EllSeg), pinned to commit `8f1ea13336fa9c662403bd5823ac13cc6a6dd632`.

The EllSeg source and pretrained weights are obtained from the original authors' repository. Retain the accompanying `License.md` and observe the applicable third-party license terms. This README does not assign a license to the local project.
