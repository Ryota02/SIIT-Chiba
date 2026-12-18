# SIIT-Chiba: Iris Abnormality Segmentation

Preprocess eye images using EllSeg for iris cropping, optional pupil removal, and 512 x 512 image/mask generation. Update existing patient-level cross-validation manifests for abnormality segmentation.

## Requirements

- Linux
- Python 3.10 or later (recommended)
- PyTorch 2.0 or later and JupyterLab
- CUDA-compatible GPU (optional)

## Installation

```bash
git clone https://github.com/Ryota02/SIIT-Chiba.git
cd SIIT-Chiba
python -m pip install -r requirements.txt
python external/download_ellseg.py
jupyter lab
```

For offline use, create an asset bundle on a machine with Internet access:

```bash
python external/download_ellseg.py --zip
```

Transfer and extract the ZIP into `external/`, then verify the assets:

```bash
python external/download_ellseg.py --verify-only
```

Use a PyTorch build compatible with your CUDA environment if GPU inference is required.

## Usage

### 1. Iris preprocessing

Open [`notebook/ellseg_bbox_512mask_save.ipynb`](notebook/ellseg_bbox_512mask_save.ipynb).

Prepare the input dataset with `Healthy/images/`, `Tissue/images/`, and `Tissue/masks/` directories. Update the following settings:

```python
DATA_ROOT = Path("/path/to/original_dataset")
OUTPUT_ROOT = Path("/path/to/output_dataset")
PUPIL_FILL_MODE = "white"   # black, white, median, local_median, inpaint
OUTPUT_IMAGE_VARIANT = "pupil_removed"  # or "original_crop"
RUN_BATCH = True
MAX_IMAGES = None
```

Set `ALLOW_DOWNLOAD = True` to download the required EllSeg assets, or set `ASSET_DIR` to the local asset directory for offline use.

### About `PUPIL_FILL_MODE`

| Value | Process |
| --- | --- |
| black/white | paint pupil black/white |
| median | Use the median of the pixels within the conventional elliptical region around the iris, excluding those in the pupil mask. |
| local_median | Use the median value of the pixels within the ring outside the pupil that lie within the ellipse and were identified as part of the iris by EllSeg. |
| inpaint | Interpolating from Surrounding Pixels Using OpenCV's Telea Method |

Run the notebook, review the results, and set `CONFIRM_SAVE = True` before running the final save cell.

### 2. Patient-level manifest generation

Open [`notebook/make_patient_level_manifest.ipynb`](notebook/make_patient_level_manifest.ipynb) and update the paths:

```python
CROPPED_ROOT = Path("/path/to/output_dataset/run_YYYYMMDD_HHMMSS_ffffff")
SAVE_MANIFESTS = False
```

Run the notebook to validate the dataset. Set `SAVE_MANIFESTS = True` to save the updated master manifest and eight fold manifests while preserving the original split assignments.

The processed dataset and manifests can then be used in the existing iris abnormality segmentation training pipeline.

output structure will be below: 

```text
datasets/
├── Tissue
├── Healthy
└──manifests
    └──run_YYYYMMDD_HHMMSS_ffffff
        └── manifests/
            ├── master_manifest.csv
            └── folds/
                ├── fold_00.csv
                ├── fold_01.csv
                ├── ...
                └── fold_07.csv
```

### 3. Run Patient-level Fold using pre-trained segmentation models

Pre-trained models which are written in yaml file are available

```bash
python3 scripts/run_kfold.py --config configs/experimentA.yaml
```

You will get output following bellow: 

```text
outputs/
└── experiment name
    ├── kfold_fold_results.csv
    ├── kfold_summary.csv
    └── models.model.output_name
        └──baseline_thr0.5/
            ├── fold_00
            ├── fold_01
            ├── ...
            └── fold_07
                └── output files ... 
```

### 4. Compare the results

Run the code below, you can get the pdf which contains all test images.

```bash
python3 scripts/combine_images.py --config configs/experimentA.yaml
```


## Notes and References

- Patient images, annotations, generated manifests, and pretrained weights are not included in this repository.
- Review iris crops and pupil masks before training.
- [EllSeg source code and license](https://github.com/RSKothari/EllSeg/tree/8f1ea13336fa9c662403bd5823ac13cc6a6dd632)
- [EllSeg paper](https://arxiv.org/abs/2007.09600)
