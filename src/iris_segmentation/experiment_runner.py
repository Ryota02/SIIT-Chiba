import copy
import gc
import time
from pathlib import Path

import pandas as pd
import torch

from src.iris_segmentation.trainer import train_from_config
from src.iris_segmentation.evaluator import evaluate_model_from_config
from src.iris_segmentation.evaluation_io import save_evaluation_results
from src.iris_segmentation.predictor import run_prediction
from src.iris_segmentation.prediction_report import (
    generate_prediction_report,
)

def get_output_root(
    cfg,
):
    preprocessing_cfg = cfg.get("preprocessing", {})
    sampling_cfg = cfg.get("sampling", {})
    sampling_enabled = sampling_cfg.get("enabled", False)
    contrast_cfg = preprocessing_cfg.get("contrast", {})
    contrast_enabled = contrast_cfg.get("enabled", False)
    contrast_method = contrast_cfg.get("method", "").lower()

    output_root = Path("outputs")
    output_dir = cfg["output"]["dir"]
    
    if sampling_enabled and (contrast_enabled and contrast_method == "clahe"): 
        sampling_clahe_dir = "clahe_sampling_" + output_dir
        
        return output_root / sampling_clahe_dir
        
    elif (contrast_enabled and contrast_method == "clahe"):
        clahe_dir = "clahe_" + output_dir
        
        return output_root / clahe_dir
        
    elif sampling_enabled: 
        sampling_dir = "sampling_" + output_dir
        
        return output_root / sampling_dir
        
    return output_root / output_dir

def get_prediction_dir(cfg):
    output_cfg = cfg.get("output", {})

    manual_prediction_dir = output_cfg.get("prediction_dir", "auto")

    if (manual_prediction_dir is not None and manual_prediction_dir != "auto"):
        return manual_prediction_dir

    postprocessing_cfg = cfg.get("postprocessing", {})

    region_probability_enabled = postprocessing_cfg.get("region_growing_from_probability", {}).get(
        "enabled",
        False,
    )

    region_intensity_enabled = postprocessing_cfg.get("region_growing_from_intensity", {}).get(
        "enabled",
        False,
    )

    gvf_enabled = postprocessing_cfg.get("gvf", {}).get(
        "enabled",
        False,
    )

    if region_probability_enabled and gvf_enabled:
        return "all_postprocessing_methods"

    if region_intensity_enabled and gvf_enabled:
        return "all_postprocessing_methods"

    if region_intensity_enabled or region_probability_enabled:
        return "predictions_region_growing"

    if gvf_enabled:
        return "predictions_gvf"

    return "predictions"

def get_experiment_name(
    cfg,
):
    output_cfg = cfg["output"]
    
    threshold = cfg.get(
        "training",
        {},
    ).get(
        "threshold",
        0.5,
    )
    
    thr_name = f"_thr{threshold:g}"

    experiment_name = output_cfg.get(
        "experiment_name",
        "auto",
    )

    # ========================================================
    # Existing experiment naming
    # ========================================================
    
    if experiment_name != "auto":
        name = experiment_name

    else: 
        names = []

        augmentation_enabled = (
            cfg.get(
                "augmentation",
                {},
            ).get(
                "enabled",
                False,
            )
        )
        
        if augmentation_enabled:
            names.append("augmentation")

        if len(names) == 0:
            name = "baseline" + thr_name

        else:
            name = "_".join(names) + thr_name

    # ========================================================
    # Fold
    # ========================================================

    fold = cfg.get("data", {}).get("fold", None)

    if fold is not None:
        name += (
            f"/fold"
            f"{int(fold):02d}"
        )

    return name


def build_model_config(
    base_cfg,
    model_key,
    model_settings,
):
    cfg = copy.deepcopy(base_cfg)

    model_cfg = copy.deepcopy(model_settings)

    model_cfg.pop("enabled", None)

    output_name = model_cfg.pop(
        "output_name",
        model_key,
    )

    cfg["model"] = model_cfg

    cfg.pop("models", None)

    cfg.pop(
        "pipeline",
        None,
    )

    output_cfg = cfg["output"]
    output_root = get_output_root(cfg)

    experiment_name = get_experiment_name(base_cfg)

    output_dir = (
        output_root
        / output_name
        / experiment_name
    )

    output_cfg["dir"] = str(output_dir)
    output_cfg["prediction_dir"] = get_prediction_dir(cfg)

    return (
        cfg,
        output_name,
        experiment_name,
    )


def get_checkpoint_path(
    cfg,
):
    return (
        Path(
            cfg["output"]["dir"]
        )
        / cfg["output"].get(
            "checkpoint",
            "best_model.pt",
        )
    )

def get_report_methods(cfg):
    postprocessing_cfg = cfg.get("postprocessing", {})

    region_probability_enabled = postprocessing_cfg.get(
        "region_growing_from_probability",
        {},
    ).get("enabled", False)

    region_intensity_enabled = postprocessing_cfg.get(
        "region_growing_from_intensity",
        {},
    ).get("enabled", False)

    gvf_enabled = postprocessing_cfg.get(
        "gvf",
        {},
    ).get("enabled", False)

    methods = ["baseline"]

    if region_probability_enabled:
        methods.append("region_growing_from_probability")

    if region_intensity_enabled:
        methods.append("region_growing_from_intensity")

    if gvf_enabled:
        methods.append("gvf")

    if region_probability_enabled and gvf_enabled:
        methods.append("region_probability_gvf")

    if region_intensity_enabled and gvf_enabled:
        methods.append("region_intensity_gvf")

    return methods


def get_report_filename(split, method):
    return f"{split}_results_{method}.pdf"


def get_report_categories(
    data_cfg,
    split,
):
    """
    Manifest mode:
        Report only categories present in the requested split.

    Folder mode:
        Keep the previous categories setting.
    """

    categories = data_cfg.get(
        "categories",
        [
            "Geometry",
            "Tissue",
            "Healthy",
        ],
    )

    manifest_path = data_cfg.get(
        "manifest",
        None,
    )

    if manifest_path is None:
        return categories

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

    available_categories = set(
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
        in available_categories
    ]


def run_prediction_report(
    cfg,
    split=None,
):
    data_cfg = cfg["data"]
    output_cfg = cfg["output"]

    report_cfg = cfg.get("report", {})

    if split is None:
        split = report_cfg.get(
            "split",
            "test",
        )

    output_root = Path(output_cfg["dir"])

    prediction_folder = output_cfg.get(
        "prediction_dir",
        "predictions",
    )

    prediction_root = (
        output_root
        / prediction_folder
        / split
    )

    categories = get_report_categories(
        data_cfg=data_cfg,
        split=split,
    )

    rows_per_page = int(report_cfg.get("rows_per_page", 4))
    methods = get_report_methods(cfg)

    print(f"[INFO] Report methods: {methods}")

    for method in methods:
        output_pdf = (
            output_root
            / get_report_filename(
                split=split,
                method=method,
            )
        )

        generate_prediction_report(
            prediction_root=prediction_root,
            output_pdf=output_pdf,
            categories=categories,
            rows_per_page=rows_per_page,
            method=method,
        )

def check_checkpoint(
    cfg,
):
    checkpoint_path = get_checkpoint_path(
        cfg
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{checkpoint_path}"
        )

    return checkpoint_path


def run_one_model(
    cfg,
    model_name,
    pipeline_cfg,
):
    train_cfg = pipeline_cfg.get("train", {})
    evaluate_cfg = pipeline_cfg.get("evaluate", {})
    predict_cfg = pipeline_cfg.get("predict", {})
    combine_cfg = pipeline_cfg.get("combine_images", {})

    evaluation_result = None
    prediction_result = None

    print("\n============================================================")
    print(f"MODEL: {model_name}")
    print(f"OUTPUT: {cfg['output']['dir']}")
    print("============================================================")

    # ========================================================
    # Train
    # ========================================================

    if train_cfg.get("enabled", False):
        print("\n-------------------- TRAIN --------------------")
        start_time = time.time()
        train_from_config(cfg)

        elapsed = (time.time() - start_time)

        print(f"[INFO] Training time: {elapsed / 60.0:.2f} min")

    # ========================================================
    # Checkpoint
    # ========================================================

    if (
        evaluate_cfg.get("enabled", False)
        or predict_cfg.get("enabled", False)
    ):
        checkpoint_path = check_checkpoint(cfg)
        print(f"[INFO] Checkpoint: {checkpoint_path}")

    # ========================================================
    # Evaluate
    # ========================================================

    if evaluate_cfg.get("enabled", False):
        print("\n------------------- EVALUATE -------------------")
        split = evaluate_cfg.get("split", "test")

        evaluation_result = evaluate_model_from_config(cfg=cfg, split=split)
        save_evaluation_results(result=evaluation_result, cfg=cfg)

    # ========================================================
    # Predict
    # ========================================================

    if predict_cfg.get("enabled", False):
        print("\n-------------------- PREDICT --------------------")
        split = predict_cfg.get("split", "test")
        prediction_result = run_prediction(cfg=cfg, split=split)

    # ========================================================
    # Combine images / PDF
    # ========================================================

    if combine_cfg.get("enabled", False):
        print("\n-------------------- REPORT ---------------------")
        report_split = combine_cfg.get(
            "split",
            predict_cfg.get(
                "split",
                "test",
            ),
        )
    
        run_prediction_report(
            cfg=cfg,
            split=report_split,
        )

    return {
         "evaluation": evaluation_result,
        "prediction": prediction_result,
    }

def run_all_models(
    base_cfg,
):
    results = []
    
    if "models" not in base_cfg:
        raise KeyError("models section is required.")

    models = base_cfg["models"]

    pipeline_cfg = base_cfg.get("pipeline", {})

    enabled_models = [
        (
            model_key,
            model_cfg,
        )
        for model_key, model_cfg
        in models.items()
        if model_cfg.get(
            "enabled",
            False,
        )
    ]

    if len(enabled_models) == 0:
        raise RuntimeError(
            "No model is enabled."
        )

    print("\n============================================================")
    print("MULTI-MODEL EXPERIMENT")
    print("============================================================")

    print(
        f"Enabled models: "
        f"{len(enabled_models)}"
    )

    for index, (
        model_key,
        model_settings,
    ) in enumerate(
        enabled_models,
        start=1,
    ):

        cfg, output_name, experiment_name = (
            build_model_config(
                base_cfg=base_cfg,
                model_key=model_key,
                model_settings=model_settings,
            )
        )

        print(
            "\n"
            "============================================================"
        )

        print(
            f"Experiment "
            f"{index}/"
            f"{len(enabled_models)}"
        )

        print(
            f"Model      : "
            f"{output_name}"
        )

        print(
            f"Experiment : "
            f"{experiment_name}"
        )

        print(
            f"Output     : "
            f"{cfg['output']['dir']}"
        )

        print("============================================================")

        try:
            result = run_one_model(
                cfg=cfg,
                model_name=output_name,
                pipeline_cfg=pipeline_cfg,
            )

            results.append({
                "model": output_name,
                "experiment": experiment_name,
                "output_dir": cfg["output"]["dir"],
                **result,
            })

        except Exception as error:

            print(
                f"\n[ERROR] "
                f"{output_name}: "
                f"{error}"
            )

            if not pipeline_cfg.get(
                "continue_on_error",
                False,
            ):
                raise

        finally:
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n============================================================")
    print("ALL EXPERIMENTS FINISHED")
    print("============================================================")

    return results