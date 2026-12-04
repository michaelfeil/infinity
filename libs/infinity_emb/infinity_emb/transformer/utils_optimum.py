# SPDX-License-Identifier: MIT
# Copyright (c) 2023-now michaelfeil

import json
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
from huggingface_hub import HfApi, get_token, hf_hub_download  # type: ignore
from huggingface_hub.constants import HUGGINGFACE_HUB_CACHE  # type: ignore

from infinity_emb._optional_imports import CHECK_ONNXRUNTIME, CHECK_OPTIMUM_AMD

from infinity_emb.log_handler import logger
from infinity_emb.primitives import Device, PoolingMethod

if CHECK_ONNXRUNTIME.is_available:
    try:
        import onnxruntime as ort  # type: ignore
        from optimum.modeling_base import OptimizedModel  # type: ignore
        from optimum.onnxruntime import (  # type: ignore
            ORTModel,
            ORTOptimizer,
        )
        from optimum.onnxruntime.configuration import OptimizationConfig  # type: ignore
    except (ImportError, RuntimeError, Exception) as ex:
        CHECK_ONNXRUNTIME.mark_dirty(ex)


def mean_pooling(last_hidden_states: np.ndarray, attention_mask: np.ndarray):
    input_mask_expanded = (np.expand_dims(attention_mask, axis=-1)).astype(float)

    sum_embeddings = np.sum(last_hidden_states.astype(float) * input_mask_expanded, axis=1)
    mask_sum = np.maximum(np.sum(input_mask_expanded, axis=1), 1e-9)

    return sum_embeddings / mask_sum


def cls_token_pooling(model_output, *args):
    return model_output[:, 0]


def _read_model_json(
    model_name_or_path: Union[str, Path], filename: str, revision: Optional[str]
) -> Optional[dict]:
    """Read a json file from a local model directory or the Hugging Face Hub, None if absent."""
    local = Path(model_name_or_path)
    if local.is_dir():
        path: Optional[Path] = local / filename
    else:
        try:
            path = Path(
                hf_hub_download(str(model_name_or_path), filename=filename, revision=revision)
            )
        except Exception:
            path = None
    if path is None or not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sentence_transformers_pooling(
    model_name_or_path: Union[str, Path], revision: Optional[str] = None
) -> Optional[PoolingMethod]:
    """The pooling of the model's sentence-transformers config (modules.json), if it has one.

    Returns None without a config, and also for pooling modes infinity does not implement here
    (e.g. lasttoken or max), so the caller can warn instead of guessing.
    """
    modules = _read_model_json(model_name_or_path, "modules.json", revision)
    if not modules:
        return None
    pooling_dir = next(
        (
            module.get("path", "")
            for module in modules
            if module.get("type", "").endswith("models.Pooling")
        ),
        None,
    )
    if not pooling_dir:
        return None
    config = _read_model_json(model_name_or_path, f"{pooling_dir}/config.json", revision)
    if not config:
        return None
    modes = {
        key[len("pooling_mode_") :].removesuffix("_tokens").removesuffix("_token")
        for key, value in config.items()
        if key.startswith("pooling_mode_") and value is True
    }
    # the compact form, e.g. {"pooling_mode": "mean"}, also accepted by sentence-transformers
    if isinstance(config.get("pooling_mode"), str):
        modes.add(config["pooling_mode"].removesuffix("_tokens").removesuffix("_token"))
    if modes == {"mean"}:
        return PoolingMethod.mean
    if modes == {"cls"}:
        return PoolingMethod.cls
    logger.warning(
        f"{model_name_or_path} uses sentence-transformers pooling {sorted(modes)}, which "
        "is not supported by this engine. Falling back to cls pooling."
    )
    return None


def select_pooling(
    model_name_or_path: Union[str, Path],
    pooling_method: PoolingMethod,
    revision: Optional[str] = None,
) -> Callable[..., np.ndarray]:
    """Pick the pooling function. `auto` follows the model's sentence-transformers config,
    and falls back to cls pooling when the model has none."""
    if pooling_method == PoolingMethod.auto:
        pooling_method = (
            sentence_transformers_pooling(model_name_or_path, revision) or PoolingMethod.cls
        )
        logger.info(f"Resolved pooling_method=auto to {pooling_method.value} pooling")
    return mean_pooling if pooling_method == PoolingMethod.mean else cls_token_pooling


def normalize(input_array, p=2, dim=1, eps=1e-12):
    # Calculate the Lp norm along the specified dimension
    norm = np.linalg.norm(input_array, ord=p, axis=dim, keepdims=True)
    norm = np.maximum(norm, eps)  # Avoid division by zero
    normalized_array = input_array / norm
    return normalized_array


def device_to_onnx(device: Device) -> str:
    CHECK_ONNXRUNTIME.mark_required()
    available = ort.get_available_providers()

    if device == Device.cpu:
        if "OpenVINOExecutionProvider" in available:
            return "OpenVINOExecutionProvider"
        return "CPUExecutionProvider"
    elif device == Device.cuda:
        if "ROCMExecutionProvider" in available:
            return "ROCMExecutionProvider"
        elif "MIGraphXExecutionProvider" in available:
            return "MIGraphXExecutionProvider"
        return "CUDAExecutionProvider"
    elif device == Device.mps:
        return "CoreMLExecutionProvider"
    elif device == Device.tensorrt:
        return "TensorrtExecutionProvider"
    elif device is None or device == Device.auto:
        if "TensorrtExecutionProvider" in available:
            return "TensorrtExecutionProvider"
        elif "CUDAExecutionProvider" in available:
            return "CUDAExecutionProvider"
        elif "MIGraphXExecutionProvider" in available:
            return "MIGraphXExecutionProvider"  # swapped order of ROCM and MIGraphX
        elif "ROCMExecutionProvider" in available:
            return "ROCMExecutionProvider"
        elif "CoreMLExecutionProvider" in available:
            return "CoreMLExecutionProvider"
        elif "OpenVINOExecutionProvider" in available:
            return "OpenVINOExecutionProvider"
        else:
            return "CPUExecutionProvider"
    else:
        raise ValueError(f"Unknown device {device}")


def optimize_model(
    model_name_or_path: Union[str, Path],
    model_class: "ORTModel",
    execution_provider: str,
    file_name: str,
    optimize_model=False,
    revision: Optional[str] = None,
    trust_remote_code: bool = True,
) -> "OptimizedModel":
    """
    Optimizes, and then loads the model to work best with the execution provider.

    Args:
        model_name_or_path (Union[str, Path]): The model name or path
        model_class (ORTModel): The model class to use, e.g. ORTModelForSequenceClassification
        execution_provider (str): The execution provider to use, e.g. "CUDAExecutionProvider"
        file_name (str): The onnx file name to use, e.g. "model.onnx"
        optimize_model (bool, optional): Whether to optimize the model. Defaults to False.
        revision (Optional[str], optional): The revision to use. Defaults to None.
        trust_remote_code (bool, optional): Whether to trust the remote code. Defaults to True.
    """

    onnx_path = Path(file_name)
    if onnx_path.is_absolute():
        onnx_path = onnx_path.relative_to(Path(model_name_or_path).absolute())
    elif Path(model_name_or_path).is_dir() and onnx_path.is_relative_to(model_name_or_path):
        onnx_path = onnx_path.relative_to(model_name_or_path)
    subfolder = onnx_path.parent.as_posix() if onnx_path.parent != Path(".") else ""

    ## If there is no need for optimization
    if execution_provider == "TensorrtExecutionProvider":
        return model_class.from_pretrained(
            model_name_or_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            provider=execution_provider,
            file_name=onnx_path.name,
            subfolder=subfolder,
            provider_options={
                "trt_fp16_enable": True,
                "trt_layer_norm_fp32_fallback": True,
                "trt_cuda_graph_enable": True,  # helps small layers
                "trt_builder_optimization_level": 3,  # select between 3-5
                # int8, not working, needs calibration table.
                # "trt_int8_use_native_calibration_table": True,
                # "trt_int8_enable": "quantize" in file_name,
            },
        )

    elif execution_provider in ["ROCMExecutionProvider", "MIGraphXExecutionProvider"]:
        CHECK_OPTIMUM_AMD.mark_required()
        return model_class.from_pretrained(
            model_name_or_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            provider=execution_provider,
            file_name=onnx_path.name,
            subfolder=subfolder,
        )

    ## path to find if model has been optimized
    CHECK_ONNXRUNTIME.mark_required()
    path_folder = (
        Path(HUGGINGFACE_HUB_CACHE) / "infinity_onnx" / execution_provider / model_name_or_path
    )
    OPTIMIZED_SUFFIX = "_optimized.onnx"
    files_optimized = list(path_folder.glob(f"**/*{OPTIMIZED_SUFFIX}"))

    logger.info(f"files_optimized: {files_optimized}")
    if files_optimized and optimize_model:
        file_optimized = files_optimized[-1]
        logger.info(f"Optimized model found at {file_optimized}, skipping optimization")
        return model_class.from_pretrained(
            file_optimized.parent.as_posix(),
            revision=revision,
            trust_remote_code=trust_remote_code,
            provider=execution_provider,
            file_name=file_optimized.name,
        )

    unoptimized_model = model_class.from_pretrained(
        model_name_or_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
        provider=execution_provider,
        file_name=onnx_path.name,
        subfolder=subfolder,
    )
    if not optimize_model or execution_provider == "TensorrtExecutionProvider":
        return unoptimized_model
    try:
        logger.info("Optimizing model")

        optimizer = ORTOptimizer.from_pretrained(unoptimized_model)

        is_gpu = not (
            "cpu" in execution_provider.lower() or "openvino" in execution_provider.lower()
        )
        optimization_config = OptimizationConfig(
            optimization_level=99,
            enable_transformers_specific_optimizations=True,
            optimize_for_gpu=is_gpu,
            fp16=is_gpu,
            # enable_gelu_approximation=True,
            # enable_gemm_fast_gelu_fusion=True, # might not work
        )

        optimized_model_path = optimizer.optimize(
            optimization_config=optimization_config,
            save_dir=path_folder.as_posix(),
            # if larger than 2gb use external data format
            one_external_file=True,
        )

        model = model_class.from_pretrained(
            optimized_model_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            provider=execution_provider,
            file_name=Path(file_name).name.replace(".onnx", OPTIMIZED_SUFFIX),
        )
    except Exception as e:
        logger.warning(f"Optimization failed with {e}. Going to use the unoptimized model.")
        model = unoptimized_model

    return model


def _list_all_repo_files(
    model_name_or_path: str,
    revision: Union[str, None] = None,
    use_auth_token: Union[bool, str] = True,
):
    if not Path(model_name_or_path).exists():
        if isinstance(use_auth_token, bool):
            token = get_token()
        else:
            token = use_auth_token
        return list(
            map(
                Path,
                HfApi().list_repo_files(model_name_or_path, revision=revision, token=token),
            )
        )
    else:
        return list(Path(model_name_or_path).glob("**/*"))


def get_onnx_files(
    *,
    model_name_or_path: str,
    revision: Union[str, None] = None,
    use_auth_token: Union[bool, str] = True,
    prefer_quantized=False,
) -> Path:
    """gets the onnx files from the repo"""
    repo_files = _list_all_repo_files(
        model_name_or_path=model_name_or_path,
        revision=revision,
        use_auth_token=use_auth_token,
    )
    pattern = "**.onnx"
    onnx_files = [p for p in repo_files if p.match(pattern)]

    prefered_regex = "quantize" if prefer_quantized else "model.onnx"
    prefered_onnx = [f for f in onnx_files if prefered_regex in f.name]
    if len(onnx_files) > 1:
        logger.info(f"Found {len(onnx_files)} onnx files: {onnx_files}")
        if prefered_onnx:
            onnx_files = prefered_onnx
        onnx_file = onnx_files[-1]
        logger.info(f"Using {onnx_file} as the model")
        return onnx_file
    elif len(onnx_files) == 1:
        return onnx_files[0]
    else:
        raise ValueError(f"No onnx files found for {model_name_or_path} and revision {revision}")
