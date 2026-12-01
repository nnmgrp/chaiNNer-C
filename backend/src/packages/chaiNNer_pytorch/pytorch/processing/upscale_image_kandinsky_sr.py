"""Kandinsky ImageSR 2.0 (GGUF Q8) node for PyTorch processing.

Unsupported GGUF schemas: Q3/Q4/Q5/Q6 builds from Abiray/Kandinsky-ImageSR-2.0-GGUF
and realrebelai/KandinskyImageSR_GGUFs use a different ComfyUI-specific schema
(general.architecture = kandinsky-imagesr2, key kandinsky_imagesr2_config,
modulation_table, 19 timesteps) and cannot be loaded by Diffusers.
"""

from __future__ import annotations

from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sanic.log import logger

from api import NodeContext
from nodes.impl.pytorch.kandinsky_sr_cache import lease_pipeline
from nodes.impl.pytorch.resource_cache import allow_model_reuse
from nodes.impl.pytorch.utils import safe_cuda_cache_empty
from nodes.properties.inputs import DirectoryInput, EnumInput, ImageInput, NumberInput
from nodes.properties.outputs import ImageOutput

from ...settings import get_settings
from .. import processing_group

INSTALL_HINT = (
    'python.exe -m pip install "kandinsky-image-sr[gguf] @ '
    "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/main/python/"
    'kandinsky_image_sr-1.1.1-py3-none-any.whl"'
)


class KandinskyScale(Enum):
    X1 = 1
    X2 = 2
    X4 = 4


def _require_packages() -> None:
    missing = [
        pkg
        for pkg in ("kandinsky_image_sr", "diffusers", "gguf")
        if find_spec(pkg) is None
    ]
    if missing:
        raise ValueError(
            f"Kandinsky ImageSR requires missing packages: {', '.join(missing)}. "
            f"Install them with: {INSTALL_HINT}"
        )


def _find_gguf(bundle: Path) -> Path:
    found = sorted(
        {
            p.resolve()
            for folder in (bundle, bundle / "transformer")
            if folder.is_dir()
            for p in folder.glob("*.gguf")
            if p.is_file()
        }
    )
    if len(found) != 1:
        names = [p.name for p in found]
        raise ValueError(
            f"Expected exactly one .gguf file in {bundle}, found {len(found)}: {names}"
        )
    return found[0]


def _check_bundle(bundle: Path) -> Path:
    missing = [
        str(p)
        for p in (
            bundle / "model_index.json",
            bundle / "transformer" / "config.json",
            bundle / "vae" / "config.json",
        )
        if not p.is_file()
    ]
    vae_dir = bundle / "vae"
    vae_weights = (
        [
            p
            for pattern in ("*.safetensors", "*.bin")
            for p in vae_dir.glob(pattern)
            if p.is_file()
        ]
        if vae_dir.is_dir()
        else []
    )
    if not vae_weights:
        missing.append(str(vae_dir / "*.safetensors | *.bin"))
    if missing:
        raise ValueError(
            f"Incomplete Kandinsky ImageSR bundle at {bundle}; missing: {', '.join(missing)}"
        )
    return _find_gguf(bundle)


@processing_group.register(
    schema_id="chainner:pytorch:upscale_image_kandinsky_sr",
    name="Upscale Image (Kandinsky ImageSR)",
    description=[
        "Enhances (1x) or upscales (2x, 4x) an RGB image using a local Kandinsky ImageSR 2.0 GGUF bundle (4B single-step DiT, prompt-free).",
        "Point Model Bundle to a local copy of kandinskylab/Kandinsky-ImageSR-2.0-GGUF containing model_index.json, transformer/config.json, vae/ (config + weights) and exactly one *.gguf (Q8_0 ~4.24 GB; BF16 reference is ~9.55 GiB). Q3-Q6 GGUF variants from Abiray or Rebel AI use a ComfyUI-only schema and are not supported.",
        "Tiling (1024 px output tiles, 25% overlap, Hann blending) is handled inside the pipeline; inputs smaller than a tile are padded internally. Minimum tested library version: kandinsky-image-sr 1.1.1 (install manually with [gguf] extra).",
        "Reference H100 numbers: x4 peak VRAM is 5.92 GiB with compiled DiT/VAE decoder and FlashAttention-3 (eager VAE decode adds ~1.9 GiB) and 4.25 s vs 4.04 s for BF16 compiled; Q8 scores 49.17 dB vs BF16 eager reference (compared to 50.79 dB for compiled BF16).",
        "Fine text and thin strokes may be hallucinated or altered; for book scans, 1x with illustration masking is recommended.",
    ],
    icon="PyTorch",
    node_context=True,
    limited_to_8bpc=True,
    inputs=[
        ImageInput(channels=3),
        DirectoryInput("Model Bundle", must_exist=True),
        EnumInput(
            KandinskyScale,
            "Scale",
            default=KandinskyScale.X1,
            option_labels={
                KandinskyScale.X1: "1x",
                KandinskyScale.X2: "2x",
                KandinskyScale.X4: "4x",
            },
        ),
        NumberInput("Creativity", min=0, max=8, default=4),
    ],
    outputs=[
        ImageOutput(
            image_type="""
                let scale = match Input2 {
                    KandinskyScale::X1 => 1,
                    KandinskyScale::X2 => 2,
                    KandinskyScale::X4 => 4,
                };
                Image { width: Input0.width * scale, height: Input0.height * scale }
            """,
            channels=3,
        )
    ],
)
def upscale_image_kandinsky_sr_node(
    context: NodeContext,
    img: np.ndarray,
    bundle_dir: Path,
    scale: KandinskyScale,
    creativity: int,
) -> np.ndarray:
    _require_packages()

    settings = get_settings(context)
    device = settings.device

    if device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(
                    "Kandinsky ImageSR requires a GPU with hardware BF16 support (Ampere or newer)."
                )
    elif device.type == "cpu":
        logger.warning(
            "Kandinsky ImageSR on CPU dequantizes 50 blocks per tile in bfloat16; expect minutes per run."
        )
    else:
        logger.warning(
            "Kandinsky ImageSR on %s runs without CUDA BF16 acceleration and may be slow or unsupported.",
            device.type,
        )

    bundle = Path(bundle_dir).resolve()
    weights = _check_bundle(bundle)
    key = (str(bundle), str(weights), str(device))
    reuse = allow_model_reuse(
        device.type, settings.budget_limit, settings.force_cache_wipe
    )
    context.add_cleanup(
        safe_cuda_cache_empty,
        after="node" if settings.force_cache_wipe else "chain",
    )

    def load() -> Any:
        from kandinsky_image_sr.quantization import load_quantized_pipeline

        logger.info("Loading Kandinsky ImageSR: %s", weights)
        return load_quantized_pipeline(str(bundle), str(weights), str(device))

    with lease_pipeline(context, key, load, reuse=reuse) as pipe:
        # chaiNNer images are BGR float32 [0, 1]; pipeline expects RGB float32 [0, 1].
        rgb = np.ascontiguousarray(np.clip(img[:, :, ::-1], 0.0, 1.0), dtype=np.float32)
        result = pipe(
            rgb,
            upscale_factor=int(scale.value),
            creativity=int(creativity),
            output_type="np",
        )
        out = np.asarray(result.images[0], dtype=np.float32)
        if out.ndim == 4:
            out = out[0]
        return np.ascontiguousarray(np.clip(out[:, :, ::-1], 0.0, 1.0))
