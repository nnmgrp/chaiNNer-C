from __future__ import annotations

from enum import Enum
from importlib.util import find_spec

import numpy as np
import torch

from api import NodeContext
from nodes.groups import Condition, if_group
from nodes.impl.pytorch.resource_cache import allow_model_reuse
from nodes.impl.pytorch.rfmsr import (
    ensure_rfmsr_trt_engine,
    resolve_rfmsr_paths,
    restore_rfmsr_trt,
    upscale_rfmsr_pytorch,
)
from nodes.impl.pytorch.utils import safe_cuda_cache_empty
from nodes.impl.pytorch.vosr2 import (
    VosrColorCorrection,
    VosrMemoryMode,
    prepare_image,
)
from nodes.impl.pytorch.vosr2_cache import release_bundle
from nodes.impl.pytorch.vosr2_download import ensure_face_model
from nodes.impl.pytorch.vosr2_memory import vram_budget
from nodes.impl.pytorch.vosr2_scene import WindowPlan
from nodes.impl.pytorch.vosr2_texture import Grain, restore_with_texture
from nodes.impl.pytorch.vosr2_trt_pipeline import (
    lease_full_session,
    release_full_session,
)
from nodes.impl.pytorch.vosr2_trt_restore import LOW_MEMORY, LatentStatistics
from nodes.properties.inputs import (
    BoolInput,
    EnumInput,
    ImageInput,
    NumberInput,
    SeedInput,
    SliderInput,
)
from nodes.properties.outputs import ImageOutput
from nodes.utils.seed import Seed

from ...settings import get_settings
from .. import processing_group


class RfmsrBackend(Enum):
    TENSORRT = "tensorrt"
    PYTORCH = "pytorch"


class RfmsrBuildEffort(Enum):
    """TensorRT build effort (0-5). Build time, not output precision."""

    FAST = 1
    DEFAULT = 3
    THOROUGH = 5


BACKEND_INPUT_ID = 7


@processing_group.register(
    schema_id="chainner:pytorch:upscale_image_rfmsr",
    name="Upscale Image (RFMSR)",
    description=[
        "Upscales an RGB image using RFMSR 1.4B (Residual Flow Matching Super-Resolution).",
        "Place rfmsr_os.safetensors (for 1-step TensorRT/PyTorch) or rfmsr.safetensors (for multi-step) into <storage_dir>/rfmsr-model/.",
    ],
    icon="PyTorch",
    inputs=[
        ImageInput(channels=3),
        NumberInput("Scale", min=1, max=8, default=4, unit="x"),
        if_group(Condition.enum(BACKEND_INPUT_ID, RfmsrBackend.PYTORCH))(
            NumberInput("Steps", min=1, max=28, default=1).with_docs(
                "Only used by the PyTorch backend: values > 1 run multi-step Euler "
                "integration with rfmsr.safetensors. TensorRT is one-step (Steps = 1).",
                hint=True,
            )
        ),
        SliderInput(
            "Sigma", min=0.0, max=2.0, default=1.0, precision=2, step=0.05
        ).with_docs(
            "Initial noise scale added to the LR latent (x_1 = z_lr + sigma * noise). Lower values (0.5-0.8) preserve cleaner line-art on scanned comics.",
            hint=True,
        ),
        SeedInput(),
        EnumInput(
            VosrColorCorrection,
            "Color Correction",
            default=VosrColorCorrection.WAVELET,
            option_labels={VosrColorCorrection.ADAIN: "AdaIN"},
        ),
        EnumInput(
            VosrMemoryMode,
            "GPU Memory",
            default=VosrMemoryMode.DEFAULT,
            option_labels={VosrMemoryMode.LOW: "Low (under 7 GB)"},
        ),
        EnumInput(
            RfmsrBackend,
            "Backend",
            default=RfmsrBackend.TENSORRT,
            option_labels={
                RfmsrBackend.TENSORRT: "TensorRT",
                RfmsrBackend.PYTORCH: "PyTorch",
            },
        ).with_id(BACKEND_INPUT_ID),
        BoolInput("Texture Fix", default=True),
        if_group(Condition.enum(BACKEND_INPUT_ID, RfmsrBackend.TENSORRT))(
            EnumInput(
                RfmsrBuildEffort,
                "TRT Build Effort",
                default=RfmsrBuildEffort.DEFAULT,
                option_labels={
                    RfmsrBuildEffort.FAST: "Fast (shorter build)",
                    RfmsrBuildEffort.DEFAULT: "Default",
                    RfmsrBuildEffort.THOROUGH: "Thorough (longer build)",
                },
            ).with_docs(
                "TensorRT build-time search effort (levels 1/3/5). It changes how "
                "long the first engine build takes, not the precision of the output. "
                "Changing it rebuilds the engine cache.",
                hint=True,
            )
        ),
    ],
    outputs=[
        ImageOutput(
            image_type="Image { width: Input0.width * Input1, height: Input0.height * Input1 }",
            channels=3,
        )
    ],
    limited_to_8bpc=True,
    node_context=True,
)
def upscale_image_rfmsr_node(
    context: NodeContext,
    img: np.ndarray,
    scale: int,
    steps: int,
    sigma: float,
    seed: Seed,
    color: VosrColorCorrection,
    memory: VosrMemoryMode,
    backend: RfmsrBackend,
    texture: bool,
    build_effort: RfmsrBuildEffort,
) -> np.ndarray:
    settings = get_settings(context)
    device = settings.device

    if backend == RfmsrBackend.TENSORRT:
        # Steps is hidden for this backend: the BF16 engine has t=1 baked in.
        steps = 1
        if device.type != "cuda" or torch.version.hip:
            raise ValueError("TensorRT requires an NVIDIA GPU.")
        if find_spec("tensorrt") is None:
            raise ValueError("TensorRT package is not installed.")

    if device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("RFMSR 1.4B requires a GPU with BF16 support.")

    vosr_paths, rfmsr_ckpt = resolve_rfmsr_paths(context, steps)
    faces = ensure_face_model(context)
    windows = WindowPlan(faces)
    windows.begin_frame(img)
    grain = Grain(seed.to_u32()) if texture else None
    reuse = allow_model_reuse(
        device.type, settings.budget_limit, settings.force_cache_wipe
    )

    image, reference = prepare_image(img, scale)
    context.add_cleanup(
        safe_cuda_cache_empty, after="node" if settings.force_cache_wipe else "chain"
    )

    if backend == RfmsrBackend.TENSORRT:
        engine = ensure_rfmsr_trt_engine(
            context, vosr_paths, rfmsr_ckpt, device, build_effort=build_effort.value
        )
        low = LOW_MEMORY if memory == VosrMemoryMode.LOW else None
        with lease_full_session(context, engine, device, reuse=reuse) as session:
            release_bundle(context.node_id)
            statistics = LatentStatistics.load(vosr_paths)
            with vram_budget(
                device,
                memory,
                context,
                settings.budget_limit,
                prepare=lambda: session.prepare(None if low is None else low.reserve),
            ) as check:
                return restore_with_texture(
                    lambda: restore_rfmsr_trt(
                        statistics,
                        image,
                        reference,
                        seed.to_u32(),
                        sigma,
                        color,
                        context,
                        check,
                        session,
                        windows=windows,
                        low=low,
                    ),
                    img,
                    scale,
                    grain,
                    check,
                    device,
                )

    release_full_session(context.node_id)
    # The PyTorch path tiles from `reference` and builds each tile tensor itself;
    # do not keep a full-size CHW float32 copy of a 10K output in RAM.
    del image
    return restore_with_texture(
        lambda: upscale_rfmsr_pytorch(
            vosr_paths,
            rfmsr_ckpt,
            None,
            reference,
            device,
            seed.to_u32(),
            steps,
            sigma,
            memory,
            color,
            context,
            reuse,
            context.node_id,
            windows=windows,
        ),
        img,
        scale,
        grain,
        context.suspend,
        device,
    )
