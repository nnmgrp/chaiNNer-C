"""RFMSR 1.4B (Residual Flow Matching SR) backend for chaiNNer-C."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import sys
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch

    from api import NodeContext, Progress
    from nodes.impl.pytorch.vosr2 import (
        BundlePaths,
        VosrColorCorrection,
        VosrMemoryMode,
    )
    from nodes.impl.pytorch.vosr2_scene import WindowPlan
    from nodes.impl.pytorch.vosr2_trt_pipeline import FullSession
    from nodes.impl.pytorch.vosr2_trt_restore import LatentStatistics, LowMemory
    from vendor.vosr2.lightningdit import LightningDiT


# Pinned 1.4B checkpoints: the LFS OIDs are their SHA-256 digests. Only the
# checkpoint a run needs is fetched; the other stays optional.
RFMSR_HOST = "https://huggingface.co/frozen2001/RFMSR/resolve/main/ckpts/RFMSR_1.4B/"
RFMSR_FILES = {
    "rfmsr_os.safetensors": {
        "size": 5_576_388_824,
        "sha256": "81ee30d6384e698df4fd7e2e5205a1c3579d4fced93928516f8b09295878b9b6",
        "url": RFMSR_HOST + "rfmsr_os.safetensors",
    },
    "rfmsr.safetensors": {
        "size": 5_576_388_824,
        "sha256": "b8424b015c6e892c7267afa3a93a1f5f3152741c99ab4e66914d6d954939d969",
        "url": RFMSR_HOST + "rfmsr.safetensors",
    },
}
# Room for the BF16 engine set next to the downloaded weights.
RFMSR_ENGINE_RESERVE = 3_000_000_000


def _onnx_cache_complete(directory: Path) -> bool:
    """All stage graphs, including the two split DiT stages, were exported and marked."""
    from nodes.impl.pytorch.vosr2_trt_models import STAGES

    return directory.is_dir() and all(
        (directory / f"{name}.onnx").is_file()
        and (directory / f"{name}.done").is_file()
        for name in STAGES
    )


def _mark_onnx_stage(directory: Path, name: str) -> None:
    """Publish a stage's done marker only after its graph and external data are on disk."""
    target = directory / f"{name}.done"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text("done", encoding="ascii")
    os.replace(temporary, target)


def _ensure_onnx_stages(
    context: NodeContext,
    onnx_shared: Path,
    onnx_dit: Path,
    vosr_paths: BundlePaths,
    rfmsr_ckpt: Path,
    device: torch.device,
) -> None:
    """Export every missing ONNX stage in a fresh short-lived subprocess.

    A process exit returns all of PyTorch's CPU allocator memory to the OS, so a
    heavy DiT export cannot fragment the heap for the following VAE stages.
    """
    from nodes.impl.pytorch.vosr2_engine_cache import compile_worker
    from nodes.impl.pytorch.vosr2_trt_models import STAGES

    onnx_shared.mkdir(parents=True, exist_ok=True)
    onnx_dit.mkdir(parents=True, exist_ok=True)
    workers = onnx_shared / ".workers"
    workers.mkdir(parents=True, exist_ok=True)

    for name in STAGES:
        target = onnx_dit if name in ("dit", "dit_kv", "dit_cached") else onnx_shared
        if name == "dit":
            if (target / "dit_kv.done").is_file() and (
                target / "dit_cached.done"
            ).is_file():
                continue
        elif (target / f"{name}.done").is_file():
            continue
        directory = workers / name
        directory.mkdir(parents=True, exist_ok=True)
        compile_worker(
            context,
            Path(__file__),
            rfmsr_ckpt,
            directory,
            device,
            label=f"RFMSR ONNX {name}",
            limit=1800,
            arguments=(
                str(vosr_paths.root),
                "1",
                str(onnx_shared),
                str(onnx_dit),
                name,
                "export",
            ),
        )


def load_rfmsr_dit_weights(model: LightningDiT, path: Path, dtype: torch.dtype) -> None:
    """Stream RFMSR safetensors into LightningDiT tensor-by-tensor (avoids 2x RAM spike)."""
    from safetensors import safe_open

    if not path.is_file():
        raise ValueError(
            f"Missing RFMSR checkpoint: {path}. Place rfmsr_os.safetensors (or rfmsr.safetensors) there."
        )
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        state = {
            (k[4:] if k.startswith("dit.") else k): checkpoint.get_tensor(k).to(
                dtype=dtype
            )
            for k in checkpoint.keys()
            if k != "ema_scale"
        }
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().requires_grad_(False)


class RfmsrBundle:
    """Drop-in replacement for VosrBundle reusing VOSR2's Qwen 2D VAE and DINOv2."""

    def __init__(
        self,
        vosr_paths: BundlePaths,
        rfmsr_ckpt: Path,
        dtype: torch.dtype,
        progress: Progress,
        *,
        keep_cpu_weights: bool = False,
    ):
        import torch

        from nodes.impl.pytorch.vosr2 import load_weights, read_configs
        from vendor.vosr2.dinov2 import build_dinov2_vitl14
        from vendor.vosr2.lightningdit import LightningDiT
        from vendor.vosr2.qwenimage_vae2d import AutoencoderKLQwenImage2D

        _, config = read_configs(vosr_paths)
        self.dtype = dtype
        with torch.inference_mode(False), torch.device("meta"):
            self.dit = LightningDiT(
                input_size=64,
                patch_size=2,
                in_channels=32,
                out_channels=16,
                hidden_size=1536,
                depth=36,
                num_heads=24,
                mlp_ratio=4,
                use_qknorm=True,
                use_swiglu=True,
                use_rope=True,
                use_rmsnorm=True,
                z_dims=1024,
                encdim_ratio=3,
            )
            self.vae = AutoencoderKLQwenImage2D.from_config_dict(config)
            self.dino = build_dinov2_vitl14()

        progress.suspend()
        load_weights(self.vae, vosr_paths.vae, torch.float32)
        progress.suspend()
        load_weights(self.dino, vosr_paths.dino, dtype)
        progress.suspend()
        load_rfmsr_dit_weights(self.dit, rfmsr_ckpt, dtype)

        self.mean = torch.tensor(config["latents_mean"]).view(1, 16, 1, 1)
        self.std = torch.tensor(config["latents_std"]).view(1, 16, 1, 1)
        self._cpu_weights = (
            {
                model: {
                    name: tensor.detach() for name, tensor in model.state_dict().items()
                }
                for model in (self.vae, self.dino, self.dit)
            }
            if keep_cpu_weights
            else {}
        )

    def offload_model(self, model: torch.nn.Module) -> None:
        state = self._cpu_weights.get(model)
        if state is None:
            model.cpu()
        elif any(tensor.device.type != "cpu" for tensor in model.parameters()):
            model.load_state_dict(state, strict=True, assign=True)

    def offload(self) -> None:
        self.offload_model(self.vae)
        self.offload_model(self.dino)
        self.offload_model(self.dit)


def resolve_rfmsr_paths(context: NodeContext, steps: int) -> tuple[BundlePaths, Path]:
    """Ensure the base VOSR2 bundle and the right pinned RFMSR checkpoint exist."""
    from nodes.impl.pytorch.vosr2_download import (
        ensure_model,
        fetch_files,
        forget_hash,
        stored_hash,
    )

    vosr_paths = ensure_model(context)
    rfmsr_dir = context.storage_dir / "rfmsr-model"
    rfmsr_dir.mkdir(parents=True, exist_ok=True)
    name = "rfmsr_os.safetensors" if steps == 1 else "rfmsr.safetensors"
    fetch_files(
        context,
        rfmsr_dir,
        {name: RFMSR_FILES[name]},
        lambda path: stored_hash(path, rfmsr_dir),
        lambda path: forget_hash(path, rfmsr_dir),
        "the RFMSR model",
        RFMSR_ENGINE_RESERVE,
    )
    return vosr_paths, rfmsr_dir / name


def ensure_rfmsr_trt_engine(
    context: NodeContext,
    vosr_paths: BundlePaths,
    rfmsr_ckpt: Path,
    device: torch.device,
    build_effort: int = 3,
) -> Path:
    """Compile and cache BF16 TensorRT engines for 1-step RFMSR (rfmsr_os)."""
    import inspect

    import onnx
    import torch

    from nodes.impl.pytorch.vosr2 import read_configs
    from nodes.impl.pytorch.vosr2_engine_cache import (
        cache_identity,
        cache_lock,
        compile_worker,
        ensure_engine_set,
        file_hash,
        identity_key,
        remove_unused_sets,
    )
    from nodes.impl.pytorch.vosr2_trt_models import STAGES, profiles
    from nodes.impl.pytorch.vosr2_trt_plugin import plugin_path

    read_configs(vosr_paths)
    root = context.storage_dir / "rfmsr-tensorrt-bf16"
    root.mkdir(parents=True, exist_ok=True)
    with cache_lock(root / "compile.lock", context):
        identity = cache_identity(device)
        identity.update(
            format=1,
            model="rfmsr-1.4b-onestep",
            rfmsr_sha256=file_hash(rfmsr_ckpt),
            vae_sha256=file_hash(vosr_paths.vae),
            dino_sha256=file_hash(vosr_paths.dino),
            plugin_sha256=file_hash(plugin_path()),
            stages={name: profiles(name) for name in STAGES},
            builder_sha256=file_hash(Path(__file__)),
            builder_optimization_level=build_effort,
        )
        identity = json.loads(json.dumps(identity))

        # Graph code plus exporter versions decide the ONNX bytes. The GPU, TRT
        # version and build effort must NOT invalidate an exported graph.
        graph_versions = {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
        }
        graph_code = {
            "models": file_hash(Path(__file__).with_name("vosr2_trt_models.py")),
            "rewrite": file_hash(Path(__file__).with_name("vosr2_trt_rewrite.py")),
            "export": hashlib.sha256(
                inspect.getsource(_build_worker_main).encode("utf-8")
            ).hexdigest(),
        }
        shared_identity = {
            "format": 1,
            "kind": "shared",
            "vae_sha256": identity["vae_sha256"],
            "dino_sha256": identity["dino_sha256"],
            "stages": identity["stages"],
            **graph_code,
            **graph_versions,
        }
        dit_identity = {
            "format": 1,
            "kind": "dit",
            "rfmsr_sha256": identity["rfmsr_sha256"],
            "stages": {
                name: profiles(name) for name in ("dit", "dit_kv", "dit_cached")
            },
            **graph_code,
            **graph_versions,
        }
        onnx_shared = root / f"onnx-shared-{identity_key(shared_identity)}"
        onnx_dit = root / f"onnx-dit-{identity_key(dit_identity)}"
        for directory, manifest_identity in (
            (onnx_shared, shared_identity),
            (onnx_dit, dit_identity),
        ):
            directory.mkdir(parents=True, exist_ok=True)
            marker = directory / "manifest.json"
            if not marker.is_file():
                temporary = marker.with_name(marker.name + ".tmp")
                temporary.write_text(
                    json.dumps(manifest_identity, sort_keys=True, indent=2),
                    encoding="utf-8",
                )
                os.replace(temporary, marker)
            try:
                (directory / "last-used").touch()
            except OSError:
                pass

        _ensure_onnx_stages(
            context, onnx_shared, onnx_dit, vosr_paths, rfmsr_ckpt, device
        )
        engine = ensure_engine_set(
            context,
            root,
            identity,
            "RFMSR BF16",
            lambda directory: compile_worker(
                context,
                Path(__file__),
                rfmsr_ckpt,
                directory,
                device,
                label="RFMSR TensorRT",
                # The full build is export-free now: only 10 engine compilations.
                limit=21600,
                arguments=(
                    str(vosr_paths.root),
                    str(build_effort),
                    str(onnx_shared),
                    str(onnx_dit),
                ),
            ),
        )
        remove_unused_sets(root, engine, identity)
        return engine


# ---------------------------------------------------------------------------
# TensorRT 1-step restoration (t = 1 -> 0, x_1 = z_lr + sigma * noise)
# ---------------------------------------------------------------------------


def restore_rfmsr_trt(
    statistics: LatentStatistics,
    image: torch.Tensor,
    reference: np.ndarray,
    seed: int,
    sigma: float,
    color: VosrColorCorrection,
    progress: Progress,
    check: Callable[[], None],
    session: FullSession,
    windows: WindowPlan | None = None,
    low: LowMemory | None = None,
) -> np.ndarray:
    import numpy as np
    import torch

    from nodes.impl.pytorch.vosr2_trt_models import profiles
    from nodes.impl.tensorrt.tiling import ShapeBounds, tile_starts, tiled_upscale

    with torch.inference_mode():
        minimum, _, maximum = profiles("encoder_pre")["x"]
        if low is not None:
            maximum = (*maximum[:-2], low.tile, low.tile)
        reserve = None if low is None else low.reserve
        if image.shape[-2] <= maximum[-2] and image.shape[-1] <= maximum[-1]:
            return _restore_rfmsr_trt_tile(
                statistics,
                image,
                reference,
                seed,
                sigma,
                color,
                progress,
                check,
                session,
                windows,
                reserve,
            )

        bounds = ShapeBounds(*minimum[-2:], *maximum[-2:], alignment=16)
        overlap = 64
        count = len(tile_starts(reference.shape[0], bounds.max_h, overlap)) * len(
            tile_starts(reference.shape[1], bounds.max_w, overlap)
        )

        class Runner:
            def __init__(self) -> None:
                self.pending: deque[np.ndarray] = deque()
                self.done = 0

            def submit(self, tile: np.ndarray) -> None:
                check()
                self.pending.append(tile)

            def collect(self, height: int, width: int) -> np.ndarray:
                check()
                tile = self.pending.popleft()
                tensor = torch.from_numpy(
                    np.ascontiguousarray(tile.transpose(2, 0, 1))
                )[None]
                result = _restore_rfmsr_trt_tile(
                    statistics,
                    tensor * 2 - 1,
                    tile,
                    seed,
                    sigma,
                    color,
                    progress.sub_progress(self.done / count, 1 / count),
                    check,
                    session,
                    windows,
                    reserve,
                )
                self.done += 1
                return result[:height, :width]

        return tiled_upscale(reference, 1, bounds, Runner(), overlap=overlap)


def _restore_rfmsr_trt_tile(
    statistics: LatentStatistics,
    image: torch.Tensor,
    reference: np.ndarray,
    seed: int,
    sigma: float,
    color: VosrColorCorrection,
    progress: Progress,
    check: Callable[[], None],
    session: FullSession,
    windows: WindowPlan | None,
    reserve: int | None,
) -> np.ndarray:
    import numpy as np
    import torch
    from torch.nn import functional

    from nodes.impl.pytorch.vosr2 import (
        VosrColorCorrection,
        color_correct,
        gaussian_weights,
    )
    from nodes.impl.pytorch.vosr2_scene import face_feather, pad_image, scene_routing
    from nodes.impl.pytorch.vosr2_trt_execution import BoundedQueue
    from nodes.impl.pytorch.vosr2_trt_restore import FiniteChecks, gpu_colour

    image = pad_image(image)
    session.begin_image(image.shape[-2], image.shape[-1], seed)
    device = session.device
    checks = FiniteChecks()
    with torch.cuda.stream(session.stream):
        check()
        session.activate(check, reserve)
        dino_image = image.to(device)
        latent = checks.add(session.vae("encoder", dino_image, check), "VAE encoding")
        layout, (ay, ax), strengths = scene_routing(image, windows)
        placed = layout.windows
        mean = session.constant("latent_mean", statistics.mean)
        std = session.constant("latent_std", statistics.std)
        latent = (latent - mean) / std
        noise = session.constants.get("noise")
        if noise is None:
            noise = torch.randn(
                latent.shape, generator=torch.Generator(device="cpu").manual_seed(seed)
            ).to(device)
            session.constants["noise"] = noise

        # Residual Flow starting state at t=1.0: x_1 = z_lr + sigma * epsilon
        x_init = latent + sigma * noise
        inputs = torch.cat((latent, x_init), dim=1)
        extra = inputs[:, :, ay // 8 : ay // 8 + 64, ax // 8 : ax // 8 + 8]
        progress.set_progress(0.2)

        dino_mean = session.constant(
            "dino_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        dino_std = session.constant(
            "dino_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        height, width = latent.shape[-2:]
        velocity = torch.zeros_like(latent)
        weights = session.constant("blend_weights", gaussian_weights(64))
        feather = session.constant("face_feather", face_feather())
        covered = np.zeros((height, width), dtype=bool)
        denominator = torch.zeros(
            (1, 1, height, width), dtype=torch.float32, device=device
        )
        for y, x in layout.grid:
            covered[y : y + 64, x : x + 64] = True
            denominator[:, :, y : y + 64, x : x + 64] += weights
        if not covered.all():
            raise RuntimeError("RFMSR window grid did not cover every output pixel.")

        def predict(value: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
            return checks.add(
                session.predict(value, condition).float(), "DiT prediction"
            )[:, :, :, :64]

        queue = BoundedQueue()
        faces = []
        for index, (y, x) in enumerate(placed):
            check()
            session.begin_window()
            source = dino_image[:, :, y * 8 : y * 8 + 512, x * 8 : x * 8 + 512]
            conditioning = functional.interpolate(
                source * 0.5 + 0.5, size=(448, 448), mode="bicubic", align_corners=False
            ).clamp_(0, 1)
            normalized = ((conditioning - dino_mean) / dino_std).float()
            condition = checks.add(session.condition(normalized), "DINO conditioning")
            crop = inputs[:, :, y : y + 64, x : x + 64]
            strength = strengths[index]
            if strength == 0:
                value = predict(crop, condition)
            elif strength == 1:
                value = predict(torch.cat((crop, extra), dim=3), condition)
            else:
                local = predict(crop, condition)
                check()
                value = local.lerp(
                    predict(torch.cat((crop, extra), dim=3), condition), strength
                )
            if index < len(layout.grid):
                velocity[:, :, y : y + 64, x : x + 64] += value * weights
            else:
                faces.append(value.clone())
            progress.set_progress(0.2 + 0.55 * (index + 1) / len(placed))
            queue.advance(check)

        velocity /= denominator
        for (y, x), value in zip(layout.faces, faces, strict=True):
            velocity[:, :, y : y + 64, x : x + 64].lerp_(value, feather)

        # Reverse Euler step t: 1.0 -> 0.0 (dt = -1.0)
        latent = x_init - velocity
        check()
        decoded = checks.add(
            session.vae("decoder", latent * std + mean, check), "VAE decoding"
        )
        checks.validate()
        if color == VosrColorCorrection.WAVELET:
            result = gpu_colour(session, decoded, reference)
        else:
            height, width = reference.shape[:2]
            rgb = (
                decoded.cpu()[0, :, :height, :width].permute(1, 2, 0).numpy() * 0.5
                + 0.5
            )
            result = np.ascontiguousarray(
                color_correct(rgb, reference, color)[:, :, ::-1], dtype=np.float32
            )
        check()
        progress.set_progress(1)
        return result


# ---------------------------------------------------------------------------
# PyTorch 1-step & multi-step Euler integration (t = 1 -> 0)
# ---------------------------------------------------------------------------


def upscale_rfmsr_pytorch(
    vosr_paths: BundlePaths,
    rfmsr_ckpt: Path,
    image: torch.Tensor | None,
    reference: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int,
    sigma: float,
    memory: VosrMemoryMode,
    color: VosrColorCorrection,
    progress: Progress,
    reuse: bool,
    node_id: object,
    windows: WindowPlan | None = None,
) -> np.ndarray:
    """Upscale with an outer tile loop when the output exceeds a safe tile size.

    `image` may be None: the tile runner rebuilds each CHW tensor from `reference`,
    so the caller does not have to keep a full-size 4-byte tensor in RAM.
    """
    import numpy as np
    import torch

    from nodes.impl.pytorch.vosr2 import VosrMemoryMode
    from nodes.impl.tensorrt.tiling import ShapeBounds, tile_starts, tiled_upscale

    with torch.inference_mode():
        tile = 1024 if memory == VosrMemoryMode.LOW else 1536
        bounds = ShapeBounds(512, 512, tile, tile, alignment=16)
        if image is not None and (
            image.shape[-2] <= bounds.max_h and image.shape[-1] <= bounds.max_w
        ):
            return _upscale_rfmsr_pytorch_tile(
                vosr_paths,
                rfmsr_ckpt,
                image,
                reference,
                device,
                seed,
                steps,
                sigma,
                memory,
                color,
                progress,
                reuse,
                node_id,
                windows,
            )

        overlap = 64
        count = len(tile_starts(reference.shape[0], tile, overlap)) * len(
            tile_starts(reference.shape[1], tile, overlap)
        )

        def tile_tensor(rgb: np.ndarray) -> torch.Tensor:
            padded = np.pad(
                rgb,
                ((0, -rgb.shape[0] % 16), (0, -rgb.shape[1] % 16), (0, 0)),
                mode="reflect",
            )
            tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)))[
                None
            ]
            return tensor * 2 - 1

        class Runner:
            def __init__(self) -> None:
                self.pending: deque[np.ndarray] = deque()
                self.done = 0

            def submit(self, tile_rgb: np.ndarray) -> None:
                progress.check_aborted()
                self.pending.append(tile_rgb)

            def collect(self, height: int, width: int) -> np.ndarray:
                progress.check_aborted()
                rgb = self.pending.popleft()
                result = _upscale_rfmsr_pytorch_tile(
                    vosr_paths,
                    rfmsr_ckpt,
                    tile_tensor(rgb),
                    rgb,
                    device,
                    seed,
                    steps,
                    sigma,
                    memory,
                    color,
                    progress.sub_progress(self.done / count, 1 / count),
                    reuse,
                    node_id,
                    windows,
                )
                self.done += 1
                return result[:height, :width]

        return tiled_upscale(
            reference, 1, bounds, Runner(), progress=progress, overlap=overlap
        )


def _upscale_rfmsr_pytorch_tile(
    vosr_paths: BundlePaths,
    rfmsr_ckpt: Path,
    image: torch.Tensor,
    reference: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int,
    sigma: float,
    memory: VosrMemoryMode,
    color: VosrColorCorrection,
    progress: Progress,
    reuse: bool,
    node_id: object,
    windows: WindowPlan | None = None,
) -> np.ndarray:
    import numpy as np
    import torch
    from torch.nn import functional

    from nodes.impl.pytorch.vosr2 import (
        MemoryPlan,
        color_correct,
        finite,
        gaussian_weights,
    )
    from nodes.impl.pytorch.vosr2_cache import _BUNDLES
    from nodes.impl.pytorch.vosr2_memory import vram_budget
    from nodes.impl.pytorch.vosr2_scene import face_feather, pad_image, scene_routing
    from nodes.impl.pytorch.vosr2_streaming import VaeStreamer

    with torch.inference_mode():
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        key = ("rfmsr", str(rfmsr_ckpt), vosr_paths.identity(), str(dtype))

        def create() -> RfmsrBundle:
            return RfmsrBundle(
                vosr_paths, rfmsr_ckpt, dtype, progress, keep_cpu_weights=True
            )

        if reuse:
            ctx = _BUNDLES.use(key, node_id, create)  # type: ignore[arg-type]
        else:
            _BUNDLES.release_node(node_id)  # type: ignore[arg-type]
            ctx = nullcontext(create())  # type: ignore[assignment]

        with ctx as bundle:
            try:
                with vram_budget(device, memory, progress) as check:
                    plan = MemoryPlan.for_mode(memory)
                    padded = pad_image(image)
                    optimized = device.type == "cuda"

                    def streamer() -> VaeStreamer:
                        map_device = torch.device("cpu")
                        if not optimized:
                            return VaeStreamer(
                                device, plan.activation_bytes, check, map_device
                            )
                        total = torch.cuda.get_device_properties(device).total_memory
                        available = total * torch.cuda.get_per_process_memory_fraction(
                            device
                        ) - torch.cuda.memory_allocated(device)
                        required = padded.shape[-2] * padded.shape[-1] * 96 * 4 * 3
                        required += 2 * plan.activation_bytes
                        if required <= available:
                            map_device = device
                        return VaeStreamer(
                            device, plan.activation_bytes, check, map_device
                        )

                    bundle.vae.to(device)
                    stream = streamer()
                    z_lr = finite(
                        stream.encode(padded.to(stream.map_device), bundle.vae).cpu(),
                        "VAE encoding",
                    )
                    z_lr = (z_lr - bundle.mean) / bundle.std
                    bundle.offload_model(bundle.vae)
                    if optimized:
                        torch.cuda.empty_cache()
                    progress.set_progress(0.2)

                    # DINOv2 per-window conditioning
                    layout, (ay, ax), strengths = scene_routing(padded, windows)
                    placed = layout.windows
                    conditions = []
                    try:
                        bundle.dino.to(device)
                        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[
                            None, :, None, None
                        ]
                        std = torch.tensor([0.229, 0.224, 0.225], device=device)[
                            None, :, None, None
                        ]
                        for idx, (y, x) in enumerate(placed):
                            check()
                            crop = padded[
                                :, :, y * 8 : y * 8 + 512, x * 8 : x * 8 + 512
                            ]
                            cond_img = (
                                functional.interpolate(
                                    crop * 0.5 + 0.5,
                                    size=(448, 448),
                                    mode="bicubic",
                                    align_corners=False,
                                )
                                .clamp_(0, 1)
                                .to(device)
                            )
                            norm = ((cond_img - mean) / std).to(bundle.dtype)
                            feat = bundle.dino.forward_intermediate_layer(norm, 17)
                            conditions.append(
                                finite(feat.float().cpu(), "DINO conditioning").to(
                                    bundle.dtype
                                )
                            )
                            progress.set_progress(0.2 + 0.1 * (idx + 1) / len(placed))
                    finally:
                        bundle.offload_model(bundle.dino)
                        if optimized:
                            torch.cuda.empty_cache()

                    # Residual Flow reverse Euler integration: t = 1.0 -> 0.0
                    height, width = z_lr.shape[-2:]
                    noise = torch.randn(
                        z_lr.shape,
                        generator=torch.Generator(device="cpu").manual_seed(seed),
                    )
                    x_curr = z_lr + sigma * noise
                    timesteps = torch.linspace(1.0, 0.0, steps + 1)
                    weights = gaussian_weights(64)
                    feather = face_feather()

                    try:
                        if plan.stream_blocks:
                            for name, module in bundle.dit.named_children():
                                if name != "blocks":
                                    module.to(device)
                        else:
                            bundle.dit.to(device)

                        total_steps = len(timesteps) - 1
                        for step_idx in range(total_steps):
                            t_curr = float(timesteps[step_idx])
                            t_prev = float(timesteps[step_idx + 1])
                            dt = t_prev - t_curr  # negative
                            t_tensor = torch.full(
                                (1,), t_curr, device=device, dtype=bundle.dtype
                            )

                            step_inputs = torch.cat((z_lr, x_curr), dim=1)
                            extra = step_inputs[
                                :, :, ay // 8 : ay // 8 + 64, ax // 8 : ax // 8 + 8
                            ]
                            velocity = torch.zeros_like(z_lr)
                            denominator = torch.zeros(
                                (1, 1, height, width), dtype=torch.float32
                            )
                            faces = []

                            def predict_window(
                                val: torch.Tensor,
                                cond: torch.Tensor,
                                timestep: torch.Tensor = t_tensor,
                            ) -> torch.Tensor:
                                pred = bundle.dit.forward_flexible(
                                    val.to(device=device, dtype=bundle.dtype),
                                    timestep,
                                    z=[cond],
                                    check_cancel=check,
                                    token_chunk=plan.token_chunk,
                                    query_chunk=1024,
                                    stream_blocks=plan.stream_blocks,
                                )
                                return finite(pred.float().cpu(), "DiT prediction")[
                                    :, :, :, :64
                                ]

                            for idx, (y, x) in enumerate(placed):
                                check()
                                crop = step_inputs[:, :, y : y + 64, x : x + 64]
                                strength = strengths[idx]
                                cond = conditions[idx].to(device)
                                if strength == 0:
                                    val = predict_window(crop, cond)
                                elif strength == 1:
                                    val = predict_window(
                                        torch.cat((crop, extra), dim=3), cond
                                    )
                                else:
                                    local = predict_window(crop, cond)
                                    check()
                                    val = local.lerp(
                                        predict_window(
                                            torch.cat((crop, extra), dim=3), cond
                                        ),
                                        strength,
                                    )
                                if idx < len(layout.grid):
                                    velocity[:, :, y : y + 64, x : x + 64] += (
                                        val * weights
                                    )
                                    denominator[:, :, y : y + 64, x : x + 64] += weights
                                else:
                                    faces.append(val)

                                frac = (
                                    step_idx + (idx + 1) / len(placed)
                                ) / total_steps
                                progress.set_progress(0.3 + 0.5 * frac)

                            velocity /= denominator
                            for (y, x), val in zip(layout.faces, faces, strict=True):
                                velocity[:, :, y : y + 64, x : x + 64].lerp_(
                                    val, feather
                                )

                            x_curr = x_curr + dt * velocity
                    finally:
                        bundle.offload_model(bundle.dit)
                        if optimized:
                            torch.cuda.empty_cache()

                    check()
                    denormalized = x_curr * bundle.std + bundle.mean
                    bundle.vae.to(device)
                    stream = streamer()
                    decoded = finite(
                        stream.decode(
                            denormalized.to(stream.map_device), bundle.vae
                        ).cpu(),
                        "VAE decoding",
                    )
                    out_h, out_w = reference.shape[:2]
                    rgb = (
                        decoded[0, :, :out_h, :out_w].permute(1, 2, 0).numpy() * 0.5
                        + 0.5
                    )
                    rgb = color_correct(rgb, reference, color)
                    check()
                    progress.set_progress(1)
                    return np.ascontiguousarray(rgb[:, :, ::-1], dtype=np.float32)
            finally:
                bundle.offload()
                if device.type == "cuda":
                    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Isolated TensorRT build worker entrypoint (invoked by compile_worker)
# ---------------------------------------------------------------------------


def _build_worker_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rfmsr_ckpt", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("gpu", type=int)
    parser.add_argument("cache", type=Path)
    parser.add_argument("vosr_root", type=Path)
    parser.add_argument("level", type=int, nargs="?", default=3)
    parser.add_argument("onnx_shared", type=Path, nargs="?", default=None)
    parser.add_argument("onnx_dit", type=Path, nargs="?", default=None)
    parser.add_argument("stage", type=str, nargs="?", default=None)
    parser.add_argument("mode", type=str, nargs="?", default="full")
    args = parser.parse_args()
    if os.name == "nt":
        ctypes.WinDLL("C:/Windows/System32/msvcp140.dll")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from nodes.impl.pytorch.vosr2_process import end_with_parent

    end_with_parent()

    import onnx
    import torch

    from api import Progress
    from nodes.impl.pytorch.vosr2 import BundlePaths, VosrMemoryMode
    from nodes.impl.pytorch.vosr2_trt_compile import report_stage
    from nodes.impl.pytorch.vosr2_trt_models import STAGES, export_model, profiles
    from nodes.impl.pytorch.vosr2_trt_rewrite import rewrite, split_dit

    torch.set_num_threads(4)
    progress = Progress.noop_progress()
    shared = args.onnx_shared or args.directory
    dit = args.onnx_dit or args.directory

    if args.mode == "export":
        name = args.stage
        if not name:
            raise ValueError("An export worker needs a stage name.")
        target = dit if name in ("dit", "dit_kv", "dit_cached") else shared
        target.mkdir(parents=True, exist_ok=True)
        report_stage(1, 1, f"Exporting RFMSR ONNX {name}")
        bundle = RfmsrBundle(
            BundlePaths(args.vosr_root), args.rfmsr_ckpt, torch.float32, progress
        )
        model = export_model(name, bundle).eval()  # type: ignore[arg-type]
        ranges = profiles(name)
        dummy = tuple(
            torch.zeros(value[0], dtype=torch.bfloat16) for value in ranges.values()
        )
        if name == "dino":
            dummy = (dummy[0].float(),)
        if name == "dit":
            dummy = (
                torch.zeros(1, 32, 64, 2, dtype=torch.bfloat16),
                torch.zeros(1, 1024, 1024, dtype=torch.bfloat16),
                torch.zeros(32, 64, dtype=torch.bfloat16),
                torch.zeros(32, 64, dtype=torch.bfloat16),
            )
        axes = {
            key: {
                axis: f"{key}_{axis}"
                for axis in range(len(shapes[0]))
                if shapes[0][axis] != shapes[2][axis]
            }
            for key, shapes in ranges.items()
        }
        axes["result"] = (
            {2: "result_height", 3: "result_width"} if name != "dino" else {}
        )
        graph_path = target / f"{name}.onnx"
        # Only the 2.8 GB DiT exceeds protobuf's 2 GB limit; keeping the small
        # VAE/DINO graphs monolithic avoids hundreds of external data files.
        with torch.inference_mode():
            torch.onnx.export(
                model,
                dummy,
                str(graph_path),
                opset_version=20,
                dynamo=False,
                external_data=name == "dit",
                input_names=list(ranges),
                output_names=["result"],
                dynamic_axes=axes,
            )
        del model, dummy
        gc.collect()
        if name == "dit":
            projection, body = split_dit(
                onnx.load(graph_path, load_external_data=False)
            )
            onnx.save(projection, target / "dit_kv.onnx")
            onnx.save(body, target / "dit_cached.onnx")
            rewrite(target / "dit_cached.onnx", "dit_cached")
            del projection, body
            gc.collect()
            for split_name in ("dit", "dit_kv", "dit_cached"):
                _mark_onnx_stage(target, split_name)
        else:
            if name == "dino":
                rewrite(graph_path, name)
            gc.collect()
            _mark_onnx_stage(target, name)
        print(f"RFMSR ONNX {name} exported", flush=True)
        return

    import tensorrt as trt

    from nodes.impl.pytorch.vosr2_memory import vram_budget
    from nodes.impl.pytorch.vosr2_plan_file import plain
    from nodes.impl.pytorch.vosr2_trt_build import stage_inputs
    from nodes.impl.pytorch.vosr2_trt_compile import compile_stage, timing_cache
    from nodes.impl.pytorch.vosr2_trt_pipeline import build_session
    from nodes.impl.pytorch.vosr2_trt_plugin import load_plugin

    load_plugin()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    timing = timing_cache(args.cache, device)
    logger = trt.Logger(trt.Logger.WARNING)
    total = len(STAGES) + 1

    for index, name in enumerate(STAGES, 1):
        report_stage(index, total, f"Compiling RFMSR BF16 {name}")
        graph_dir = dit if name in ("dit", "dit_kv", "dit_cached") else shared
        compile_stage(
            name,
            graph_dir / f"{name}.onnx",
            plain(args.directory, name),
            logger,
            timing,
            optimization_level=args.level,
        )
        torch.cuda.empty_cache()

    # Only now do we need the FP32 weights: the numerical reference check.
    bundle = RfmsrBundle(
        BundlePaths(args.vosr_root), args.rfmsr_ckpt, torch.float32, progress
    )
    report_stage(total, total, "Validating RFMSR BF16 stage boundaries")
    records = []
    generator = torch.Generator(device="cpu").manual_seed(937)
    session = build_session(args.directory, device)
    try:
        with torch.inference_mode(), vram_budget(
            device, VosrMemoryMode.DEFAULT, progress
        ) as check:
            session.activate(check)
            for name in STAGES:
                model = export_model(name, bundle).eval().to(device)  # type: ignore[arg-type]
                for width in (64, 72) if name == "dit_cached" else (0,):
                    values = stage_inputs(name, width, generator, device)
                    expected = model(*values).float()
                    actual = session.stage(name, *values).float().clone()
                    relative = float(
                        torch.linalg.vector_norm(actual - expected)
                        / torch.linalg.vector_norm(expected).clamp_min(1e-9)
                    )
                    if not bool(torch.isfinite(actual).all()) or relative > 0.03:
                        raise RuntimeError(
                            f"RFMSR {name} numerical validation failed: {relative}"
                        )
                    records.append(
                        {"stage": name, "width": width, "relative_l2": relative}
                    )
                    check()
                    del values, expected, actual
                del model
                torch.cuda.empty_cache()
    finally:
        session.close()

    engines = {}
    for name in STAGES:
        with plain(args.directory, name).open("rb") as file:
            engines[name] = hashlib.file_digest(file, "sha256").hexdigest()
    (args.directory / "validation.json").write_text(
        json.dumps({"engines": engines, "profiles": records}, indent=2),
        encoding="utf-8",
    )
    print("All BF16 RFMSR stages validated", flush=True)


if __name__ == "__main__":
    _build_worker_main()
