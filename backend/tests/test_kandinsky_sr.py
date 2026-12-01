"""Unit tests for the Kandinsky ImageSR 2.0 node and its SharedCache lifecycle."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal, cast

import numpy as np
import pytest
import torch

from api import NodeContext, NodeId, SettingsParser
from nodes.impl.pytorch import kandinsky_sr_cache
from nodes.impl.tensorrt import cache as tensorrt_cache
from packages.chaiNNer_pytorch.pytorch.processing import (
    upscale_image_kandinsky_sr as node_mod,
)


class _DummyContext(NodeContext):
    def __init__(
        self,
        node_id: NodeId | None = None,
        settings_dict: dict[str, Any] | None = None,
    ) -> None:
        self._node_id = (
            cast(NodeId, "kandinsky-test-node") if node_id is None else node_id
        )
        self._settings = SettingsParser(
            {"use_cpu": True} if settings_dict is None else settings_dict
        )
        self.cleanups: list[tuple[Callable[[], None], str]] = []

    @property
    def aborted(self) -> bool:
        return False

    @property
    def paused(self) -> bool:
        return False

    def set_progress(self, progress: float) -> None:
        pass

    @property
    def settings(self) -> SettingsParser:
        return self._settings

    @property
    def node_id(self) -> NodeId:
        return self._node_id

    @property
    def storage_dir(self) -> Path:
        return Path(".")

    def add_cleanup(
        self, fn: Callable[[], None], after: Literal["node", "chain"] = "chain"
    ) -> None:
        self.cleanups.append((fn, after))


def _make_bundle(
    root: Path,
    *,
    gguf_paths: tuple[str, ...] = ("Kandinsky-ImageSR-2.0-x1-Q8_0.gguf",),
    with_model_index: bool = True,
    with_transformer_config: bool = True,
    with_vae_config: bool = True,
    with_vae_weights: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if with_model_index:
        (root / "model_index.json").write_text("{}", encoding="utf-8")
    if with_transformer_config:
        (root / "transformer").mkdir(parents=True, exist_ok=True)
        (root / "transformer" / "config.json").write_text("{}", encoding="utf-8")
    if with_vae_config or with_vae_weights:
        (root / "vae").mkdir(parents=True, exist_ok=True)
    if with_vae_config:
        (root / "vae" / "config.json").write_text("{}", encoding="utf-8")
    if with_vae_weights:
        (root / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"weights")
    for rel in gguf_paths:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"GGUF")
    return root


class _FakePipeline:
    def __init__(self, device: str) -> None:
        self.device = device
        self.transformer = object()
        self.vae = object()
        self.components = {"transformer": self.transformer, "vae": self.vae}
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        rgb: np.ndarray,
        *,
        upscale_factor: int,
        creativity: int,
        output_type: str,
    ) -> SimpleNamespace:
        assert rgb.dtype == np.float32
        assert rgb.flags["C_CONTIGUOUS"]
        assert output_type == "np"
        self.calls.append(
            {
                "rgb": rgb.copy(),
                "upscale_factor": upscale_factor,
                "creativity": creativity,
            }
        )
        h, w, c = rgb.shape
        out = np.repeat(np.repeat(rgb, upscale_factor, axis=0), upscale_factor, axis=1)
        assert out.shape == (h * upscale_factor, w * upscale_factor, c)
        return SimpleNamespace(images=out[None, ...])


def _install_fake_kandinsky(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[str, str, str]], list[_FakePipeline]]:
    loaded_args: list[tuple[str, str, str]] = []
    created_pipes: list[_FakePipeline] = []

    fake_pkg = ModuleType("kandinsky_image_sr")
    fake_quant = ModuleType("kandinsky_image_sr.quantization")

    def fake_load_quantized_pipeline(
        model: str, weights: str | Path, device: str | torch.device = "cuda"
    ) -> _FakePipeline:
        loaded_args.append((model, str(weights), str(device)))
        pipe = _FakePipeline(str(device))
        created_pipes.append(pipe)
        return pipe

    fake_quant.load_quantized_pipeline = fake_load_quantized_pipeline  # type: ignore[attr-defined]
    fake_pkg.quantization = fake_quant  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "kandinsky_image_sr", fake_pkg)
    monkeypatch.setitem(sys.modules, "kandinsky_image_sr.quantization", fake_quant)
    monkeypatch.setattr(node_mod, "find_spec", lambda _name: object())
    return loaded_args, created_pipes


def test_node_registered_and_navi_variants_match():
    import packages.chaiNNer_pytorch  # noqa: F401
    from api import registry
    from nodes.properties.inputs import EnumInput

    importlib.import_module(
        "packages.chaiNNer_pytorch.pytorch.processing.upscale_image_kandinsky_sr"
    )
    registry._refresh_nodes()
    node = registry.get_node("chainner:pytorch:upscale_image_kandinsky_sr")
    assert node.name == "Upscale Image (Kandinsky ImageSR)"
    assert node.node_context is True
    assert "Limited color depth" in node.description

    scale_input = cast(EnumInput[node_mod.KandinskyScale], node.inputs[2])
    expected_variants = [
        EnumInput.get_variant_type(variant) for variant in scale_input.enum
    ]
    image_type = str(node.outputs[0].output_type)
    for variant in expected_variants:
        assert variant in image_type


def test_missing_packages_raise_clear_value_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(
        node_mod, "find_spec", lambda name: None if name == "gguf" else object()
    )
    img = np.zeros((4, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="gguf") as exc_info:
        node_mod.upscale_image_kandinsky_sr_node(
            _DummyContext(),
            img,
            tmp_path,
            node_mod.KandinskyScale.X1,
            4,
        )
    assert "pip install" in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"with_model_index": False},
        {"with_transformer_config": False},
        {"with_vae_config": False},
        {"with_vae_weights": False},
        {"gguf_paths": ()},
        {"gguf_paths": ("a.gguf", "b.gguf")},
        {"gguf_paths": ("a.gguf", "transformer/b.gguf")},
    ],
)
def test_bundle_validation_rejects_incomplete_or_ambiguous_bundles(
    tmp_path: Path, kwargs: dict[str, Any]
):
    bundle = _make_bundle(tmp_path / "bundle", **kwargs)
    with pytest.raises(ValueError):
        node_mod._check_bundle(bundle)


def test_bundle_validation_accepts_root_or_transformer_gguf(tmp_path: Path):
    b1 = _make_bundle(tmp_path / "root_gguf", gguf_paths=("model.gguf",))
    b2 = _make_bundle(tmp_path / "subdir_gguf", gguf_paths=("transformer/model.gguf",))
    assert node_mod._check_bundle(b1) == (b1 / "model.gguf").resolve()
    assert node_mod._check_bundle(b2) == (b2 / "transformer" / "model.gguf").resolve()


def test_bgr_rgb_roundtrip_scales_and_cache_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bundle = _make_bundle(tmp_path / "bundle")
    loaded_args, created_pipes = _install_fake_kandinsky(monkeypatch)
    cache_empty_calls: list[str] = []
    monkeypatch.setattr(
        kandinsky_sr_cache,
        "safe_cuda_cache_empty",
        lambda: cache_empty_calls.append("cleared"),
    )

    ctx = _DummyContext(
        node_id=cast(NodeId, "node-cache-test"),
        settings_dict={"use_cpu": True, "budget_limit": 0, "force_cache_wipe": False},
    )
    # Pure red in chaiNNer BGR format: [B=0, G=0, R=1]
    bgr_red = np.zeros((8, 10, 3), dtype=np.float32)
    bgr_red[:, :, 2] = 1.0

    try:
        out1 = node_mod.upscale_image_kandinsky_sr_node(
            ctx, bgr_red, bundle, node_mod.KandinskyScale.X1, 4
        )
        assert out1.shape == (8, 10, 3)
        assert out1.dtype == np.float32
        np.testing.assert_allclose(out1, bgr_red)
        # Pipeline must have received RGB red: [R=1, G=0, B=0]
        sent_rgb = created_pipes[0].calls[0]["rgb"]
        np.testing.assert_allclose(sent_rgb[:, :, 0], 1.0)
        np.testing.assert_allclose(sent_rgb[:, :, 2], 0.0)

        # Second run reuses the same cached pipeline and upscales 4x
        out4 = node_mod.upscale_image_kandinsky_sr_node(
            ctx, bgr_red, bundle, node_mod.KandinskyScale.X4, 6
        )
        assert out4.shape == (32, 40, 3)
        assert len(loaded_args) == 1
        assert created_pipes[0].calls[1]["upscale_factor"] == 4
        assert created_pipes[0].calls[1]["creativity"] == 6

        # Releasing the node drops references and clears CUDA cache
        tensorrt_cache.release_node(ctx.node_id)
        assert not hasattr(created_pipes[0], "transformer")
        assert not hasattr(created_pipes[0], "vae")
        assert created_pipes[0].components == {}
        assert cache_empty_calls == ["cleared"]

        # Non-zero budget_limit disables reuse via allow_model_reuse -> closes immediately
        ctx_no_reuse = _DummyContext(
            node_id=cast(NodeId, "node-no-reuse"),
            settings_dict={
                "use_cpu": True,
                "budget_limit": 4,
                "force_cache_wipe": False,
            },
        )
        node_mod.upscale_image_kandinsky_sr_node(
            ctx_no_reuse, bgr_red, bundle, node_mod.KandinskyScale.X2, 2
        )
        assert len(loaded_args) == 2
        assert not hasattr(created_pipes[1], "transformer")
        assert len(cache_empty_calls) == 2
    finally:
        tensorrt_cache.release_node(ctx.node_id)


def test_device_change_evicts_previous_cached_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bundle = _make_bundle(tmp_path / "bundle")
    loaded_args, created_pipes = _install_fake_kandinsky(monkeypatch)
    monkeypatch.setattr(kandinsky_sr_cache, "safe_cuda_cache_empty", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    checked_devices: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda *, including_emulation=True: checked_devices.append(
            torch.device("cuda:1")
        )
        or True,
    )

    node_id = cast(NodeId, "node-device-switch")
    img = np.zeros((4, 4, 3), dtype=np.float32)

    try:
        ctx_cpu = _DummyContext(node_id=node_id, settings_dict={"use_cpu": True})
        node_mod.upscale_image_kandinsky_sr_node(
            ctx_cpu, img, bundle, node_mod.KandinskyScale.X1, 4
        )
        ctx_gpu = _DummyContext(
            node_id=node_id, settings_dict={"use_cpu": False, "gpu_index": 1}
        )
        node_mod.upscale_image_kandinsky_sr_node(
            ctx_gpu, img, bundle, node_mod.KandinskyScale.X1, 4
        )

        assert [args[2] for args in loaded_args] == ["cpu", "cuda:1"]
        assert checked_devices == [torch.device("cuda:1")]
        assert not hasattr(created_pipes[0], "transformer")
        assert hasattr(created_pipes[1], "transformer")
    finally:
        tensorrt_cache.release_node(node_id)


def test_cuda_without_hardware_bf16_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bundle = _make_bundle(tmp_path / "bundle")
    _install_fake_kandinsky(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda *, including_emulation=True: False
    )

    ctx = _DummyContext(settings_dict={"use_cpu": False, "gpu_index": 0})
    img = np.zeros((4, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="BF16"):
        node_mod.upscale_image_kandinsky_sr_node(
            ctx, img, bundle, node_mod.KandinskyScale.X1, 4
        )
