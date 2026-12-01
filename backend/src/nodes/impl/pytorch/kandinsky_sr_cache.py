"""Kandinsky ImageSR pipeline cache backed by SharedCache and node-cache release."""

from __future__ import annotations

import gc
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from typing import Any

from api import NodeContext, NodeId
from nodes.impl.pytorch.utils import safe_cuda_cache_empty
from nodes.impl.tensorrt.cache import SharedCache


def _close_pipeline(pipe: Any) -> None:
    """Drop heavy model references and flush the CUDA allocator cache."""
    for attr in ("transformer", "vae"):
        try:
            delattr(pipe, attr)
        except AttributeError:
            pass
    components = getattr(pipe, "components", None)
    if isinstance(components, dict):
        components.clear()
    gc.collect()
    safe_cuda_cache_empty()


_PIPELINES: SharedCache[Any] = SharedCache(_close_pipeline)


def release_pipeline(node_id: NodeId) -> None:
    _PIPELINES.release_node(node_id)


@contextmanager
def lease_pipeline(
    context: NodeContext,
    key: Hashable,
    create: Callable[[], Any],
    *,
    reuse: bool,
) -> Iterator[Any]:
    """Keep a Kandinsky pipeline in VRAM/RAM between runs when `reuse` is True,
    or close it immediately after execution otherwise."""
    if not reuse:
        _PIPELINES.release_node(context.node_id)
        pipe = create()
        try:
            yield pipe
        finally:
            _close_pipeline(pipe)
        return

    with _PIPELINES.use(key, context.node_id, create) as pipe:
        yield pipe
