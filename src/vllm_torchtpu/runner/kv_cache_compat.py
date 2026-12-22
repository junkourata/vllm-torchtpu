# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""vLLM KV cache spec/group helpers decoupling TPU callers from v0.34 layouts.

Remove once callers migrate directly to vLLM's RFC #42449 part 2 layer-config API.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol, TypeGuard, cast, runtime_checkable

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import (
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_kv_cache_spec_kind,
)


class KVCacheGroupSpecLike(Protocol):
    """Structural contract for `KVCacheGroupSpec` or test group stubs."""

    @property
    def layer_names(self) -> Sequence[str]: ...

    @property
    def kv_cache_spec(self) -> KVCacheSpec: ...


@runtime_checkable
class SpecWrapperLike(Protocol):
    """Structural contract for objects wrapping a `kv_cache_spec`."""

    @property
    def kv_cache_spec(self) -> KVCacheSpec: ...


type KVCacheLayerEntry = KVCacheSpec
type KVCacheGroupEntry = KVCacheGroupSpecLike
type KVCachePolicySubject = KVCacheLayerEntry | KVCacheGroupEntry | SpecWrapperLike


def _is_group_with_spec(obj: object) -> TypeGuard[KVCacheGroupSpecLike]:
    """Return True for a `KVCacheGroupSpec` or duck-typed group wrapper."""
    if isinstance(obj, KVCacheGroupSpec):
        return True
    return not isinstance(obj, KVCacheSpec) and isinstance(obj, SpecWrapperLike)


def is_uniform_type_spec(spec: object) -> TypeGuard[UniformTypeKVCacheSpecs]:
    """Return True if `spec` is a `UniformTypeKVCacheSpecs` wrapper."""
    return isinstance(spec, UniformTypeKVCacheSpecs)


def unwrap_layer_spec(entry: KVCacheLayerEntry) -> KVCacheSpec:
    """Return the underlying `KVCacheSpec` for `entry`."""
    return entry


def replace_layer_spec[T: KVCacheLayerEntry](entry: T, spec: KVCacheSpec) -> T:
    """Return `entry` with its underlying `KVCacheSpec` replaced by `spec`."""
    del entry
    return cast(T, spec)


def mark_entry_as_draft[T: KVCacheLayerEntry](entry: T) -> T:
    """Return `entry` marked with `is_draft=True`."""
    return cast(T, replace(cast(Any, entry), is_draft=True))


def iter_leaf_entries(
    spec_or_group: KVCachePolicySubject,
) -> tuple[KVCacheLayerEntry, ...]:
    """Return all per-layer entries inside a group or spec."""
    return iter_leaf_specs(spec_or_group)


def iter_leaf_specs(spec_or_group: KVCachePolicySubject) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a group or spec."""
    if _is_group_with_spec(spec_or_group):
        return iter_leaf_specs(spec_or_group.kv_cache_spec)
    if is_uniform_type_spec(spec_or_group):
        leaves: list[KVCacheSpec] = []
        for child in spec_or_group.kv_cache_specs.values():
            leaves.extend(iter_leaf_specs(child))
        return tuple(leaves)
    return (cast(KVCacheSpec, spec_or_group),)


def group_named_specs(group: KVCacheGroupEntry) -> dict[str, KVCacheSpec]:
    """Return `{layer_name: KVCacheSpec}` for a KV cache group."""
    spec = group.kv_cache_spec
    if is_uniform_type_spec(spec):
        return dict(spec.kv_cache_specs)
    return {name: spec for name in group.layer_names}


def group_representative_spec(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return one representative leaf `KVCacheSpec` for `group`."""
    spec = group.kv_cache_spec
    if is_uniform_type_spec(spec):
        return spec.first_spec
    return spec


def group_spec_for_builder(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return the spec object passed to `AttentionGroup` and metadata builders."""
    return group.kv_cache_spec


def group_block_size(group: KVCacheGroupEntry) -> int:
    """Return the token block size of `group`."""
    return int(group.kv_cache_spec.block_size)


def group_layer_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the per-layer page size in bytes for `group`."""
    spec = group.kv_cache_spec
    if not is_uniform_type_spec(spec):
        return int(spec.page_size_bytes)
    leaves = iter_leaf_specs(spec)
    return max(int(s.page_size_bytes) for s in leaves)


def group_total_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the total bytes per block across all layers in `group`."""
    spec = group.kv_cache_spec
    if is_uniform_type_spec(spec):
        return int(spec.page_size_bytes)
    return int(spec.page_size_bytes) * len(group.layer_names)


def _representative_leaf_spec(entry_or_group: KVCachePolicySubject) -> KVCacheSpec:
    """Return one leaf `KVCacheSpec` from a group or spec."""
    if _is_group_with_spec(entry_or_group):
        return group_representative_spec(entry_or_group)
    if is_uniform_type_spec(entry_or_group):
        return entry_or_group.first_spec
    return cast(KVCacheSpec, entry_or_group)


def is_full_attention_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses full-attention allocation policy."""
    return isinstance(_representative_leaf_spec(entry_or_group), FullAttentionSpec)


def is_exact_full_attention_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True for plain (non-MLA, non-SWA, non-chunked) full attention."""
    spec = _representative_leaf_spec(entry_or_group)
    return (
        type(spec) is FullAttentionSpec
        and spec.sliding_window is None
        and spec.attention_chunk_size is None
    )


def is_sliding_window_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses sliding-window allocation policy."""
    return isinstance(_representative_leaf_spec(entry_or_group), SlidingWindowSpec)


def is_encoder_only_spec(spec_or_group: KVCachePolicySubject) -> bool:
    """Return True for `EncoderOnlyAttentionSpec`."""
    return isinstance(
        _representative_leaf_spec(spec_or_group), EncoderOnlyAttentionSpec
    )


def is_mamba_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` represents a Mamba/GDN/KDA state cache."""
    leaves = iter_leaf_specs(entry_or_group)
    return bool(leaves) and isinstance(leaves[0], MambaSpec)


def get_sliding_window(entry_or_group: KVCachePolicySubject) -> int | None:
    """Return the sliding window size for a group or spec."""
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves:
        return None
    leaf = leaves[0]
    if isinstance(leaf, SlidingWindowSpec):
        return int(leaf.sliding_window)
    if isinstance(leaf, FullAttentionSpec):
        return int(leaf.sliding_window) if leaf.sliding_window is not None else None
    return None


def get_mamba_num_speculative_blocks(entry_or_group: KVCachePolicySubject) -> int:
    """Return the number of speculative Mamba blocks for a group or layer."""
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(leaves[0].num_speculative_blocks)


def get_mamba_num_prefill_checkpoint_blocks(
    entry_or_group: KVCachePolicySubject,
) -> int:
    """Return the number of prefill checkpoint blocks for a Mamba group/layer."""
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(leaves[0].num_prefill_checkpoint_blocks)


def get_mamba_prefill_checkpoint_alignment(
    entry_or_group: KVCachePolicySubject,
) -> int | None:
    """Return the prefill checkpoint alignment for a Mamba group or layer."""
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return None
    return leaves[0].prefill_checkpoint_alignment


def group_max_num_blocks_per_req(
    group_or_spec: KVCacheGroupEntry | KVCacheLayerEntry,
    vllm_config: VllmConfig,
    max_len: int | None = None,
) -> int:
    """Return max block-table entries per request for a group or spec."""
    resolved_max_len = (
        vllm_config.model_config.max_model_len if max_len is None else max_len
    )
    spec = (
        group_or_spec.kv_cache_spec
        if _is_group_with_spec(group_or_spec)
        else cast(KVCacheSpec, group_or_spec)
    )
    return int(spec.max_num_blocks_per_req(vllm_config, resolved_max_len))


def group_spec_kind(group: KVCacheGroupEntry) -> KVCacheSpecKind:
    """Return the `KVCacheSpecKind` for a KV cache group."""
    return get_kv_cache_spec_kind(group.kv_cache_spec)


def can_layers_share_block_table(
    named_entries: Mapping[str, KVCacheLayerEntry],
) -> bool:
    """Return whether `named_entries` can share one KV cache group."""
    if not named_entries:
        return False
    return bool(UniformTypeKVCacheSpecs.is_uniform_type(dict(named_entries)))


def make_full_attention_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a `FullAttentionSpec` layer entry."""
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )


def make_sliding_window_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a `SlidingWindowSpec` layer entry."""
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        sliding_window=sliding_window,
        **kwargs,
    )


def make_mla_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build an `MLAAttentionSpec` layer entry."""
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )
