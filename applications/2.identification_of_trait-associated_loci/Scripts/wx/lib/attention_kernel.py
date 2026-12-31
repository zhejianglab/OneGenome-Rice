"""MUXI-compatible Q/K capture and fixed-horizon causal attention kernel."""
from __future__ import annotations

import math
import warnings
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


def select_attention_layer(model: object, layer_index: int) -> Tuple[object, int, int]:
    """Select a decoder self-attention layer with Python negative-index semantics."""
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "gpt_neox", None), "layers", None),
    ]
    layers = next((value for value in candidates if value is not None), None)
    if layers is None:
        raise ValueError("cannot locate transformer layers on model")
    count = len(layers)
    normalized = layer_index if layer_index >= 0 else count + layer_index
    if normalized < 0 or normalized >= count:
        raise ValueError(f"layer_index={layer_index} outside [-{count}, {count - 1}]")
    layer = layers[normalized]
    attention = getattr(layer, "self_attn", None) or getattr(layer, "attention", None) or getattr(layer, "attn", None)
    if attention is None:
        raise ValueError(f"layer {normalized} has no recognized attention module")
    return attention, normalized, count


def _first_attribute(module: object, names: Iterable[str]) -> object | None:
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    return None


@torch.no_grad()
def fixed_horizon_causal_column_sums(
    q: torch.Tensor,
    k: torch.Tensor,
    horizon: int,
    include_self: bool = True,
    block_rows: int = 512,
) -> torch.Tensor:
    """Return mean-head band column sums using the *full* causal softmax.

    q/k are [batch, heads, length, head_dim]. Query rows and denominator key
    columns are streamed in blocks, so no L×L matrix is retained. The softmax
    denominator always includes every causal key; only the final column-sum
    aggregation is restricted to q=p..p+D (or p+1..p+D).

    Uniform-expectation normalization is deliberately not performed here.
    """
    if q.shape != k.shape or q.ndim != 4:
        raise ValueError("q and k must have identical [B,H,L,D] shapes")
    if horizon < 0 or block_rows <= 0:
        raise ValueError("horizon must be >=0 and block_rows must be >0")
    batch, heads, length, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros((batch, length), dtype=torch.float32, device=q.device)
    # Keep matmuls in the model's supported low precision, but all softmax state
    # and accumulation in float32 for numerical stability on CUDA and MACA.
    q_mat = q if q.dtype in (torch.float16, torch.bfloat16) else q.to(torch.float32)
    k_mat = k if k.dtype in (torch.float16, torch.bfloat16) else k.to(torch.float32)

    for batch_index in range(batch):
        result_heads = torch.zeros((heads, length), dtype=torch.float32, device=q.device)
        for row0 in range(0, length, block_rows):
            row1 = min(row0 + block_rows, length)
            queries = q_mat[batch_index, :, row0:row1, :]
            rows = torch.arange(row0, row1, device=q.device).view(1, -1, 1)
            running_max = torch.full((heads, row1 - row0), -float("inf"), dtype=torch.float32, device=q.device)
            running_sum = torch.zeros_like(running_max)

            # Full-causal denominator, streamed over every possible causal key.
            for key0 in range(0, row1, block_rows):
                key1 = min(key0 + block_rows, row1)
                keys = k_mat[batch_index, :, key0:key1, :].transpose(-1, -2)
                logits = (torch.matmul(queries, keys) * scale).float()
                columns = torch.arange(key0, key1, device=q.device).view(1, 1, -1)
                logits.masked_fill_(columns > rows, -float("inf"))
                block_max = logits.max(dim=-1).values
                new_max = torch.maximum(running_max, block_max)
                running_sum = running_sum * torch.exp(running_max - new_max) + torch.exp(
                    logits - new_max.unsqueeze(-1)
                ).sum(dim=-1)
                running_max = new_max

            # Restrict only the aggregation band. The denominator above remains full.
            key0 = max(0, row0 - horizon)
            key1 = row1 if include_self else max(key0, row1 - 1)
            if key1 <= key0:
                continue
            # Stream the aggregation keys too: a full D-wide band is NOT
            # a block-sized tensor (H * block_rows * (D + block_rows) was huge).
            row_2d = torch.arange(row0, row1, device=q.device).view(-1, 1)
            for column0 in range(key0, key1, block_rows):
                column1 = min(column0 + block_rows, key1)
                keys = k_mat[batch_index, :, column0:column1, :].transpose(-1, -2)
                logits = (torch.matmul(queries, keys) * scale).float()
                columns_2d = torch.arange(column0, column1, device=q.device).view(1, -1)
                distance = row_2d - columns_2d
                lower = 0 if include_self else 1
                band = (distance >= lower) & (distance <= horizon)
                # Mask BEFORE exp: future/out-of-band extreme logits must not
                # overflow and become inf*0 -> NaN.
                logits.masked_fill_(~band.unsqueeze(0), -float("inf"))
                logits.sub_(running_max.unsqueeze(-1)).exp_()
                logits.div_(running_sum.unsqueeze(-1).clamp_min(1e-12))
                result_heads[:, column0:column1] += logits.sum(dim=1)
        out[batch_index] = result_heads.mean(dim=0)
    return out


class AttentionExtractor:
    """Persistent model wrapper: hooks are attached once and reused for all tiles."""

    def __init__(self, model: object, tokenizer: object, device: str, layer_index: int = -2) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.attention, self.normalized_layer, self.layer_count = select_attention_layer(model, layer_index)
        self.captured: Dict[str, torch.Tensor] = {}
        q_projection = _first_attribute(self.attention, ("q_proj", "wq", "query", "q"))
        k_projection = _first_attribute(self.attention, ("k_proj", "wk", "key", "k"))
        if q_projection is None or k_projection is None:
            raise ValueError("attention Q/K projection names are not recognized")
        config = getattr(model, "config", None)
        if getattr(config, "sliding_window", None) is not None:
            raise NotImplementedError("sliding-window attention is not full-causal attention; use the supported OGR checkpoint")
        if getattr(config, "model_type", "mixtral") not in {"mixtral", "llama"}:
            raise NotImplementedError("only OGR-compatible Mixtral/Llama split-half RoPE is implemented; validate any new architecture explicitly")
        self.query_heads = int(getattr(config, "num_attention_heads"))
        self.kv_heads = int(getattr(config, "num_key_value_heads", self.query_heads))
        if self.query_heads % self.kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        def capture_q(_module: object, _inputs: object, output: torch.Tensor) -> None:
            batch, length, width = output.shape
            head_dim = width // self.query_heads
            self.captured["q"] = output.view(batch, length, self.query_heads, head_dim).permute(0, 2, 1, 3).contiguous().detach()

        def capture_k(_module: object, _inputs: object, output: torch.Tensor) -> None:
            batch, length, width = output.shape
            head_dim = width // self.kv_heads
            value = output.view(batch, length, self.kv_heads, head_dim).permute(0, 2, 1, 3).contiguous()
            if self.kv_heads != self.query_heads:
                value = value.repeat_interleave(self.query_heads // self.kv_heads, dim=1)
            self.captured["k"] = value.detach()

        self.hooks = [q_projection.register_forward_hook(capture_q), k_projection.register_forward_hook(capture_k)]
        self.tokenizer.model_max_length = int(1e9)

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the Mixtral/Llama split-half RoPE used by the OGR checkpoint.

        Q/K hooks capture projection outputs before the model applies RoPE. The
        older helper silently returned unrotated tensors whenever a transformers
        rotary API signature changed. This implementation derives RoPE directly
        from the checkpoint config and fails loudly for unsupported rope scaling.
        """
        config = getattr(self.model, "config", None)
        scaling = getattr(config, "rope_scaling", None)
        if scaling not in (None, {}):
            raise NotImplementedError(f"rope_scaling is not supported by this extractor: {scaling!r}")
        theta = float(getattr(config, "rope_theta", 10000.0))
        head_dim = int(q.shape[-1])
        if head_dim % 2:
            raise ValueError(f"RoPE head dimension must be even, got {head_dim}")
        length = int(q.shape[-2])
        # Match transformers MixtralRotaryEmbedding: frequencies are formed for
        # even dimensions, then concatenated so rotate_half() pairs the two halves.
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim)
        )
        batch = int(q.shape[0])
        # Follow transformers MixtralRotaryEmbedding's operation order exactly.
        # On MACA, torch.outer and the model's batched matmul are mathematically
        # equivalent but differ slightly in low-level reduction/rounding.
        inv_freq_expanded = inv_freq[None, :, None].expand(batch, -1, 1)
        position_ids = torch.arange(length, device=q.device, dtype=torch.float32)[None, :].expand(batch, -1)
        position_ids_expanded = position_ids[:, None, :]
        frequencies = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        cos = embedding.cos()[:, None].to(q.dtype)
        sin = embedding.sin()[:, None].to(q.dtype)

        def rotate(value: torch.Tensor) -> torch.Tensor:
            half = value.shape[-1] // 2
            rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
            return value * cos + rotated * sin

        return rotate(q), rotate(k)

    def score_batch(self, sequences: Sequence[str], horizon: int, include_self: bool, block_rows: int) -> List[np.ndarray]:
        if not sequences:
            return []
        self.captured.clear()
        encoded = self.tokenizer(list(sequences), return_tensors="pt", truncation=False, padding=False, add_special_tokens=False)
        encoded.pop("token_type_ids", None)
        lengths = [len(sequence) for sequence in sequences]
        token_length = int(encoded["input_ids"].shape[1])
        if any(length != token_length for length in lengths):
            raise ValueError("tokenizer must map each nucleotide to exactly one token with no special tokens")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        self.model.eval()
        with torch.no_grad():
            # Q/K hooks only need the decoder. Avoid allocating unused [B,L,V]
            # language-model logits after a long-context forward pass.
            backbone = getattr(self.model, "model", None)
            if callable(backbone):
                backbone(**encoded, use_cache=False, output_attentions=False,
                         output_hidden_states=False, return_dict=True)
            else:
                self.model(**encoded, use_cache=False)
        if "q" not in self.captured or "k" not in self.captured:
            raise RuntimeError("Q/K hooks did not capture tensors")
        q, k = self._apply_rope(self.captured["q"].to(self.device), self.captured["k"].to(self.device))
        scores = fixed_horizon_causal_column_sums(q, k, horizon, include_self, block_rows)
        return [row.detach().cpu().numpy().astype(np.float32, copy=False) for row in scores]

    def score_same_length_sequences(
        self,
        sequences: Sequence[str],
        horizon: int,
        include_self: bool,
        block_rows: int,
        batch_size: int,
    ) -> List[np.ndarray]:
        # Attention depends on sequence tokens, not sample identity. Deduplicating
        # identical pseudo-sequences is exact and makes invariant/major-haplotype
        # windows much cheaper while each sample retains its own coordinate map.
        unique_sequences: List[str] = []
        unique_index: Dict[str, int] = {}
        sample_to_unique: List[int] = []
        for sequence in sequences:
            index = unique_index.get(sequence)
            if index is None:
                index = len(unique_sequences)
                unique_index[sequence] = index
                unique_sequences.append(sequence)
            sample_to_unique.append(index)

        groups: Dict[int, List[int]] = defaultdict(list)
        for index, sequence in enumerate(unique_sequences):
            groups[len(sequence)].append(index)
        unique_output: List[np.ndarray | None] = [None] * len(unique_sequences)

        def score_with_fallback(chosen: List[int]) -> None:
            try:
                batch_scores = self.score_batch(
                    [unique_sequences[index] for index in chosen],
                    horizon, include_self, block_rows,
                )
            except (IndexError, RuntimeError) as exc:
                if len(chosen) == 1:
                    raise
                # Record text only; leave the except block before retrying so
                # traceback frames cannot retain failed-forward GPU tensors.
                failure = f"{type(exc).__name__}: {exc}"
            else:
                failure = None
            if failure is not None:
                warnings.warn(
                    f"batch attention failed for size {len(chosen)}; "
                    f"retrying smaller batches: {failure}", RuntimeWarning,
                )
                self.captured.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                middle = len(chosen) // 2
                score_with_fallback(chosen[:middle])
                score_with_fallback(chosen[middle:])
                return
            for index, score in zip(chosen, batch_scores):
                unique_output[index] = score

        for length in sorted(groups):
            indices = groups[length]
            for start in range(0, len(indices), max(1, batch_size)):
                score_with_fallback(indices[start:start + max(1, batch_size)])
        if any(value is None for value in unique_output):
            raise RuntimeError("one or more deduplicated sequences were not scored")
        return [unique_output[index] for index in sample_to_unique]  # type: ignore[list-item]
