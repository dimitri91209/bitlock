# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Deterministic `7`-dtype `.safetensors` fixture builders, HuggingFace `AutoConfig` /
`AutoModelForCausalLM` custom architectures, and exact native baseline loaders for universal
multimodal (`Conv1d`, `Conv2d`, `Conv3d`, SigLIP non-power-of-two `1152 <-> 4304`, nested tied
`language_model.lm_head`, and Whisper/Qwen2-Audio `proj_out`) and diverse Mixture-of-Experts
(`2D` Mixtral `w1`/`w2`/`w3`, `shared_expert` + `shared_expert_gate`, `*TopKRouter`, and `3D`
stacked fused `gate_up_proj` + `down_proj` / separate `gate_proj` + `up_proj` + `down_proj`)
verification on AMD RDNA 4 (`gfx1201`).

Chronological execution order in this module:
  1. Canonical constants (`SUPPORTED_FIXTURE_DTYPES`, `STACKED_MOE_3D_DTYPES`, `FIXTURE_FAMILIES`)
     and offline tokenizer copy helper (`copy_offline_tokenizer_files`).
  2. Custom `PreTrainedConfig` classes (`UniversalTextConfig`, `UniversalVlmConfig`,
     `UniversalAudioConfig`, `UniversalDiverseMoe{2d,3dFused,3dSeparate}Config`) and `CUDAGraph`-compatible
     `PreTrainedModel` (`GenerationMixin`) architectures (`UniversalLanguageForCausalLM`,
     `UniversalVlmForCausalLM`, `UniversalAudioForCausalLM`,
     `UniversalDiverseMoe{2d,3dFused,3dSeparate}ForCausalLM`), registered idempotently via
     `register_universal_fixture_models()`.
  3. Compressible trained-like weight and companion-scale generators across `BF16`, `FP16`, `FP32`,
     `FP8` (`float8_e4m3fn` + `[128, 128]` `weight_scale_inv`), `INT8` (`int8` + per-row
     `weight_scale`), `GPTQ` `INT4` (`qweight` + `qzeros` + `scales` + `g_idx`), and `NVFP4`
     (packed `E2M1` `uint8` + `float8_e4m3fn` `weight_scale` + `float32` `weight_scale_2`), written
     strictly under ephemeral `/dev/shm` directories via `build_fixture_checkpoint()`.
  4. Exact `FP32` native pre-quantized linear / Mixture-of-Experts modules and
     `load_native_fixture_model()` loading unmodified `.safetensors` baselines onto `cuda` with
     zero missing or unexpected keys.

Used by:
  - `scripts/verify_multimodal_and_moe_universality.py`
Calls:
  - `scripts/common/cli_runner.py:REPO_ROOT`
  - `integrations/lsi4_hf/abi.py:E2M1_LUT`
  - `integrations/lsi4_hf/checkpoint_loader.py:resolve_config_dtype`
  - `integrations/lsi4_hf/companion_tensors.py:_infer_group_size`
  - `safetensors.torch:{safe_open, save_file}`, `torch`, and `transformers`
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import safe_open, save_file
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig, PretrainedConfig, PreTrainedModel
from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from .cli_runner import REPO_ROOT

_INTEGRATIONS_DIR = REPO_ROOT / "integrations"
import sys as _sys

if str(_INTEGRATIONS_DIR) not in _sys.path:
    _sys.path.insert(0, str(_INTEGRATIONS_DIR))

from lsi4_hf.abi import E2M1_LUT
from lsi4_hf.checkpoint_loader import resolve_config_dtype
from lsi4_hf.companion_tensors import _infer_group_size


# --- Stage 1: Canonical Fixture Constants & Offline Tokenizer Provisioning ---

SUPPORTED_FIXTURE_DTYPES: tuple[str, ...] = (
    "bf16",
    "fp16",
    "fp32",
    "fp8",
    "int8",
    "gptq_int4",
    "nvfp4",
)

STACKED_MOE_3D_DTYPES: tuple[str, ...] = (
    "bf16",
    "fp16",
    "fp32",
)

FIXTURE_FAMILIES: tuple[str, ...] = (
    "vlm",
    "audio",
    "diverse_moe",
    "diverse_moe_3d_fused",
    "diverse_moe_3d_separate",
)

_TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def copy_offline_tokenizer_files(dst_dir: Path, repo_root: Path = REPO_ROOT) -> None:
    """
    Copy the offline `32,000`-token SentencePiece/Fast tokenizer assets from
    `test_models/tinyllama_1_1b_bf16` into `dst_dir` and write a deterministic greedy
    `generation_config.json` (`bos_token_id=1`, `eos_token_id=2`, `pad_token_id=0`).
    """
    src_tok_dir = Path(repo_root) / "test_models" / "tinyllama_1_1b_bf16"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in _TOKENIZER_FILENAMES:
        src_p = src_tok_dir / fname
        if src_p.is_file():
            shutil.copyfile(src_p, dst_dir / fname)
    gen_cfg = {
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "do_sample": False,
        "use_cache": True,
    }
    (dst_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


# --- Stage 2: Custom HuggingFace Configurations & `CUDAGraph`-Safe Architectures ---


class UniversalTextConfig(PretrainedConfig):
    """Configuration for the nested causal language-model backbone inside `UniversalVlmForCausalLM`."""

    model_type = "universal_text_lm"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 2048,
        intermediate_size: int = 5632,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.use_cache = bool(use_cache)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )


class UniversalVlmConfig(PretrainedConfig):
    """
    Composite Vision-Language-Video configuration combining a `4D` `Conv2d` + SigLIP `1152 <-> 4304`
    vision tower, a `5D` `Conv3d` video patch embedder, a two-layer multimodal projector, and a
    nested `UniversalTextConfig` (`text_config.tie_word_embeddings=True`).
    """

    model_type = "universal_vlm"
    sub_configs = {"text_config": UniversalTextConfig}

    def __init__(
        self,
        vision_hidden_size: int = 1152,
        vision_intermediate_size: int = 4304,
        vision_num_heads: int = 16,
        vision_patch_size: int = 14,
        vision_image_size: int = 56,
        video_temporal_patch_size: int = 2,
        text_config: dict[str, Any] | UniversalTextConfig | None = None,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        self.vision_hidden_size = int(vision_hidden_size)
        self.vision_intermediate_size = int(vision_intermediate_size)
        self.vision_num_heads = int(vision_num_heads)
        self.vision_patch_size = int(vision_patch_size)
        self.vision_image_size = int(vision_image_size)
        self.video_temporal_patch_size = int(video_temporal_patch_size)
        if isinstance(text_config, UniversalTextConfig):
            self.text_config = text_config
        elif isinstance(text_config, dict):
            self.text_config = UniversalTextConfig(**text_config)
        else:
            self.text_config = UniversalTextConfig()
        self.vocab_size = self.text_config.vocab_size
        self.hidden_size = self.text_config.hidden_size
        self.num_hidden_layers = self.text_config.num_hidden_layers
        self.num_attention_heads = self.text_config.num_attention_heads
        self.num_key_value_heads = self.text_config.num_key_value_heads
        self.head_dim = self.text_config.head_dim
        self.max_position_embeddings = self.text_config.max_position_embeddings
        self.use_cache = bool(use_cache)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )


class UniversalAudioConfig(PretrainedConfig):
    """
    Audio-Language model configuration with `Conv1d` (`conv1`, strided `conv2`, `groups=16`
    `grouped_conv`, and `groups=D` `depthwise_conv`), `3D` `embed_positions` passthrough, audio
    encoder + projector, and causal decoder with `proj_out` tied to `model.decoder.embed_tokens`.
    """

    model_type = "universal_audio"

    def __init__(
        self,
        num_mel_bins: int = 80,
        audio_hidden_size: int = 1024,
        audio_intermediate_size: int = 2048,
        audio_num_heads: int = 8,
        audio_conv_groups: int = 16,
        audio_max_positions: int = 32,
        vocab_size: int = 32000,
        hidden_size: int = 2048,
        intermediate_size: int = 5632,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        self.num_mel_bins = int(num_mel_bins)
        self.audio_hidden_size = int(audio_hidden_size)
        self.audio_intermediate_size = int(audio_intermediate_size)
        self.audio_num_heads = int(audio_num_heads)
        self.audio_conv_groups = int(audio_conv_groups)
        self.audio_max_positions = int(audio_max_positions)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.use_cache = bool(use_cache)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )


class _UniversalDiverseMoeConfigBase(PretrainedConfig):
    """Shared configuration base for `2D`, fused `3D`, and separate `3D` Mixture-of-Experts models."""

    moe_layout: str = "per_expert_2d"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 1536,
        moe_intermediate_size: int = 768,
        shared_expert_intermediate_size: int = 3584,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 6,
        num_local_experts: int = 16,
        num_experts_per_tok: int = 2,
        norm_topk_prob: bool = True,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.shared_expert_intermediate_size = int(shared_expert_intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.num_local_experts = int(num_local_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.use_cache = bool(use_cache)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )


class UniversalDiverseMoe2dConfig(_UniversalDiverseMoeConfigBase):
    model_type = "universal_diverse_moe_2d"
    moe_layout = "per_expert_2d"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)


class UniversalDiverseMoe3dFusedConfig(_UniversalDiverseMoeConfigBase):
    model_type = "universal_diverse_moe_3d_fused"
    moe_layout = "fused_3d"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)


class UniversalDiverseMoe3dSeparateConfig(_UniversalDiverseMoeConfigBase):
    model_type = "universal_diverse_moe_3d_separate"
    moe_layout = "separate_3d"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)


class _RMSNorm(nn.Module):
    """Exact `FP32`-variance root-mean-square layer normalization with `1D` `weight` parameter."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(var + self.eps)
        return (normed * self.weight.to(torch.float32)).to(x.dtype)


class _RotaryEmbedding(nn.Module):
    """`CUDAGraph`-safe rotary position embedding caching initialized `FP32` `inv_freq` per device."""

    def __init__(self, head_dim: int, max_position_embeddings: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.base = float(base)
        self._inv_freq_by_device: dict[torch.device, torch.Tensor] = {}

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        cached = self._inv_freq_by_device.get(device)
        if cached is None or cached.device != device:
            cached = 1.0 / (
                self.base
                ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / float(self.head_dim))
            )
            self._inv_freq_by_device[device] = cached
        return cached

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv = self._get_inv_freq(x.device)
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (_rotate_half(q) * sin_u), (k * cos_u) + (_rotate_half(k) * sin_u)


class _CausalSelfAttention(nn.Module):
    """
    Grouped-query causal self-attention compatible with both `DynamicCache` and `StaticCache`
    (`0` `.item()` / `.nonzero()` host syncs during `torch.cuda.CUDAGraph` capture and replay).
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_attention_heads)
        self.num_kv_heads = int(num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.layer_idx = int(layer_idx)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_allow: torch.Tensor,
        past_key_values: Any = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rotary(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)

        if self.num_kv_groups > 1:
            k_exp = k.unsqueeze(2).expand(bsz, self.num_kv_heads, self.num_kv_groups, -1, self.head_dim).reshape(
                bsz, self.num_heads, -1, self.head_dim
            )
            v_exp = v.unsqueeze(2).expand(bsz, self.num_kv_heads, self.num_kv_groups, -1, self.head_dim).reshape(
                bsz, self.num_heads, -1, self.head_dim
            )
        else:
            k_exp = k
            v_exp = v

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        scores = scores.to(torch.float32).masked_fill(~causal_allow, -1.0e30)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v_exp.dtype)
        attn_out = torch.matmul(probs, v_exp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(attn_out)


class _SwiGLUMLP(nn.Module):
    """Standard SwiGLU feed-forward network (`gate_proj`, `up_proj`, `down_proj`)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _DenseDecoderLayer(nn.Module):
    """Single causal decoder block combining `_CausalSelfAttention` and `_SwiGLUMLP`."""

    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _CausalSelfAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            layer_idx=layer_idx,
        )
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _SwiGLUMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_allow: torch.Tensor,
        past_key_values: Any = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            cos=cos,
            sin=sin,
            causal_allow=causal_allow,
            past_key_values=past_key_values,
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


def _build_positions_and_causal_mask(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    past_key_values: Any,
    position_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Construct `position_ids` (`[B, seq_len]`) and `causal_allow` (`[1, 1, seq_len, kv_len]` bool)
    without calling `int(...)` or `.item()` on `StaticCache.get_seq_length()` (`0D` GPU tensor).
    """
    past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
    cache_pos = torch.arange(seq_len, device=device, dtype=torch.long) + past_seen
    pos_ids = position_ids if position_ids is not None else cache_pos.unsqueeze(0).expand(batch_size, -1)
    if past_key_values is not None:
        kv_len, _ = past_key_values.get_mask_sizes(seq_len, 0)
    else:
        kv_len = seq_len
    kv_idx = torch.arange(kv_len, device=device, dtype=torch.long)
    causal_allow = kv_idx.view(1, 1, 1, kv_len) <= cache_pos.view(1, 1, seq_len, 1)
    return pos_ids, causal_allow


class _DenseDecoderBackbone(nn.Module):
    """Token embedding + `N`-layer causal decoder backbone."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_DenseDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = _RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
    ) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            inputs_embeds = self.embed_tokens(input_ids)
        bsz, seq_len, _ = inputs_embeds.shape
        pos_ids, causal_allow = _build_positions_and_causal_mask(
            bsz, seq_len, inputs_embeds.device, past_key_values, position_ids
        )
        cos, sin = self.rotary_emb(inputs_embeds, pos_ids)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cos=cos,
                sin=sin,
                causal_allow=causal_allow,
                past_key_values=past_key_values,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class UniversalLanguageForCausalLM(PreTrainedModel, GenerationMixin):
    """Nested causal language model (`language_model` inside `UniversalVlmForCausalLM`)."""

    config_class = UniversalTextConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: UniversalTextConfig) -> None:
        super().__init__(config)
        self.model = _DenseDecoderBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        _ = (use_cache, kwargs)
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        hidden = out.last_hidden_state
        sl = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        logits = self.lm_head(hidden[:, sl, :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=out.past_key_values)


class _VisionPatchEmbeddings(nn.Module):
    """
    SigLIP/CLIP-style vision patch embedder owning `4D` `patch_embedding` (`Conv2d`) plus `3D`
    `cls_token` and `pos_embed` `GenericNd` passthrough parameters.

    Queries `self.patch_embedding.weight.dtype` and `self.patch_embedding.weight.device` directly
    inside `forward()` to exercise `bind_multimodal_conv_parent_shims` while `weight` stays `None` at rest.
    """

    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__()
        v_dim = config.vision_hidden_size
        p_sz = config.vision_patch_size
        grid = config.vision_image_size // p_sz
        num_patches = grid * grid
        self.cls_token = nn.Parameter(torch.zeros(1, 1, v_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, v_dim))
        self.patch_embedding = nn.Conv2d(3, v_dim, kernel_size=p_sz, stride=p_sz, bias=True)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        target_dtype = self.patch_embedding.weight.dtype
        target_device = self.patch_embedding.weight.device
        patches = self.patch_embedding(pixel_values.to(dtype=target_dtype, device=target_device))
        tokens = patches.flatten(2).transpose(1, 2)
        cls_tok = self.cls_token.to(dtype=tokens.dtype, device=tokens.device).expand(tokens.shape[0], -1, -1)
        seq = torch.cat((cls_tok, tokens), dim=1)
        pos = self.pos_embed[:, : seq.shape[1], :].to(dtype=seq.dtype, device=seq.device)
        return seq + pos


class _SiglipVisionAttention(nn.Module):
    """Bidirectional vision encoder multi-head attention (`1152 -> 1152`)."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.out_proj(ctx)


class _SiglipVisionMLP(nn.Module):
    """SigLIP non-power-of-two vision feed-forward block (`1152 -> 4304 -> 1152`)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _SiglipVisionEncoderLayer(nn.Module):
    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__()
        self.layernorm1 = _RMSNorm(config.vision_hidden_size, 1e-5)
        self.self_attn = _SiglipVisionAttention(config.vision_hidden_size, config.vision_num_heads)
        self.layernorm2 = _RMSNorm(config.vision_hidden_size, 1e-5)
        self.mlp = _SiglipVisionMLP(config.vision_hidden_size, config.vision_intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layernorm1(x))
        x = x + self.mlp(self.layernorm2(x))
        return x


class _SiglipVisionEncoder(nn.Module):
    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_SiglipVisionEncoderLayer(config)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _VisionTower(nn.Module):
    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__()
        self.embeddings = _VisionPatchEmbeddings(config)
        self.encoder = _SiglipVisionEncoder(config)
        self.post_layernorm = _RMSNorm(config.vision_hidden_size, 1e-5)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.post_layernorm(self.encoder(self.embeddings(pixel_values)))


class _VideoPatchEmbed(nn.Module):
    """
    Qwen2-VL-style `5D` `Conv3d` video patch embedder querying `self.proj.weight.dtype` and
    `self.proj.weight.device` inside `forward()` to exercise `bind_multimodal_conv_parent_shims`.
    """

    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__()
        t_p = config.video_temporal_patch_size
        s_p = config.vision_patch_size
        self.proj = nn.Conv3d(
            3,
            config.vision_hidden_size,
            kernel_size=(t_p, s_p, s_p),
            stride=(t_p, s_p, s_p),
            bias=False,
        )

    def forward(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        vid_dtype = self.proj.weight.dtype
        vid_device = self.proj.weight.device
        out_5d = self.proj(pixel_values_videos.to(dtype=vid_dtype, device=vid_device))
        return out_5d.flatten(2).transpose(1, 2)


class _VideoVisualModule(nn.Module):
    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__()
        self.patch_embed = _VideoPatchEmbed(config)

    def forward(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        return self.patch_embed(pixel_values_videos)


class _MultiModalProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, out_dim, bias=False)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class UniversalVlmForCausalLM(PreTrainedModel, GenerationMixin):
    """
    Vision-Language-Video causal model exercising `Lsi4Conv2d`, `Lsi4Conv3d`, `3D` `GenericNd`
    `pos_embed`/`cls_token`, SigLIP `1152 <-> 4304` `Lsi4Linear`, `multi_modal_projector`, and
    nested `language_model.lm_head` tied to `language_model.model.embed_tokens` (`ExactFunnel`).
    """

    config_class = UniversalVlmConfig

    def __init__(self, config: UniversalVlmConfig) -> None:
        super().__init__(config)
        self.vision_tower = _VisionTower(config)
        self.visual = _VideoVisualModule(config)
        self.multi_modal_projector = _MultiModalProjector(
            config.vision_hidden_size, config.text_config.hidden_size
        )
        self.language_model = UniversalLanguageForCausalLM(config.text_config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.language_model.set_output_embeddings(new_embeddings)

    def _synthesize_multimodal_inputs(
        self,
        input_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministically synthesize `[B, 3, 56, 56]` image and `[B, 3, 4, 28, 28]` video inputs from `input_ids`."""
        bsz = int(input_ids.shape[0])
        dev = input_ids.device
        seed_f = ((input_ids[:, :1].to(torch.float32) % 17.0) - 8.0) * 0.0625
        img_grid = torch.linspace(-0.5, 0.5, 3 * 56 * 56, device=dev, dtype=torch.float32).view(1, 3, 56, 56)
        vid_grid = torch.linspace(-0.5, 0.5, 3 * 4 * 28 * 28, device=dev, dtype=torch.float32).view(
            1, 3, 4, 28, 28
        )
        pv = (img_grid + seed_f.view(bsz, 1, 1, 1)).to(dtype=dtype)
        pvv = (vid_grid - seed_f.view(bsz, 1, 1, 1, 1)).to(dtype=dtype)
        return pv, pvv

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        _ = (attention_mask, kwargs)
        if input_ids is None:
            raise ValueError("input_ids is required")
        tok_embeds = self.language_model.get_input_embeddings()(input_ids)

        run_mm = (pixel_values is not None) or (pixel_values_videos is not None) or (int(input_ids.shape[1]) > 1)
        if run_mm:
            if pixel_values is None or pixel_values_videos is None:
                syn_pv, syn_pvv = self._synthesize_multimodal_inputs(input_ids, tok_embeds.dtype)
                if pixel_values is None:
                    pixel_values = syn_pv
                if pixel_values_videos is None:
                    pixel_values_videos = syn_pvv
            vis_tokens = self.vision_tower(pixel_values)
            vid_tokens = self.visual(pixel_values_videos)
            mm_pooled = (vis_tokens.mean(dim=1, keepdim=True) + vid_tokens.mean(dim=1, keepdim=True)) * 0.5
            mm_proj = self.multi_modal_projector(mm_pooled.to(tok_embeds.dtype))
            tok_embeds = tok_embeds + mm_proj * 0.125

        return self.language_model(
            inputs_embeds=tok_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
        )


class _AudioConvFrontend(nn.Module):
    """
    Whisper/Qwen2-Audio `1D` convolution stack owning `conv1` (`[D, 80, 3]`, `pad=1`), strided
    `conv2` (`[D, D, 3]`, `stride=2, pad=1`), grouped `grouped_conv` (`groups=16`, `[D, D//16, 3]`),
    and depthwise `depthwise_conv` (`groups=D`, `[D, 1, 4]`, preserved as native `Passthrough`).

    Queries `self.conv1.weight.dtype` inside `forward()` to exercise `bind_multimodal_conv_parent_shims`.
    """

    def __init__(self, config: UniversalAudioConfig) -> None:
        super().__init__()
        d = config.audio_hidden_size
        g = config.audio_conv_groups
        self.conv1 = nn.Conv1d(config.num_mel_bins, d, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv1d(d, d, kernel_size=3, stride=2, padding=1, bias=True)
        self.grouped_conv = nn.Conv1d(d, d, kernel_size=3, stride=1, padding=1, groups=g, bias=True)
        self.depthwise_conv = nn.Conv1d(d, d, kernel_size=4, stride=1, padding=0, groups=d, bias=False)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        conv_dtype = self.conv1.weight.dtype
        conv_device = self.conv1.weight.device
        x = F.gelu(self.conv1(input_features.to(dtype=conv_dtype, device=conv_device)), approximate="tanh")
        x = F.gelu(self.conv2(x), approximate="tanh")
        x = F.gelu(self.grouped_conv(x), approximate="tanh")
        x = self.depthwise_conv(x)
        return x.transpose(1, 2).contiguous()


class _AudioPositionHolder(nn.Module):
    """Holds `3D` `[1, S, D]` sinusoidal/learned `embed_positions.weight` (`GenericNd` passthrough)."""

    def __init__(self, max_positions: int, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, max_positions, hidden_size))

    def forward(self, seq_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return self.weight[:, :seq_len, :].to(dtype=dtype, device=device)


class _AudioEncoderSubmodel(nn.Module):
    def __init__(self, config: UniversalAudioConfig) -> None:
        super().__init__()
        d = config.audio_hidden_size
        self.embed_positions = _AudioPositionHolder(config.audio_max_positions, d)
        self.layernorm1 = _RMSNorm(d, 1e-5)
        self.self_attn = _SiglipVisionAttention(d, config.audio_num_heads)
        self.layernorm2 = _RMSNorm(d, 1e-5)
        self.fc1 = nn.Linear(d, config.audio_intermediate_size, bias=False)
        self.fc2 = nn.Linear(config.audio_intermediate_size, d, bias=False)
        self.layer_norm = _RMSNorm(d, 1e-5)

    def forward(self, conv_frames: torch.Tensor) -> torch.Tensor:
        x = conv_frames + self.embed_positions(conv_frames.shape[1], conv_frames.dtype, conv_frames.device)
        x = x + self.self_attn(self.layernorm1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.layernorm2(x)), approximate="tanh"))
        return self.layer_norm(x)


class _AudioEncoderDecoderContainer(nn.Module):
    def __init__(self, config: UniversalAudioConfig) -> None:
        super().__init__()
        self.encoder = _AudioEncoderSubmodel(config)
        self.decoder = _DenseDecoderBackbone(config)


class UniversalAudioForCausalLM(PreTrainedModel, GenerationMixin):
    """
    Audio-Language model exercising `Lsi4Conv1d` (`conv1`, strided `conv2`, `groups=16`
    `grouped_conv`), verbatim `Passthrough` depthwise `nn.Conv1d` (`[512, 1, 4]`), `3D`
    `model.encoder.embed_positions.weight` passthrough, and `proj_out` tied to
    `model.decoder.embed_tokens` (`ExactFunnel`).
    """

    config_class = UniversalAudioConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"proj_out.weight": "model.decoder.embed_tokens.weight"}

    def __init__(self, config: UniversalAudioConfig) -> None:
        super().__init__(config)
        self.audio_tower = _AudioConvFrontend(config)
        self.model = _AudioEncoderDecoderContainer(config)
        self.audio_projector = nn.Linear(config.audio_hidden_size, config.hidden_size, bias=False)
        self.proj_out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.decoder.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.decoder.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.proj_out

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.proj_out = new_embeddings

    def _synthesize_audio_features(self, input_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Deterministically synthesize `[B, 80, 70]` log-mel spectrogram features (`70 -> 35 -> 35 -> 32` frames)."""
        bsz = int(input_ids.shape[0])
        dev = input_ids.device
        seed_f = ((input_ids[:, :1].to(torch.float32) % 19.0) - 9.0) * 0.0625
        mel_grid = torch.linspace(-0.5, 0.5, 80 * 70, device=dev, dtype=torch.float32).view(1, 80, 70)
        return (mel_grid + seed_f.view(bsz, 1, 1)).to(dtype=dtype)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        _ = (attention_mask, kwargs)
        if input_ids is None:
            raise ValueError("input_ids is required")
        tok_embeds = self.model.decoder.embed_tokens(input_ids)

        run_audio = (input_features is not None) or (int(input_ids.shape[1]) > 1)
        if run_audio:
            if input_features is None:
                input_features = self._synthesize_audio_features(input_ids, tok_embeds.dtype)
            conv_frames = self.audio_tower(input_features)
            enc_out = self.model.encoder(conv_frames)
            aud_summary = self.audio_projector(enc_out.mean(dim=1, keepdim=True).to(tok_embeds.dtype))
            tok_embeds = tok_embeds + aud_summary * 0.125

        dec_out = self.model.decoder(
            inputs_embeds=tok_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        hidden = dec_out.last_hidden_state
        sl = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        logits = self.proj_out(hidden[:, sl, :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=dec_out.past_key_values)


class UniversalTopKRouter(nn.Module):
    """
    HuggingFace `5.x`-style custom `*TopKRouter` owning a bare `2D` `nn.Parameter` `weight`
    (`[num_experts, hidden_dim]`) replaced by `Lsi4TopKRouter` during BitLock loading.
    """

    def __init__(self, config: _UniversalDiverseMoeConfigBase) -> None:
        super().__init__()
        self.top_k = int(config.num_experts_per_tok)
        self.num_experts = int(config.num_local_experts)
        self.hidden_dim = int(config.hidden_size)
        self.norm_topk_prob = bool(config.norm_topk_prob)
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_2d = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(x_2d, self.weight)
        probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            denom = top_w.sum(dim=-1, keepdim=True)
            top_w = torch.where(denom != 0.0, top_w / denom, torch.zeros_like(top_w))
        return router_logits, top_w.to(router_logits.dtype), top_idx


class UniversalDiverseMoeExperts(nn.Module):
    """
    `CUDAGraph`-compatible `3D` Mixture-of-Experts block supporting both fused
    `(gate_up_proj, down_proj)` and separate `(gate_proj, up_proj, down_proj)` `3D` parameters
    using `index_select` + batched `torch.bmm` (`0` `.nonzero()` / `.item()` host syncs).
    """

    def __init__(self, config: _UniversalDiverseMoeConfigBase) -> None:
        super().__init__()
        self.num_experts = int(config.num_local_experts)
        self.hidden_dim = int(config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        self.act_fn = nn.SiLU()
        self._has_fused = config.moe_layout != "separate_3d"
        if self._has_fused:
            self.gate_up_proj = nn.Parameter(
                torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
            )
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
            )
        else:
            self.gate_proj = nn.Parameter(
                torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
            )
            self.up_proj = nn.Parameter(
                torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
            )
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        x_2d = hidden_states.reshape(-1, self.hidden_dim)
        t_cnt = int(x_2d.shape[0])
        k_sel = int(top_k_index.shape[-1])
        flat_idx = top_k_index.reshape(-1).to(torch.long)
        x_rep = x_2d.unsqueeze(1).expand(t_cnt, k_sel, self.hidden_dim).reshape(t_cnt * k_sel, 1, self.hidden_dim)

        if self._has_fused:
            w_gu = self.gate_up_proj.index_select(0, flat_idx)
            gu = torch.bmm(x_rep, w_gu.transpose(1, 2)).squeeze(1)
            g, u = gu.chunk(2, dim=-1)
        else:
            w_g = self.gate_proj.index_select(0, flat_idx)
            w_u = self.up_proj.index_select(0, flat_idx)
            g = torch.bmm(x_rep, w_g.transpose(1, 2)).squeeze(1)
            u = torch.bmm(x_rep, w_u.transpose(1, 2)).squeeze(1)

        inter = (F.silu(g.to(torch.float32)) * u.to(torch.float32)).to(orig_dtype).unsqueeze(1)
        w_dn = self.down_proj.index_select(0, flat_idx)
        dn = torch.bmm(inter, w_dn.transpose(1, 2)).squeeze(1)
        weighted = dn.view(t_cnt, k_sel, self.hidden_dim).to(torch.float32) * top_k_weights.view(
            t_cnt, k_sel, 1
        ).to(torch.float32)
        return weighted.sum(dim=1).to(orig_dtype)


class _DiverseSparseMoeBlock(nn.Module):
    """
    Combines `UniversalTopKRouter` (`mlp.gate`), `UniversalDiverseMoeExperts` (`mlp.experts`),
    Qwen2MoE/DeepSeek-style `mlp.shared_expert`, and `[1, H]` `mlp.shared_expert_gate`.
    """

    def __init__(self, config: _UniversalDiverseMoeConfigBase) -> None:
        super().__init__()
        self.gate = UniversalTopKRouter(config)
        self.experts = UniversalDiverseMoeExperts(config)
        self.shared_expert = _SwiGLUMLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, h_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, h_dim)
        _, top_w, top_idx = self.gate(flat)
        routed = self.experts(flat, top_idx, top_w)
        shared = torch.sigmoid(self.shared_expert_gate(flat).to(torch.float32)).to(flat.dtype) * self.shared_expert(
            flat
        )
        return (routed + shared).view(bsz, seq_len, h_dim)


class _DiverseMoeDecoderLayer(nn.Module):
    def __init__(self, config: _UniversalDiverseMoeConfigBase, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _CausalSelfAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            layer_idx=layer_idx,
        )
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _DiverseSparseMoeBlock(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_allow: torch.Tensor,
        past_key_values: Any = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            cos=cos,
            sin=sin,
            causal_allow=causal_allow,
            past_key_values=past_key_values,
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _DiverseMoeBackbone(nn.Module):
    def __init__(self, config: _UniversalDiverseMoeConfigBase) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_DiverseMoeDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = _RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
    ) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            inputs_embeds = self.embed_tokens(input_ids)
        bsz, seq_len, _ = inputs_embeds.shape
        pos_ids, causal_allow = _build_positions_and_causal_mask(
            bsz, seq_len, inputs_embeds.device, past_key_values, position_ids
        )
        cos, sin = self.rotary_emb(inputs_embeds, pos_ids)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cos=cos,
                sin=sin,
                causal_allow=causal_allow,
                past_key_values=past_key_values,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class _UniversalDiverseMoeForCausalLMBase(PreTrainedModel, GenerationMixin):
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: _UniversalDiverseMoeConfigBase) -> None:
        super().__init__(config)
        self.model = _DiverseMoeBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        _ = (use_cache, kwargs)
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        hidden = out.last_hidden_state
        sl = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        logits = self.lm_head(hidden[:, sl, :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=out.past_key_values)


class UniversalDiverseMoe2dForCausalLM(_UniversalDiverseMoeForCausalLMBase):
    config_class = UniversalDiverseMoe2dConfig

    def __init__(self, config: UniversalDiverseMoe2dConfig) -> None:
        super().__init__(config)


class UniversalDiverseMoe3dFusedForCausalLM(_UniversalDiverseMoeForCausalLMBase):
    config_class = UniversalDiverseMoe3dFusedConfig

    def __init__(self, config: UniversalDiverseMoe3dFusedConfig) -> None:
        super().__init__(config)


class UniversalDiverseMoe3dSeparateForCausalLM(_UniversalDiverseMoeForCausalLMBase):
    config_class = UniversalDiverseMoe3dSeparateConfig

    def __init__(self, config: UniversalDiverseMoe3dSeparateConfig) -> None:
        super().__init__(config)


_MODELS_REGISTERED = False


def register_universal_fixture_models() -> None:
    """
    Idempotently register all universal multimodal and diverse Mixture-of-Experts configs, causal
    language models, and Mixtral `w1`/`w3`/`w2` -> `gate_up_proj`/`down_proj` `WeightConverter`s.
    """
    global _MODELS_REGISTERED
    if _MODELS_REGISTERED:
        return

    for model_type, cfg_cls, mdl_cls in (
        ("universal_text_lm", UniversalTextConfig, UniversalLanguageForCausalLM),
        ("universal_vlm", UniversalVlmConfig, UniversalVlmForCausalLM),
        ("universal_audio", UniversalAudioConfig, UniversalAudioForCausalLM),
        ("universal_diverse_moe_2d", UniversalDiverseMoe2dConfig, UniversalDiverseMoe2dForCausalLM),
        ("universal_diverse_moe_3d_fused", UniversalDiverseMoe3dFusedConfig, UniversalDiverseMoe3dFusedForCausalLM),
        (
            "universal_diverse_moe_3d_separate",
            UniversalDiverseMoe3dSeparateConfig,
            UniversalDiverseMoe3dSeparateForCausalLM,
        ),
    ):
        AutoConfig.register(model_type, cfg_cls, exist_ok=True)
        AutoModelForCausalLM.register(cfg_cls, mdl_cls, exist_ok=True)

    register_checkpoint_conversion_mapping(
        "universal_diverse_moe_2d",
        [
            WeightConverter(
                source_patterns=[
                    "mlp.experts.*.w1.weight",
                    "mlp.experts.*.w3.weight",
                ],
                target_patterns="mlp.experts.gate_up_proj",
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            WeightConverter(
                source_patterns="mlp.experts.*.w2.weight",
                target_patterns="mlp.experts.down_proj",
                operations=[MergeModulelist(dim=0)],
            ),
        ],
        overwrite=True,
    )
    _MODELS_REGISTERED = True


# --- Stage 3: Deterministic `7`-Dtype Trained-Like `.safetensors` Builders ---


def _torch_float_dtype(dtype_key: str) -> torch.dtype:
    if dtype_key == "fp16":
        return torch.float16
    if dtype_key == "fp32":
        return torch.float32
    return torch.bfloat16


def _torch_dtype_json_str(dtype_key: str) -> str:
    if dtype_key == "fp16":
        return "float16"
    if dtype_key == "fp32":
        return "float32"
    return "bfloat16"


def _sample_bounded_octave_float(
    shape: tuple[int, ...],
    gen: torch.Generator,
    out_dtype: torch.dtype,
    base_scale: float = 0.03125,
    zero_prob: float = 0.16,
) -> torch.Tensor:
    """
    Sample continuous IEEE-754 weights bounded within a `6`-octave per-row dynamic window with
    `zero_prob` exact `+0.0` entries (`0` out-of-window `NAT_CSR` outliers -> `BF16`, `FP16`, and
    `FP32` tiles compress cleanly via `8`-octave `de3` subformats).
    """
    rows = int(shape[0])
    rest = int(math.prod(shape[1:])) if len(shape) > 1 else 1
    row_idx = torch.arange(rows, dtype=torch.int64).view(rows, 1)
    row_mult = torch.pow(2.0, -((row_idx % 3).to(torch.float32))) * float(base_scale)

    oct_off = torch.randint(0, 6, (rows, rest), generator=gen, dtype=torch.int32).to(torch.float32)
    mant = 1.0 + torch.rand((rows, rest), generator=gen, dtype=torch.float32) * 0.984375
    sgn = (torch.randint(0, 2, (rows, rest), generator=gen, dtype=torch.int32) * 2 - 1).to(torch.float32)
    keep = torch.rand((rows, rest), generator=gen, dtype=torch.float32) >= float(zero_prob)
    signed_vals = sgn * mant * torch.pow(2.0, -oct_off) * row_mult
    vals = torch.where(keep, signed_vals, torch.zeros_like(signed_vals))
    return vals.reshape(shape).to(dtype=out_dtype).contiguous()


def _sample_structured_vocab_table(
    vocab_size: int,
    hidden_size: int,
    gen: torch.Generator,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Construct a full-rank `[vocab_size, hidden_size]` token embedding / tied language-model head
    matrix with:
      1. Bounded `6`-octave per-row dynamic range and canonical `+0.0` zeros (`0` `NAT_CSR`
         outliers) so swizzled `de3` (`BF16`/`FP16`/`FP32`) and `2`-Plane `ExactFunnel` shrink
         strictly below native `.safetensors`.
      2. Eight disjoint `64`-column positive-sign sectors (`sector = row_idx % 8`) paired with `8`
         unique salient token rows (`salient_id[s] = 256 + s * 4000 + s`, `3x` dyadic scale `0.09375`
         vs `0.03125` background) so every prompt deterministically selects its sector's unique
         salient token with `>= +6.0` logit margin (`0` ties, `0` `BF16`-vs-`FP32` argmax flips)
         while keeping special tokens `0..=3` (`eos_token_id=2`) strongly suppressed.
    """
    oct_off = torch.randint(0, 6, (vocab_size, hidden_size), generator=gen, dtype=torch.int32).to(torch.float32)
    mant = 1.0 + torch.rand((vocab_size, hidden_size), generator=gen, dtype=torch.float32) * 0.984375
    sgn = (
        torch.randint(0, 2, (vocab_size, hidden_size), generator=gen, dtype=torch.int32) * 2 - 1
    ).to(torch.float32)
    keep_mask = torch.rand((vocab_size, hidden_size), generator=gen, dtype=torch.float32) >= 0.12

    sector_width = 64
    num_sectors = 8
    row_sectors = torch.arange(vocab_size, dtype=torch.long) % num_sectors
    for s in range(num_sectors):
        c0 = s * sector_width
        c1 = c0 + sector_width
        if c1 <= hidden_size:
            mask_s = row_sectors == s
            sgn[mask_s, c0:c1] = 1.0
            keep_mask[mask_s, c0:c1] = True

    sgn[:4, : min(hidden_size, num_sectors * sector_width)] = -1.0

    row_scale = torch.full((vocab_size, 1), 0.03125, dtype=torch.float32)
    for s in range(num_sectors):
        sid = (256 + s * 4000 + s) % vocab_size
        if sid >= 8:
            row_scale[sid] = 0.09375
    row_scale[:4] = 2.0**-10

    signed_vals = sgn * mant * torch.pow(2.0, -oct_off) * row_scale
    out = torch.where(keep_mask, signed_vals, torch.zeros_like(signed_vals))
    return out.to(dtype=out_dtype).contiguous()


def _sample_structured_router_gate(
    num_experts: int,
    hidden_size: int,
    gen: torch.Generator,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Construct a `[num_experts, hidden_size]` Mixture-of-Experts router gate aligned with the `8`
    embedding sectors (`expert 2*s` at scale `0.125` and `expert 2*s + 1` at scale `0.09375` on
    sector `s`) so `top_k = 2` expert selection maintains wide margins (`>= +4.0` router logit
    units over rank-3, `0` routing ties) while staying inside a `6`-octave per-row window.
    """
    oct_off = torch.randint(0, 6, (num_experts, hidden_size), generator=gen, dtype=torch.int32).to(torch.float32)
    mant = 1.0 + torch.rand((num_experts, hidden_size), generator=gen, dtype=torch.float32) * 0.984375
    sgn = (
        torch.randint(0, 2, (num_experts, hidden_size), generator=gen, dtype=torch.int32) * 2 - 1
    ).to(torch.float32)
    keep_mask = torch.rand((num_experts, hidden_size), generator=gen, dtype=torch.float32) >= 0.12

    row_scale = torch.full((num_experts, 1), 0.0625, dtype=torch.float32)
    sector_width = 64
    for e in range(num_experts):
        s = (e // 2) % 8
        c0 = s * sector_width
        c1 = c0 + sector_width
        if c1 <= hidden_size:
            sgn[e, c0:c1] = 1.0
            keep_mask[e, c0:c1] = True
        row_scale[e] = 0.125 if (e % 2 == 0) else 0.09375

    signed_vals = sgn * mant * torch.pow(2.0, -oct_off) * row_scale
    out = torch.where(keep_mask, signed_vals, torch.zeros_like(signed_vals))
    return out.to(dtype=out_dtype).contiguous()


def _emit_linear_tensors(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    out_features: int,
    in_features: int,
    dtype_key: str,
    gen: torch.Generator,
    base_scale: float = 0.03125,
) -> None:
    """
    Populate `<prefix>.*` weight and companion scale/zero tensors inside `tensors` matching upstream
    `.safetensors` conventions across all `7` supported formats.
    """
    if dtype_key in ("bf16", "fp16", "fp32"):
        dt = _torch_float_dtype(dtype_key)
        tensors[f"{prefix}.weight"] = _sample_bounded_octave_float(
            (out_features, in_features), gen=gen, out_dtype=dt, base_scale=base_scale
        )
        return

    if dtype_key == "fp8":
        w_f32 = _sample_bounded_octave_float(
            (out_features, in_features),
            gen=gen,
            out_dtype=torch.float32,
            base_scale=1.0,
            zero_prob=0.18,
        )
        # Scale magnitudes into normal E4M3 octave range [0.5, 16.0] (`0` subnormals, `~18%` zeros).
        w_fp8 = (w_f32 * 8.0).clamp(-16.0, 16.0).to(torch.float8_e4m3fn).contiguous()
        blk_n = (out_features + 127) // 128
        blk_k = (in_features + 127) // 128
        sc_choices = torch.tensor([1.0, 1.25, 1.5, 1.75], dtype=torch.float32) * (float(base_scale) / 16.0)
        sc_idx = torch.randint(0, 4, (blk_n, blk_k), generator=gen, dtype=torch.long)
        tensors[f"{prefix}.weight"] = w_fp8
        tensors[f"{prefix}.weight_scale_inv"] = sc_choices[sc_idx].contiguous()
        return

    if dtype_key == "int8":
        # Mix 2:4-sparse / narrow [-7..7] blocks (~65%) with wider [-31..31] INT8 blocks (~35%)
        # so multi-tier TOPS-Cascade shrinks INT8 strictly below 1 byte/elem while exercising INT8 tiles.
        n_quads = (out_features * in_features) // 4
        q_small = torch.randint(-7, 8, (n_quads, 4), generator=gen, dtype=torch.int8)
        # Zero 2 lanes per quad on the first 65% of quads (2:4 structured sparsity).
        sparse_cut = int(n_quads * 0.65)
        pair_pat = torch.randint(0, 6, (sparse_cut,), generator=gen, dtype=torch.long)
        zero_pairs = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 0, 1, 0],
                [1, 0, 0, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 1],
            ],
            dtype=torch.int8,
        )
        q_small[:sparse_cut] = q_small[:sparse_cut] * zero_pairs[pair_pat]
        if sparse_cut < n_quads:
            q_wide = torch.randint(-31, 32, (n_quads - sparse_cut, 4), generator=gen, dtype=torch.int8)
            q_small[sparse_cut:] = q_wide
        w_i8 = q_small.reshape(out_features, in_features).contiguous()
        sc_choices = torch.tensor([1.0, 1.25, 1.5, 1.75], dtype=torch.float32) * (float(base_scale) / 32.0)
        sc_idx = torch.randint(0, 4, (out_features, 1), generator=gen, dtype=torch.long)
        tensors[f"{prefix}.weight"] = w_i8
        tensors[f"{prefix}.weight_scale"] = sc_choices[sc_idx].contiguous()
        return

    if dtype_key == "gptq_int4":
        if in_features % 8 != 0 or out_features % 8 != 0:
            raise ValueError(f"GPTQ requires in_features ({in_features}) and out_features ({out_features}) % 8 == 0")
        group_size = 128
        n_groups = (in_features + group_size - 1) // group_size
        # Unsigned 4-bit codes centered at zero_point = 8 (`qzeros` nibble = 7 since GPTQ stores `z - 1`).
        n_quads = (in_features * out_features) // 4
        signed_q = torch.randint(-6, 7, (n_quads, 4), generator=gen, dtype=torch.int32)
        sparse_cut = int(n_quads * 0.70)
        pair_pat = torch.randint(0, 6, (sparse_cut,), generator=gen, dtype=torch.long)
        zero_pairs = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 0, 1, 0],
                [1, 0, 0, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 1],
            ],
            dtype=torch.int32,
        )
        signed_q[:sparse_cut] = signed_q[:sparse_cut] * zero_pairs[pair_pat]
        # `signed_q` is laid out row-major `[out_features, in_features]` so each 4-col quad aligns with `[16x64]` tiles!
        w_u4_nk = (signed_q.reshape(out_features, in_features) + 8).clamp(0, 15)
        w_u4_kn = w_u4_nk.t().contiguous().view(in_features // 8, 8, out_features)
        shifts = (torch.arange(8, dtype=torch.int32) * 4).view(1, 8, 1)
        qweight = (w_u4_kn << shifts).sum(dim=1, dtype=torch.int32).to(torch.int32).contiguous()
        qzeros = torch.full((n_groups, out_features // 8), 0x77777777, dtype=torch.int32)
        sc_choices = torch.tensor([1.0, 1.25, 1.5, 1.75], dtype=torch.float32) * (float(base_scale) / 8.0)
        sc_idx = torch.randint(0, 4, (n_groups, out_features), generator=gen, dtype=torch.long)
        scales = sc_choices[sc_idx].to(torch.bfloat16).contiguous()
        g_idx = (torch.arange(in_features, dtype=torch.int32) // int(group_size)).contiguous()
        tensors[f"{prefix}.qweight"] = qweight
        tensors[f"{prefix}.qzeros"] = qzeros
        tensors[f"{prefix}.scales"] = scales
        tensors[f"{prefix}.g_idx"] = g_idx
        return

    if dtype_key == "nvfp4":
        if in_features % 16 != 0:
            raise ValueError(f"NVFP4 requires in_features ({in_features}) % 16 == 0")
        n_quads = (out_features * in_features) // 4
        # Sample non-zero E2M1 nibbles `{1,2,3,4,5, 9,10,11,12,13}` and apply 2:4 quad sparsity on 70% of quads.
        nz_codes = torch.tensor([1, 2, 3, 4, 5, 9, 10, 11, 12, 13], dtype=torch.uint8)
        code_idx = torch.randint(0, len(nz_codes), (n_quads, 4), generator=gen, dtype=torch.long)
        quad_nibbles = nz_codes[code_idx]
        sparse_cut = int(n_quads * 0.70)
        pair_pat = torch.randint(0, 6, (sparse_cut,), generator=gen, dtype=torch.long)
        zero_pairs = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 0, 1, 0],
                [1, 0, 0, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 1],
            ],
            dtype=torch.uint8,
        )
        quad_nibbles[:sparse_cut] = quad_nibbles[:sparse_cut] * zero_pairs[pair_pat]
        nibbles = quad_nibbles.reshape(out_features, in_features // 2, 2)
        packed_u8 = (nibbles[:, :, 0] | (nibbles[:, :, 1] << 4)).to(torch.uint8).contiguous()
        ws_choices = torch.tensor([0.25, 0.375, 0.5, 0.75], dtype=torch.float32).to(torch.float8_e4m3fn)
        ws_idx = torch.randint(0, 4, (out_features, in_features // 16), generator=gen, dtype=torch.long)
        tensors[f"{prefix}.weight"] = packed_u8
        tensors[f"{prefix}.weight_scale"] = ws_choices[ws_idx].contiguous()
        tensors[f"{prefix}.weight_scale_2"] = torch.tensor([float(base_scale) * 0.75], dtype=torch.float32)
        return

    raise ValueError(f"Unsupported fixture dtype_key={dtype_key!r}")


def _attach_prequant_config_metadata(cfg_dict: dict[str, Any], dtype_key: str) -> None:
    """Attach upstream `compression_config` / `quantization_config` metadata for pre-quantized formats."""
    if dtype_key == "fp8":
        cfg_dict["compression_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    elif dtype_key == "int8":
        cfg_dict["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "quantization_status": "compressed",
        }
    elif dtype_key == "gptq_int4":
        cfg_dict["quantization_config"] = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "desc_act": True,
            "sym": True,
        }
    elif dtype_key == "nvfp4":
        cfg_dict["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
        }


def _emit_dense_decoder_backbone(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    dtype_key: str,
    gen: torch.Generator,
) -> None:
    float_dt = _torch_float_dtype(dtype_key)
    head_dim = hidden_size // num_heads
    kv_dim = num_kv_heads * head_dim

    tensors[f"{prefix}.embed_tokens.weight"] = _sample_structured_vocab_table(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen=gen,
        out_dtype=float_dt,
    )
    for idx in range(num_layers):
        lp = f"{prefix}.layers.{idx}"
        tensors[f"{lp}.input_layernorm.weight"] = (
            1.0 + 0.125 * torch.sin(torch.arange(hidden_size, dtype=torch.float32) * 0.07)
        ).to(float_dt)
        _emit_linear_tensors(tensors, f"{lp}.self_attn.q_proj", hidden_size, hidden_size, dtype_key, gen, 0.03125)
        _emit_linear_tensors(tensors, f"{lp}.self_attn.k_proj", kv_dim, hidden_size, dtype_key, gen, 0.03125)
        _emit_linear_tensors(tensors, f"{lp}.self_attn.v_proj", kv_dim, hidden_size, dtype_key, gen, 0.0078125)
        _emit_linear_tensors(tensors, f"{lp}.self_attn.o_proj", hidden_size, hidden_size, dtype_key, gen, 0.0078125)
        tensors[f"{lp}.post_attention_layernorm.weight"] = (
            1.0 + 0.125 * torch.cos(torch.arange(hidden_size, dtype=torch.float32) * 0.05)
        ).to(float_dt)
        _emit_linear_tensors(
            tensors, f"{lp}.mlp.gate_proj", intermediate_size, hidden_size, dtype_key, gen, 0.0078125
        )
        _emit_linear_tensors(
            tensors, f"{lp}.mlp.up_proj", intermediate_size, hidden_size, dtype_key, gen, 0.0078125
        )
        _emit_linear_tensors(
            tensors, f"{lp}.mlp.down_proj", hidden_size, intermediate_size, dtype_key, gen, 0.0078125
        )
    tensors[f"{prefix}.norm.weight"] = (
        4.0 + 0.5 * torch.sin(torch.arange(hidden_size, dtype=torch.float32) * 0.11)
    ).to(float_dt)


def build_fixture_checkpoint(
    family: str,
    dtype_key: str,
    out_dir: Path,
    seed: int = 20260605,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """
    Materialize a complete HuggingFace `.safetensors` checkpoint + offline tokenizer under `out_dir`
    for `(family, dtype_key)` (`vlm`, `audio`, `diverse_moe`, `diverse_moe_3d_fused`, or
    `diverse_moe_3d_separate`).
    """
    register_universal_fixture_models()
    if family not in FIXTURE_FAMILIES:
        raise ValueError(f"Unknown fixture family {family!r}; expected one of {FIXTURE_FAMILIES}")
    if dtype_key not in SUPPORTED_FIXTURE_DTYPES:
        raise ValueError(f"Unknown dtype_key {dtype_key!r}; expected one of {SUPPORTED_FIXTURE_DTYPES}")
    if family in ("diverse_moe_3d_fused", "diverse_moe_3d_separate") and dtype_key not in STACKED_MOE_3D_DTYPES:
        raise ValueError(f"{family} supports raw 3D float dtypes {STACKED_MOE_3D_DTYPES}, got {dtype_key!r}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    copy_offline_tokenizer_files(out_dir, repo_root=repo_root)

    case_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(f"{family}:{dtype_key}"))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + case_hash)

    float_dt = _torch_float_dtype(dtype_key)
    dt_json = _torch_dtype_json_str(dtype_key)
    tensors: dict[str, torch.Tensor] = {}

    if family == "vlm":
        cfg = UniversalVlmConfig()
        v_dim = cfg.vision_hidden_size
        v_inter = cfg.vision_intermediate_size
        p_sz = cfg.vision_patch_size
        t_sz = cfg.video_temporal_patch_size
        num_patches = (cfg.vision_image_size // p_sz) ** 2

        tensors["vision_tower.embeddings.cls_token"] = _sample_bounded_octave_float(
            (1, 1, v_dim), gen=gen, out_dtype=float_dt, base_scale=0.0625, zero_prob=0.05
        )
        tensors["vision_tower.embeddings.pos_embed"] = _sample_bounded_octave_float(
            (1, num_patches + 1, v_dim), gen=gen, out_dtype=float_dt, base_scale=0.0625, zero_prob=0.05
        )
        tensors["vision_tower.embeddings.patch_embedding.weight"] = _sample_bounded_octave_float(
            (v_dim, 3, p_sz, p_sz), gen=gen, out_dtype=float_dt, base_scale=0.03125
        )
        tensors["vision_tower.embeddings.patch_embedding.bias"] = (
            torch.linspace(-0.0625, 0.0625, v_dim, dtype=torch.float32).to(float_dt).contiguous()
        )
        tensors["vision_tower.encoder.layers.0.layernorm1.weight"] = torch.ones(v_dim, dtype=float_dt)
        for attn_p in ("q_proj", "k_proj", "v_proj", "out_proj"):
            _emit_linear_tensors(
                tensors, f"vision_tower.encoder.layers.0.self_attn.{attn_p}", v_dim, v_dim, dtype_key, gen, 0.03125
            )
        tensors["vision_tower.encoder.layers.0.layernorm2.weight"] = torch.ones(v_dim, dtype=float_dt)
        _emit_linear_tensors(
            tensors, "vision_tower.encoder.layers.0.mlp.fc1", v_inter, v_dim, dtype_key, gen, 0.03125
        )
        _emit_linear_tensors(
            tensors, "vision_tower.encoder.layers.0.mlp.fc2", v_dim, v_inter, dtype_key, gen, 0.015625
        )
        tensors["vision_tower.post_layernorm.weight"] = torch.ones(v_dim, dtype=float_dt)

        tensors["visual.patch_embed.proj.weight"] = _sample_bounded_octave_float(
            (v_dim, 3, t_sz, p_sz, p_sz), gen=gen, out_dtype=float_dt, base_scale=0.03125
        )

        _emit_linear_tensors(
            tensors, "multi_modal_projector.linear_1", cfg.text_config.hidden_size, v_dim, dtype_key, gen, 0.015625
        )
        _emit_linear_tensors(
            tensors,
            "multi_modal_projector.linear_2",
            cfg.text_config.hidden_size,
            cfg.text_config.hidden_size,
            dtype_key,
            gen,
            0.0078125,
        )
        _emit_dense_decoder_backbone(
            tensors=tensors,
            prefix="language_model.model",
            vocab_size=cfg.text_config.vocab_size,
            hidden_size=cfg.text_config.hidden_size,
            intermediate_size=cfg.text_config.intermediate_size,
            num_layers=cfg.text_config.num_hidden_layers,
            num_heads=cfg.text_config.num_attention_heads,
            num_kv_heads=cfg.text_config.num_key_value_heads,
            dtype_key=dtype_key,
            gen=gen,
        )
        cfg_dict = cfg.to_dict()
        cfg_dict["architectures"] = ["UniversalVlmForCausalLM"]
        cfg_dict["dtype"] = dt_json
        cfg_dict["torch_dtype"] = dt_json
        cfg_dict["text_config"]["dtype"] = dt_json
        cfg_dict["text_config"]["torch_dtype"] = dt_json
        _attach_prequant_config_metadata(cfg_dict, dtype_key)

    elif family == "audio":
        cfg = UniversalAudioConfig()
        a_dim = cfg.audio_hidden_size
        a_inter = cfg.audio_intermediate_size
        g = cfg.audio_conv_groups

        tensors["audio_tower.conv1.weight"] = _sample_bounded_octave_float(
            (a_dim, cfg.num_mel_bins, 3), gen=gen, out_dtype=float_dt, base_scale=0.03125
        )
        tensors["audio_tower.conv1.bias"] = torch.linspace(-0.05, 0.05, a_dim, dtype=torch.float32).to(float_dt)
        tensors["audio_tower.conv2.weight"] = _sample_bounded_octave_float(
            (a_dim, a_dim, 3), gen=gen, out_dtype=float_dt, base_scale=0.03125
        )
        tensors["audio_tower.conv2.bias"] = torch.linspace(-0.05, 0.05, a_dim, dtype=torch.float32).to(float_dt)
        tensors["audio_tower.grouped_conv.weight"] = _sample_bounded_octave_float(
            (a_dim, a_dim // g, 3), gen=gen, out_dtype=float_dt, base_scale=0.03125
        )
        tensors["audio_tower.grouped_conv.bias"] = torch.linspace(-0.05, 0.05, a_dim, dtype=torch.float32).to(
            float_dt
        )
        tensors["audio_tower.depthwise_conv.weight"] = _sample_bounded_octave_float(
            (a_dim, 1, 4), gen=gen, out_dtype=float_dt, base_scale=0.0625, zero_prob=0.05
        )
        tensors["model.encoder.embed_positions.weight"] = _sample_bounded_octave_float(
            (1, cfg.audio_max_positions, a_dim), gen=gen, out_dtype=float_dt, base_scale=0.0625, zero_prob=0.05
        )
        tensors["model.encoder.layernorm1.weight"] = torch.ones(a_dim, dtype=float_dt)
        for attn_p in ("q_proj", "k_proj", "v_proj", "out_proj"):
            _emit_linear_tensors(
                tensors, f"model.encoder.self_attn.{attn_p}", a_dim, a_dim, dtype_key, gen, 0.03125
            )
        tensors["model.encoder.layernorm2.weight"] = torch.ones(a_dim, dtype=float_dt)
        _emit_linear_tensors(tensors, "model.encoder.fc1", a_inter, a_dim, dtype_key, gen, 0.03125)
        _emit_linear_tensors(tensors, "model.encoder.fc2", a_dim, a_inter, dtype_key, gen, 0.015625)
        tensors["model.encoder.layer_norm.weight"] = torch.ones(a_dim, dtype=float_dt)

        _emit_linear_tensors(tensors, "audio_projector", cfg.hidden_size, a_dim, dtype_key, gen, 0.0078125)
        _emit_dense_decoder_backbone(
            tensors=tensors,
            prefix="model.decoder",
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_layers=cfg.num_hidden_layers,
            num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            dtype_key=dtype_key,
            gen=gen,
        )
        cfg_dict = cfg.to_dict()
        cfg_dict["architectures"] = ["UniversalAudioForCausalLM"]
        cfg_dict["dtype"] = dt_json
        cfg_dict["torch_dtype"] = dt_json
        _attach_prequant_config_metadata(cfg_dict, dtype_key)

    else:
        if family == "diverse_moe":
            cfg = UniversalDiverseMoe2dConfig()
            arch_name = "UniversalDiverseMoe2dForCausalLM"
        elif family == "diverse_moe_3d_fused":
            cfg = UniversalDiverseMoe3dFusedConfig()
            arch_name = "UniversalDiverseMoe3dFusedForCausalLM"
        else:
            cfg = UniversalDiverseMoe3dSeparateConfig()
            arch_name = "UniversalDiverseMoe3dSeparateForCausalLM"

        h_dim = cfg.hidden_size
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        e_cnt = cfg.num_local_experts
        i_moe = cfg.moe_intermediate_size
        i_sh = cfg.shared_expert_intermediate_size

        tensors["model.embed_tokens.weight"] = _sample_structured_vocab_table(
            vocab_size=cfg.vocab_size,
            hidden_size=h_dim,
            gen=gen,
            out_dtype=float_dt,
        )
        for idx in range(cfg.num_hidden_layers):
            lp = f"model.layers.{idx}"
            tensors[f"{lp}.input_layernorm.weight"] = (
                1.0 + 0.125 * torch.sin(torch.arange(h_dim, dtype=torch.float32) * 0.07)
            ).to(float_dt)
            _emit_linear_tensors(tensors, f"{lp}.self_attn.q_proj", h_dim, h_dim, dtype_key, gen, 0.03125)
            _emit_linear_tensors(tensors, f"{lp}.self_attn.k_proj", kv_dim, h_dim, dtype_key, gen, 0.03125)
            _emit_linear_tensors(tensors, f"{lp}.self_attn.v_proj", kv_dim, h_dim, dtype_key, gen, 0.0078125)
            _emit_linear_tensors(tensors, f"{lp}.self_attn.o_proj", h_dim, h_dim, dtype_key, gen, 0.0078125)
            tensors[f"{lp}.post_attention_layernorm.weight"] = (
                1.0 + 0.125 * torch.cos(torch.arange(h_dim, dtype=torch.float32) * 0.05)
            ).to(float_dt)

            # Router gate `[16, 1536]` in native float (quantized into `Lsi4TopKRouter`) + `[1, 1536]` shared gate.
            tensors[f"{lp}.mlp.gate.weight"] = _sample_structured_router_gate(
                num_experts=e_cnt, hidden_size=h_dim, gen=gen, out_dtype=float_dt
            )
            tensors[f"{lp}.mlp.shared_expert_gate.weight"] = _sample_bounded_octave_float(
                (1, h_dim), gen=gen, out_dtype=float_dt, base_scale=0.0625, zero_prob=0.05
            )
            _emit_linear_tensors(tensors, f"{lp}.mlp.shared_expert.gate_proj", i_sh, h_dim, dtype_key, gen, 0.0078125)
            _emit_linear_tensors(tensors, f"{lp}.mlp.shared_expert.up_proj", i_sh, h_dim, dtype_key, gen, 0.0078125)
            _emit_linear_tensors(tensors, f"{lp}.mlp.shared_expert.down_proj", h_dim, i_sh, dtype_key, gen, 0.0078125)

            if family == "diverse_moe":
                for e in range(e_cnt):
                    ep = f"{lp}.mlp.experts.{e}"
                    _emit_linear_tensors(tensors, f"{ep}.w1", i_moe, h_dim, dtype_key, gen, 0.015625)
                    _emit_linear_tensors(tensors, f"{ep}.w3", i_moe, h_dim, dtype_key, gen, 0.015625)
                    _emit_linear_tensors(tensors, f"{ep}.w2", h_dim, i_moe, dtype_key, gen, 0.0078125)
            elif family == "diverse_moe_3d_fused":
                gu_flat = _sample_bounded_octave_float(
                    (e_cnt * 2 * i_moe, h_dim), gen=gen, out_dtype=float_dt, base_scale=0.015625
                )
                dn_flat = _sample_bounded_octave_float(
                    (e_cnt * h_dim, i_moe), gen=gen, out_dtype=float_dt, base_scale=0.0078125
                )
                tensors[f"{lp}.mlp.experts.gate_up_proj"] = gu_flat.view(e_cnt, 2 * i_moe, h_dim).contiguous()
                tensors[f"{lp}.mlp.experts.down_proj"] = dn_flat.view(e_cnt, h_dim, i_moe).contiguous()
            else:
                g_flat = _sample_bounded_octave_float(
                    (e_cnt * i_moe, h_dim), gen=gen, out_dtype=float_dt, base_scale=0.015625
                )
                u_flat = _sample_bounded_octave_float(
                    (e_cnt * i_moe, h_dim), gen=gen, out_dtype=float_dt, base_scale=0.015625
                )
                dn_flat = _sample_bounded_octave_float(
                    (e_cnt * h_dim, i_moe), gen=gen, out_dtype=float_dt, base_scale=0.0078125
                )
                tensors[f"{lp}.mlp.experts.gate_proj"] = g_flat.view(e_cnt, i_moe, h_dim).contiguous()
                tensors[f"{lp}.mlp.experts.up_proj"] = u_flat.view(e_cnt, i_moe, h_dim).contiguous()
                tensors[f"{lp}.mlp.experts.down_proj"] = dn_flat.view(e_cnt, h_dim, i_moe).contiguous()

        tensors["model.norm.weight"] = (
            4.0 + 0.5 * torch.sin(torch.arange(h_dim, dtype=torch.float32) * 0.11)
        ).to(float_dt)
        cfg_dict = cfg.to_dict()
        cfg_dict["architectures"] = [arch_name]
        cfg_dict["dtype"] = dt_json
        cfg_dict["torch_dtype"] = dt_json
        _attach_prequant_config_metadata(cfg_dict, dtype_key)

    for bad_key in ("_name_or_path", "_commit_hash"):
        cfg_dict.pop(bad_key, None)
        if isinstance(cfg_dict.get("text_config"), dict):
            cfg_dict["text_config"].pop(bad_key, None)

    save_file(tensors, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(
        json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "family": family,
        "dtype": dtype_key,
        "tensor_count": len(tensors),
        "safetensors_bytes": int((out_dir / "model.safetensors").stat().st_size),
    }


# --- Stage 4: Exact `FP32` Native Pre-Quantized Oracle Reconstruction ---


def _dequantize_scaled_weight_f32(
    kind: str,
    tensors: dict[str, torch.Tensor],
    fp8_block_size: list[int] | tuple[int, int] = (128, 128),
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """Dequantize `("gptq", "nvfp4", "fp8_block", "affine_row")` into `(w_f32, row_scale_opt, post_scale_secondary)`."""
    dev = next(iter(tensors.values())).device
    row_scale_t: torch.Tensor | None = None
    post_scale_secondary = 1.0

    with torch.no_grad():
        if kind == "gptq":
            qw = tensors["qweight"]
            qz = tensors["qzeros"]
            sc = tensors["scales"].to(torch.float32)
            shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=dev)
            k_in = int(qw.shape[0]) * 8
            n_out = int(qw.shape[1])
            w_u4 = ((qw.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(k_in, n_out)
            z_u4 = (((qz.unsqueeze(2) >> shifts.view(1, 1, 8)) & 0xF) + 1).reshape(int(qz.shape[0]), n_out)
            g_idx = tensors.get("g_idx")
            if g_idx is None:
                gs = _infer_group_size(k_in, int(sc.shape[0]))
                g_idx_t = torch.arange(k_in, device=dev, dtype=torch.int64) // gs
            else:
                g_idx_t = g_idx.to(torch.int64)
            w_f32 = ((w_u4.to(torch.float32) - z_u4[g_idx_t].to(torch.float32)) * sc[g_idx_t]).t().contiguous()
        elif kind == "nvfp4":
            w = tensors["weight"]
            e2m1_lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)
            lo = (w & 0xF).to(torch.long)
            hi = ((w >> 4) & 0xF).to(torch.long)
            unpacked = torch.stack([e2m1_lut[lo], e2m1_lut[hi]], dim=-1).reshape(
                int(w.shape[0]), int(w.shape[1]) * 2
            )
            ws = tensors["weight_scale"].to(torch.float32).repeat_interleave(16, dim=1)
            if "weight_scale_2" in tensors:
                scale_secondary = tensors["weight_scale_2"].to(torch.float32)
            else:
                scale_secondary = 1.0 / tensors["weight_global_scale"].to(torch.float32)
            w_f32 = (unpacked * ws).to(torch.float32).contiguous()
            post_scale_secondary = float(scale_secondary.reshape(-1)[0].item())
        elif kind == "fp8_block":
            w = tensors["weight"].to(torch.float32)
            bn, bk = int(fp8_block_size[0]), int(fp8_block_size[1])
            ws = (
                tensors["weight_scale_inv"]
                .to(torch.float32)
                .repeat_interleave(bn, dim=0)
                .repeat_interleave(bk, dim=1)[: w.shape[0], : w.shape[1]]
            )
            w_f32 = (w * ws).to(torch.float32).contiguous()
        elif kind == "affine_row":
            w = tensors["weight"].to(torch.float32)
            ws = tensors["weight_scale"].to(torch.float32)
            n_out = int(w.shape[0])
            if ws.numel() == 1:
                w_f32 = w.contiguous()
                post_scale_secondary = float(ws.reshape(-1)[0].item())
            elif ws.numel() == n_out:
                w_f32 = w.contiguous()
                row_scale_t = ws.reshape(1, n_out).to(torch.float32).contiguous()
            else:
                w_f32 = (w * ws).to(torch.float32).contiguous()
        else:
            raise ValueError(f"Unsupported pre-quantized linear kind={kind!r}")
    return w_f32, row_scale_t, post_scale_secondary


class _ExactNativeScaledLinear(nn.Module):
    """Exact `FP32` `K`-chunked `torch.bmm` / `torch.mm` native linear module (`CUDAGraph`-safe)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kind: str,
        tensors: dict[str, torch.Tensor],
        fp8_block_size: list[int] | tuple[int, int] = (128, 128),
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        w_f32, row_scale_t, post_scale_secondary = _dequantize_scaled_weight_f32(kind, tensors, fp8_block_size)
        self.post_scale_secondary = float(post_scale_secondary)
        self.register_buffer("row_scale_buf", row_scale_t, persistent=False)

        ks = math.gcd(self.in_features, 256)
        if ks >= 64:
            self._ks = ks
            self._n_kb = self.in_features // ks
            w_bmm = w_f32.view(self.out_features, self._n_kb, ks).permute(1, 2, 0).contiguous()
            del w_f32
            self.register_buffer("w_bmm", w_bmm, persistent=False)
            self.register_buffer("w_f32", None, persistent=False)
        else:
            self._ks = 0
            self._n_kb = 0
            self.register_buffer("w_bmm", None, persistent=False)
            self.register_buffer("w_f32", w_f32, persistent=False)

        self.register_buffer(
            "bias_buf",
            bias.to(torch.float32).contiguous() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features).to(torch.float32)
        if self.w_bmm is not None:
            xb = x_2d.view(-1, self._n_kb, self._ks).permute(1, 0, 2).contiguous()
            out = torch.bmm(xb, self.w_bmm).sum(dim=0, dtype=torch.float32)
        else:
            out = torch.mm(x_2d, self.w_f32.t())
        if self.row_scale_buf is not None:
            out = out * self.row_scale_buf
        if self.post_scale_secondary != 1.0:
            out = out * self.post_scale_secondary
        if self.bias_buf is not None:
            out = out + self.bias_buf
        return out.to(x.dtype).view(*x.shape[:-1], self.out_features)


class _ExactNativeMoeExperts(nn.Module):
    """Exact `FP32` `CUDAGraph`-safe Mixture-of-Experts reference for pre-quantized `2D` experts."""

    def __init__(self, gate_up_f32: torch.Tensor, down_f32: torch.Tensor) -> None:
        super().__init__()
        self.num_experts = int(gate_up_f32.shape[0])
        self.intermediate_dim = int(gate_up_f32.shape[1]) // 2
        self.hidden_dim = int(gate_up_f32.shape[2])
        self.act_fn = nn.SiLU()
        self.register_buffer("gate_up_f32", gate_up_f32.contiguous(), persistent=False)
        self.register_buffer("down_f32", down_f32.contiguous(), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        x_2d = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        t_cnt = int(x_2d.shape[0])
        k_sel = int(top_k_index.shape[-1])
        flat_idx = top_k_index.reshape(-1).to(torch.long)
        x_rep = x_2d.unsqueeze(1).expand(t_cnt, k_sel, self.hidden_dim).reshape(t_cnt * k_sel, 1, self.hidden_dim)

        w_gu = self.gate_up_f32.index_select(0, flat_idx)
        gu = torch.bmm(x_rep, w_gu.transpose(1, 2)).squeeze(1)
        g, u = gu.chunk(2, dim=-1)
        inter = (F.silu(g) * u).to(orig_dtype).to(torch.float32).unsqueeze(1)
        w_dn = self.down_f32.index_select(0, flat_idx)
        dn = torch.bmm(inter, w_dn.transpose(1, 2)).squeeze(1)
        weighted = dn.view(t_cnt, k_sel, self.hidden_dim) * top_k_weights.view(t_cnt, k_sel, 1).to(torch.float32)
        return weighted.sum(dim=1).to(orig_dtype)


def load_native_fixture_model(
    orig_dir: Path,
    device: str = "cuda",
) -> tuple[PreTrainedModel, torch.dtype, dict[str, Any]]:
    """
    Load the unmodified `.safetensors` baseline checkpoint from `orig_dir` onto `device`:
      - Pure floating-point (`BF16`, `FP16`, `FP32`) models load via `AutoModelForCausalLM.from_pretrained`
        with `output_loading_info=True`, asserting `0` missing and `0` unexpected keys.
      - Pre-quantized (`FP8`, `INT8`, `GPTQ` `INT4`, `NVFP4`) models materialize exact `FP32`
        `_ExactNativeScaledLinear` and `_ExactNativeMoeExperts` modules on `device`.
    """
    register_universal_fixture_models()
    cfg = AutoConfig.from_pretrained(str(orig_dir), local_files_only=True)
    qcfg = getattr(cfg, "quantization_config", None) or getattr(cfg, "compression_config", None) or {}
    q_method = qcfg.get("quant_method") if isinstance(qcfg, dict) else None

    if q_method is None:
        dt = resolve_config_dtype(cfg, allow_float64=False)
        model, load_info = AutoModelForCausalLM.from_pretrained(
            str(orig_dir),
            dtype=dt,
            device_map=device,
            local_files_only=True,
            output_loading_info=True,
        )
        assert not load_info["missing_keys"], f"Native missing_keys: {load_info['missing_keys']}"
        assert not load_info["unexpected_keys"], f"Native unexpected_keys: {load_info['unexpected_keys']}"
        model.eval()
        return model, dt, load_info

    compute_dt = resolve_config_dtype(cfg, allow_float64=False)
    fp8_block_size = qcfg.get("weight_block_size", [128, 128]) if isinstance(qcfg, dict) else [128, 128]
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    if hasattr(cfg, "compression_config"):
        delattr(cfg, "compression_config")

    raw_sd: dict[str, torch.Tensor] = {}
    for sf in sorted(orig_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw_sd[k] = f.get_tensor(k)

    prefixes: set[str] = set()
    consumed_keys: set[str] = set()
    for k in raw_sd:
        for suf in (".weight", ".qweight", ".weight_packed"):
            if k.endswith(suf):
                prefixes.add(k[: -len(suf)])

    plain_sd: dict[str, torch.Tensor] = {}
    scaled_mods: dict[str, tuple[str, dict[str, torch.Tensor], torch.Tensor | None, int, int]] = {}

    for pfx in sorted(prefixes):
        bias_t = raw_sd.get(f"{pfx}.bias")
        if f"{pfx}.qweight" in raw_sd:
            qw = raw_sd[f"{pfx}.qweight"]
            tmap: dict[str, torch.Tensor] = {
                "qweight": qw,
                "qzeros": raw_sd[f"{pfx}.qzeros"],
                "scales": raw_sd[f"{pfx}.scales"],
            }
            consumed_keys.update({f"{pfx}.qweight", f"{pfx}.qzeros", f"{pfx}.scales"})
            if f"{pfx}.g_idx" in raw_sd:
                tmap["g_idx"] = raw_sd[f"{pfx}.g_idx"]
                consumed_keys.add(f"{pfx}.g_idx")
            if bias_t is not None:
                consumed_keys.add(f"{pfx}.bias")
            scaled_mods[pfx] = ("gptq", tmap, bias_t, int(qw.shape[0]) * 8, int(qw.shape[1]))
            continue

        w_key = f"{pfx}.weight_packed" if f"{pfx}.weight_packed" in raw_sd else f"{pfx}.weight"
        w = raw_sd[w_key]
        has_weight_scale2 = f"{pfx}.weight_scale_2" in raw_sd
        has_wgs = f"{pfx}.weight_global_scale" in raw_sd
        if (has_weight_scale2 or has_wgs) and f"{pfx}.weight_scale" in raw_sd and w.dtype == torch.uint8:
            tmap_nv = {"weight": w, "weight_scale": raw_sd[f"{pfx}.weight_scale"]}
            consumed_keys.update({w_key, f"{pfx}.weight_scale"})
            if has_weight_scale2:
                tmap_nv["weight_scale_2"] = raw_sd[f"{pfx}.weight_scale_2"]
                consumed_keys.add(f"{pfx}.weight_scale_2")
            else:
                tmap_nv["weight_global_scale"] = raw_sd[f"{pfx}.weight_global_scale"]
                consumed_keys.add(f"{pfx}.weight_global_scale")
            if bias_t is not None:
                consumed_keys.add(f"{pfx}.bias")
            scaled_mods[pfx] = ("nvfp4", tmap_nv, bias_t, int(w.shape[1]) * 2, int(w.shape[0]))
        elif f"{pfx}.weight_scale_inv" in raw_sd and w.dtype == torch.float8_e4m3fn:
            consumed_keys.update({w_key, f"{pfx}.weight_scale_inv"})
            if bias_t is not None:
                consumed_keys.add(f"{pfx}.bias")
            scaled_mods[pfx] = (
                "fp8_block",
                {"weight": w, "weight_scale_inv": raw_sd[f"{pfx}.weight_scale_inv"]},
                bias_t,
                int(w.shape[1]),
                int(w.shape[0]),
            )
        elif f"{pfx}.weight_scale" in raw_sd and w.dtype in (torch.int8, torch.float8_e5m2, torch.float8_e4m3fn):
            consumed_keys.update({w_key, f"{pfx}.weight_scale"})
            if bias_t is not None:
                consumed_keys.add(f"{pfx}.bias")
            scaled_mods[pfx] = (
                "affine_row",
                {"weight": w, "weight_scale": raw_sd[f"{pfx}.weight_scale"]},
                bias_t,
                int(w.shape[1]),
                int(w.shape[0]),
            )
        else:
            plain_sd[f"{pfx}.weight"] = w.to(compute_dt)
            consumed_keys.add(w_key)
            if bias_t is not None:
                plain_sd[f"{pfx}.bias"] = bias_t.to(compute_dt)
                consumed_keys.add(f"{pfx}.bias")

    for k, v in raw_sd.items():
        if k not in consumed_keys:
            plain_sd[k] = v.to(compute_dt)

    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)]
    with torch.device("meta"):
        model = model_cls(cfg)

    # Collapse per-expert 2D `mlp.experts.{e}.{w1,w3,w2}` into `_ExactNativeMoeExperts` when present.
    moe_expert_bases: set[str] = set()
    for pfx in list(scaled_mods):
        if ".mlp.experts.0.w1" in pfx or pfx.startswith("mlp.experts.0.w1"):
            moe_expert_bases.add(pfx[: -len(".0.w1")])

    for moe_base in sorted(moe_expert_bases):
        orig_exp_mod = model.get_submodule(moe_base)
        e_cnt = int(orig_exp_mod.num_experts)
        gu_list: list[torch.Tensor] = []
        dn_list: list[torch.Tensor] = []
        for e in range(e_cnt):
            for proj_tag in ("w1", "w3", "w2"):
                if f"{moe_base}.{e}.{proj_tag}" not in scaled_mods:
                    raise RuntimeError(f"Missing expert projection {moe_base}.{e}.{proj_tag}")
            k1, tm1, _, _, _ = scaled_mods.pop(f"{moe_base}.{e}.w1")
            k3, tm3, _, _, _ = scaled_mods.pop(f"{moe_base}.{e}.w3")
            k2, tm2, _, _, _ = scaled_mods.pop(f"{moe_base}.{e}.w2")
            w1_f, rs1, ps1 = _dequantize_scaled_weight_f32(
                k1, {tk: tv.to(device) for tk, tv in tm1.items()}, fp8_block_size
            )
            w3_f, rs3, ps3 = _dequantize_scaled_weight_f32(
                k3, {tk: tv.to(device) for tk, tv in tm3.items()}, fp8_block_size
            )
            w2_f, row_scale2, post_scale2 = _dequantize_scaled_weight_f32(
                k2, {tk: tv.to(device) for tk, tv in tm2.items()}, fp8_block_size
            )
            if rs1 is not None:
                w1_f = w1_f * rs1.t()
            if ps1 != 1.0:
                w1_f = w1_f * ps1
            if rs3 is not None:
                w3_f = w3_f * rs3.t()
            if ps3 != 1.0:
                w3_f = w3_f * ps3
            if row_scale2 is not None:
                w2_f = w2_f * row_scale2.t()
            if post_scale2 != 1.0:
                w2_f = w2_f * post_scale2
            gu_list.append(torch.cat((w1_f, w3_f), dim=0))
            dn_list.append(w2_f)
        model.set_submodule(
            moe_base,
            _ExactNativeMoeExperts(torch.stack(gu_list, dim=0), torch.stack(dn_list, dim=0)),
        )

    for pfx, (kind, tmap, bias_t, k_in, n_out) in scaled_mods.items():
        b_dev = bias_t.to(device=device, dtype=torch.float32) if bias_t is not None else None
        tmap_dev = {tk: tv.to(device=device) for tk, tv in tmap.items()}
        model.set_submodule(
            pfx,
            _ExactNativeScaledLinear(
                k_in,
                n_out,
                kind=kind,
                tensors=tmap_dev,
                fp8_block_size=fp8_block_size,
                bias=b_dev,
            ),
        )

    tied_map = model.get_expanded_tied_weights_keys(all_submodels=True)
    for tgt_k, src_k in tied_map.items():
        if tgt_k not in plain_sd and src_k in plain_sd:
            plain_sd[tgt_k] = plain_sd[src_k]

    for name, _p in list(model.named_parameters(remove_duplicate=False)):
        if name in plain_sd:
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent._parameters[attr] = nn.Parameter(
                plain_sd[name].to(device=device, dtype=compute_dt), requires_grad=False
            )

    for mod_name, submod in list(model.named_modules()):
        if isinstance(submod, _RotaryEmbedding):
            fresh_re = _RotaryEmbedding(
                head_dim=submod.head_dim,
                max_position_embeddings=submod.max_position_embeddings,
                base=submod.base,
            ).to(device=device)
            model.set_submodule(mod_name, fresh_re)

    leftover_meta = [n for n, p in model.named_parameters(remove_duplicate=False) if p.is_meta] + [
        n for n, b in model.named_buffers(remove_duplicate=False) if b.is_meta
    ]
    assert not leftover_meta, f"Native pre-quantized fixture still has meta tensors: {leftover_meta[:8]}"
    if (orig_dir / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(str(orig_dir), local_files_only=True)
    model.eval()
    return model, compute_dt, {"missing_keys": [], "unexpected_keys": []}


__all__ = [
    "FIXTURE_FAMILIES",
    "STACKED_MOE_3D_DTYPES",
    "SUPPORTED_FIXTURE_DTYPES",
    "UniversalAudioConfig",
    "UniversalAudioForCausalLM",
    "UniversalDiverseMoe2dConfig",
    "UniversalDiverseMoe2dForCausalLM",
    "UniversalDiverseMoe3dFusedConfig",
    "UniversalDiverseMoe3dFusedForCausalLM",
    "UniversalDiverseMoe3dSeparateConfig",
    "UniversalDiverseMoe3dSeparateForCausalLM",
    "UniversalLanguageForCausalLM",
    "UniversalTextConfig",
    "UniversalTopKRouter",
    "UniversalVlmConfig",
    "UniversalVlmForCausalLM",
    "build_fixture_checkpoint",
    "copy_offline_tokenizer_files",
    "load_native_fixture_model",
    "register_universal_fixture_models",
]
