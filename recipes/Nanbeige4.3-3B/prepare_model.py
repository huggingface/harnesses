"""Prepare the pinned Nanbeige checkpoint for TRL 1.20, Transformers 5.25.1 and vLLM 0.35.

Keep the vLLM attention path. Route tree-packed training through Transformers' attention
registry and forward tree indices through both decoder loops and gradient checkpointing.
Preserve whitespace when rendering earlier tool calls so the prefix keeps its token IDs.
The local copy links the weight shards. It leaves the Hub snapshot untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil

DEFAULT_MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
DEFAULT_REVISION = "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"

PATCH_MARKER = "# [nanbeige43_run patched for TRL tree_fa3 + Transformers 5.x]"
CHAT_TEMPLATE_MARKER = "{# [nanbeige43_run prefix-preserving chat_template] #}"

_ALL_ATTN_CLASS = '''

class NanbeigeAllAttention(NanbeigeAttention):
    """Generic Transformers `ALL_ATTENTION_FUNCTIONS` adapter (enables TRL `tree_fa3` & FA3/FA4)."""

    def __init__(self, config: NanbeigeConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.scaling = self.head_dim ** -0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        past_key_value = getattr(self, "past_key_value", past_key_value)
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim).contiguous()
        attn_output = self.o_proj(attn_output)
        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value
'''


def patch_modeling_nanbeige(source: str) -> str:
    """Apply all 6 TRL + Transformers 5.x compatibility patches to `modeling_nanbeige.py`. Idempotent."""
    if PATCH_MARKER in source:
        return source

    text = source

    # 0. Add functools + GenerationMixin imports safely
    anchor_import = "import math\n"
    if anchor_import not in text:
        raise ValueError("modeling_nanbeige.py: missing `import math` anchor")
    text = text.replace(anchor_import, f"{PATCH_MARKER}\nimport functools\nimport math\n", 1)

    anchor_ptm = "from transformers.modeling_utils import PreTrainedModel\n"
    if anchor_ptm not in text:
        raise ValueError("modeling_nanbeige.py: missing PreTrainedModel import anchor")
    text = text.replace(
        anchor_ptm,
        "from transformers.modeling_utils import PreTrainedModel\n"
        "try:\n"
        "    from transformers.generation import GenerationMixin\n"
        "except ImportError:\n"
        "    class GenerationMixin:  # type: ignore[no-redef]\n"
        "        pass\n",
        1,
    )

    # 1. Insert NanbeigeAllAttention right before NANBEIGE_ATTENTION_CLASSES
    anchor_attn_map = "NANBEIGE_ATTENTION_CLASSES = {\n"
    if text.count(anchor_attn_map) != 1:
        raise ValueError("modeling_nanbeige.py: expected exactly 1 NANBEIGE_ATTENTION_CLASSES definition")
    text = text.replace(anchor_attn_map, _ALL_ATTN_CLASS + "\n\n" + anchor_attn_map, 1)

    # 2. Fallback to NanbeigeAllAttention when config._attn_implementation is e.g. "tree_fa3"
    old_self_attn = (
        "        self.self_attn = NANBEIGE_ATTENTION_CLASSES[config._attn_implementation]"
        "(config=config, layer_idx=layer_idx)\n"
    )
    new_self_attn = (
        "        attn_cls = NANBEIGE_ATTENTION_CLASSES.get(config._attn_implementation, NanbeigeAllAttention)\n"
        "        self.self_attn = attn_cls(config=config, layer_idx=layer_idx)\n"
    )
    if text.count(old_self_attn) != 1:
        raise ValueError("modeling_nanbeige.py: missing self.self_attn dispatch anchor")
    text = text.replace(old_self_attn, new_self_attn, 1)

    # 3. Declare _supports_flash_attn = True on NanbeigePreTrainedModel
    old_fa2 = "    _supports_flash_attn_2 = True\n"
    new_fa2 = "    _supports_flash_attn = True\n    _supports_flash_attn_2 = True\n"
    if text.count(old_fa2) != 1:
        raise ValueError("modeling_nanbeige.py: missing _supports_flash_attn_2 anchor")
    text = text.replace(old_fa2, new_fa2, 1)

    # 4. Forward **kwargs through gradient checkpointing in NanbeigeModel.forward
    old_gc = (
        "                if self.gradient_checkpointing and self.training:\n"
        "                    layer_outputs = self._gradient_checkpointing_func(\n"
        "                        decoder_layer.__call__,\n"
        "                        hidden_states,\n"
        "                        causal_mask,\n"
        "                        position_ids,\n"
        "                        past_key_values,\n"
        "                        output_attentions,\n"
        "                        use_cache,\n"
        "                        cache_position,\n"
        "                    )\n"
    )
    new_gc = (
        "                if self.gradient_checkpointing and self.training:\n"
        "                    layer_fn = functools.partial(decoder_layer.__call__, **kwargs) if kwargs else decoder_layer.__call__\n"
        "                    layer_outputs = self._gradient_checkpointing_func(\n"
        "                        layer_fn,\n"
        "                        hidden_states,\n"
        "                        causal_mask,\n"
        "                        position_ids,\n"
        "                        past_key_values,\n"
        "                        output_attentions,\n"
        "                        use_cache,\n"
        "                        cache_position,\n"
        "                    )\n"
    )
    if text.count(old_gc) != 1:
        raise ValueError("modeling_nanbeige.py: missing gradient_checkpointing block anchor")
    text = text.replace(old_gc, new_gc, 1)

    # 5. Skip dense causal mask materialization for tree_fa3 and any non-eager/non-sdpa/non-fa2 custom backend
    old_mask = '        if self.config._attn_implementation in ("sglang", "vllm"):\n            return None\n'
    new_mask = (
        '        if self.config._attn_implementation not in ("eager", "sdpa", "flash_attention_2"):\n'
        "            return None\n"
    )
    if text.count(old_mask) != 1:
        raise ValueError("modeling_nanbeige.py: missing _update_causal_mask anchor")
    text = text.replace(old_mask, new_mask, 1)

    # 6. Inherit GenerationMixin, fix _tied_weights_keys dict format, and forward **kwargs in NanbeigeForCausalLM
    old_cls = 'class NanbeigeForCausalLM(NanbeigePreTrainedModel):\n    _tied_weights_keys = ["lm_head.weight"]\n'
    new_cls = (
        "class NanbeigeForCausalLM(NanbeigePreTrainedModel, GenerationMixin):\n"
        '    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}\n'
    )
    if text.count(old_cls) != 1:
        raise ValueError("modeling_nanbeige.py: missing NanbeigeForCausalLM class header anchor")
    text = text.replace(old_cls, new_cls, 1)

    old_fwd_sig = (
        "        return_dict: Optional[bool] = None,\n"
        "        cache_position: Optional[torch.LongTensor] = None,\n"
        "    ) -> Union[Tuple, CausalLMOutputWithPast]:\n"
    )
    new_fwd_sig = (
        "        return_dict: Optional[bool] = None,\n"
        "        cache_position: Optional[torch.LongTensor] = None,\n"
        "        **kwargs,\n"
        "    ) -> Union[Tuple, CausalLMOutputWithPast]:\n"
    )
    if text.count(old_fwd_sig) != 1:
        raise ValueError("modeling_nanbeige.py: missing NanbeigeForCausalLM.forward signature anchor")
    text = text.replace(old_fwd_sig, new_fwd_sig, 1)

    old_model_call = "            return_dict=return_dict,\n            cache_position=cache_position,\n        )\n"
    new_model_call = (
        "            return_dict=return_dict,\n"
        "            cache_position=cache_position,\n"
        "            **kwargs,\n"
        "        )\n"
    )
    if text.count(old_model_call) != 1:
        raise ValueError("modeling_nanbeige.py: missing NanbeigeForCausalLM self.model(...) call anchor")
    text = text.replace(old_model_call, new_model_call, 1)

    # 7. Fix Transformers 5.x meta-device loading for NanbeigeRotaryEmbedding:
    #    - Drop the unused legacy (524288, 128) _cos_cached/_sin_cached buffers (5.9 GB/GPU of dead uninitialized memory)
    #    - Recompute float32 `inv_freq` inside NanbeigePreTrainedModel._init_weights so `from_pretrained` never leaves
    #      uninitialized CUDA memory (NaN / zeros) in non-persistent RoPE buffers!
    old_rope_cache = (
        "        # For BC we register cos and sin cached\n"
        "        self.max_seq_len_cached = max_position_embeddings\n"
        "        t = torch.arange(self.max_seq_len_cached, device=device, dtype=torch.int64).type_as(self.inv_freq)\n"
        "        t = t / self.scaling_factor\n"
        "        freqs = torch.outer(t, self.inv_freq)\n"
        "        # Different from paper, but it uses a different permutation in order to obtain the same calculation\n"
        "        emb = torch.cat((freqs, freqs), dim=-1)\n"
        '        self.register_buffer("_cos_cached", emb.cos().to(torch.get_default_dtype()), persistent=False)\n'
        '        self.register_buffer("_sin_cached", emb.sin().to(torch.get_default_dtype()), persistent=False)\n'
    )
    new_rope_cache = (
        "        # Legacy _cos_cached/_sin_cached are unused by forward() and waste 5.9 GB/GPU at 524k context\n"
        "        self.max_seq_len_cached = max_position_embeddings\n"
        '        self.register_buffer("_cos_cached", torch.empty(0, device=device), persistent=False)\n'
        '        self.register_buffer("_sin_cached", torch.empty(0, device=device), persistent=False)\n'
    )
    if text.count(old_rope_cache) != 1:
        raise ValueError("modeling_nanbeige.py: missing NanbeigeRotaryEmbedding cache anchor")
    text = text.replace(old_rope_cache, new_rope_cache, 1)

    old_init_weights = (
        "        elif isinstance(module, nn.Embedding):\n"
        "            module.weight.data.normal_(mean=0.0, std=std)\n"
        "            if module.padding_idx is not None:\n"
        "                module.weight.data[module.padding_idx].zero_()\n"
    )
    new_init_weights = (
        old_init_weights
        + "        elif isinstance(module, NanbeigeRotaryEmbedding):\n"
        + "            dev = module.inv_freq.device\n"
        + "            inv_freq = 1.0 / (\n"
        + "                module.base ** (torch.arange(0, module.dim, 2, dtype=torch.int64, device=dev).float() / module.dim)\n"
        + "            )\n"
        + '            module.register_buffer("inv_freq", inv_freq, persistent=False)\n'
        + '            module.register_buffer("_cos_cached", torch.empty(0, device=dev), persistent=False)\n'
        + '            module.register_buffer("_sin_cached", torch.empty(0, device=dev), persistent=False)\n'
    )
    if text.count(old_init_weights) != 1:
        raise ValueError("modeling_nanbeige.py: missing NanbeigePreTrainedModel._init_weights anchor")
    text = text.replace(old_init_weights, new_init_weights, 1)

    return text


def patch_tokenizer_chat_template(tokenizer_config_text: str) -> str:
    """Patch `Nanbeige4.3-3B` `chat_template` to preserve exact assistant whitespace across turns.

    Stock `tokenizer_config.json` applies `reasoning_content|trim` and `content|trim` and forces
    double newlines before `<tool_call>`, causing ~5% per-turn tokenization drift (`samples_per_rollout`
    ~2.2x and KV prefix-cache misses in vLLM). Preserving the model's exact trailing newlines inside
    `<think>...</think>` and before `<tool_call>` keeps turn-to-turn token IDs bit-identical.
    """
    cfg = json.loads(tokenizer_config_text)
    ct = cfg.get("chat_template")
    if not isinstance(ct, str) or CHAT_TEMPLATE_MARKER in ct:
        return tokenizer_config_text

    old_block = (
        "        {%- set content = content|trim %}\n"
        "        {%- set reasoning_content = reasoning_content|trim %}\n"
        "        \n"
        "        {%- if (preserve_thinking is defined and preserve_thinking is false) and (loop.index0 < ns.last_query_index) %}\n"
        "            {{- '<|im_start|>' + message.get('role', '') + '\\n<think>\\n\\n</think>\\n\\n' + content }}\n"
        "        {%- else %}\n"
        "            {{- '<|im_start|>' + message.get('role', '') + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}\n"
        "        {%- endif %}"
    )
    new_block = (
        "        {%- set _c = content.lstrip('\\n') if content is string else '' %}\n"
        "        {%- set content_trimmed = _c|trim %}\n"
        "        {%- if (preserve_thinking is defined and preserve_thinking is false) and (loop.index0 < ns.last_query_index) %}\n"
        "            {{- '<|im_start|>' + message.get('role', '') + '\\n<think>\\n\\n</think>\\n\\n' + content_trimmed }}\n"
        "        {%- else %}\n"
        "            {%- if reasoning_content.endswith('\\n') %}\n"
        "                {{- '<|im_start|>' + message.get('role', '') + '\\n<think>\\n' + reasoning_content + '</think>\\n\\n' + _c }}\n"
        "            {%- else %}\n"
        "                {{- '<|im_start|>' + message.get('role', '') + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + _c }}\n"
        "            {%- endif %}\n"
        "        {%- endif %}"
    )
    old_tc_block = (
        "                    {%- if loop.first %}\n"
        "                        {%- if content|trim %}\n"
        "                            {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}\n"
        "                        {%- else %}\n"
        "                            {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}\n"
        "                        {%- endif %}"
    )
    new_tc_block = (
        "                    {%- if loop.first %}\n"
        "                        {%- if content_trimmed %}\n"
        "                            {%- if _c.endswith('\\n') %}\n"
        "                                {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}\n"
        "                            {%- else %}\n"
        "                                {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}\n"
        "                            {%- endif %}\n"
        "                        {%- else %}\n"
        "                            {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}\n"
        "                        {%- endif %}"
    )
    if old_block not in ct or old_tc_block not in ct:
        raise ValueError("tokenizer_config.json: missing expected Nanbeige4.3-3B chat_template anchors")

    cfg["chat_template"] = CHAT_TEMPLATE_MARKER + ct.replace(old_block, new_block, 1).replace(
        old_tc_block, new_tc_block, 1
    )
    return json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"


def prepare_model(
    out_dir: pathlib.Path,
    *,
    src_dir: pathlib.Path | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
) -> pathlib.Path:
    """Create a local patched copy of Nanbeige/Nanbeige4.3-3B in `out_dir` (symlinking weight shards)."""
    if src_dir is None:
        from huggingface_hub import snapshot_download

        src_dir = pathlib.Path(snapshot_download(model_id, revision=revision))
    else:
        src_dir = pathlib.Path(src_dir).resolve()

    out_dir = pathlib.Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in sorted(src_dir.iterdir()):
        if item.name.startswith(".") or item.name == "figures":
            continue
        dst = out_dir / item.name
        if item.name == "modeling_nanbeige.py":
            patched = patch_modeling_nanbeige(item.read_text(encoding="utf-8"))
            dst.write_text(patched, encoding="utf-8")
        elif item.name == "tokenizer_config.json":
            patched_tok = patch_tokenizer_chat_template(item.read_text(encoding="utf-8"))
            dst.write_text(patched_tok, encoding="utf-8")
        elif item.suffix in (".safetensors", ".bin"):
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(item.resolve(), dst)
        elif item.is_file():
            shutil.copy2(item, dst)

    marker = out_dir / ".nanbeige43_prepared"
    marker.write_text(
        f"model_id={model_id}\nrevision={revision}\nsrc={src_dir}\nchat_template_v2=1\n", encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p.add_argument("--src", type=pathlib.Path, default=None, help="Existing local snapshot directory (skips download)")
    p.add_argument("--out", type=pathlib.Path, required=True, help="Output directory for patched serve+train copy")
    args = p.parse_args(argv)

    out = prepare_model(args.out, src_dir=args.src, model_id=args.model, revision=args.revision)
    print(f"[prepare_model] ready: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
