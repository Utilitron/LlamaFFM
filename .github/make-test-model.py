"""Writes a tiny model with random weights and a real vocabulary, for the integration tests.

    python3 make-test-model.py <vocabulary.gguf> <output.gguf> [hybrid]

It is a llama model, or with "hybrid" an LFM2 one, whose first layer keeps a running state that cannot go back.

The vocabulary is models/ggml-vocab-qwen2.gguf from the llama.cpp repository.
"""
import sys

import gguf
import numpy as np

source, output = sys.argv[1:3]
hybrid = sys.argv[3:] == ["hybrid"]
vocab = gguf.GGUFReader(source)
writer = gguf.GGUFWriter(output, "lfm2" if hybrid else "llama")
for key, field in vocab.fields.items():
    if key.startswith("tokenizer.") and key != "tokenizer.chat_template":
        if field.types[0] == gguf.GGUFValueType.ARRAY:
            writer.add_array(key, field.contents())
        else:
            writer.add_key_value(key, field.contents(), field.types[0])

tokens = len(vocab.fields["tokenizer.ggml.tokens"].contents())
# 32 per head, because the quantized cache types work in blocks of 32
# Two layers, because a control vector cannot change the first
width, heads, layers, inner = 64, 2, 2, 64
writer.add_context_length(4096)
writer.add_embedding_length(width)
writer.add_block_count(layers)
writer.add_feed_forward_length(inner)
writer.add_head_count(heads)
writer.add_head_count_kv([0, heads] if hybrid else heads)
if hybrid:
    writer.add_shortconv_l_cache(3)
writer.add_layer_norm_rms_eps(1e-5)
writer.add_rope_dimension_count(width // heads)
writer.add_vocab_size(tokens)
writer.add_chat_template(
    "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}")

random = np.random.default_rng(1)


def weights(*shape):
    return (random.standard_normal(shape) * 0.1).astype(np.float32)


ones = np.ones(width, np.float32)
writer.add_tensor("token_embd.weight", weights(tokens, width))
writer.add_tensor("token_embd_norm.weight" if hybrid else "output_norm.weight", ones)
writer.add_tensor("output.weight", weights(tokens, width))
for layer in range(layers):
    prefix = f"blk.{layer}."
    writer.add_tensor(prefix + "attn_norm.weight", ones)
    writer.add_tensor(prefix + "ffn_norm.weight", ones)
    if hybrid and layer == 0:
        writer.add_tensor(prefix + "shortconv.conv.weight", weights(width, 3))
        writer.add_tensor(prefix + "shortconv.in_proj.weight", weights(3 * width, width))
        writer.add_tensor(prefix + "shortconv.out_proj.weight", weights(width, width))
    else:
        for name in "attn_q", "attn_k", "attn_v", "attn_output":
            writer.add_tensor(prefix + name + ".weight", weights(width, width))
        if hybrid:
            for name in "attn_q_norm", "attn_k_norm":
                writer.add_tensor(prefix + name + ".weight", np.ones(width // heads, np.float32))
    writer.add_tensor(prefix + "ffn_gate.weight", weights(inner, width))
    writer.add_tensor(prefix + "ffn_up.weight", weights(inner, width))
    writer.add_tensor(prefix + "ffn_down.weight", weights(width, inner))
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
