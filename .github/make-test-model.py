"""Writes a tiny llama model with random weights and a real vocabulary, for the integration tests.

    python3 make-test-model.py <vocabulary.gguf> <output.gguf>

The vocabulary is models/ggml-vocab-qwen2.gguf from the llama.cpp repository.
"""
import sys

import gguf
import numpy as np

source, output = sys.argv[1:]
vocab = gguf.GGUFReader(source)
writer = gguf.GGUFWriter(output, "llama")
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
writer.add_head_count_kv(heads)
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
writer.add_tensor("output_norm.weight", ones)
writer.add_tensor("output.weight", weights(tokens, width))
for layer in range(layers):
    prefix = f"blk.{layer}."
    writer.add_tensor(prefix + "attn_norm.weight", ones)
    writer.add_tensor(prefix + "ffn_norm.weight", ones)
    for name in "attn_q", "attn_k", "attn_v", "attn_output":
        writer.add_tensor(prefix + name + ".weight", weights(width, width))
    writer.add_tensor(prefix + "ffn_gate.weight", weights(inner, width))
    writer.add_tensor(prefix + "ffn_up.weight", weights(inner, width))
    writer.add_tensor(prefix + "ffn_down.weight", weights(width, inner))
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
