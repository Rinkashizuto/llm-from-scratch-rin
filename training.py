import torch
from gpt import GPTModel, generate_text_simple
import tiktoken

def text_to_token_ids(txt, tokenizer):
    encoded = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

GPT_CONFIG_124M = {
"vocab_size": 50257,
"context_length": 256,
"emb_dim": 768,
"n_heads": 12,
"n_layers": 12,
"drop_rate": 0.1,
"qkv_bias": False
}

torch.manual_seed(133)
model = GPTModel(GPT_CONFIG_124M)
model.eval()

start = "Hello world"
tokenizer = tiktoken.get_encoding("gpt2")
token_ids = generate_text_simple(model=model, idx=text_to_token_ids(start, tokenizer), max_new_tokens=10, context_size=GPT_CONFIG_124M["context_length"])

print("Output : ", token_ids_to_text(token_ids, tokenizer))

