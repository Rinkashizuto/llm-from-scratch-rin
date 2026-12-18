import math

import torch
from torch import nn


GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
        self.eps = 1e-5

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.scale * normalized + self.shift


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (
            1 + torch.tanh(
                math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))
            )
        )


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = 4 * config["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(config["emb_dim"], hidden_dim),
            GELU(),
            nn.Linear(hidden_dim, config["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        emb_dim = config["emb_dim"]
        num_heads = config["n_heads"]
        if emb_dim % num_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads.")

        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=config["qkv_bias"])
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=config["qkv_bias"])
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=config["qkv_bias"])
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(config["drop_rate"])
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(config["context_length"], config["context_length"]),
                diagonal=1,
            ),
        )

    def forward(self, x):
        batch_size, num_tokens, _ = x.shape

        def split_heads(projection):
            projected = projection(x)
            projected = projected.view(
                batch_size, num_tokens, self.num_heads, self.head_dim
            )
            return projected.transpose(1, 2)

        queries = split_heads(self.W_query)
        keys = split_heads(self.W_key)
        values = split_heads(self.W_value)

        scores = queries @ keys.transpose(2, 3)
        mask = self.mask[:num_tokens, :num_tokens].bool()
        scores = scores.masked_fill(mask, -torch.inf)
        weights = torch.softmax(
            scores / math.sqrt(self.head_dim),
            dim=-1,
        )
        weights = self.dropout(weights)

        context = (weights @ values).transpose(1, 2)
        context = context.contiguous().view(batch_size, num_tokens, -1)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.att = MultiHeadAttention(config)
        self.ff = FeedForward(config)
        self.norm1 = LayerNorm(config["emb_dim"])
        self.norm2 = LayerNorm(config["emb_dim"])
        self.drop_shortcut = nn.Dropout(config["drop_rate"])

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return residual + x


class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(
            config["vocab_size"], config["emb_dim"]
        )
        self.pos_emb = nn.Embedding(
            config["context_length"], config["emb_dim"]
        )
        self.drop_emb = nn.Dropout(config["drop_rate"])
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config["n_layers"])]
        )
        self.final_norm = LayerNorm(config["emb_dim"])
        self.out_head = nn.Linear(
            config["emb_dim"], config["vocab_size"], bias=False
        )

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape
        positions = torch.arange(sequence_length, device=token_ids.device)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)
        x = self.drop_emb(x)
        for block in self.trf_blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.out_head(x)
