"""
Download OpenAI GPT-2 weights and load them into this project's GPTModel.

The download/loading helpers come from the llms-from-scratch package. The
project's default GPT-2 configuration uses 256 context positions, while the
official GPT-2 checkpoints contain 1024 position embeddings. For contexts
shorter than 1024, this script keeps the first N official position embeddings.
"""

import argparse
import copy

import torch

from gpt import GPTModel


MODEL_SIZES = {
    "124M": {"emb_dim": 768, "n_heads": 12, "n_layers": 12},
    "355M": {"emb_dim": 1024, "n_heads": 16, "n_layers": 24},
    "774M": {"emb_dim": 1280, "n_heads": 20, "n_layers": 36},
    "1558M": {"emb_dim": 1600, "n_heads": 25, "n_layers": 48},
}


def build_config(model_size, context_length):
    model_size_config = MODEL_SIZES[model_size]
    return {
        "vocab_size": 50257,
        "context_length": context_length,
        "emb_dim": model_size_config["emb_dim"],
        "n_heads": model_size_config["n_heads"],
        "n_layers": model_size_config["n_layers"],
        "drop_rate": 0.1,
        "qkv_bias": True,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and load OpenAI GPT-2 weights."
    )
    parser.add_argument(
        "--model-size",
        choices=MODEL_SIZES,
        default="124M",
        help="Official GPT-2 model size (default: 124M).",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=256,
        help="Context length for this project's model (maximum 1024).",
    )
    parser.add_argument(
        "--models-dir",
        default="gpt2",
        help="Directory in which to cache downloaded official files.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Checkpoint path (default: gpt2_<size>_openai.pth).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not 1 <= args.context_length <= 1024:
        raise ValueError("context-length must be between 1 and 1024.")

    try:
        from llms_from_scratch.ch05 import (
            download_and_load_gpt2,
            load_weights_into_gpt,
        )
    except ImportError as exc:
        raise ImportError(
            "llms-from-scratch is required. Install it with "
            "`python -m pip install 'llms-from-scratch>=1.0.20,<2.0'`."
        ) from exc

    config = build_config(args.model_size, args.context_length)
    model = GPTModel(config)

    print(
        f"Downloading/loading official GPT-2 {args.model_size} "
        f"weights into {args.context_length} context positions..."
    )
    settings, params = download_and_load_gpt2(
        model_size=args.model_size,
        models_dir=args.models_dir,
    )

    # Official checkpoints have 1024 position embeddings. Copy params before
    # trimming so the cached download remains unchanged.
    params = copy.deepcopy(params)
    params["wpe"] = params["wpe"][:args.context_length]

    load_weights_into_gpt(model, params)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    output = args.output or f"gpt2_{args.model_size.lower()}_openai.pth"
    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "config": config,
        "source": "OpenAI GPT-2",
        "model_size": args.model_size,
        "settings": settings,
        "position_embeddings": args.context_length,
    }
    torch.save(checkpoint, output)

    print(f"Device: {device}")
    print(f"Saved official GPT-2 weights to: {output}")


if __name__ == "__main__":
    main()
