import argparse

import torch
import tiktoken

from gpt import GPTModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate text using a saved GPT checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default="gpt2_124m_openai.pth",
        help="Checkpoint to load (default: gpt2_124m_openai.pth).",
    )
    parser.add_argument(
        "--prompt",
        default="Hello",
        help="Text prompt used to start generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Number of tokens to generate (default: 50).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature. Omit to use greedy decoding.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional number of highest-probability tokens to sample from.",
    )
    return parser.parse_args()


def text_to_token_ids(text, tokenizer, device):
    token_ids = tokenizer.encode(
        text,
        allowed_special={"<|endoftext|>"},
    )
    return torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def generate(
    model,
    token_ids,
    max_new_tokens,
    context_size,
    temperature=None,
    top_k=None,
):
    if temperature is not None and temperature <= 0:
        raise ValueError("--temperature must be greater than zero.")

    for _ in range(max_new_tokens):
        idx_cond = token_ids[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]

        if top_k is not None:
            if top_k <= 0:
                raise ValueError("--top-k must be greater than zero.")
            top_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = torch.where(
                logits < top_logits[:, -1, None],
                torch.full_like(logits, float("-inf")),
                logits,
            )

        if temperature is None:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

        token_ids = torch.cat((token_ids, next_token), dim=1)

    return token_ids


def main():
    args = parse_args()

    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens cannot be negative.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint["config"]
    model = GPTModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt_ids = text_to_token_ids(args.prompt, tokenizer, device)
    context_size = config["context_length"]

    if prompt_ids.size(1) > context_size:
        prompt_ids = prompt_ids[:, -context_size:]

    generated_ids = generate(
        model,
        prompt_ids,
        args.max_new_tokens,
        context_size,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print(token_ids_to_text(generated_ids, tokenizer))


if __name__ == "__main__":
    main()