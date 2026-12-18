import time
from pathlib import Path

import torch
import tiktoken

from dataset import create_dataloader
from gpt import GPT_CONFIG_124M, GPTModel


DATASET_DIR = Path("datasets")
CHECKPOINT_PATH = Path("gpt_pretrained_checkpoint_v2.pth")


def text_to_token_ids(text, tokenizer, device):
    tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def loss_for_batch(input_ids, target_ids, model, device):
    input_ids = input_ids.to(device)
    target_ids = target_ids.to(device)
    logits = model(input_ids)
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_ids.flatten(),
    )


def loss_for_loader(loader, model, device, max_batches=None):
    if len(loader) == 0:
        return float("nan")

    batch_count = len(loader)
    if max_batches is not None:
        batch_count = min(batch_count, max_batches)
    if batch_count == 0:
        return float("nan")

    total_loss = 0.0
    for batch_index, (input_ids, target_ids) in enumerate(loader):
        if batch_index >= batch_count:
            break
        total_loss += loss_for_batch(
            input_ids, target_ids, model, device
        ).item()
    return total_loss / batch_count


@torch.no_grad()
def generate_sample(model, tokenizer, device, prompt):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    token_ids = text_to_token_ids(prompt, tokenizer, device)
    for _ in range(50):
        token_ids = token_ids[:, -context_size:]
        logits = model(token_ids)[:, -1, :]
        next_token = logits.argmax(dim=-1, keepdim=True)
        token_ids = torch.cat((token_ids, next_token), dim=1)
    model.train()
    print(token_ids_to_text(token_ids, tokenizer).replace("\n", " "))


def evaluate(model, train_loader, validation_loader, device, max_batches):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        train_loss = loss_for_loader(
            train_loader, model, device, max_batches
        )
        validation_loss = loss_for_loader(
            validation_loader, model, device, max_batches
        )
    model.train(was_training)
    return train_loss, validation_loss


def train(
    model,
    train_loader,
    validation_loader,
    optimizer,
    device,
    epochs,
    eval_frequency,
    eval_batches,
    prompt,
    tokenizer,
):
    train_losses = []
    validation_losses = []
    tokens_seen_at_evaluations = []
    tokens_seen = 0
    global_step = 0

    for epoch in range(epochs):
        model.train()
        for input_ids, target_ids in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(input_ids, target_ids, model, device)
            loss.backward()
            optimizer.step()

            tokens_seen += input_ids.numel()
            global_step += 1

            if global_step % eval_frequency == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_loss, validation_loss = evaluate(
                    model,
                    train_loader,
                    validation_loader,
                    device,
                    eval_batches,
                )
                train_losses.append(train_loss)
                validation_losses.append(validation_loss)
                tokens_seen_at_evaluations.append(tokens_seen)
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Step {global_step} | "
                    f"train={train_loss:.4f} "
                    f"validation={validation_loss:.4f}"
                )
                generate_sample(model, tokenizer, device, prompt)

    return train_losses, validation_losses, tokens_seen_at_evaluations


def read_text(path):
    with path.open("r", encoding="utf-8") as file:
        return file.read()


def main():
    tokenizer = tiktoken.get_encoding("gpt2")
    train_text = read_text(DATASET_DIR / "train.txt")
    validation_text = read_text(DATASET_DIR / "validation.txt")
    config = GPT_CONFIG_124M

    train_loader = create_dataloader(
        train_text,
        batch_size=2,
        context_length=config["context_length"],
        stride=config["context_length"],
        shuffle=True,
        drop_last=True,
    )
    validation_loader = create_dataloader(
        validation_text,
        batch_size=2,
        context_length=config["context_length"],
        stride=config["context_length"],
        shuffle=False,
        drop_last=False,
    )
    if len(train_loader) == 0:
        raise ValueError("Training dataset is too short.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(123)

    model = GPTModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004,
        weight_decay=0.1,
    )

    print(f"Device: {device}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")
    started_at = time.perf_counter()
    train_losses, validation_losses, tokens_seen = train(
        model,
        train_loader,
        validation_loader,
        optimizer,
        device,
        epochs=1,
        eval_frequency=100,
        eval_batches=20,
        prompt="Robert Boulter is an English film",
        tokenizer=tokenizer,
    )
    elapsed = time.perf_counter() - started_at

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "train_losses": train_losses,
        "validation_losses": validation_losses,
        "tokens_seen_at_evaluations": tokens_seen,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Saved checkpoint: {CHECKPOINT_PATH}")
    print(f"Training time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
