
import time
import torch
import tiktoken

from gpt import GPTModel, generate_text_simple
from pretraining import (
    GPT_CONFIG_124M,
    train_loader,
    validation_loader,
)

# ============================================================
# 2. TOKENIZER
# ============================================================

tokenizer = tiktoken.get_encoding("gpt2")


def text_to_token_ids(txt, tokenizer):
    encoded = tokenizer.encode(
        txt,
        allowed_special={"<|endoftext|>"}
    )

    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


# ============================================================
# 3. LOSS CALCULATION
# ============================================================

def calc_loss_batch(input_batch, target_batch, model, device):

    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)

    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )

    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):

    total_loss = 0.0

    if len(data_loader) == 0:
        return float("nan")

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    if num_batches == 0:
        return float("nan")

    for i, (input_batch, target_batch) in enumerate(data_loader):

        if i >= num_batches:
            break

        loss = calc_loss_batch(
            input_batch,
            target_batch,
            model,
            device
        )

        total_loss += loss.item()

    return total_loss / num_batches


# ============================================================
# 4. MODEL EVALUATION
# ============================================================

def evaluate_model(model, train_loader, validation_loader, device, eval_iter):

    previous_mode = model.training
    model.eval()

    try:
        with torch.no_grad():

            train_loss = calc_loss_loader(
                train_loader,
                model,
                device,
                num_batches=eval_iter
            )

            validation_loss = calc_loss_loader(
                validation_loader,
                model,
                device,
                num_batches=eval_iter
            )

    finally:
        model.train(previous_mode)

    return train_loss, validation_loss


# ============================================================
# 5. TEXT GENERATION
# ============================================================

def generate_and_print_sample(
    model,
    tokenizer,
    device,
    start_context
):

    previous_mode = model.training
    model.eval()

    try:
        context_size = model.pos_emb.weight.shape[0]

        encoded = text_to_token_ids(
            start_context,
            tokenizer
        ).to(device)

        with torch.no_grad():

            token_ids = generate_text_simple(
                model,
                encoded,
                max_new_tokens=50,
                context_size=context_size
            )

        decoded_text = token_ids_to_text(
            token_ids,
            tokenizer
        )

        print("Generated text:")
        print(decoded_text.replace("\n", " "))

    finally:
        model.train(previous_mode)


# ============================================================
# 6. GPU TIMING HELPER
# ============================================================

def synchronize_device(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ============================================================
# 7. TRAINING LOOP
# ============================================================

def train_model_simple(
    model,
    train_loader,
    validation_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
    start_context,
    tokenizer
):

    train_losses = []
    validation_losses = []
    tokens_seen_at_evaluations = []

    tokens_seen = 0
    global_step = 0

    if eval_freq <= 0:
        raise ValueError("eval_freq must be greater than zero.")

    if len(train_loader) == 0:
        raise ValueError("Training DataLoader has no batches.")

    total_start_time = time.perf_counter()

    for epoch in range(num_epochs):

        model.train()

        epoch_start_time = time.perf_counter()

        print(f"\n========== EPOCH {epoch + 1}/{num_epochs} ==========")

        for input_batch, target_batch in train_loader:

            # ------------------------------------
            # Forward and backward propagation
            # ------------------------------------

            optimizer.zero_grad(set_to_none=True)

            loss = calc_loss_batch(
                input_batch,
                target_batch,
                model,
                device
            )

            loss.backward()

            optimizer.step()

            # ------------------------------------
            # Track training progress
            # ------------------------------------

            tokens_seen += input_batch.numel()
            global_step += 1

            # ------------------------------------
            # Periodic evaluation
            # ------------------------------------

            if global_step % eval_freq == 0:

                synchronize_device(device)

                train_loss, validation_loss = evaluate_model(
                    model,
                    train_loader,
                    validation_loader,
                    device,
                    eval_iter
                )

                train_losses.append(train_loss)
                validation_losses.append(validation_loss)
                tokens_seen_at_evaluations.append(tokens_seen)

                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {global_step:06d} | "
                    f"Training Loss: {train_loss:.4f} | "
                    f"Validation Loss: {validation_loss:.4f}"
                )

                # Generate text only during evaluation
                generate_and_print_sample(
                    model,
                    tokenizer,
                    device,
                    start_context
                )

        # ----------------------------------------
        # Epoch completion
        # ----------------------------------------

        synchronize_device(device)

        epoch_time = time.perf_counter() - epoch_start_time

        print(f"\nEpoch {epoch + 1} completed.")
        print(f"Epoch duration: {epoch_time:.2f} seconds")

    # ========================================================
    # 8. TRAINING COMPLETION
    # ========================================================

    synchronize_device(device)

    total_time = time.perf_counter() - total_start_time

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Total steps: {global_step}")
    print(f"Total tokens seen: {tokens_seen:,}")
    print(f"Total training time: {total_time:.2f} seconds")

    return train_losses, validation_losses, tokens_seen_at_evaluations


# ============================================================
# 9. DATALOADER VALIDATION
# ============================================================

print("\n========== DATALOADER INFORMATION ==========")
print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(validation_loader)}")

if len(train_loader) == 0:
    raise ValueError(
        "Not enough training data to create a batch."
    )

if len(validation_loader) == 0:
    raise ValueError(
        "Not enough validation data to create a batch."
    )


# ============================================================
# 11. DEVICE AND MODEL INITIALIZATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(123)

if device.type == "cuda":
    torch.cuda.manual_seed_all(123)

model = GPTModel(GPT_CONFIG_124M)
model.to(device)


# ============================================================
# 12. OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0004,
    weight_decay=0.1
)


# ============================================================
# 13. HARDWARE INFORMATION
# ============================================================

print("\n========== HARDWARE INFORMATION ==========")
print("Device:", device)
print("Model device:", next(model.parameters()).device)

if device.type == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "Allocated VRAM:",
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    print(
        "Reserved VRAM:",
        f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
    )


# ============================================================
# 14. START PRETRAINING
# ============================================================

num_epochs = 1

train_losses, validation_losses, tokens_seen_at_evaluations = train_model_simple(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    optimizer=optimizer,
    device=device,
    num_epochs=num_epochs,
    eval_freq=100,
    eval_iter=20,
    start_context="Robert Boulter is an English film",
    tokenizer=tokenizer
)


# ============================================================
# 15. SAVE TRAINED MODEL
# ============================================================

checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "config": GPT_CONFIG_124M,
    "train_losses": train_losses,
    "validation_losses": validation_losses,
    "tokens_seen_at_evaluations": tokens_seen_at_evaluations
}

torch.save(checkpoint, "gpt_pretrained_checkpoint_v2.pth")

print("\nModel checkpoint saved successfully!")


print("\n========== FINAL RESULTS ==========")

print("Final Training Loss:", train_losses[-1])
print("Final Validation Loss:", validation_losses[-1])