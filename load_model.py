
import torch

import matplotlib.pyplot as plt

# Import your GPT architecture
from gpt import GPTModel

# Same configuration used during training
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize model architecture
model = GPTModel(GPT_CONFIG_124M).to(device)

# Load checkpoint
checkpoint = torch.load(
    "gpt_pretrained_checkpoint.pth",
    map_location=device,
    weights_only=False
)

# Restore learned parameters
model.load_state_dict(checkpoint["model_state_dict"])

# Display training results
train_losses = checkpoint["train_losses"]
validation_losses = checkpoint["validation_losses"]

print("========== CHECKPOINT LOADED ==========")
print("Device:", device)
print("Training steps:", len(train_losses))
print("Tokens seen at evaluations:", checkpoint["tokens_seen_at_evaluations"])

print("\n========== FINAL TRAINING RESULTS ==========")
print("Final Training Loss:", train_losses[-1])
print("Final Validation Loss:", validation_losses[-1])



plt.figure(figsize=(10, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(validation_losses, label="Validation Loss")

plt.xlabel("Evaluation Steps")
plt.ylabel("Cross-Entropy Loss")
plt.title("GPT Pretraining Progress")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()