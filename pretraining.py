from dataset import create_dataloader


DATASET_PATHS = {
    "test": "datasets/test.txt",
    "train": "datasets/train.txt",
    "validation": "datasets/validation.txt",
}

with open(DATASET_PATHS["train"], "r", encoding="utf-8") as file:
    train_text = file.read()

with open(DATASET_PATHS["validation"], "r", encoding="utf-8") as file:
    validation_text = file.read()

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}

train_loader = create_dataloader(
    train_text,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

validation_loader = create_dataloader(
    validation_text,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))