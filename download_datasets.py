from datasets import load_dataset

# Download WikiText-2 raw version
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

# Save each split as a separate text file
for split in ["train", "validation", "test"]:

    texts = dataset[split]["text"]

    with open(f"{split}.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(texts))

print("Dataset downloaded successfully!")