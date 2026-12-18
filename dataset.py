import torch
import tiktoken
from torch.utils.data import DataLoader, Dataset


class TextDataset(Dataset):
    def __init__(self, text, tokenizer, context_length, stride):
        token_ids = tokenizer.encode(text)
        if len(token_ids) <= context_length:
            raise ValueError(
                "Text is too short for the configured context length."
            )

        self.inputs = []
        self.targets = []
        for start in range(0, len(token_ids) - context_length, stride):
            input_chunk = token_ids[start:start + context_length]
            target_chunk = token_ids[start + 1:start + context_length + 1]
            self.inputs.append(torch.tensor(input_chunk, dtype=torch.long))
            self.targets.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


def create_dataloader(
    text,
    *,
    batch_size=2,
    context_length=256,
    stride=256,
    shuffle=True,
    drop_last=True,
):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = TextDataset(text, tokenizer, context_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )
