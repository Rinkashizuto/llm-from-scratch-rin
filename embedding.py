import tiktoken
import torch
import dataset


datasets_dir = {
"test":"datasets/test.txt",
"train":"datasets/train.txt",
"validation":"datasets/validation.txt"}

with open(datasets_dir["test"], "r", encoding="utf-8") as f:
    raw_txt = f.read()

input_dim = 50257
output_dim = 256

max_length = 4
dataloader = create_dataloader(raw_txt, batch_size=8, max_length=max_length, stride=max_length, shuffle=False)
