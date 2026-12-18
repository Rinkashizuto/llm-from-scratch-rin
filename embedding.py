import torch
from dataset import create_dataloader


datasets_dir = {
"test":"datasets/test.txt",
"train":"datasets/train.txt",
"validation":"datasets/validation.txt"}

with open(datasets_dir["test"], "r", encoding="utf-8") as f:
    raw_txt = f.read()


total_char = 1289979
total_tokens = 284614
input_dim = 50257
output_dim = 256
max_length = 4

torch.manual_seed(123)

token_embedding_layer = torch.nn.Embedding(input_dim, output_dim)
dataloader = create_dataloader(raw_txt, batch_size=8, max_length=max_length, stride=max_length, shuffle=False)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)

token_embeddings = token_embedding_layer(inputs)

context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length))

input_embedding = pos_embeddings + token_embeddings
