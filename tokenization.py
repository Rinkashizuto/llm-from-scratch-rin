import tiktoken

datasets_dir = {
"test":"datasets/test.txt",
"train":"datasets/train.txt",
"validation":"datasets/validation.txt"}

with open(datasets_dir["test"], "r", encoding="utf-8") as f:
    raw_txt = f.read()

tokenizer = tiktoken.get_encoding("gpt2")

encoder = tokenizer.encode(raw_txt)

decoder = tokenizer.decode(encoder)