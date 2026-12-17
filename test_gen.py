import torch
import tiktoken

from gpt import GPTModel, GPT_CONFIG_124M, generate_text_simple

# 1. Initialize tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

# 2. Initialize model
torch.manual_seed(123)

model = GPTModel(GPT_CONFIG_124M)
model.eval()

# 3. Give the model a prompt
prompt = "Hello, I am"

encoded = tokenizer.encode(prompt)
idx = torch.tensor(encoded).unsqueeze(0)

# 4. Generate text
with torch.no_grad():
    output = generate_text_simple(
        model,
        idx,
        max_new_tokens=20,
        context_size=GPT_CONFIG_124M["context_length"]
    )

# 5. Decode generated tokens
decoded = tokenizer.decode(output.squeeze(0).tolist())

print("Prompt:", prompt)
print("Generated:", decoded)