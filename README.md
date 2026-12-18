# LLM From Scratch

A compact PyTorch implementation of a GPT-style language model. The repository
supports local training and loading OpenAI GPT-2 weights.

## Project files

- `gpt.py` — model architecture and 124M default configuration
- `dataset.py` — GPT-2 tokenization and PyTorch dataloaders
- `training.py` — local training, evaluation, sampling, and checkpoint saving
- `load_openai_gpt2_weights.py` — download official GPT-2 weights and convert
  them to this repository's checkpoint format
- `main.py` — load a checkpoint and generate text
- `datasets/` — local train, validation, and test text

## Setup

This setup was tested in Kali Linux on WSL 2. Create a virtual environment
from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch tiktoken matplotlib
python -m pip install 'llms-from-scratch>=1.0.20,<2.0'
```

Select `.venv/bin/python` as the VS Code interpreter. CPU execution works;
NVIDIA GPU acceleration is used automatically when available in WSL.

## Data

Place UTF-8 text files at:

```text
datasets/train.txt
datasets/validation.txt
datasets/test.txt
```

To download WikiText-2:

```bash
cd datasets
python download_datasets.py
cd ..
```

The dataset files are intentionally ignored by Git.

## Train locally

```bash
python training.py
```

The script uses `GPT_CONFIG_124M` from `gpt.py`, a 256-token context, AdamW,
and saves `gpt_pretrained_checkpoint_v2.pth`.

## Load OpenAI GPT-2 weights

```bash
python load_openai_gpt2_weights.py
```

The default is GPT-2 124M with a 256-token context and creates
`gpt2_124m_openai.pth`. Official downloaded files are cached in `gpt2/`.

Options:

```bash
python load_openai_gpt2_weights.py --model-size 355M --context-length 512
python load_openai_gpt2_weights.py --output custom_gpt2.pth
```

Supported sizes are `124M`, `355M`, `774M`, and `1558M`. Context length must
be between 1 and 1024. The official 1024 position embeddings are trimmed when
a shorter context is selected.

The OpenAI loader uses `qkv_bias=True`; this setting is recorded in the
checkpoint configuration. Do not load this checkpoint with a
`qkv_bias=False` configuration.

## Generate text

```bash
python main.py \
  --checkpoint gpt2_124m_openai.pth \
  --prompt "Hello, my name is" \
  --max-new-tokens 50
```

Greedy generation is the default. Optional sampling:

```bash
python main.py \
  --checkpoint gpt2_124m_openai.pth \
  --prompt "The future of AI is" \
  --temperature 0.8 \
  --top-k 50 \
  --max-new-tokens 100
```

Run commands from the repository root because dataset and checkpoint paths are
relative to the working directory.
