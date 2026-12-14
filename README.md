# Transformer from Scratch (PyTorch)

A minimal, readable implementation of the encoder-decoder Transformer from
[*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017),
written in plain PyTorch with no pretrained weights and no `nn.Transformer`.

The goal is clarity: every component is a small, commented class so you can read the
code top to bottom and see exactly how the architecture fits together.

## Features

- Scaled dot-product attention with optional masking
- Multi-head attention (`W_q`, `W_k`, `W_v`, `W_o` projections)
- Sinusoidal positional encoding
- Position-wise feed-forward network (GELU)
- Pre-norm residual sublayers (LayerNorm → sublayer → add)
- Encoder and decoder stacks (masked self-attention + cross-attention)
- Padding and causal masks
- Weight tying between target embedding and output projection
- Warmup + inverse-sqrt learning-rate schedule
- Label-smoothing loss
- Greedy autoregressive decoding
- Copy-task demo that trains on CPU

## Project structure

```
.
├── transformer.py     # full implementation + smoke test + copy-task demo
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

Run a shape-check forward pass:

```bash
python transformer.py
```

Train on the toy copy task (works on CPU; uses a GPU automatically if available):

```bash
python transformer.py --train
python transformer.py --train --steps 500   # faster, shorter run
```

Use the model in your own code:

```python
from transformer import Transformer

model = Transformer(
    src_vocab_size=10_000,
    tgt_vocab_size=10_000,
    d_model=512, h=8, N=6, d_ff=2048,
    dropout=0.1, pad_idx=0,
)

logits = model(src_ids, tgt_ids)   # [batch, tgt_len, tgt_vocab_size]
```

## Architecture

| Component | Class / function | Notes |
|---|---|---|
| Attention | `scaled_dot_product_attention` | `softmax(QKᵀ / √d_k) V` |
| Multi-head attention | `MultiHeadAttention` | `d_k = d_model / h` |
| Feed-forward | `FeedForward` | `d_ff` is typically `4 × d_model` |
| Positional encoding | `PositionalEncoding` | fixed sinusoids, stored as a buffer |
| Residual + norm | `SublayerConnection` | pre-norm variant |
| Encoder | `EncoderLayer`, `Encoder` | bidirectional self-attention |
| Decoder | `DecoderLayer`, `Decoder` | causal self-attention + cross-attention |
| Masks | `make_pad_mask`, `make_causal_mask`, `make_tgt_mask` | boolean, `True` = masked |
| Full model | `Transformer` | `forward`, `encode`, `decode`, `greedy_decode` |
| Training helpers | `TransformerLRScheduler`, `LabelSmoothingLoss` | as in the paper |

### Default hyperparameters (paper base model)

| Name | Value |
|---|---|
| `d_model` | 512 |
| `h` (heads) | 8 |
| `N` (layers) | 6 |
| `d_ff` | 2048 |
| `dropout` | 0.1 |
| `warmup_steps` | 4000 |

The demo uses a much smaller configuration (`d_model=128`, `N=2`) so it runs quickly on a laptop CPU.

## Differences from the original paper

- **Pre-norm** instead of post-norm, which trains more stably (used by GPT-style models).
- **GELU** instead of ReLU in the feed-forward network.
- Attention projections have no bias terms.

## Possible extensions

- Beam search decoding
- Training on a real dataset (e.g. Multi30k translation)
- Decoder-only (GPT-style) variant
- Learned or rotary positional embeddings

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017
- Harvard NLP, [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

