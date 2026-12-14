"""
transformer.py — Full Transformer from Scratch in PyTorch
==========================================================
Implements "Attention is All You Need" (Vaswani et al., 2017)
Every component is self-contained with no pretrained weights needed.

Usage:
    python transformer.py          # runs a smoke-test forward pass
    python transformer.py --train  # trains a tiny copy-task demo

Requirements:
    pip install torch
"""

import argparse
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

# ─────────────────────────────────────────────────────────────
# 1. SCALED DOT-PRODUCT ATTENTION
# ─────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    """
    Core attention operation.

    Args:
        Q : [batch, heads, seq_q, d_k]
        K : [batch, heads, seq_k, d_k]
        V : [batch, heads, seq_k, d_v]
        mask: boolean tensor — True positions are masked out (set to -inf)
        dropout: nn.Dropout module (optional)

    Returns:
        output  : [batch, heads, seq_q, d_v]
        weights : [batch, heads, seq_q, seq_k]  — useful for visualization
    """
    d_k = Q.size(-1)

    # Dot-product scores, scaled to prevent vanishing softmax gradients
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # scores: [batch, heads, seq_q, seq_k]

    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))

    weights = F.softmax(scores, dim=-1)

    if dropout is not None:
        weights = dropout(weights)

    output = torch.matmul(weights, V)
    return output, weights


# ─────────────────────────────────────────────────────────────
# 2. MULTI-HEAD ATTENTION
# ─────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Runs h attention heads in parallel, concatenates results.

    Each head learns independent Q/K/V projections → different
    relationship types (syntax, coreference, semantics, etc.)
    """

    def __init__(self, d_model, h, dropout=0.1):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"

        self.h     = h
        self.d_k   = d_model // h   # dimension per head

        # Four learned linear projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for layer in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, Q, K, V, mask=None):
        """
        Args:
            Q, K, V : [batch, seq, d_model]
            mask    : [batch, 1, seq_q, seq_k] — broadcast over heads

        Returns:
            output  : [batch, seq, d_model]
        """
        B = Q.size(0)

        # Project and split into h heads
        # [B, seq, d_model] → [B, seq, h, d_k] → [B, h, seq, d_k]
        def project_and_split(x, W):
            return W(x).view(B, -1, self.h, self.d_k).transpose(1, 2)

        Q = project_and_split(Q, self.W_q)
        K = project_and_split(K, self.W_k)
        V = project_and_split(V, self.W_v)

        # Attention over each head simultaneously
        attn_out, self.attn_weights = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )
        # attn_out: [B, h, seq, d_k]

        # Concatenate heads and project back to d_model
        # [B, h, seq, d_k] → [B, seq, h*d_k] → [B, seq, d_model]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.W_o(attn_out)


# ─────────────────────────────────────────────────────────────
# 3. POSITION-WISE FEED-FORWARD NETWORK
# ─────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Two-layer MLP applied independently at each token position.
    d_ff is typically 4 × d_model.

    Stores "factual knowledge" learned during training.
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1      = nn.Linear(d_model, d_ff)
        self.w2      = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.xavier_uniform_(self.w2.weight)

    def forward(self, x):
        # x: [batch, seq, d_model]
        return self.w2(self.dropout(F.gelu(self.w1(x))))


# ─────────────────────────────────────────────────────────────
# 4. POSITIONAL ENCODING
# ─────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding — fixed, not learned.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Each dimension gets a different frequency. The model can
    attend to relative positions via linear combinations.
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Build the full encoding table once
        pe  = torch.zeros(max_len, d_model)                         # [max_len, d_model]
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1) # [max_len, 1]
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )                                                             # [d_model/2]

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)                                          # [1, max_len, d_model]

        # Register as buffer (not a parameter — not trained)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq, d_model]
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────
# 5. SUBLAYER WRAPPER — Residual + LayerNorm
# ─────────────────────────────────────────────────────────────

class SublayerConnection(nn.Module):
    """
    Apply LayerNorm → sublayer → add residual (pre-norm variant).

    Pre-norm (LayerNorm before sublayer) is more stable than the
    original post-norm formulation and used in GPT/LLaMA.

    Output = x + sublayer(LayerNorm(x))
    """

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


# ─────────────────────────────────────────────────────────────
# 6. ENCODER LAYER
# ─────────────────────────────────────────────────────────────

class EncoderLayer(nn.Module):
    """
    One encoder layer = Self-Attention → Add&Norm → FFN → Add&Norm

    Bidirectional — every token can attend to all other tokens.
    """

    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn       = FeedForward(d_model, d_ff, dropout)
        self.sublayer  = nn.ModuleList([
            SublayerConnection(d_model, dropout),
            SublayerConnection(d_model, dropout),
        ])

    def forward(self, x, src_mask=None):
        # Self-attention: queries, keys, values all come from x
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask=src_mask))
        x = self.sublayer[1](x, self.ffn)
        return x


# ─────────────────────────────────────────────────────────────
# 7. DECODER LAYER
# ─────────────────────────────────────────────────────────────

class DecoderLayer(nn.Module):
    """
    One decoder layer = Masked Self-Attn → Cross-Attn → FFN (each with Add&Norm)

    Two attention mechanisms:
      - Masked self-attention: attends to previous output tokens only (causal)
      - Cross-attention: queries from decoder, keys/values from encoder output
    """

    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, h, dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn        = FeedForward(d_model, d_ff, dropout)
        self.sublayer   = nn.ModuleList([
            SublayerConnection(d_model, dropout),
            SublayerConnection(d_model, dropout),
            SublayerConnection(d_model, dropout),
        ])

    def forward(self, x, encoder_out, src_mask=None, tgt_mask=None):
        # 1. Masked self-attention (causal — can't see future tokens)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask=tgt_mask))

        # 2. Cross-attention: Q from decoder, K & V from encoder
        x = self.sublayer[1](x, lambda x: self.cross_attn(x, encoder_out, encoder_out, mask=src_mask))

        # 3. FFN
        x = self.sublayer[2](x, self.ffn)
        return x


# ─────────────────────────────────────────────────────────────
# 8. ENCODER & DECODER STACKS
# ─────────────────────────────────────────────────────────────

def clones(module, N):
    """Produce N independent copies of a module."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class Encoder(nn.Module):
    """Stack of N encoder layers with a final LayerNorm."""

    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm   = nn.LayerNorm(layer.self_attn.W_q.in_features)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return self.norm(x)


class Decoder(nn.Module):
    """Stack of N decoder layers with a final LayerNorm."""

    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm   = nn.LayerNorm(layer.self_attn.W_q.in_features)

    def forward(self, x, encoder_out, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_out, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.norm(x)


# ─────────────────────────────────────────────────────────────
# 9. MASKS
# ─────────────────────────────────────────────────────────────

def make_pad_mask(seq, pad_idx=0):
    """
    Mask out padding tokens in the source sequence.
    Returns [batch, 1, 1, seq_len] — broadcasts over heads and query dim.
    """
    return (seq == pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len, device):
    """
    Upper-triangular mask — prevents decoder from attending to future tokens.
    Returns [1, 1, seq_len, seq_len].
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return mask.unsqueeze(0).unsqueeze(0)


def make_tgt_mask(tgt, pad_idx=0):
    """Combined padding + causal mask for the decoder target sequence."""
    B, T    = tgt.shape
    pad_mask = make_pad_mask(tgt, pad_idx)                        # [B, 1, 1, T]
    cau_mask = make_causal_mask(T, tgt.device)                    # [1, 1, T, T]
    return pad_mask | cau_mask                                     # [B, 1, T, T]


# ─────────────────────────────────────────────────────────────
# 10. FULL TRANSFORMER
# ─────────────────────────────────────────────────────────────

class Transformer(nn.Module):
    """
    Full encoder-decoder transformer.

    Hyperparameters (paper defaults):
        d_model = 512   — embedding dimension
        h       = 8     — attention heads
        N       = 6     — encoder/decoder layers each
        d_ff    = 2048  — FFN hidden dim  (4 × d_model)
        dropout = 0.1
    """

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model  = 512,
        h        = 8,
        N        = 6,
        d_ff     = 2048,
        max_len  = 5000,
        dropout  = 0.1,
        pad_idx  = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx

        # Embeddings
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)

        # Encoder / Decoder stacks
        enc_layer = EncoderLayer(d_model, h, d_ff, dropout)
        dec_layer = DecoderLayer(d_model, h, d_ff, dropout)
        self.encoder = Encoder(enc_layer, N)
        self.decoder = Decoder(dec_layer, N)

        # Output projection → vocab logits
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

        # Tie embedding weights with output projection (common trick)
        self.output_proj.weight = self.tgt_embed.weight

        self._init_params()

    def _init_params(self):
        """Xavier uniform init for all linear/embedding weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask):
        x = self.pos_enc(self.src_embed(src) * math.sqrt(self.src_embed.embedding_dim))
        return self.encoder(x, mask=src_mask)

    def decode(self, tgt, encoder_out, src_mask, tgt_mask):
        x = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.tgt_embed.embedding_dim))
        return self.decoder(x, encoder_out, src_mask=src_mask, tgt_mask=tgt_mask)

    def forward(self, src, tgt):
        """
        Args:
            src : [batch, src_len]  — source token IDs
            tgt : [batch, tgt_len]  — target token IDs (teacher-forced)

        Returns:
            logits : [batch, tgt_len, tgt_vocab_size]
        """
        src_mask = make_pad_mask(src, self.pad_idx)       # [B, 1, 1, src_len]
        tgt_mask = make_tgt_mask(tgt, self.pad_idx)       # [B, 1, tgt_len, tgt_len]

        encoder_out = self.encode(src, src_mask)           # [B, src_len, d_model]
        decoder_out = self.decode(tgt, encoder_out, src_mask, tgt_mask)  # [B, tgt_len, d_model]

        return self.output_proj(decoder_out)               # [B, tgt_len, vocab]

    @torch.no_grad()
    def greedy_decode(self, src, max_len, bos_idx, eos_idx):
        """
        Simple greedy autoregressive decoding.
        Generates one token at a time until EOS or max_len.
        """
        self.eval()
        src_mask    = make_pad_mask(src, self.pad_idx)
        encoder_out = self.encode(src, src_mask)

        B      = src.size(0)
        tgt    = torch.full((B, 1), bos_idx, dtype=torch.long, device=src.device)
        done   = torch.zeros(B, dtype=torch.bool, device=src.device)

        for _ in range(max_len - 1):
            tgt_mask = make_causal_mask(tgt.size(1), src.device)
            dec_out  = self.decode(tgt, encoder_out, src_mask, tgt_mask)
            logits   = self.output_proj(dec_out[:, -1])   # last token only
            next_tok = logits.argmax(dim=-1, keepdim=True)
            tgt      = torch.cat([tgt, next_tok], dim=1)

            done |= (next_tok.squeeze(-1) == eos_idx)
            if done.all():
                break

        return tgt


# ─────────────────────────────────────────────────────────────
# 11. LEARNING RATE SCHEDULE (Warmup + Inverse Sqrt Decay)
# ─────────────────────────────────────────────────────────────

class TransformerLRScheduler:
    """
    lrate = d_model^(-0.5) · min(step^(-0.5), step · warmup^(-1.5))

    Linearly warms up for `warmup_steps` steps, then decays.
    This is crucial — transformers are unstable without warmup.
    """

    def __init__(self, optimizer, d_model, warmup_steps=4000):
        self.optimizer     = optimizer
        self.d_model       = d_model
        self.warmup_steps  = warmup_steps
        self.step_num      = 0

    def step(self):
        self.step_num += 1
        lr = self._get_lr()
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        return lr

    def _get_lr(self):
        s = self.step_num
        w = self.warmup_steps
        return self.d_model ** (-0.5) * min(s ** (-0.5), s * w ** (-1.5))


# ─────────────────────────────────────────────────────────────
# 12. LABEL SMOOTHING LOSS
# ─────────────────────────────────────────────────────────────

class LabelSmoothingLoss(nn.Module):
    """
    Cross-entropy with label smoothing (ε=0.1 in the paper).

    Instead of hard 1-hot targets, spreads ε probability mass
    across all classes. Prevents overconfidence, improves BLEU.
    """

    def __init__(self, vocab_size, pad_idx=0, smoothing=0.1):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.pad_idx   = pad_idx
        self.smoothing = smoothing
        self.vocab_size = vocab_size
        self.confidence = 1.0 - smoothing

    def forward(self, logits, target):
        """
        Args:
            logits : [batch*seq, vocab_size]
            target : [batch*seq]
        """
        log_probs = F.log_softmax(logits, dim=-1)

        # Build smooth target distribution
        smooth_dist = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 2))
        smooth_dist[:, self.pad_idx] = 0
        smooth_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        # Zero loss on padding
        mask = (target == self.pad_idx)
        smooth_dist[mask] = 0

        return self.criterion(log_probs, smooth_dist)


# ─────────────────────────────────────────────────────────────
# 13. SMOKE-TEST — Copy Task Demo
# ─────────────────────────────────────────────────────────────

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_smoke_test():
    """Verifies shapes are correct for a random forward pass."""
    print("─" * 55)
    print("SMOKE TEST — random forward pass")
    print("─" * 55)

    VOCAB  = 100
    B, SRC, TGT = 4, 12, 10
    model = Transformer(src_vocab_size=VOCAB, tgt_vocab_size=VOCAB,
                        d_model=128, h=4, N=2, d_ff=256)
    model.eval()

    src = torch.randint(1, VOCAB, (B, SRC))
    tgt = torch.randint(1, VOCAB, (B, TGT))

    with torch.no_grad():
        logits = model(src, tgt)

    print(f"  src shape   : {list(src.shape)}")
    print(f"  tgt shape   : {list(tgt.shape)}")
    print(f"  logits shape: {list(logits.shape)}  ← [batch, tgt_len, vocab]")
    print(f"  Parameters  : {count_parameters(model):,}")
    print("  ✓ Forward pass OK\n")


def run_copy_task(steps=2000, d_model=128, h=4, N=2, d_ff=256,
                  vocab=20, seq_len=10, batch=32):
    """
    Trains the transformer on a trivial copy task:
      input  = random sequence of token IDs
      target = same sequence (learn to copy it)

    A tiny but real training loop — validates the full pipeline.
    """
    print("─" * 55)
    print("COPY TASK — training demo")
    print("─" * 55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device : {device}")
    print(f"  Steps  : {steps}")

    PAD, BOS, EOS = 0, 1, 2

    model = Transformer(
        src_vocab_size=vocab, tgt_vocab_size=vocab,
        d_model=d_model, h=h, N=N, d_ff=d_ff,
        dropout=0.1, pad_idx=PAD
    ).to(device)

    print(f"  Params : {count_parameters(model):,}\n")

    optimizer = Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = TransformerLRScheduler(optimizer, d_model, warmup_steps=400)
    criterion = LabelSmoothingLoss(vocab, pad_idx=PAD, smoothing=0.1)

    model.train()
    total_loss = 0.0
    log_every  = steps // 10

    for step in range(1, steps + 1):
        # Generate random copy-task batch
        # Source: random tokens; Target: BOS + source + EOS (teacher-forced)
        seq = torch.randint(3, vocab, (batch, seq_len), device=device)
        src = seq
        tgt_in  = torch.cat([torch.full((batch, 1), BOS, device=device), seq], dim=1)
        tgt_out = torch.cat([seq, torch.full((batch, 1), EOS, device=device)], dim=1)

        optimizer.zero_grad()
        logits = model(src, tgt_in)                            # [B, seq+1, vocab]
        loss   = criterion(
            logits.reshape(-1, vocab),
            tgt_out.reshape(-1)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = scheduler.step()
        optimizer.step()

        total_loss += loss.item()

        if step % log_every == 0:
            avg = total_loss / log_every
            print(f"  step {step:5d}/{steps}  loss={avg:.3f}  lr={lr:.2e}")
            total_loss = 0.0

    # Quick inference check
    print("\n  Greedy decode on a sample:")
    model.eval()
    sample_src = torch.randint(3, vocab, (1, seq_len), device=device)
    pred = model.greedy_decode(sample_src, max_len=seq_len+5, bos_idx=BOS, eos_idx=EOS)
    print(f"    input : {sample_src[0].tolist()}")
    print(f"    output: {pred[0][1:].tolist()}  (BOS stripped)")
    print("\n  ✓ Training complete\n")


# ─────────────────────────────────────────────────────────────
# 14. ARCHITECTURE SUMMARY
# ─────────────────────────────────────────────────────────────

SUMMARY = """
TRANSFORMER ARCHITECTURE — COMPONENT MAP
─────────────────────────────────────────────────────────────
Input tokens (IDs)
  └─ nn.Embedding(vocab, d_model)           # learnable lookup
      └─ × sqrt(d_model)                    # scale before PE
          └─ PositionalEncoding             # fixed sinusoidal signal
              └─ Dropout

ENCODER (×N layers)
  └─ EncoderLayer
      ├─ SublayerConnection (residual + LayerNorm)
      │    └─ MultiHeadAttention(Q=x, K=x, V=x)    # self-attention
      │         ├─ h parallel heads
      │         ├─ W_q, W_k, W_v projections
      │         ├─ scaled_dot_product_attention
      │         └─ W_o projection
      └─ SublayerConnection (residual + LayerNorm)
           └─ FeedForward (Linear → GELU → Linear)

DECODER (×N layers)
  └─ DecoderLayer
      ├─ SublayerConnection
      │    └─ MultiHeadAttention(Q=x, K=x, V=x)    # masked self-attn
      ├─ SublayerConnection
      │    └─ MultiHeadAttention(Q=x, K=enc, V=enc) # cross-attention
      └─ SublayerConnection
           └─ FeedForward

Output
  └─ Linear(d_model → vocab_size)           # weight-tied to tgt_embed
      └─ Softmax (at inference) / log-softmax + KL (at train)

MASKS
  ├─ Padding mask  : hides <PAD> tokens from attention
  └─ Causal mask   : upper-triangular, hides future tokens in decoder

KEY NUMBERS (paper defaults)
  d_model=512  h=8  N=6  d_ff=2048  dropout=0.1  warmup=4000
─────────────────────────────────────────────────────────────
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Transformer from scratch')
    parser.add_argument('--train', action='store_true', help='Run copy-task training demo')
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()

    print(SUMMARY)
    run_smoke_test()

    if args.train:
        run_copy_task(steps=args.steps)
    else:
        print("Tip: run with --train to see a live training loop on the copy task.")

    