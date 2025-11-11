# Transformer Implementation

A complete implementation of the Transformer architecture from "Attention Is All You Need" (Vaswani et al., 2017).

## Project Structure

```
attention-is-simple/
├── transformer/
│   ├── __init__.py
│   ├── attention.py          # Scaled dot-product attention
│   ├── positional_encoding.py # Positional encoding
│   ├── multi_head_attention.py # Multi-head attention
│   ├── feed_forward.py       # Position-wise feed-forward networks
│   ├── encoder.py            # Encoder layer and stack
│   ├── decoder.py            # Decoder layer and stack
│   └── transformer.py        # Full Transformer model
├── tests/
│   ├── __init__.py
│   ├── test_attention.py
│   ├── test_positional_encoding.py
│   ├── test_multi_head_attention.py
│   ├── test_feed_forward.py
│   ├── test_encoder.py
│   ├── test_decoder.py
│   └── test_transformer.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Running Tests

```bash
pytest tests/ -v
```

## Components

1. **Scaled Dot-Product Attention**: The core attention mechanism
2. **Positional Encoding**: Adds positional information to embeddings
3. **Multi-Head Attention**: Parallel attention heads for richer representations
4. **Feed-Forward Networks**: Position-wise fully connected layers
5. **Encoder Layer**: Self-attention + feed-forward with residual connections
6. **Decoder Layer**: Masked self-attention + cross-attention + feed-forward
7. **Encoder/Decoder Stacks**: Multiple layers of encoder/decoder
8. **Transformer**: Complete model for sequence-to-sequence tasks

## Usage Example

```python
from transformer import Transformer

model = Transformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,
    num_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6,
    dim_feedforward=2048,
    max_seq_length=5000,
    dropout=0.1
)

# Forward pass
src = torch.randint(0, 10000, (batch_size, src_len))
tgt = torch.randint(0, 10000, (batch_size, tgt_len))
output = model(src, tgt)
```

