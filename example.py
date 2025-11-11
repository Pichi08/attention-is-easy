"""
Example usage of the Transformer model.

This script demonstrates how to use the Transformer for a simple sequence-to-sequence task.
"""

import torch
from transformer import Transformer


def main():
    """Example usage of Transformer model."""
    # Model hyperparameters
    src_vocab_size = 10000
    tgt_vocab_size = 10000
    d_model = 512
    num_heads = 8
    num_encoder_layers = 6
    num_decoder_layers = 6
    dim_feedforward = 2048
    max_seq_length = 5000
    dropout = 0.1
    
    # Create model
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        dim_feedforward=dim_feedforward,
        max_seq_length=max_seq_length,
        dropout=dropout
    )
    
    # Example input sequences
    batch_size = 2
    src_len = 10
    tgt_len = 12
    
    # Create dummy source and target sequences
    src = torch.randint(1, src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_len))
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    
    print(f"Input source shape: {src.shape}")
    print(f"Input target shape: {tgt.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output represents logits over vocabulary for each target position")
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()

