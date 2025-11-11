"""
Unit tests for scaled dot-product attention mechanism.
"""

import torch
import pytest
from transformer.attention import scaled_dot_product_attention


class TestScaledDotProductAttention:
    """Test cases for scaled dot-product attention."""
    
    def test_basic_attention(self):
        """Test basic attention computation without mask."""
        batch_size, num_heads, seq_len, d_k = 2, 4, 10, 64
        d_v = 64
        
        query = torch.randn(batch_size, num_heads, seq_len, d_k)
        key = torch.randn(batch_size, num_heads, seq_len, d_k)
        value = torch.randn(batch_size, num_heads, seq_len, d_v)
        
        output, attention_weights = scaled_dot_product_attention(query, key, value)
        
        # Check output shape
        assert output.shape == (batch_size, num_heads, seq_len, d_v)
        
        # Check attention weights shape
        assert attention_weights.shape == (batch_size, num_heads, seq_len, seq_len)
        
        # Check attention weights sum to 1
        assert torch.allclose(attention_weights.sum(dim=-1), torch.ones_like(attention_weights.sum(dim=-1)), atol=1e-5)
    
    def test_attention_with_padding_mask(self):
        """Test attention with padding mask."""
        batch_size, num_heads, seq_len, d_k = 2, 4, 10, 64
        d_v = 64
        
        query = torch.randn(batch_size, num_heads, seq_len, d_k)
        key = torch.randn(batch_size, num_heads, seq_len, d_k)
        value = torch.randn(batch_size, num_heads, seq_len, d_v)
        
        # Create padding mask: 0 for padding, 1 for valid positions
        # Assume positions 8 and 9 are padding
        mask = torch.ones(batch_size, 1, seq_len, seq_len)
        mask[:, :, :, 8:] = 0  # Mask out last 2 positions
        
        output, attention_weights = scaled_dot_product_attention(query, key, value, mask=mask)
        
        # Check that attention weights for masked positions are approximately 0
        assert torch.allclose(attention_weights[:, :, :, 8:], torch.zeros_like(attention_weights[:, :, :, 8:]), atol=1e-5)
    
    def test_attention_with_causal_mask(self):
        """Test attention with causal mask (for decoder)."""
        batch_size, num_heads, seq_len, d_k = 2, 4, 10, 64
        d_v = 64
        
        query = torch.randn(batch_size, num_heads, seq_len, d_k)
        key = torch.randn(batch_size, num_heads, seq_len, d_k)
        value = torch.randn(batch_size, num_heads, seq_len, d_v)
        
        # Create causal mask: lower triangular matrix
        mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
        mask = mask.expand(batch_size, num_heads, -1, -1)
        
        output, attention_weights = scaled_dot_product_attention(query, key, value, mask=mask)
        
        # Check that attention weights for future positions are 0
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                assert torch.allclose(attention_weights[:, :, i, j], torch.zeros_like(attention_weights[:, :, i, j]), atol=1e-5)
    
    def test_attention_with_dropout(self):
        """Test attention with dropout."""
        batch_size, num_heads, seq_len, d_k = 2, 4, 10, 64
        d_v = 64
        
        query = torch.randn(batch_size, num_heads, seq_len, d_k)
        key = torch.randn(batch_size, num_heads, seq_len, d_k)
        value = torch.randn(batch_size, num_heads, seq_len, d_v)
        
        dropout = torch.nn.Dropout(p=0.1)
        dropout.eval()  # Set to eval mode so dropout doesn't change values
        output, attention_weights = scaled_dot_product_attention(query, key, value, dropout=dropout)
        
        # Check output shape
        assert output.shape == (batch_size, num_heads, seq_len, d_v)
        
        # Check attention weights still sum to 1 (in eval mode, dropout doesn't change values)
        assert torch.allclose(attention_weights.sum(dim=-1), torch.ones_like(attention_weights.sum(dim=-1)), atol=1e-5)
    
    def test_attention_different_sequence_lengths(self):
        """Test attention with different query and key sequence lengths."""
        batch_size, num_heads = 2, 4
        seq_len_q, seq_len_k, d_k = 10, 15, 64
        d_v = 64
        
        query = torch.randn(batch_size, num_heads, seq_len_q, d_k)
        key = torch.randn(batch_size, num_heads, seq_len_k, d_k)
        value = torch.randn(batch_size, num_heads, seq_len_k, d_v)
        
        output, attention_weights = scaled_dot_product_attention(query, key, value)
        
        # Check output shape: should match query sequence length
        assert output.shape == (batch_size, num_heads, seq_len_q, d_v)
        
        # Check attention weights shape: seq_len_q x seq_len_k
        assert attention_weights.shape == (batch_size, num_heads, seq_len_q, seq_len_k)

