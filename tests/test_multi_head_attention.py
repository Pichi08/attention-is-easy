"""
Unit tests for multi-head attention.
"""

import torch
import pytest
from transformer.multi_head_attention import MultiHeadAttention


class TestMultiHeadAttention:
    """Test cases for multi-head attention."""
    
    def test_multi_head_attention_shape(self):
        """Test that multi-head attention produces correct output shape."""
        d_model = 512
        num_heads = 8
        batch_size = 2
        seq_len = 10
        
        mha = MultiHeadAttention(d_model, num_heads)
        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)
        
        output = mha(query, key, value)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_multi_head_attention_different_sequence_lengths(self):
        """Test multi-head attention with different query and key lengths."""
        d_model = 512
        num_heads = 8
        batch_size = 2
        seq_len_q = 10
        seq_len_k = 15
        
        mha = MultiHeadAttention(d_model, num_heads)
        query = torch.randn(batch_size, seq_len_q, d_model)
        key = torch.randn(batch_size, seq_len_k, d_model)
        value = torch.randn(batch_size, seq_len_k, d_model)
        
        output = mha(query, key, value)
        
        # Output should match query sequence length
        assert output.shape == (batch_size, seq_len_q, d_model)
    
    def test_multi_head_attention_with_mask(self):
        """Test multi-head attention with mask."""
        d_model = 512
        num_heads = 8
        batch_size = 2
        seq_len = 10
        
        mha = MultiHeadAttention(d_model, num_heads)
        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)
        
        # Create padding mask
        mask = torch.ones(batch_size, seq_len, seq_len)
        mask[:, :, 8:] = 0  # Mask out last 2 positions
        
        output = mha(query, key, value, mask=mask)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_multi_head_attention_with_4d_mask(self):
        """Test multi-head attention with 4D mask."""
        d_model = 512
        num_heads = 8
        batch_size = 2
        seq_len = 10
        
        mha = MultiHeadAttention(d_model, num_heads)
        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)
        
        # Create 4D mask with num_heads dimension
        mask = torch.ones(batch_size, 1, seq_len, seq_len)
        mask[:, :, :, 8:] = 0
        
        output = mha(query, key, value, mask=mask)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_multi_head_attention_gradient_flow(self):
        """Test that gradients can flow through multi-head attention."""
        d_model = 512
        num_heads = 8
        batch_size = 2
        seq_len = 10
        
        mha = MultiHeadAttention(d_model, num_heads)
        query = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        key = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        value = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        
        output = mha(query, key, value)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist
        assert query.grad is not None
        assert key.grad is not None
        assert value.grad is not None
    
    def test_multi_head_attention_different_heads(self):
        """Test multi-head attention with different number of heads."""
        d_model = 512
        batch_size = 2
        seq_len = 10
        
        for num_heads in [1, 2, 4, 8, 16]:
            mha = MultiHeadAttention(d_model, num_heads)
            query = torch.randn(batch_size, seq_len, d_model)
            key = torch.randn(batch_size, seq_len, d_model)
            value = torch.randn(batch_size, seq_len, d_model)
            
            output = mha(query, key, value)
            assert output.shape == (batch_size, seq_len, d_model)
    
    def test_multi_head_attention_invalid_num_heads(self):
        """Test that invalid num_heads raises an error."""
        d_model = 512
        num_heads = 7  # Not divisible by d_model
        
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_model, num_heads)
    
    def test_multi_head_attention_dropout(self):
        """Test that dropout is applied during training."""
        d_model = 512
        num_heads = 8
        batch_size = 2
        seq_len = 10
        
        mha = MultiHeadAttention(d_model, num_heads, dropout=0.5)
        mha.train()  # Enable dropout
        
        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)
        
        output1 = mha(query, key, value)
        output2 = mha(query, key, value)
        
        # With dropout, outputs should be different (with high probability)
        # Note: This is probabilistic, but with dropout=0.5, it's very likely
        assert not torch.allclose(output1, output2, atol=1e-5)

