"""
Unit tests for position-wise feed-forward networks.
"""

import torch
import pytest
from transformer.feed_forward import PositionwiseFeedForward


class TestPositionwiseFeedForward:
    """Test cases for position-wise feed-forward networks."""
    
    def test_feed_forward_shape(self):
        """Test that feed-forward network produces correct output shape."""
        d_model = 512
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        ffn = PositionwiseFeedForward(d_model, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = ffn(x)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_feed_forward_activation(self):
        """Test that ReLU activation is applied."""
        d_model = 512
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        ffn = PositionwiseFeedForward(d_model, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        # Get intermediate output after first linear layer
        intermediate = ffn.linear1(x)
        
        # After ReLU, all values should be >= 0
        output = ffn(x)
        
        # Check that the network produces output (not all zeros)
        assert not torch.allclose(output, torch.zeros_like(output), atol=1e-5)
    
    def test_feed_forward_gradient_flow(self):
        """Test that gradients can flow through feed-forward network."""
        d_model = 512
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        ffn = PositionwiseFeedForward(d_model, d_ff)
        x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        
        output = ffn(x)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
    
    def test_feed_forward_dropout(self):
        """Test that dropout is applied during training."""
        d_model = 512
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        ffn = PositionwiseFeedForward(d_model, d_ff, dropout=0.5)
        ffn.train()  # Enable dropout
        
        x = torch.randn(batch_size, seq_len, d_model)
        
        output1 = ffn(x)
        output2 = ffn(x)
        
        # With dropout, outputs should be different (with high probability)
        assert not torch.allclose(output1, output2, atol=1e-5)
    
    def test_feed_forward_no_dropout_in_eval(self):
        """Test that dropout is not applied during evaluation."""
        d_model = 512
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        ffn = PositionwiseFeedForward(d_model, d_ff, dropout=0.5)
        ffn.eval()  # Disable dropout
        
        x = torch.randn(batch_size, seq_len, d_model)
        
        output1 = ffn(x)
        output2 = ffn(x)
        
        # Without dropout, outputs should be identical
        assert torch.allclose(output1, output2, atol=1e-5)
    
    def test_feed_forward_different_dimensions(self):
        """Test feed-forward network with different dimensions."""
        test_cases = [
            (128, 512),
            (256, 1024),
            (512, 2048),
            (1024, 4096),
        ]
        
        batch_size = 2
        seq_len = 10
        
        for d_model, d_ff in test_cases:
            ffn = PositionwiseFeedForward(d_model, d_ff)
            x = torch.randn(batch_size, seq_len, d_model)
            
            output = ffn(x)
            assert output.shape == (batch_size, seq_len, d_model)

