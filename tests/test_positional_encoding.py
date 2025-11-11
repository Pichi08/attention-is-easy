"""
Unit tests for positional encoding.
"""

import torch
import pytest
import math
from transformer.positional_encoding import PositionalEncoding


class TestPositionalEncoding:
    """Test cases for positional encoding."""
    
    def test_positional_encoding_shape(self):
        """Test that positional encoding has correct shape."""
        d_model = 512
        max_seq_length = 100
        batch_size = 2
        seq_len = 50
        
        pos_enc = PositionalEncoding(d_model, max_seq_length)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = pos_enc(x)
        
        # Output should have same shape as input
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_positional_encoding_values(self):
        """Test that positional encoding values are correct."""
        d_model = 128
        max_seq_length = 100
        
        pos_enc = PositionalEncoding(d_model, max_seq_length)
        
        # Check first position
        pos_0 = pos_enc.pe[0, 0, :].cpu()
        
        # For position 0, even dimensions should be sin(0) = 0
        # and odd dimensions should be cos(0) = 1
        assert torch.allclose(pos_0[0::2], torch.zeros(d_model // 2), atol=1e-5)
        assert torch.allclose(pos_0[1::2], torch.ones(d_model // 2), atol=1e-5)
    
    def test_positional_encoding_different_positions(self):
        """Test that different positions have different encodings."""
        d_model = 64
        max_seq_length = 100
        
        pos_enc = PositionalEncoding(d_model, max_seq_length)
        
        # Get encodings for different positions
        pos_0 = pos_enc.pe[0, 0, :]
        pos_1 = pos_enc.pe[0, 1, :]
        pos_10 = pos_enc.pe[0, 10, :]
        
        # Different positions should have different encodings
        assert not torch.allclose(pos_0, pos_1, atol=1e-5)
        assert not torch.allclose(pos_0, pos_10, atol=1e-5)
        assert not torch.allclose(pos_1, pos_10, atol=1e-5)
    
    def test_positional_encoding_sinusoidal_pattern(self):
        """Test that encoding follows sinusoidal pattern."""
        d_model = 64
        max_seq_length = 100
        
        pos_enc = PositionalEncoding(d_model, max_seq_length)
        
        # Check a specific position and dimension
        pos = 5
        dim = 0  # Even dimension
        
        # Compute expected value
        div_term = math.exp(-math.log(10000.0) * 0 / d_model)
        expected = math.sin(pos * div_term)
        
        actual = pos_enc.pe[0, pos, dim].item()
        assert abs(actual - expected) < 1e-5
    
    def test_positional_encoding_dropout(self):
        """Test that dropout is applied."""
        d_model = 64
        max_seq_length = 100
        batch_size = 2
        seq_len = 50
        
        # Create positional encoding with dropout
        pos_enc = PositionalEncoding(d_model, max_seq_length, dropout=0.5)
        pos_enc.train()  # Enable dropout
        
        x = torch.randn(batch_size, seq_len, d_model)
        output = pos_enc(x)
        
        # Output should have same shape
        assert output.shape == (batch_size, seq_len, d_model)
        
        # With dropout, output should be different from input + pe
        pos_enc.eval()  # Disable dropout
        output_no_dropout = pos_enc(x)
        
        # In eval mode, output should equal input + pe (approximately)
        expected = x + pos_enc.pe[:, :seq_len, :]
        assert torch.allclose(output_no_dropout, expected, atol=1e-5)
    
    def test_positional_encoding_longer_sequence(self):
        """Test positional encoding with sequence longer than max_seq_length."""
        d_model = 64
        max_seq_length = 100
        batch_size = 2
        seq_len = 150  # Longer than max_seq_length
        
        pos_enc = PositionalEncoding(d_model, max_seq_length)
        x = torch.randn(batch_size, seq_len, d_model)
        
        # Should still work, but only use first max_seq_length positions
        output = pos_enc(x)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_positional_encoding_gradient_flow(self):
        """Test that gradients can flow through positional encoding."""
        d_model = 64
        max_seq_length = 100
        batch_size = 2
        seq_len = 50
        
        pos_enc = PositionalEncoding(d_model, max_seq_length)
        x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        
        output = pos_enc(x)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist for input
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))

