"""
Unit tests for encoder layer and encoder stack.
"""

import torch
import pytest
from transformer.encoder import EncoderLayer, Encoder


class TestEncoderLayer:
    """Test cases for encoder layer."""
    
    def test_encoder_layer_shape(self):
        """Test that encoder layer produces correct output shape."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder_layer = EncoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = encoder_layer(x)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_encoder_layer_with_mask(self):
        """Test encoder layer with attention mask."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder_layer = EncoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        # Create padding mask
        mask = torch.ones(batch_size, seq_len, seq_len)
        mask[:, :, 8:] = 0
        
        output = encoder_layer(x, mask)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_encoder_layer_gradient_flow(self):
        """Test that gradients can flow through encoder layer."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder_layer = EncoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        
        output = encoder_layer(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
    
    def test_encoder_layer_residual_connection(self):
        """Test that residual connections work correctly."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder_layer = EncoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = encoder_layer(x)
        
        # Output should be different from input (due to transformations)
        assert not torch.allclose(output, x, atol=1e-5)
    
    def test_encoder_layer_dropout(self):
        """Test that dropout is applied during training."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder_layer = EncoderLayer(d_model, num_heads, d_ff, dropout=0.5)
        encoder_layer.train()
        
        x = torch.randn(batch_size, seq_len, d_model)
        
        output1 = encoder_layer(x)
        output2 = encoder_layer(x)
        
        # With dropout, outputs should be different
        assert not torch.allclose(output1, output2, atol=1e-5)


class TestEncoder:
    """Test cases for encoder stack."""
    
    def test_encoder_shape(self):
        """Test that encoder produces correct output shape."""
        num_layers = 6
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder = Encoder(num_layers, d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = encoder(x)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_encoder_with_mask(self):
        """Test encoder with attention mask."""
        num_layers = 6
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder = Encoder(num_layers, d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        # Create padding mask
        mask = torch.ones(batch_size, seq_len, seq_len)
        mask[:, :, 8:] = 0
        
        output = encoder(x, mask)
        
        assert output.shape == (batch_size, seq_len, d_model)
    
    def test_encoder_multiple_layers(self):
        """Test encoder with different numbers of layers."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        for num_layers in [1, 2, 4, 6]:
            encoder = Encoder(num_layers, d_model, num_heads, d_ff)
            x = torch.randn(batch_size, seq_len, d_model)
            
            output = encoder(x)
            assert output.shape == (batch_size, seq_len, d_model)
    
    def test_encoder_gradient_flow(self):
        """Test that gradients can flow through encoder."""
        num_layers = 6
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        seq_len = 10
        
        encoder = Encoder(num_layers, d_model, num_heads, d_ff)
        x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
        
        output = encoder(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))

