"""
Unit tests for decoder layer and decoder stack.
"""

import torch
import pytest
from transformer.decoder import DecoderLayer, Decoder


class TestDecoderLayer:
    """Test cases for decoder layer."""
    
    def test_decoder_layer_shape(self):
        """Test that decoder layer produces correct output shape."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder_layer = DecoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model)
        encoder_output = torch.randn(batch_size, src_len, d_model)
        
        output = decoder_layer(x, encoder_output)
        
        assert output.shape == (batch_size, tgt_len, d_model)
    
    def test_decoder_layer_with_masks(self):
        """Test decoder layer with attention masks."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder_layer = DecoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model)
        encoder_output = torch.randn(batch_size, src_len, d_model)
        
        # Create causal mask for target (lower triangular)
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len)).unsqueeze(0).expand(batch_size, -1, -1)
        
        # Create padding mask for source
        src_mask = torch.ones(batch_size, src_len, src_len)
        src_mask[:, :, 8:] = 0
        
        output = decoder_layer(x, encoder_output, src_mask, tgt_mask)
        
        assert output.shape == (batch_size, tgt_len, d_model)
    
    def test_decoder_layer_gradient_flow(self):
        """Test that gradients can flow through decoder layer."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder_layer = DecoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model, requires_grad=True)
        encoder_output = torch.randn(batch_size, src_len, d_model, requires_grad=True)
        
        output = decoder_layer(x, encoder_output)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert encoder_output.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
    
    def test_decoder_layer_residual_connection(self):
        """Test that residual connections work correctly."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder_layer = DecoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model)
        encoder_output = torch.randn(batch_size, src_len, d_model)
        
        output = decoder_layer(x, encoder_output)
        
        # Output should be different from input
        assert not torch.allclose(output, x, atol=1e-5)
    
    def test_decoder_layer_cross_attention(self):
        """Test that cross-attention uses encoder output."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder_layer = DecoderLayer(d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model)
        
        # Create two different encoder outputs
        encoder_output1 = torch.randn(batch_size, src_len, d_model)
        encoder_output2 = torch.randn(batch_size, src_len, d_model)
        
        output1 = decoder_layer(x, encoder_output1)
        output2 = decoder_layer(x, encoder_output2)
        
        # Outputs should be different due to different encoder outputs
        assert not torch.allclose(output1, output2, atol=1e-5)


class TestDecoder:
    """Test cases for decoder stack."""
    
    def test_decoder_shape(self):
        """Test that decoder produces correct output shape."""
        num_layers = 6
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder = Decoder(num_layers, d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model)
        encoder_output = torch.randn(batch_size, src_len, d_model)
        
        output = decoder(x, encoder_output)
        
        assert output.shape == (batch_size, tgt_len, d_model)
    
    def test_decoder_with_masks(self):
        """Test decoder with attention masks."""
        num_layers = 6
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder = Decoder(num_layers, d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model)
        encoder_output = torch.randn(batch_size, src_len, d_model)
        
        # Create masks
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len)).unsqueeze(0).expand(batch_size, -1, -1)
        src_mask = torch.ones(batch_size, src_len, src_len)
        
        output = decoder(x, encoder_output, src_mask, tgt_mask)
        
        assert output.shape == (batch_size, tgt_len, d_model)
    
    def test_decoder_multiple_layers(self):
        """Test decoder with different numbers of layers."""
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        for num_layers in [1, 2, 4, 6]:
            decoder = Decoder(num_layers, d_model, num_heads, d_ff)
            x = torch.randn(batch_size, tgt_len, d_model)
            encoder_output = torch.randn(batch_size, src_len, d_model)
            
            output = decoder(x, encoder_output)
            assert output.shape == (batch_size, tgt_len, d_model)
    
    def test_decoder_gradient_flow(self):
        """Test that gradients can flow through decoder."""
        num_layers = 6
        d_model = 512
        num_heads = 8
        d_ff = 2048
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        decoder = Decoder(num_layers, d_model, num_heads, d_ff)
        x = torch.randn(batch_size, tgt_len, d_model, requires_grad=True)
        encoder_output = torch.randn(batch_size, src_len, d_model, requires_grad=True)
        
        output = decoder(x, encoder_output)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert encoder_output.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))

