"""
Unit tests for full Transformer model.
"""

import torch
import pytest
from transformer.transformer import Transformer


class TestTransformer:
    """Test cases for Transformer model."""
    
    def test_transformer_shape(self):
        """Test that Transformer produces correct output shape."""
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        model = Transformer(src_vocab_size, tgt_vocab_size)
        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))
        
        output = model(src, tgt)
        
        assert output.shape == (batch_size, tgt_len, tgt_vocab_size)
    
    def test_transformer_with_masks(self):
        """Test Transformer with custom masks."""
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        model = Transformer(src_vocab_size, tgt_vocab_size)
        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))
        
        # Create custom masks
        src_mask = torch.ones(batch_size, 1, src_len, src_len)
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len)).unsqueeze(0).unsqueeze(0)
        tgt_mask = tgt_mask.expand(batch_size, 1, -1, -1)
        
        output = model(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
        
        assert output.shape == (batch_size, tgt_len, tgt_vocab_size)
    
    def test_transformer_with_padding(self):
        """Test Transformer with padding masks."""
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        model = Transformer(src_vocab_size, tgt_vocab_size)
        src = torch.randint(1, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_len))
        
        # Add padding tokens (0)
        src[:, 8:] = 0
        tgt[:, 10:] = 0
        
        output = model(src, tgt)
        
        assert output.shape == (batch_size, tgt_len, tgt_vocab_size)
    
    def test_transformer_gradient_flow(self):
        """Test that gradients can flow through Transformer."""
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        model = Transformer(src_vocab_size, tgt_vocab_size)
        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))
        
        output = model(src, tgt)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist for model parameters
        has_grad = False
        for param in model.parameters():
            if param.grad is not None:
                has_grad = True
                break
        assert has_grad
    
    def test_transformer_different_configurations(self):
        """Test Transformer with different configurations."""
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        configs = [
            {'d_model': 256, 'num_heads': 4, 'num_encoder_layers': 2, 'num_decoder_layers': 2},
            {'d_model': 512, 'num_heads': 8, 'num_encoder_layers': 6, 'num_decoder_layers': 6},
            {'d_model': 1024, 'num_heads': 16, 'num_encoder_layers': 4, 'num_decoder_layers': 4},
        ]
        
        for config in configs:
            model = Transformer(src_vocab_size, tgt_vocab_size, **config)
            src = torch.randint(0, src_vocab_size, (batch_size, src_len))
            tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))
            
            output = model(src, tgt)
            assert output.shape == (batch_size, tgt_len, tgt_vocab_size)
    
    def test_transformer_generate_square_subsequent_mask(self):
        """Test the generate_square_subsequent_mask method."""
        model = Transformer(1000, 1000)
        mask = model.generate_square_subsequent_mask(5)
        
        # Check shape
        assert mask.shape == (5, 5)
        
        # Check that upper triangular part is -inf
        for i in range(5):
            for j in range(i + 1, 5):
                assert mask[i, j] == float('-inf')
        
        # Check that lower triangular part (including diagonal) is 0
        for i in range(5):
            for j in range(i + 1):
                assert mask[i, j] == 0.0
    
    def test_transformer_create_padding_mask(self):
        """Test the create_padding_mask method."""
        model = Transformer(1000, 1000)
        seq = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 0, 0, 0]])
        mask = model.create_padding_mask(seq, padding_idx=0)
        
        # Check shape
        assert mask.shape == (2, 1, 1, 5)
        
        # Check that padding positions are 0
        assert mask[0, 0, 0, 3] == 0
        assert mask[0, 0, 0, 4] == 0
        assert mask[1, 0, 0, 2] == 0
        
        # Check that valid positions are 1
        assert mask[0, 0, 0, 0] == 1
        assert mask[0, 0, 0, 1] == 1
        assert mask[0, 0, 0, 2] == 1
    
    def test_transformer_inference_mode(self):
        """Test Transformer in evaluation mode."""
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        model = Transformer(src_vocab_size, tgt_vocab_size)
        model.eval()
        
        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))
        
        with torch.no_grad():
            output = model(src, tgt)
        
        assert output.shape == (batch_size, tgt_len, tgt_vocab_size)

