import torch
import torch.nn as nn
from typing import Optional
from transformer.multi_head_attention import MultiHeadAttention
from transformer.feed_forward import PositionwiseFeedForward


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Initialize decoder layer.
        
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            d_ff: Dimension of the feed-forward network
            dropout: Dropout probability
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of decoder layer.
        
        Args:
            x: Decoder input tensor of shape (batch_size, tgt_len, d_model)
            encoder_output: Encoder output tensor of shape (batch_size, src_len, d_model)
            src_mask: Optional mask for encoder output (padding mask)
            tgt_mask: Optional mask for decoder input (causal mask + padding mask)
        
        Returns:
            Output tensor of shape (batch_size, tgt_len, d_model)
        """
        # Masked self-attention with residual connection and layer norm
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # Cross-attention with residual connection and layer norm
        # Convert src_mask from (batch, src_len, src_len) or (batch, 1, src_len, src_len) to (batch, tgt_len, src_len) for cross-attention
        cross_attn_mask = src_mask
        if src_mask is not None:
            tgt_len = x.size(1)
            src_len = encoder_output.size(1)
            
            # Handle 4D mask: (batch, 1, src_len, src_len) -> squeeze to 3D
            if src_mask.dim() == 4:
                src_mask = src_mask.squeeze(1)  # (batch, src_len, src_len)
            
            # Handle 3D mask: (batch, src_len, src_len) -> convert to (batch, tgt_len, src_len)
            if src_mask.dim() == 3 and src_mask.size(1) == src_len and src_mask.size(2) == src_len:
                # Extract valid encoder positions (first row of mask)
                valid_positions = src_mask[:, 0, :]  # (batch, src_len)
                # Expand to (batch, tgt_len, src_len) - each decoder position can attend to same encoder positions
                cross_attn_mask = valid_positions.unsqueeze(1).expand(-1, tgt_len, -1)  # (batch, tgt_len, src_len)
        
        cross_attn_output = self.cross_attn(x, encoder_output, encoder_output, cross_attn_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # Feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x


class Decoder(nn.Module):
    """
    Decoder stack consisting of multiple decoder layers.
    """
    
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Initialize decoder stack.
        
        Args:
            num_layers: Number of decoder layers
            d_model: Dimension of the model
            num_heads: Number of attention heads
            d_ff: Dimension of the feed-forward network
            dropout: Dropout probability
        """
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of decoder stack.
        
        Args:
            x: Decoder input tensor of shape (batch_size, tgt_len, d_model)
            encoder_output: Encoder output tensor of shape (batch_size, src_len, d_model)
            src_mask: Optional mask for encoder output
            tgt_mask: Optional mask for decoder input
        
        Returns:
            Output tensor of shape (batch_size, tgt_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return x

