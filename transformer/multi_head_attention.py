import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from transformer.attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        """
        Initialize multi-head attention.
        
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension of each head
        
        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(p=dropout)
    
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension into (num_heads, d_k).
        
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        
        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, d_k)
        """
        batch_size, seq_len, d_model = x.size()
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
    
    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combine heads back into a single dimension.
        
        Args:
            x: Tensor of shape (batch_size, num_heads, seq_len, d_k)
        
        Returns:
            Tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, num_heads, seq_len, d_k = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """        
        Args:
            query: Query tensor of shape (batch_size, seq_len_q, d_model)
            key: Key tensor of shape (batch_size, seq_len_k, d_model)
            value: Value tensor of shape (batch_size, seq_len_v, d_model)
            mask: Optional mask tensor of shape (batch_size, 1, seq_len_q, seq_len_k)
                  or (batch_size, seq_len_q, seq_len_k)
        
        Returns:
            Output tensor of shape (batch_size, seq_len_q, d_model)
        """
        batch_size = query.size(0)
        
        # Linear projections and split into heads
        Q = self.split_heads(self.W_q(query))  # (batch_size, num_heads, seq_len_q, d_k)
        K = self.split_heads(self.W_k(key))    # (batch_size, num_heads, seq_len_k, d_k)
        V = self.split_heads(self.W_v(value))  # (batch_size, num_heads, seq_len_v, d_k)
        
        # Expand mask if needed
        if mask is not None:
            if mask.dim() == 3:
                # Expand to include num_heads dimension
                mask = mask.unsqueeze(1).expand(batch_size, self.num_heads, -1, -1)
            elif mask.dim() == 4:
                # Already has num_heads dimension or batch dimension
                if mask.size(1) == 1:
                    mask = mask.expand(batch_size, self.num_heads, -1, -1)
        
        # Apply scaled dot-product attention
        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.dropout)
        
        # Combine heads
        output = self.combine_heads(attn_output)  # (batch_size, seq_len_q, d_model)
        
        # Final linear projection
        output = self.W_o(output)
        
        return output

