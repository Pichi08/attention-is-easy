import torch
import torch.nn as nn
import math
from typing import Optional


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    where pos is the position and i is the dimension.
    """
    
    def __init__(
        self,
        d_model: int,
        max_seq_length: int = 5000,
        dropout: float = 0.1
    ):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Dimension of the model embeddings
            max_seq_length: Maximum sequence length to pre-compute encodings for
            dropout: Dropout probability to apply after adding positional encoding
        """
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        
        # Compute div_term: 10000^(2i/d_model) for even dimensions
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * 
            (-math.log(10000.0) / d_model)
        )
        
        # Apply sin to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # Apply cos to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension and register as buffer (not a parameter)
        pe = pe.unsqueeze(0)  # Shape: (1, max_seq_length, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        
        Returns:
            Tensor with positional encoding added, same shape as input
        """
        seq_len = x.size(1)
        
        # If sequence is longer than max_seq_length, compute additional positions on-the-fly
        if seq_len > self.pe.size(1):
            # Use pre-computed positions up to max_seq_length
            pe = self.pe[:, :, :]
            
            # Compute additional positions
            additional_len = seq_len - self.pe.size(1)
            position = torch.arange(
                self.pe.size(1), 
                self.pe.size(1) + additional_len, 
                dtype=torch.float, 
                device=x.device
            ).unsqueeze(1)
            
            div_term = torch.exp(
                torch.arange(0, self.d_model, 2).float().to(x.device) * 
                (-math.log(10000.0) / self.d_model)
            )
            
            additional_pe = torch.zeros(additional_len, self.d_model, device=x.device)
            additional_pe[:, 0::2] = torch.sin(position * div_term)
            additional_pe[:, 1::2] = torch.cos(position * div_term)
            additional_pe = additional_pe.unsqueeze(0)  # (1, additional_len, d_model)
            
            # Concatenate pre-computed and additional positional encodings
            pe = torch.cat([pe, additional_pe], dim=1)  # (1, seq_len, d_model)
        else:
            # Use pre-computed positions
            pe = self.pe[:, :seq_len, :]
        
        # Add positional encoding to input
        x = x + pe
        
        # Apply dropout
        return self.dropout(x)

