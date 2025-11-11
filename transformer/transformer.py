import torch
import torch.nn as nn
from typing import Optional
from transformer.encoder import Encoder
from transformer.decoder import Decoder
from transformer.positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    """
    Complete Transformer model.
    
    The Transformer model consists of:
    1. Input embeddings and positional encoding (for both source and target)
    2. Encoder stack
    3. Decoder stack
    4. Output projection layer
    """
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        max_seq_length: int = 5000,
        dropout: float = 0.1,
        padding_idx: int = 0
    ):
        """
        Initialize Transformer model.
        
        Args:
            src_vocab_size: Size of source vocabulary
            tgt_vocab_size: Size of target vocabulary
            d_model: Dimension of the model
            num_heads: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            dim_feedforward: Dimension of feed-forward networks
            max_seq_length: Maximum sequence length for positional encoding
            dropout: Dropout probability
            padding_idx: Index of padding token in vocabulary
        """
        super().__init__()
        self.d_model = d_model
        
        # Embedding layers
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=padding_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=padding_idx)
        
        # Positional encoding
        self.src_pos_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        self.tgt_pos_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Encoder and decoder stacks
        self.encoder = Encoder(num_encoder_layers, d_model, num_heads, dim_feedforward, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, num_heads, dim_feedforward, dropout)
        
        # Output projection layer
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        """Initialize parameters using Xavier uniform initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """
        Generate a square mask for the sequence.
        
        The masked positions are filled with 0, and the unmasked positions are filled with 1.
        This mask is used for causal attention in the decoder.
        
        Args:
            sz: Size of the mask (sequence length)
        
        Returns:
            Mask tensor of shape (sz, sz) where lower triangular part is 1
        """
        mask = torch.triu(torch.ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        mask = mask.masked_fill(mask == 0, float(0))
        return mask
    
    def create_padding_mask(self, seq: torch.Tensor, padding_idx: int = 0) -> torch.Tensor:
        """
        Create padding mask for a sequence.
        
        Args:
            seq: Sequence tensor of shape (batch_size, seq_len)
            padding_idx: Index of padding token
        
        Returns:
            Mask tensor of shape (batch_size, 1, 1, seq_len) where
            1 indicates valid positions and 0 indicates padding positions
        """
        mask = (seq != padding_idx).unsqueeze(1).unsqueeze(2)
        return mask.float()
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of Transformer.
        
        Args:
            src: Source sequence tensor of shape (batch_size, src_len)
            tgt: Target sequence tensor of shape (batch_size, tgt_len)
            src_mask: Optional custom mask for source attention
            tgt_mask: Optional custom mask for target attention
            src_padding_mask: Optional padding mask for source (batch_size, src_len)
            tgt_padding_mask: Optional padding mask for target (batch_size, tgt_len)
        
        Returns:
            Output tensor of shape (batch_size, tgt_len, tgt_vocab_size)
        """
        # Create padding masks if not provided
        if src_padding_mask is None:
            src_padding_mask = self.create_padding_mask(src)
        else:
            src_padding_mask = src_padding_mask.unsqueeze(1).unsqueeze(2)
        
        if tgt_padding_mask is None:
            tgt_padding_mask = self.create_padding_mask(tgt)
        else:
            tgt_padding_mask = tgt_padding_mask.unsqueeze(1).unsqueeze(2)
        
        # Create causal mask for target if not provided
        if tgt_mask is None:
            tgt_len = tgt.size(1)
            causal_mask = self.generate_square_subsequent_mask(tgt_len).to(tgt.device)
            # Convert causal mask from -inf/0 to 0/1 format (0 = masked, 1 = valid)
            # -inf positions (future) should be 0 (masked), 0 positions (valid) should be 1
            causal_mask = (causal_mask != float('-inf')).float()
            # Expand padding mask to full 2D mask
            # tgt_padding_mask is (batch_size, 1, 1, tgt_len), we need (batch_size, tgt_len, tgt_len)
            tgt_padding_2d = tgt_padding_mask.squeeze(1).squeeze(1)  # (batch_size, tgt_len)
            tgt_padding_2d = tgt_padding_2d.unsqueeze(1).expand(-1, tgt_len, -1)  # (batch_size, tgt_len, tgt_len)
            # Each row is the same (padding info for key positions)
            # Combine causal mask and padding mask: both must be 1 for position to be valid
            tgt_mask = causal_mask.unsqueeze(0) * tgt_padding_2d
        else:
            # Combine provided mask with padding mask
            # Expand padding mask if needed
            if tgt_mask.dim() == 2:
                tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)
            tgt_mask = tgt_mask * tgt_padding_mask
        
        # Use provided src_mask or padding mask
        if src_mask is None:
            src_mask = src_padding_mask
        
        # Source embeddings and positional encoding
        src_emb = self.src_embedding(src) * (self.d_model ** 0.5)  # Scale embeddings
        src_emb = self.src_pos_encoding(src_emb)
        
        # Target embeddings and positional encoding
        tgt_emb = self.tgt_embedding(tgt) * (self.d_model ** 0.5)  # Scale embeddings
        tgt_emb = self.tgt_pos_encoding(tgt_emb)
        
        # Encoder forward pass
        encoder_output = self.encoder(src_emb, src_mask)
        
        # Decoder forward pass
        decoder_output = self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)
        
        # Output projection
        output = self.output_projection(decoder_output)
        
        return output

