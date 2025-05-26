import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """
    Self-attention mechanism for capturing long-range dependencies in protein sequences.
    """
    
    def __init__(self, hidden_dim):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = torch.sqrt(torch.tensor(hidden_dim, dtype=torch.float32))
        
    def forward(self, x):
        # x: [batch_size, seq_len, hidden_dim]
        Q = self.query(x)  # [batch_size, seq_len, hidden_dim]
        K = self.key(x)    # [batch_size, seq_len, hidden_dim]
        V = self.value(x)  # [batch_size, seq_len, hidden_dim]
        
        # Calculate attention scores
        attention = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [batch_size, seq_len, seq_len]
        
        # Softmax normalization
        attention = F.softmax(attention, dim=-1)  # [batch_size, seq_len, seq_len]
        
        # Weighted fusion
        output = torch.matmul(attention, V)  # [batch_size, seq_len, hidden_dim]
        
        return output


class ResidualBlock(nn.Module):
    """
    Residual block with self-attention and feed-forward layers.
    """
    
    def __init__(self, hidden_dim, dropout=0.1):
        super(ResidualBlock, self).__init__()
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.attention = SelfAttention(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Residual connection for attention layer
        attended = self.attention(self.layer_norm1(x))
        x = x + self.dropout(attended)
        
        # Residual connection for feed-forward layer
        feed_forward = self.feed_forward(self.layer_norm2(x))
        x = x + self.dropout(feed_forward)
        
        return x 