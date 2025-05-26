import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import ResidualBlock


class DeepSolNet(nn.Module):
    """
    DeepSolNet: A deep learning model for protein solubility prediction.
    
    The model combines bidirectional LSTM, multi-scale CNN, self-attention mechanism,
    and bilinear pooling for comprehensive protein sequence analysis.
    
    Args:
        input_dim (int): Input dimension from protein language model embeddings
        hidden_dim (int): Hidden dimension for internal layers
        output_dim (int): Output dimension (2 for binary classification)
        n_layers (int): Number of LSTM layers
        dropout (float): Dropout rate for regularization
    """
    
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers, dropout=0.2):
        super(DeepSolNet, self).__init__()
        
        # 1. Initial feature projection layer for dimensionality reduction
        self.projection = nn.Linear(input_dim, hidden_dim)
        
        # 2. Bidirectional LSTM layer for sequence context encoding
        self.lstm = nn.LSTM(
            hidden_dim, 
            hidden_dim, 
            num_layers=n_layers, 
            bidirectional=True, 
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        
        # 3. Multi-scale CNN module - capture features at different scales
        self.conv1 = nn.Conv1d(hidden_dim*2, hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(hidden_dim*2, hidden_dim, kernel_size=5, padding=2)
        self.conv5 = nn.Conv1d(hidden_dim*2, hidden_dim, kernel_size=7, padding=3)
        
        # 4. Multi-head attention mechanism - focus on key regions in sequence
        self.residual_blocks = nn.Sequential(
            ResidualBlock(hidden_dim*2, dropout),
            ResidualBlock(hidden_dim*2, dropout)
        )
        
        # 5. Bilinear pooling - capture richer feature interactions
        self.bilinear_pool = nn.Bilinear(hidden_dim*2, hidden_dim*2, hidden_dim)
        
        # Calculate final feature dimension
        # 3 CNN pooling (each hidden_dim) + bilinear pooling (hidden_dim) + attention pooling (hidden_dim*2)
        final_dim = hidden_dim*3 + hidden_dim + hidden_dim*2
        
        # 6. Regularization and Dropout
        self.layer_norm = nn.LayerNorm(final_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout * 1.5)  # Stronger dropout for output layer
        
        # 7. Output layers
        self.fc1 = nn.Linear(final_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
        # Activation function
        self.gelu = nn.GELU()  # GELU performs better than ReLU
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        
        # Dimensionality reduction projection
        x = self.projection(x)  # [batch_size, seq_len, hidden_dim]
        
        # Bidirectional LSTM processing
        lstm_out, _ = self.lstm(x)  # [batch_size, seq_len, hidden_dim*2]
        
        # Residual blocks processing - attention mechanism
        attention_out = self.residual_blocks(lstm_out)  # [batch_size, seq_len, hidden_dim*2]
        
        # Multi-scale CNN processing
        cnn_in = lstm_out.permute(0, 2, 1)  # [batch_size, hidden_dim*2, seq_len]
        conv1_out = self.gelu(self.conv1(cnn_in))  # [batch_size, hidden_dim, seq_len]
        conv3_out = self.gelu(self.conv3(cnn_in))  # [batch_size, hidden_dim, seq_len]
        conv5_out = self.gelu(self.conv5(cnn_in))  # [batch_size, hidden_dim, seq_len]
        
        # Global pooling
        pool1 = torch.max(conv1_out, dim=2)[0]  # [batch_size, hidden_dim]
        pool3 = torch.max(conv3_out, dim=2)[0]  # [batch_size, hidden_dim]
        pool5 = torch.max(conv5_out, dim=2)[0]  # [batch_size, hidden_dim]
        
        # Attention pooling
        attention_pool = torch.mean(attention_out, dim=1)  # [batch_size, hidden_dim*2]
        
        # Bilinear pooling - capture high-order interactions
        bilinear_feats = self.bilinear_pool(
            lstm_out[:, 0, :],  # First token
            lstm_out[:, -1, :]  # Last token
        )  # [batch_size, hidden_dim]
        
        # Feature fusion
        concat = torch.cat([pool1, pool3, pool5, bilinear_feats, attention_pool], dim=1)
        
        # Normalization and dropout
        concat = self.layer_norm(concat)
        concat = self.dropout1(concat)
        
        # Final classification
        out = self.gelu(self.fc1(concat))
        out = self.dropout2(out)
        out = self.fc2(out)
        
        return out 