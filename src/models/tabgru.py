"""
TabGRU: Transformer + Attention + BiGRU
Key differences from baselines:
1. Learnable Positional Encoding (not fixed sinusoidal)
2. BiGRU (not unidirectional GRU)
3. Attention Pooling (not just last time step)
"""

import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    """
    Attention pooling layer (Eq. 13-14 in paper).
    Computes attention weights over time steps and returns weighted sum.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, seq_len, hidden_size)
        scores = self.attention(x)  # (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)  # (batch, seq_len, 1)
        # Weighted sum: Z = sum(alpha_t * x_t)
        context = torch.sum(weights * x, dim=1)  # (batch, hidden_size)
        return context


class TabGRUModel(nn.Module):
    """
    TabGRU architecture:
    Input -> Linear Projection -> + Learnable PE
    -> Transformer Encoder (3 layers, 4 heads)
    -> BiGRU (1 layer, 64 units)
    -> Attention Pooling
    -> FC -> rainfall intensity
    """

    def __init__(self, input_size, cfg):
        super().__init__()
        d_model = cfg["model"]["d_model"]
        n_heads = cfg["model"]["n_heads"]
        n_layers = cfg["model"]["n_encoder_layers"]
        dim_ff = cfg["model"]["dim_feedforward"]
        hidden_size = cfg["model"]["gru_hidden_size"]
        dropout = cfg["model"]["dropout"]
        window_size = cfg["model"]["window_size"]

        # Linear projection
        self.input_proj = nn.Linear(input_size, d_model)

        # Learnable Positional Encoding (Eq. 9-10)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, window_size, d_model) * 0.02
        )

        # Multi-Head Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Bidirectional GRU
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=cfg["model"]["gru_num_layers"],
            batch_first=True,
            bidirectional=True,
            dropout=0,
        )

        # Attention Pooling
        self.attention_pool = AttentionPooling(hidden_size * 2)  # *2 for bidirectional

        # Output layer (ReLU ensures non-negative rainfall prediction)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 1),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # Add learnable positional encoding
        x = x + self.pos_encoding[:, :x.size(1), :]

        # Transformer encoder
        x = self.encoder(x)  # (batch, seq_len, d_model)

        # BiGRU
        x, _ = self.bigru(x)  # (batch, seq_len, hidden_size*2)

        # Attention pooling
        x = self.attention_pool(x)  # (batch, hidden_size*2)

        # Output
        return self.fc(x).squeeze(-1)
