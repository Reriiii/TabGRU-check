import torch
import torch.nn as nn
import math


class TransformerModel(nn.Module):
    """Transformer encoder-only baseline."""

    def __init__(self, input_size, cfg):
        super().__init__()
        d_model = cfg["model"]["d_model"]
        n_heads = cfg["model"]["n_heads"]
        n_layers = cfg["model"]["n_encoder_layers"]
        dim_ff = cfg["model"]["dim_feedforward"]
        dropout = cfg["model"]["dropout"]

        self.input_proj = nn.Linear(input_size, d_model)

        # Fixed positional encoding
        self.pos_encoding = nn.Parameter(
            self._sinusoidal_encoding(cfg["model"]["window_size"], d_model),
            requires_grad=False,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def _sinusoidal_encoding(seq_len, d_model):
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, seq_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = self.input_proj(x)
        x = x + self.pos_encoding[:, :x.size(1), :]
        x = self.encoder(x)
        x = x[:, -1, :]  # last time step
        return self.fc(x).squeeze(-1)
