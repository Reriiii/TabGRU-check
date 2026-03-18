import torch
import torch.nn as nn


class GRUModel(nn.Module):
    """Single-layer GRU baseline."""

    def __init__(self, input_size, cfg):
        super().__init__()
        hidden_size = cfg["model"]["gru_hidden_size"]
        dropout = cfg["model"]["dropout"]

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=cfg["model"]["gru_num_layers"],
            batch_first=True,
            dropout=0,
        )
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        return self.fc(out).squeeze(-1)
