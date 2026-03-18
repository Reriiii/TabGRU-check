import torch
import torch.nn as nn


class BiGRUModel(nn.Module):
    """Bidirectional GRU baseline."""

    def __init__(self, input_size, cfg):
        super().__init__()
        hidden_size = cfg["model"]["gru_hidden_size"]
        dropout = cfg["model"]["dropout"]

        self.bigru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=cfg["model"]["gru_num_layers"],
            batch_first=True,
            bidirectional=True,
            dropout=0,
        )
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 1),  # *2 for bidirectional
        )

    def forward(self, x):
        out, _ = self.bigru(x)
        out = out[:, -1, :]  # last time step, concat of fwd+bwd
        return self.fc(out).squeeze(-1)
