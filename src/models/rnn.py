import torch
import torch.nn as nn


class RNNModel(nn.Module):
    """Basic RNN baseline."""

    def __init__(self, input_size, cfg):
        super().__init__()
        hidden_size = cfg["model"]["gru_hidden_size"]
        dropout = cfg["model"]["dropout"]

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0,
        )
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.rnn(x)
        out = out[:, -1, :]  # last time step
        return self.fc(out).squeeze(-1)
