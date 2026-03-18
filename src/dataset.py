"""
PyTorch Dataset: sliding window over preprocessed time series.
Window size = 30 minutes (30 samples at 1-min resolution).
Windows with NaN in features or label are excluded.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class CMLRainfallDataset(Dataset):
    """
    Sliding window dataset.
    Each sample: (X[t-W+1:t+1], y[t]) where W = window_size.
    X shape: (window_size, n_features)
    y shape: scalar (rainfall intensity at time t)

    Windows containing any NaN in X or y are automatically excluded.
    """

    def __init__(self, features_df, labels_df, window_size=30):
        self.window_size = window_size
        X = features_df.values.astype(np.float32)
        y = labels_df.values.astype(np.float32).ravel()
        timestamps = features_df.index

        # Build valid indices: no NaN in the window X or target y
        total_windows = len(X) - window_size + 1
        valid = []
        for i in range(total_windows):
            x_window = X[i : i + window_size]
            y_val = y[i + window_size - 1]
            if not (np.isnan(x_window).any() or np.isnan(y_val)):
                valid.append(i)

        self.valid_indices = np.array(valid, dtype=np.int64)
        self.X = X
        self.y = y
        self.timestamps = timestamps

        n_dropped = total_windows - len(valid)
        if n_dropped > 0:
            print(f"    Dataset: {len(valid)}/{total_windows} valid windows ({n_dropped} dropped due to NaN)")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        i = self.valid_indices[idx]
        x = self.X[i : i + self.window_size]
        y = self.y[i + self.window_size - 1]
        return torch.from_numpy(x.copy()), torch.tensor(y, dtype=torch.float32)

    def get_timestamp(self, idx):
        """Get the timestamp of the prediction target for sample idx."""
        i = self.valid_indices[idx]
        return self.timestamps[i + self.window_size - 1]


def create_dataloaders(site_data, cfg):
    """Create train/val/test DataLoaders for a site."""
    window_size = cfg["model"]["window_size"]
    batch_size = cfg["training"]["batch_size"]

    train_ds = CMLRainfallDataset(site_data["train_X"], site_data["train_y"], window_size)
    val_ds = CMLRainfallDataset(site_data["val_X"], site_data["val_y"], window_size)
    test_ds = CMLRainfallDataset(site_data["test_X"], site_data["test_y"], window_size)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader, test_ds
