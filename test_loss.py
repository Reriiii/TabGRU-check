
import torch
import torch.nn as nn
import numpy as np

class WeightedMSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs, targets):
        weights = torch.exp(targets)
        loss = weights * (inputs - targets) ** 2
        return loss.mean()

def test_wmse():
    criterion = WeightedMSELoss()
    
    # Simple case: inputs == targets
    targets = torch.tensor([0.0, 1.0, 2.0])
    inputs = torch.tensor([0.0, 1.0, 2.0])
    loss = criterion(inputs, targets)
    assert loss.item() == 0.0
    print("Test 1 (Zero Loss) Passed")

    # Case with specific values
    # targets: log(1+0)=0, log(1+e-1)=1, log(1+e^2-1)=2
    # weights: exp(0)=1, exp(1)=e, exp(2)=e^2
    targets = torch.tensor([0.0, 1.0])
    inputs = torch.tensor([1.0, 2.0])
    # squared errors: (1-0)^2 = 1, (2-1)^2 = 1
    # weighted: 1*1 = 1, e*1 = e
    # mean: (1 + e) / 2
    expected = (1 + np.exp(1)) / 2
    loss = criterion(inputs, targets)
    assert np.allclose(loss.item(), expected)
    print(f"Test 2 (Manual Calc) Passed: {loss.item():.4f} == {expected:.4f}")

if __name__ == "__main__":
    test_wmse()
