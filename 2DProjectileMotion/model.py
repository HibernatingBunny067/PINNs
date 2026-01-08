import torch.nn as nn

class twoDProjectileEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1,32),
            nn.GELU(),
            nn.Linear(32,32),
            nn.GELU(),
            nn.Linear(32,32),
            nn.GELU(),
            nn.Linear(32,2)
        )
    def forward(self,x):
        return self.net(x)