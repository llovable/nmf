# models.py
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils import spectral_norm


class ConditionalCritic(nn.Module):
    """
    조건부 WGAN critic: D(target | source).
    무조건부 critic은 '단백질처럼 보이는지'만 보고, 소스와의 대응은 보지 않는다.
    pix2pix (Isola et al.), OmiImp, ImpuGAN과 같은 조건부 판별.
    gradient penalty는 target 쪽에만 건다 (조건은 고정).
    """
    def __init__(self, target_size: int, cond_size: int, hidden_dim: int = 512,
                 embed_dim: int = 256, use_spectral_norm: bool = True):
        super().__init__()
        lin = spectral_norm if use_spectral_norm else (lambda m: m)
        self.tgt_in = lin(nn.Linear(target_size, embed_dim))
        self.cond_in = lin(nn.Linear(cond_size, embed_dim))
        self.layer1 = lin(nn.Linear(embed_dim * 2, hidden_dim))
        self.layer2 = lin(nn.Linear(hidden_dim, hidden_dim // 2))
        self.classifier = lin(nn.Linear(hidden_dim // 2, 1))
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.norm2 = nn.GroupNorm(8, hidden_dim // 2)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.2)

    def forward(self, target: Tensor, cond: Tensor) -> Tensor:
        h = torch.cat([self.relu(self.tgt_in(target)), self.relu(self.cond_in(cond))], dim=1)
        h = self.relu(self.norm1(self.layer1(h)))
        h = self.drop(h)
        h = self.relu(self.norm2(self.layer2(h)))
        h = self.drop(h)
        return self.classifier(h)
