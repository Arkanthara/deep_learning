import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(
        self,
        image_channels: int,
        nb_channels: int,
        nb_blocks: int,
        cond_channels: int,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(cond_channels)
        self.bn = nn.BatchNorm2d(image_channels)
        self.gamma = nn.Linear(cond_channels, image_channels)
        self.beta = nn.Linear(cond_channels, image_channels)
        self.conv_in = nn.Conv2d(image_channels, nb_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.blocks = nn.ModuleList([ResidualBlock(nb_channels, kernel_size=kernel_size) for _ in range(nb_blocks)])
        self.conv_out = nn.Conv2d(nb_channels, image_channels, kernel_size=kernel_size, padding=kernel_size // 2)
    
    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise) # TODO: not used yet
        if cond.shape[1] != 0:
            gamma = self.gamma(cond)
            beta = self.beta(cond)
        else:
            gamma = torch.ones(noisy_input.shape[0], noisy_input.shape[1], device=noisy_input.device)
            beta = torch.zeros(noisy_input.shape[0], noisy_input.shape[1], device=noisy_input.device)
        x = self.bn(noisy_input)
        x = x * gamma.view(-1, x.shape[1], 1, 1) + beta.view(-1, x.shape[1], 1, 1)
        x = self.conv_in(x)
        for block in self.blocks:
            x = block(x)
        return self.conv_out(x)


class NoiseEmbedding(nn.Module):
    def __init__(self, cond_channels: int) -> None:
        super().__init__()
        assert cond_channels % 2 == 0
        self.register_buffer('weight', torch.randn(1, cond_channels // 2))
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert input.ndim == 1
        f = 2 * torch.pi * input.unsqueeze(1) @ self.weight
        return torch.cat([f.cos(), f.sin()], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, nb_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(nb_channels)
        self.conv1 = nn.Conv2d(nb_channels, nb_channels, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        self.norm2 = nn.BatchNorm2d(nb_channels)
        self.conv2 = nn.Conv2d(nb_channels, nb_channels, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.norm1(x)))
        y = self.conv2(F.relu(self.norm2(y)))
        return x + y
