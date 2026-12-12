import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Model(nn.Module):
    def __init__(
        self,
        image_channels: int,
        image_size: int,
        nb_channels: int,
        bottleneck: int,
        cond_channels: int,
        noise_channels: int,
        kernel_size: int = 5,
    ) -> None:
        assert bottleneck % 2 == 0, "Bottleneck must be a power of 2"
        super().__init__()
        self.conv_in = nn.Conv2d(image_channels, nb_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv_out = nn.Conv2d(nb_channels, image_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.blocks_in = nn.ModuleList()
        self.blocks_out = nn.ModuleList()

        nb_channels_in = nb_channels
        for i in range(int(math.log2(image_size) - math.log2(bottleneck))):
            self.blocks_in.append(BlockIn(nb_channels_in, kernel_size=kernel_size, cond_channels=cond_channels, noise_channels=noise_channels))
            nb_channels_in *= 2

        nb_channels_out = nb_channels_in
        for i in range(int(math.log2(image_size) - math.log2(bottleneck))):
            self.blocks_out.append(BlockOut(nb_channels_out, kernel_size=kernel_size, cond_channels=cond_channels, noise_channels=noise_channels))
            nb_channels_out //= 2
    
    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        # I apply a supplementary conv layer to the input to get right number of channels.
        # I also apply one conv layer less to the output to get right number of channels.
        skips = []
        x = self.conv_in(noisy_input)

        for block in self.blocks_in:
            skips.append(x)
            x = block(x, c_noise, y)
            
        for block, skip in zip(self.blocks_out, reversed(skips)):
            x = block(x, skip, c_noise, y)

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


class NoiseEmbedder(nn.Module):
    def __init__(self, noise_channels: int, image_channels: int) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(noise_channels)
        self.bn = nn.BatchNorm2d(image_channels, affine=False)
        self.gamma = nn.Linear(noise_channels, image_channels)
        self.beta = nn.Linear(noise_channels, image_channels)
    
    def forward(self, input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise)
        if cond.shape[1] != 0:
            gamma = self.gamma(cond)
            beta = self.beta(cond)
        else:
            gamma = torch.ones(input.shape[0], input.shape[1], device=input.device)
            beta = torch.zeros(input.shape[0], input.shape[1], device=input.device)
        input = self.bn(input) * gamma.view(-1, input.shape[1], 1, 1) + beta.view(-1, input.shape[1], 1, 1)
        return input


class ConditionalEmbedder(nn.Module):
    def __init__(self, cond_channels: int, image_channels: int) -> None:
        super().__init__()
        self.cond = nn.Linear(1, cond_channels)
        self.bn = nn.BatchNorm2d(image_channels, affine=False)
        self.gamma = nn.Linear(cond_channels, image_channels)
        self.beta = nn.Linear(cond_channels, image_channels)
    
    def forward(self, input: torch.Tensor, c_cond: torch.Tensor | None = None) -> torch.Tensor:
        if c_cond is None:
            return input
        c_cond = self.cond(c_cond)
        if c_cond.shape[1] != 0:
            gamma = self.gamma(c_cond)
            beta = self.beta(c_cond)
        else:
            gamma = torch.ones(input.shape[0], input.shape[1], device=input.device)
            beta = torch.zeros(input.shape[0], input.shape[1], device=input.device)
        input = self.bn(input) * gamma.view(-1, input.shape[1], 1, 1) + beta.view(-1, input.shape[1], 1, 1)
        return input


class BlockIn(nn.Module):
    def __init__(self, nb_channels: int, kernel_size: int = 3, cond_channels: int = 0, noise_channels: int = 0) -> None:
        super().__init__()
        self.cond_emb = ConditionalEmbedder(cond_channels, nb_channels)
        self.noise_emb = NoiseEmbedder(noise_channels, nb_channels)
        self.norm1 = nn.BatchNorm2d(nb_channels)
        self.conv1 = nn.Conv2d(nb_channels, nb_channels, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        self.norm2 = nn.BatchNorm2d(nb_channels)
        self.conv2 = nn.Conv2d(nb_channels, 2 * nb_channels, kernel_size=kernel_size, stride=2, padding=kernel_size // 2)
    
    def forward(self, x: torch.Tensor, c_noise: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        x = self.cond_emb(x, y)
        x = self.noise_emb(x, c_noise)
        x = self.conv1(F.relu(self.norm1(x)))
        x = self.conv2(F.relu(self.norm2(x)))
        return x

class BlockOut(nn.Module):
    def __init__(self, nb_channels: int, kernel_size: int = 3, cond_channels: int = 0, noise_channels: int = 0) -> None:
        super().__init__()
        self.cond_emb = ConditionalEmbedder(cond_channels, nb_channels)
        self.noise_emb = NoiseEmbedder(noise_channels, nb_channels)
        self.norm1 = nn.BatchNorm2d(nb_channels)
        self.conv1 = nn.ConvTranspose2d(nb_channels, nb_channels // 2, kernel_size=kernel_size, stride=2, padding=kernel_size // 2, output_padding=1)
        self.norm2 = nn.BatchNorm2d(nb_channels)
        self.conv2 = nn.Conv2d(nb_channels, nb_channels // 2, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor, c_noise: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        x = self.cond_emb(x, y)
        x = self.noise_emb(x, c_noise)
        x = self.conv1(F.relu(self.norm1(x)))
        x = torch.cat([x, skip], dim=1)
        x = self.conv2(F.relu(self.norm2(x)))
        return x

