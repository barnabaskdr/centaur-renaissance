"""Clay v1.5's encoder, inference path only: Clay-foundation/model claymodel/{model,backbone,factory,utils}.py at commit
f14e698f (Apache-2.0, Clay Foundation; its Transformer from lucidrains/vit-pytorch, its embedding from DOFA), with the
training-only masking dropped since mask_ratio 0 without shuffling keeps every patch in order. Module names match the
checkpoint's `model.encoder.*` keys; its tokens matched the clone's on view d000 (probe.md)."""

import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn


def _sincos_1d(waves: torch.Tensor, *, dim: int) -> torch.Tensor:
    omega = 1.0 / (10000 ** (torch.arange(dim // 2, device=waves.device) / (dim // 2 - 1)))
    scaled = waves[:, None] * omega[None, :]
    return torch.cat((scaled.sin(), scaled.cos()), dim=1).float()


def _sincos_2d_gsd(side: int, *, dim: int, gsd: torch.Tensor) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    omega = torch.arange(dim // 4) / (dim // 4 - 1)
    omega = 1.0 / (10000 ** (2 * omega / dim)) * (gsd.to(x.device) / 1.0)  # Clay's own scaling, kept verbatim
    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1).float()


class FeedForward(nn.Module):
    def __init__(self, dim: int, *, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim))


class Attention(nn.Module):
    def __init__(self, dim: int, *, heads: int, dim_head: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.to_out = nn.Linear(dim_head * heads, dim, bias=False)

    def run(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = (
            rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        )
        return self.to_out(rearrange(F.scaled_dot_product_attention(q, k, v, dropout_p=0.0), "b h n d -> b n (h d)"))


class Transformer(nn.Module):
    def __init__(self, dim: int, *, depth: int, heads: int, dim_head: int, mlp_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.blocks = [
            (Attention(dim=dim, heads=heads, dim_head=dim_head), FeedForward(dim=dim, hidden_dim=mlp_dim))
            for _ in range(depth)
        ]
        self.layers = nn.ModuleList(nn.ModuleList(pair) for pair in self.blocks)  # registers them as layers.{i}.{0,1}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.blocks:
            x = attn.run(x) + x
            x = ff.net(x) + x
        return self.norm(x)


class FCBlock(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.l1 = nn.Linear(size, size)
        self.l2 = nn.Linear(size, size)

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.gelu(self.l2(F.gelu(self.l1(x))))


class WavesTransformer(nn.Module):
    def __init__(self, wave_dim: int, *, output_dim: int, num_latent_tokens: int, embed_dim: int) -> None:
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        layer = nn.TransformerEncoderLayer(
            d_model=wave_dim, nhead=4, activation="gelu", dropout=0, norm_first=False, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.fc_weight = nn.Linear(wave_dim, output_dim)
        self.fc_bias = nn.Linear(wave_dim, embed_dim)
        self.weight_tokens = nn.Parameter(torch.zeros(num_latent_tokens, wave_dim))
        self.bias_token = nn.Parameter(torch.zeros(1, wave_dim))

    def run(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([self.weight_tokens, x, self.bias_token], dim=0)
        out = self.encoder(x)
        n = self.num_latent_tokens
        return self.fc_weight(out[n:-1] + x[n:-1]), self.fc_bias(out[-1])


class DynamicEmbedding(nn.Module):
    def __init__(self, wave_dim: int, *, num_latent_tokens: int, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.wave_dim = wave_dim
        self.patch_size = patch_size
        self.weight_generator = WavesTransformer(
            wave_dim=wave_dim,
            output_dim=patch_size**2 * embed_dim,
            num_latent_tokens=num_latent_tokens,
            embed_dim=embed_dim,
        )
        self.fclayer = FCBlock(wave_dim)

    def run(self, batch: torch.Tensor, waves: torch.Tensor) -> torch.Tensor:
        weight, bias = self.weight_generator.run(
            self.fclayer.run(_sincos_1d(waves=waves, dim=self.wave_dim).to(batch.device))
        )
        kernel = rearrange(weight, "cin (cout k1 k2) -> cout cin k1 k2", k1=self.patch_size, k2=self.patch_size)
        out = F.conv2d(batch, kernel * 0.02, bias=bias, stride=self.patch_size)
        return rearrange(out, "b c h w -> b (h w) c")


class Encoder(nn.Module):
    def __init__(self, patch_size: int, *, dim: int, depth: int, heads: int, dim_head: int, mlp_ratio: int) -> None:
        super().__init__()
        self.dim = dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.patch_embedding = DynamicEmbedding(
            wave_dim=128, num_latent_tokens=128, patch_size=patch_size, embed_dim=dim
        )
        self.transformer = Transformer(
            dim=dim, depth=depth, heads=heads, dim_head=dim_head, mlp_dim=int(dim * mlp_ratio)
        )

    def run(self, cube: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode a Clay datacube to [B, 1 + L, dim] tokens, the class token first."""
        patches = self.patch_embedding.run(cube["pixels"], cube["waves"])
        b, n, _ = patches.shape
        pos = _sincos_2d_gsd(side=int(math.sqrt(n)), dim=self.dim - 8, gsd=cube["gsd"]).to(patches.device)
        meta = torch.hstack((cube["time"], cube["latlon"])).to(patches.device)
        patches = patches + torch.cat((repeat(pos, "L D -> B L D", B=b), repeat(meta, "B D -> B L D", L=n)), dim=-1)
        return self.transformer.run(torch.cat((repeat(self.cls_token, "1 1 D -> B 1 D", B=b), patches), dim=1))
