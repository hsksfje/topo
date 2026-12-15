"""Modulated SIREN, set-conditioned latent U-Net and cosine DDPM."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from NITO.nn import BC_Encoder, C_Encoder


class SIREN(nn.Module):
    def __init__(self, latent, width, layers, omega):
        super().__init__()
        self.latent = latent
        self.omega = omega
        self.in_layer = nn.Linear(2, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))
        self.out_layer = nn.Linear(width, 1)
        self.film = nn.Linear(latent, 2 * width * (layers - 1))
        with torch.no_grad():
            self.in_layer.weight.uniform_(-0.5, 0.5)
            bound = math.sqrt(6 / width) / omega
            for layer in self.hidden:
                layer.weight.uniform_(-bound, bound)
                layer.bias.zero_()
            nn.init.normal_(self.film.weight, std=0.1 / math.sqrt(latent))
            self.film.bias.zero_()

    def forward(self, coords, z):
        h = torch.sin(self.omega * self.in_layer(coords))
        modulations = self.film(z).reshape(len(z), len(self.hidden), 2, 1, h.shape[-1])
        for i, layer in enumerate(self.hidden):
            gamma, beta = modulations[:, i].unbind(1)
            h = torch.sin(self.omega * ((1 + gamma) * layer(h) + beta))
        return torch.sigmoid(self.out_layer(h).squeeze(-1))

    def encode(self, coords, target, rate, steps=3, *, meta_gradient=False):
        with torch.enable_grad():
            z = target.new_zeros(len(target), self.latent, requires_grad=True)
            for _ in range(steps):
                loss = (self(coords, z) - target).square().mean(dim=1).sum()
                gradient, = torch.autograd.grad(loss, z, create_graph=meta_gradient)
                z = z - rate * gradient
            return z if meta_gradient else z.detach()

    def decode(self, coords, z, chunk):
        return torch.cat([self(block, z) for block in coords.split(chunk)], dim=1)


def condition_batch(inputs, device):
    def padded(index):
        values = [torch.as_tensor(item[index], device=device) for item in inputs]
        counts = torch.tensor([len(value) for value in values], device=device)
        fields = nn.utils.rnn.pad_sequence(values, batch_first=True)
        mask = torch.arange(fields.shape[1], device=device)[None] < counts[:, None]
        return fields, mask

    loads, lm = padded(0)
    supports, sm = padded(1)
    vf = loads.new_tensor([[item[2]] for item in inputs])
    return loads, lm, supports, sm, vf


class ConditionEncoder(nn.Module):
    """Reuse the NITO boundary pooling and scalar encoder cited by NG-TO."""
    def __init__(self, width, latent):
        super().__init__()
        bpom_layers = [4] + [4 * width] * 4 + [width]
        self.loads = BC_Encoder(bpom_layers)
        self.supports = BC_Encoder(bpom_layers)
        self.volume = C_Encoder([1, 4 * width, width])
        self.combine = nn.Linear(7 * width, latent)

    def forward(self, loads, lm, supports, sm, vf):
        load_features = self.loads(loads, mask=lm, bc_size=loads.shape[1])
        support_features = self.supports(supports, mask=sm, bc_size=supports.shape[1])
        return self.combine(torch.cat((load_features, support_features, self.volume(vf)), dim=1))


class ResBlock(nn.Module):
    def __init__(self, incoming, width, time_width):
        super().__init__()
        self.first = nn.Sequential(nn.Conv1d(incoming, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU())
        self.time = nn.Linear(time_width, width)
        self.second = nn.Sequential(nn.Conv1d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU())
        self.skip = nn.Conv1d(incoming, width, 1) if incoming != width else nn.Identity()

    def forward(self, x, t):
        return self.second(self.first(x) + self.time(t)[..., None]) + self.skip(x)


class LinearAttention(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(1, width)
        self.qkv = nn.Conv1d(width, 3 * width, 1)
        self.output = nn.Conv1d(width, width, 1)

    def forward(self, x):
        b, c, length = x.shape
        q, k, v = (h.reshape(b, self.heads, c // self.heads, length)
                   for h in self.qkv(self.norm(x)).chunk(3, dim=1))
        context = torch.einsum('bhil,bhjl->bhij', k.softmax(dim=-1), v)
        attended = torch.einsum('bhij,bhil->bhjl', context, q.softmax(dim=-2))
        return x + self.output(attended.reshape(b, c, length))


class Denoiser(nn.Module):
    def __init__(self, latent, widths):
        super().__init__()
        first = widths[0]
        time_width = first * 4
        self.condition = ConditionEncoder(first, latent)
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(first // 2) / (first // 2)))
        self.time = nn.Sequential(nn.Linear(first, time_width), nn.SiLU(), nn.Linear(time_width, time_width))
        self.down = nn.ModuleList()
        incoming = 2
        for width in widths:
            self.down.append(nn.ModuleList((ResBlock(incoming, width, time_width), LinearAttention(width),
                                           nn.Conv1d(width, width, 4, 2, 1))))
            incoming = width
        self.middle = ResBlock(incoming, incoming, time_width)
        self.up = nn.ModuleList()
        for width in reversed(widths):
            self.up.append(nn.ModuleList((nn.ConvTranspose1d(incoming, width, 4, 2, 1),
                                         ResBlock(width * 2, width, time_width), LinearAttention(width))))
            incoming = width
        self.out = nn.Conv1d(first, 1, 1)

    def forward(self, z, time, condition_embedding):
        phase = time[:, None] * self.frequencies
        t = self.time(torch.cat((phase.sin(), phase.cos()), dim=-1))
        h = torch.stack((z, condition_embedding), dim=1)
        skips = []
        for block, attention, downsample in self.down:
            h = attention(block(h, t))
            skips.append(h)
            h = downsample(h)
        h = self.middle(h, t)
        for (upsample, block, attention), skip in zip(self.up, reversed(skips)):
            h = attention(block(torch.cat((upsample(h), skip), dim=1), t))
        return self.out(h).squeeze(1)


class Diffusion:
    def __init__(self, steps, device):
        self.steps = steps
        t = torch.arange(steps + 1, dtype=torch.float64, device=device) / steps
        curve = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
        self.beta = (1 - curve[1:] / curve[:-1]).clamp(1e-6, .999).float()
        self.alpha = 1 - self.beta
        self.bar = self.alpha.cumprod(0)
        previous = F.pad(self.bar[:-1], (1, 0), value=1)
        self.posterior = self.beta * (1 - previous) / (1 - self.bar)

    @torch.no_grad()
    def sample(self, network, features, latent, generator):
        condition = network.condition(*features)
        z = torch.randn((len(condition), latent), generator=generator, device=condition.device)
        for step in reversed(range(self.steps)):
            t = torch.full((len(z),), step, device=z.device, dtype=torch.long)
            predicted_noise = network(z, t, condition)
            mean = (z - self.beta[step] / (1 - self.bar[step]).sqrt() * predicted_noise) / self.alpha[step].sqrt()
            z = mean
            if step > 0:
                z = z + self.posterior[step].sqrt() * torch.randn(z.shape, generator=generator, device=z.device)
        return z


def make_models(config, device):
    ncf = SIREN(config['latent'], config['siren_width'], config['siren_layers'], config['omega']).to(device)
    network = Denoiser(config['latent'], config['widths']).to(device)
    return ncf, network
