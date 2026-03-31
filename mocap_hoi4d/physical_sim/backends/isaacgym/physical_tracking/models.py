"""Actor-Critic model for PPO-based physical tracking."""
import torch
import numpy as np
from typing import Optional, Union


class RunningMeanStd(torch.nn.Module):
    def __init__(self, dim: int, clamp: float = 0):
        super().__init__()
        self.epsilon = 1e-5
        self.clamp = clamp
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float64))
        self.register_buffer("count", torch.ones((), dtype=torch.float64))

    def forward(self, x, unnorm=False):
        mean = self.mean.to(torch.float32)
        var = self.var.to(torch.float32) + self.epsilon
        if unnorm:
            if self.clamp:
                x = torch.clamp(x, min=-self.clamp, max=self.clamp)
            return mean + torch.sqrt(var) * x
        x = (x - mean) * torch.rsqrt(var)
        if self.clamp:
            return torch.clamp(x, min=-self.clamp, max=self.clamp)
        return x

    @torch.no_grad()
    def update(self, x):
        x = x.view(-1, x.size(-1))
        var, mean = torch.var_mean(x, dim=0, unbiased=True)
        count = x.size(0)
        count_ = count + self.count
        delta = mean - self.mean
        m = self.var * self.count + var * count + delta ** 2 * self.count * count / count_
        self.mean.copy_(self.mean + delta * count / count_)
        self.var.copy_(m / count_)
        self.count.copy_(count_)


class ACModel(torch.nn.Module):

    class Critic(torch.nn.Module):
        def __init__(self, state_dim, value_dim=1):
            super().__init__()
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(state_dim, 2048), torch.nn.GELU(),
                torch.nn.Linear(2048, 2048), torch.nn.GELU(),
                torch.nn.Linear(2048, 1024), torch.nn.GELU(),
                torch.nn.Linear(1024, 1024), torch.nn.GELU(),
                torch.nn.Linear(1024, 512), torch.nn.GELU(),
                torch.nn.Linear(512, value_dim),
            )
            for n, p in self.mlp.named_parameters():
                if "bias" in n:
                    torch.nn.init.constant_(p, 0.0)
                elif "weight" in n:
                    torch.nn.init.uniform_(p, -0.0001, 0.0001)

        def forward(self, s):
            return self.mlp(s.view(s.size(0), -1))

    class Actor(torch.nn.Module):
        def __init__(self, state_dim, act_dim):
            super().__init__()
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(state_dim, 2048), torch.nn.GELU(),
                torch.nn.Linear(2048, 2048), torch.nn.GELU(),
                torch.nn.Linear(2048, 1024), torch.nn.GELU(),
                torch.nn.Linear(1024, 1024), torch.nn.GELU(),
                torch.nn.Linear(1024, 512), torch.nn.GELU(),
            )
            self.mu = torch.nn.Linear(512, act_dim)
            self.log_sigma = torch.nn.Linear(512, act_dim)
            with torch.no_grad():
                torch.nn.init.uniform_(self.mu.weight, -0.00001, 0.00001)
                torch.nn.init.constant_(self.log_sigma.bias, -3)
                torch.nn.init.uniform_(self.log_sigma.weight, -0.0001, 0.0001)

        def forward(self, s):
            s = s.view(s.size(0), -1)
            latent = self.mlp(s)
            mu = self.mu(latent)
            log_sigma = self.log_sigma(latent)
            sigma = torch.exp(log_sigma) + 1e-8
            return torch.distributions.Normal(mu, sigma)

    def __init__(self, state_dim: int, act_dim: int, value_dim: int = 1):
        super().__init__()
        self.state_dim = state_dim
        self.actor = self.Actor(state_dim, act_dim)
        self.critic = self.Critic(state_dim, value_dim)
        self.ob_normalizer = RunningMeanStd(state_dim, clamp=5.0)

    def observe(self, obs, norm=True):
        s = obs.view(*obs.shape[:-1], -1, self.state_dim)
        return self.ob_normalizer(s) if norm else s

    def act(self, obs, stochastic=None):
        if stochastic is None:
            stochastic = self.training
        s = self.observe(obs)
        pi = self.actor(s)
        if stochastic:
            a = pi.sample()
            lp = pi.log_prob(a)
            v = self.critic(s)
            return a, v, lp
        else:
            return pi.mean

    def evaluate(self, obs):
        s = self.observe(obs)
        return self.critic(s)

    def forward(self, obs):
        s = self.observe(obs)
        pi = self.actor(s)
        v = self.critic(s)
        return pi, v
