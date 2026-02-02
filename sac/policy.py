import torch
from torch.distributions import Normal
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, s_dim, a_dim, hidden_dim=256, log_std_min=-20.0, log_std_max=2.0):
        super().__init__()
        self.s_dim       = s_dim
        self.a_dim       = a_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.stability   = 1e-6

        self.fc1          = nn.Linear(s_dim, hidden_dim)
        self.fc2          = nn.Linear(hidden_dim, hidden_dim)
        self.mu_head      = nn.Linear(hidden_dim, a_dim)
        self.log_std_head = nn.Linear(hidden_dim, a_dim)


    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))

        mu      = self.mu_head(x)
        log_std = self.log_std_head(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)

        return mu, log_std
    

    @torch.no_grad()
    def action(self, s, deterministic=False):
        one = (s.dim() == 1)
        if one:
            s = s.unsqueeze(0)
        
        mu, log_std = self.forward(s)

        if deterministic:
            a = torch.tanh(mu)
        else:
            std = log_std.exp()
            u   = mu + std * torch.randn_like(mu)
            a   = torch.tanh(u)
        
        if one:
            a = a.squeeze(0)
        
        return a
    

    def sample(self, s):
        assert s.dim() == 2 and s.size(-1) == self.s_dim

        mu, log_std = self.forward(s)
        std = log_std.exp()

        epsilon = torch.randn_like(mu)
        u       = mu + std * epsilon
        a       = torch.tanh(u)

        distribution = Normal(mu, std)
        logp_u       = distribution.log_prob(u).sum(dim=-1)

        correction = torch.log(1.0 - a.pow(2)+ self.stability).sum(dim=-1)
        logp_a     = logp_u - correction
        assert logp_a.dim() == 1


        return a, logp_a