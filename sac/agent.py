import torch
import torch.nn.functional as F
from sac.networks import QNetwork, VNetwork
from sac.policy import Actor

class Agent:
    def __init__(self, device, s_dim, a_dim, hidden_dim, lr, gamma, tau, alpha):
        self.device = device
        self.gamma  = gamma
        self.tau    = tau
        self.alpha  = alpha

        self.q1 = QNetwork(s_dim, a_dim, hidden_dim).to(device)
        self.q2 = QNetwork(s_dim, a_dim, hidden_dim).to(device)

        self.v        = VNetwork(s_dim, hidden_dim).to(device)
        self.v_target = VNetwork(s_dim, hidden_dim).to(device)
        self.v_target.load_state_dict(self.v.state_dict())

        self.actor = Actor(s_dim, a_dim, hidden_dim).to(device)

        self.q_optim  = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.v_optim  = torch.optim.Adam(self.v.parameters(), lr=lr)
        self.pi_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
    
    def q_update(self, s, a, r, s_prime, done):
        assert s.dim() == 2 and a.dim() == 2
        assert r.shape == (s.size(0), 1)
        assert done.shape == (s.size(0), 1)

        with torch.no_grad():
            y = r + self.gamma * (1.0 - done) * self.v_target(s_prime)

        q1_pred = self.q1(s,a)
        q2_pred = self.q2(s,a)
        q_loss  = F.mse_loss(q1_pred, y) + F.mse_loss(q2_pred, y)

        self.q_optim.zero_grad()
        q_loss.backward()
        self.q_optim.step()

    def v_update(self, s):
        with torch.no_grad():
            a_pi, logp_a = self.actor.sample(s) 
            q_min = torch.min(self.q1(s, a_pi), self.q2(s, a_pi))  
            v_target = q_min - self.alpha * logp_a.unsqueeze(-1)   

        v_pred = self.v(s)                   
        v_loss = F.mse_loss(v_pred, v_target)    

        self.v_optim.zero_grad()
        v_loss.backward()
        self.v_optim.step()

    @torch.no_grad()
    def soft_v_target_update(self):
        for v, v_target in zip(self.v.parameters(), self.v_target.parameters()):
            v_target.mul_(1.0 - self.tau)
            v_target.add_(self.tau * v)

    @torch.no_grad()
    def hard_v_target_update(self):
        self.v_target.load_state_dict(self.v.state_dict())

    def pi_update(self, s):
        for p in self.q1.parameters(): p.requires_grad_(False)
        for p in self.q2.parameters(): p.requires_grad_(False)

        a_pi, logp_a = self.actor.sample(s)
        assert logp_a.shape == (s.size(0),)

        q_min   = torch.min(self.q1(s,a_pi), self.q2(s, a_pi))
        pi_loss = (self.alpha * logp_a.unsqueeze(-1) - q_min).mean()

        self.pi_optim.zero_grad()
        pi_loss.backward()
        self.pi_optim.step()

        for p in self.q1.parameters(): p.requires_grad_(True)
        for p in self.q2.parameters(): p.requires_grad_(True)
        
    
    def update(self, buffer, batch_size):
        s, a, r, s_prime, done = buffer.sample(batch_size, self.device)
        assert r.dim() == 2 and r.size(-1) == 1
        assert done.dim() == 2 and done.size(-1) == 1

        self.q_update(s, a, r, s_prime, done)
        self.v_update(s)
        self.pi_update(s)