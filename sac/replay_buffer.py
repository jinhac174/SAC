import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity, s_dim, a_dim):
        
        self.capacity = int(capacity)
        self.s_dim    = int(s_dim)
        self.a_dim    = int(a_dim)

        self.ptr  = 0
        self.size = 0

        self.states      = np.zeros((self.capacity, self.s_dim), dtype=np.float32)
        self.actions     = np.zeros((self.capacity, self.a_dim), dtype=np.float32)
        self.rewards     = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.s_dim), dtype=np.float32)
        self.dones       = np.zeros((self.capacity, 1), dtype=np.float32)

    def __len__(self):
        return self.size

    def add(self, s, a, r, s_prime, done):
        i = self.ptr

        s  = np.asarray(s, dtype=np.float32).reshape(-1)
        a  = np.asarray(a, dtype=np.float32).reshape(-1)
        s_prime = np.asarray(s_prime, dtype=np.float32).reshape(-1)

        assert s.shape[0]  == self.s_dim
        assert s_prime.shape[0] == self.s_dim
        assert a.shape[0]  == self.a_dim

        self.states[i]      = s
        self.actions[i]     = a
        self.rewards[i, 0]  = np.float32(r)
        self.next_states[i] = s_prime
        self.dones[i, 0]    = np.float32(done)

        self.ptr  = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, device):
        i = np.random.randint(0, self.size, size=batch_size)

        s       = torch.as_tensor(self.states[i], device=device, dtype=torch.float32)
        a       = torch.as_tensor(self.actions[i], device=device, dtype=torch.float32)
        r       = torch.as_tensor(self.rewards[i], device=device, dtype=torch.float32)
        s_prime = torch.as_tensor(self.next_states[i], device=device, dtype=torch.float32)
        d       = torch.as_tensor(self.dones[i], device=device, dtype=torch.float32)
        
        return s, a, r, s_prime, d