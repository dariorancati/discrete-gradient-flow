import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyNetwork(nn.Module):
    def __init__(self, num_nodes, embedding_dim=16, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        self.shared = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.v_head = nn.Linear(hidden_dim, num_nodes)
        self.log_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    def forward(self, node_idx, t_idx=None):
        h = self.shared(self.embedding(node_idx))
        gradV = self.v_head(h)
        beta = F.softplus(self.log_beta)
        return gradV, beta

    @torch.no_grad()
    def get_potential(self, t=None):
        all_nodes = torch.arange(self.embedding.num_embeddings, device=self.log_beta.device)
        return self.forward(all_nodes)


class DirectVtModel(nn.Module):
    def __init__(self, num_nodes, num_times, use_beta=True, dtype=torch.float64):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_times = num_times
        self.use_beta = use_beta
        self.V = nn.Parameter(torch.zeros(num_times, num_nodes, dtype=dtype))
        if use_beta:
            self.log_beta = nn.Parameter(torch.zeros(num_times, dtype=dtype))
        else:
            self.register_buffer('log_beta', torch.full((num_times,), -20.0, dtype=dtype))

    def forward(self, node_idx, t_idx):
        B = node_idx.shape[0]
        V_t = self.V[t_idx]
        V_x = V_t[torch.arange(B, device=self.V.device), node_idx]
        gradV = V_t - V_x.unsqueeze(1)
        beta = F.softplus(self.log_beta[t_idx]).unsqueeze(1)
        return gradV, beta

    @torch.no_grad()
    def get_potential(self, t=0):
        V_t = self.V[t]
        gradV = V_t.unsqueeze(0) - V_t.unsqueeze(1)
        beta = F.softplus(self.log_beta[t])
        return gradV, beta
