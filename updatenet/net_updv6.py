import torch
import torch.nn as nn
from functools import partial
import math

class GAUN(nn.Module):
    def __init__(self, in_dim=2304, out_dim=768, num_heads=8, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        assert in_dim == out_dim * 3
        self.c = out_dim

        # temporal fusion over 3 states: [z0, z_prev, z_cur]
        self.t_norm = nn.LayerNorm(out_dim)
        self.t_attn = nn.MultiheadAttention(out_dim, num_heads, dropout=dropout, batch_first=True)

        # spatial fusion over N tokens
        self.s_norm1 = nn.LayerNorm(out_dim)
        self.s_attn = nn.MultiheadAttention(out_dim, num_heads, dropout=dropout, batch_first=True)
        self.s_norm2 = nn.LayerNorm(out_dim)
        hidden = int(out_dim * mlp_ratio)
        self.s_mlp = nn.Sequential(
            nn.Linear(out_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim), nn.Dropout(dropout)
        )

        self.delta = nn.Linear(out_dim, out_dim)
        self.gate = nn.Linear(out_dim, out_dim)
        self.gamma = nn.Parameter(torch.tensor(0.1))

        nn.init.constant_(self.gate.bias, -1.0)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x, x0):
        # x: [B, N, 3C], x0: [B, N, C]
        z0, z_prev, z_cur = torch.chunk(x, 3, dim=-1)      # each [B, N, C]
        B, N, C = z_cur.shape

        # token-wise temporal attention: (B*N, 3, C)
        t = torch.stack([z0, z_prev, z_cur], dim=2).reshape(B * N, 3, C)
        t_in = self.t_norm(t)
        t_out = self.t_attn(t_in, t_in, t_in, need_weights=False)[0]
        z = t_out[:, 2, :].reshape(B, N, C)                # refined current token

        # spatial transformer over N tokens
        z = z + self.s_attn(self.s_norm1(z), self.s_norm1(z), self.s_norm1(z), need_weights=False)[0]
        z = z + self.s_mlp(self.s_norm2(z))

        delta = self.delta(z)
        gate = torch.sigmoid(self.gate(z))
        return x0 + self.gamma * gate * delta


# if __name__ == '__main__':
#
#     # network test
#     net = UpdateResNet512()
#     update_model=torch.load('/home/ckc/Downloads/pysot_official/checkpoint36.pth.tar')
#     print(update_model.keys())
#     net.load_state_dict(update_model['state_dict'])
#     #out=net(torch.ones(64,3,256,256))
#     print(net)


