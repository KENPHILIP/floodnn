"""PyTorch versions of the same equations, written explicitly (no nn.RNN/nn.LSTM/nn.GRU inside the models).
NOT RUN in the authoring environment (no disk space for PyTorch). Run torch_impl/test_cells_torch.py first on your machine."""
import torch, torch.nn as nn

class RNNCellScratch(nn.Module):
    def __init__(s, d, h): super().__init__(); s.W = nn.Parameter(torch.empty(d, h)); s.U = nn.Parameter(torch.empty(h, h)); s.b = nn.Parameter(torch.zeros(h)); s.h = h; s.reset()
    def reset(s):
        k = s.h ** -0.5; nn.init.uniform_(s.W, -k, k); nn.init.orthogonal_(s.U)
    def forward(s, x, state):
        h, _ = state; hn = torch.tanh(x @ s.W + h @ s.U + s.b); return hn, (hn, None)

class LSTMCellScratch(nn.Module):                      # gate order [i, f, g, o]
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.W = nn.Parameter(torch.empty(d, 4 * h)); s.U = nn.Parameter(torch.empty(h, 4 * h)); s.b = nn.Parameter(torch.zeros(4 * h)); s.reset()
    def reset(s):
        k = s.h ** -0.5; nn.init.uniform_(s.W, -k, k)
        for i in range(4): nn.init.orthogonal_(s.U.data[:, i * s.h:(i + 1) * s.h])
        s.b.data[s.h:2 * s.h] = 1.0
    def forward(s, x, state):
        h, c = state; a = x @ s.W + h @ s.U + s.b; H = s.h
        i, f, g, o = torch.sigmoid(a[:, :H]), torch.sigmoid(a[:, H:2 * H]), torch.tanh(a[:, 2 * H:3 * H]), torch.sigmoid(a[:, 3 * H:])
        c = f * c + i * g; h = o * torch.tanh(c); return h, (h, c)

class GRUCellScratch(nn.Module):                       # gate order [z, r, n]; h_t = (1-z)*h_{t-1} + z*h~  (reset applied BEFORE the recurrent matmul)
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.W = nn.Parameter(torch.empty(d, 3 * h)); s.U = nn.Parameter(torch.empty(h, 3 * h)); s.b = nn.Parameter(torch.zeros(3 * h)); s.reset()
    def reset(s):
        k = s.h ** -0.5; nn.init.uniform_(s.W, -k, k)
        for i in range(3): nn.init.orthogonal_(s.U.data[:, i * s.h:(i + 1) * s.h])
    def forward(s, x, state):
        h, _ = state; H = s.h
        z = torch.sigmoid(x @ s.W[:, :H] + h @ s.U[:, :H] + s.b[:H]); r = torch.sigmoid(x @ s.W[:, H:2 * H] + h @ s.U[:, H:2 * H] + s.b[H:2 * H])
        hh = torch.tanh(x @ s.W[:, 2 * H:] + (r * h) @ s.U[:, 2 * H:] + s.b[2 * H:]); hn = (1 - z) * h + z * hh; return hn, (hn, None)

class SeqNet(nn.Module):
    def __init__(s, cell, d, h, dropout=0.0):
        super().__init__(); s.cell = {"rnn": RNNCellScratch, "lstm": LSTMCellScratch, "gru": GRUCellScratch}[cell](d, h); s.h = h
        s.drop = nn.Dropout(dropout); s.head = nn.Linear(h, 1)
    def forward(s, x):                                  # x: (B, T, D) -> logit/regression value (B,)
        B, T, _ = x.shape; st = (x.new_zeros(B, s.h), x.new_zeros(B, s.h))
        for t in range(T): out, st = s.cell(x[:, t], st)
        return s.head(s.drop(out)).squeeze(-1)
