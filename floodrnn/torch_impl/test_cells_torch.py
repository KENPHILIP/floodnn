"""Parity test: the scratch LSTM must reproduce torch.nn.LSTM exactly when given the same weights. Run: python torch_impl/test_cells_torch.py"""
import torch, torch.nn as nn
from cells_torch import LSTMCellScratch
torch.manual_seed(0); D, H, B, T = 5, 7, 4, 11
ref = nn.LSTM(D, H, batch_first=True).double(); cell = LSTMCellScratch(D, H).double()
with torch.no_grad():                                     # torch order is [i, f, g, o], same as ours
    cell.W.copy_(ref.weight_ih_l0.T); cell.U.copy_(ref.weight_hh_l0.T); cell.b.copy_(ref.bias_ih_l0 + ref.bias_hh_l0)
x = torch.randn(B, T, D).double(); out_ref, _ = ref(x)
h = torch.zeros(B, H).double(); c = torch.zeros(B, H).double(); outs = []
for t in range(T): h, (h, c) = cell(x[:, t], (h, c)); outs.append(h)
err = (torch.stack(outs, 1) - out_ref).abs().max().item(); print("max abs difference vs torch.nn.LSTM:", err); assert err < 1e-10; print("PASS")
