"""
Vanilla RNN, LSTM and GRU implemented from first principles in NumPy,
with hand-derived back-propagation through time (BPTT).

Notation (batch-first): x is (B, T, D); hidden size H; many-to-one head on the last hidden state.

Vanilla RNN   h_t = tanh(x_t W + h_{t-1} U + b)
LSTM          i,f,o = sigmoid(.), g = tanh(.);  c_t = f*c_{t-1} + i*g;  h_t = o*tanh(c_t)
              gate order in stacked matrices: [i, f, g, o]
GRU (Cho 2014; Chung 2014 interpolation)
              z = sigmoid(x Wz + h Uz + bz);  r = sigmoid(x Wr + h Ur + br)
              h~ = tanh(x Wn + (r*h) Un + bn);  h_t = (1-z)*h_{t-1} + z*h~
              gate order: [z, r, n]
Head          regression: y = h_T Wy + by   |   classification: logit = h_T Wy + by, p = sigmoid(logit)
"""
import numpy as np

def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -60, 60)))

class SeqModel:
    def __init__(self, cell, n_in, n_hid, task="classification", seed=0, dtype=np.float64):
        assert cell in ("rnn", "lstm", "gru") and task in ("classification", "regression")
        self.cell, self.D, self.H, self.task, self.dtype = cell, n_in, n_hid, task, dtype
        rng = np.random.default_rng(seed)
        G = {"rnn": 1, "lstm": 4, "gru": 3}[cell]
        s = 1.0 / np.sqrt(n_hid)
        self.p = {
            "W": rng.uniform(-s, s, (n_in, G * n_hid)).astype(dtype),
            "U": self._orthogonal_blocks(rng, n_hid, G).astype(dtype),
            "b": np.zeros(G * n_hid, dtype=dtype),
            "Wy": rng.uniform(-s, s, (n_hid, 1)).astype(dtype),
            "by": np.zeros(1, dtype=dtype),
        }
        if cell == "lstm":                      # forget-gate bias = 1 (Jozefowicz et al., 2015 practice)
            self.p["b"][n_hid:2 * n_hid] = 1.0
        self.pos_weight = 1.0

    @staticmethod
    def _orthogonal_blocks(rng, H, G):
        blocks = []
        for _ in range(G):
            q, _r = np.linalg.qr(rng.standard_normal((H, H)))
            blocks.append(q)
        return np.concatenate(blocks, axis=1)

    # ------------------------------------------------------------------ forward
    def forward(self, x, keep_cache=True):
        B, T, D = x.shape; H = self.H; W, U, b = self.p["W"], self.p["U"], self.p["b"]
        h = np.zeros((B, H), self.dtype); c = np.zeros((B, H), self.dtype)
        cache = []
        for t in range(T):
            xt = x[:, t, :]
            if self.cell == "rnn":
                h_new = np.tanh(xt @ W + h @ U + b)
                cache.append((xt, h, h_new))
                h = h_new
            elif self.cell == "lstm":
                a = xt @ W + h @ U + b
                i, f = sigmoid(a[:, :H]), sigmoid(a[:, H:2 * H])
                g, o = np.tanh(a[:, 2 * H:3 * H]), sigmoid(a[:, 3 * H:])
                c_new = f * c + i * g
                tc = np.tanh(c_new)
                h_new = o * tc
                cache.append((xt, h, c, i, f, g, o, c_new, tc))
                h, c = h_new, c_new
            else:  # gru
                az = xt @ W[:, :H] + h @ U[:, :H] + b[:H]
                ar = xt @ W[:, H:2 * H] + h @ U[:, H:2 * H] + b[H:2 * H]
                z, r = sigmoid(az), sigmoid(ar)
                hh = np.tanh(xt @ W[:, 2 * H:] + (r * h) @ U[:, 2 * H:] + b[2 * H:])
                h_new = (1 - z) * h + z * hh
                cache.append((xt, h, z, r, hh))
                h = h_new
        out = h @ self.p["Wy"] + self.p["by"]
        out = out[:, 0]
        return out, (cache, h, x.shape) if keep_cache else None

    def predict(self, x, batch=2048):
        res = []
        for s in range(0, len(x), batch):
            o, _ = self.forward(x[s:s + batch], keep_cache=False)
            res.append(sigmoid(o) if self.task == "classification" else o)
        return np.concatenate(res)

    # --------------------------------------------------------------------- loss
    def loss_and_dout(self, out, y):
        B = len(y)
        if self.task == "regression":
            d = out - y
            return 0.5 * np.mean(d ** 2), d / B
        p = sigmoid(out)
        w = np.where(y > 0.5, self.pos_weight, 1.0)
        eps = 1e-12
        l = -(w * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))).mean()
        return l, w * (p - y) / B

    # ---------------------------------------------------------------- backward
    def backward(self, dout, ctx, want_dx=False, track_h_grad=False):
        cache, hT, shape = ctx
        B, T, D = shape; H = self.H
        W, U = self.p["W"], self.p["U"]
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        g["Wy"] = hT.T @ dout[:, None]; g["by"] = dout.sum(keepdims=True)
        dh = dout[:, None] @ self.p["Wy"].T
        dc = np.zeros((B, H), self.dtype)
        dx = np.zeros((B, T, D), self.dtype) if want_dx else None
        hnorms = np.zeros(T) if track_h_grad else None
        for t in reversed(range(T)):
            if track_h_grad: hnorms[t] = np.linalg.norm(dh)          # ||dL/dh_t|| (vanishing-gradient diagnostic)
            if self.cell == "rnn":
                xt, hp, hn = cache[t]
                da = dh * (1 - hn ** 2)
                g["W"] += xt.T @ da; g["U"] += hp.T @ da; g["b"] += da.sum(0)
                if want_dx: dx[:, t, :] = da @ W.T
                dh = da @ U.T
            elif self.cell == "lstm":
                xt, hp, cp, i, f, gg, o, cn, tc = cache[t]
                do = dh * tc
                dc = dc + dh * o * (1 - tc ** 2)
                di, df, dg = dc * gg, dc * cp, dc * i
                da = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - gg ** 2), do * o * (1 - o)], axis=1)
                g["W"] += xt.T @ da; g["U"] += hp.T @ da; g["b"] += da.sum(0)
                if want_dx: dx[:, t, :] = da @ W.T
                dh = da @ U.T
                dc = dc * f
            else:
                xt, hp, z, r, hh = cache[t]
                dhh = dh * z; dz = dh * (hh - hp); dhp = dh * (1 - z)
                da_n = dhh * (1 - hh ** 2)
                drh = da_n @ U[:, 2 * H:].T                          # gradient w.r.t. (r*h_prev)
                dr = drh * hp; dhp = dhp + drh * r
                da_z, da_r = dz * z * (1 - z), dr * r * (1 - r)
                g["W"][:, :H] += xt.T @ da_z; g["W"][:, H:2 * H] += xt.T @ da_r; g["W"][:, 2 * H:] += xt.T @ da_n
                g["U"][:, :H] += hp.T @ da_z; g["U"][:, H:2 * H] += hp.T @ da_r; g["U"][:, 2 * H:] += (r * hp).T @ da_n
                g["b"][:H] += da_z.sum(0); g["b"][H:2 * H] += da_r.sum(0); g["b"][2 * H:] += da_n.sum(0)
                if want_dx: dx[:, t, :] = da_z @ W[:, :H].T + da_r @ W[:, H:2 * H].T + da_n @ W[:, 2 * H:].T
                dhp = dhp + da_z @ U[:, :H].T + da_r @ U[:, H:2 * H].T
                dh = dhp
        return g, dx, hnorms

def clip_global_norm(grads, max_norm):
    tot = np.sqrt(sum((v ** 2).sum() for v in grads.values()))
    if max_norm is not None and tot > max_norm:
        s = max_norm / (tot + 1e-12)
        for k in grads: grads[k] = grads[k] * s
    return tot

class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
