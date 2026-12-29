"""The methods we compare. Each gives one score per isotope and spectrum."""
import numpy as np
import torch
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn


# ---------- baseline: fit known templates ----------
def fit_scores(det, X, gains=(1.0,)):
    """How much worse does the fit get when one isotope is left out?

    With several gains, the gain with the best full fit is used first.
    """
    out = np.zeros((len(X), det.n_iso))
    for i, x in enumerate(X):
        w = 1 / np.sqrt(x + 1)
        best = min(((nnls((det.at(g) * w).T, x * w)[1], g) for g in gains))
        T = (det.at(best[1]) * w).T
        coef, full = nnls(T, x * w)
        for k in range(det.n_iso):
            if coef[k] > 0:
                without = nnls(np.delete(T, k, axis=1), x * w)[1]
                out[i, k] = without**2 - full**2
    return out


# ---------- boosted trees, one per isotope ----------
class Trees:
    def fit(self, X, Y):
        X = np.sqrt(X.reshape(len(X), -1, 4).sum(2))      # 64 wider bins
        self.models = [HistGradientBoostingClassifier(max_iter=150, random_state=0)
                       .fit(X, y) for y in Y.T]
        return self

    def score(self, X):
        X = np.sqrt(X.reshape(len(X), -1, 4).sum(2))
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])


# ---------- small 1D CNN ----------
class CNN:
    def __init__(self, epochs=15, seed=0):
        self.epochs, self.seed = epochs, seed

    def build(self, n_out):
        return nn.Sequential(
            nn.Conv1d(1, 16, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(32 * 32, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_out))

    @staticmethod
    def prepare(X):
        return torch.tensor(np.sqrt(X) / 5, dtype=torch.float32)[:, None]

    def fit(self, X, Y, X_val, Y_val):
        torch.manual_seed(self.seed)
        self.net = self.build(Y.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        loss = nn.BCEWithLogitsLoss()
        x, y = self.prepare(X), torch.tensor(Y, dtype=torch.float32)
        xv, yv = self.prepare(X_val), torch.tensor(Y_val, dtype=torch.float32)
        best = np.inf
        for _ in range(self.epochs):
            self.net.train()
            for b in torch.randperm(len(x)).split(128):
                opt.zero_grad()
                loss(self.net(x[b]), y[b]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val = loss(self.net(xv), yv).item()
            if val < best:                         # keep the best epoch
                best = val
                keep = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(keep)
        return self

    def score(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(self.prepare(X)).numpy()
