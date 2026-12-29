"""Is the CNN really better at 30 counts? Repeat it with three seeds."""
import numpy as np
from methods import CNN, fit_scores
from spectra import Detector, make_set

train_det, test_det = Detector("templates_train.npz"), Detector("templates_test.npz")
X, Y = make_set(train_det, 20000, 10)
Xv, Yv = make_set(train_det, 4000, 11)
Xt, Yt = make_set(test_det, 3000, 900, counts=30)


def show(name, score):
    s = score(Xv)
    cut = [np.quantile(s[Yv[:, k] == 0, k], 0.99) for k in range(Yv.shape[1])]
    hit = score(Xt) > cut
    print(f"{name:14s} found {100*hit[Yt == 1].mean():.1f}%   false {100*hit[Yt == 0].mean():.2f}%")


show("template fit", lambda x: fit_scores(train_det, x))
for seed in (0, 1, 2):
    show(f"CNN, seed {seed}", CNN(seed=seed).fit(X, Y, Xv, Yv).score)
