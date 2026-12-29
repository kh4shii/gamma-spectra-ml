"""Train everything, run every test, save results.json and the figures."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from methods import CNN, Trees, fit_scores
from spectra import Detector, make_set

FALSE_ALARM = 0.01
SCAN = np.arange(0.94, 1.0601, 0.01)               # gains tried by the scan fit
train_det = Detector("templates_train.npz")
test_det = Detector("templates_test.npz")          # separate Monte Carlo run

# steady = no gain drift, drift = gain within 5 %
Xs, Ys = make_set(train_det, 20000, 10)
Xsv, Ysv = make_set(train_det, 4000, 11)
Xd, Yd = make_set(train_det, 20000, 12, drift=0.05)
Xdv, Ydv = make_set(train_det, 4000, 13, drift=0.05)

print("training ...")
trees = Trees().fit(Xs, Ys)
cnn = CNN().fit(Xs, Ys, Xsv, Ysv)
cnn_d = CNN().fit(Xd, Yd, Xdv, Ydv)
METHODS = {
    "template fit": lambda X: fit_scores(train_det, X),
    "template fit + gain scan": lambda X: fit_scores(train_det, X, SCAN),
    "trees": trees.score,
    "CNN": cnn.score,
    "CNN trained with drift": cnn_d.score,
}
# Alarm thresholds come from validation data, one per isotope.
# Methods built for drift get validation data with drift.
cut = {}
for name, f in METHODS.items():
    X, Y = (Xdv, Ydv) if "scan" in name or "drift" in name else (Xsv, Ysv)
    s = f(X)
    cut[name] = [np.quantile(s[Y[:, k] == 0, k], 1 - FALSE_ALARM) for k in range(Y.shape[1])]


def evaluate(X, Y):
    row = {}
    for name, f in METHODS.items():
        s = f(X)
        hit = s > cut[name]
        row[name] = {
            "auc": float(np.mean([roc_auc_score(y, v) for y, v in zip(Y.T, s.T)])),
            "found": float(hit[Y == 1].mean()),
            "false": float(hit[Y == 0].mean())}
    return row


def table(title, rows):
    print("\n" + title)
    for name in METHODS:
        print(f"  {name:26s}" + "".join(
            f"| {r[name]['found']*100:3.0f} / {r[name]['false']*100:4.1f} " for r in rows.values()))
    print("  columns:", list(rows), " cells: found % / false alarm %")


N = 1500
results = {}
results["drift"] = {f"{100*g:.0f}%": evaluate(*make_set(test_det, N, 100 + i, fixed_drift=g))
                    for i, g in enumerate((0, .01, .02, .03, .05, .08, .12))}
table("gain shift", results["drift"])
results["counts"] = {str(c): evaluate(*make_set(test_det, N, 200 + i, counts=c))
                     for i, c in enumerate((10, 30, 100, 300, 1000, 10000))}
table("counts per isotope (training had 20 to 3000)", results["counts"])
worse = Detector("templates_test.npz", resolution=0.09)
results["other_detector"] = {"9% resolution": evaluate(*make_set(worse, N, 300))}
table("detector with 9 % resolution instead of 7 %", results["other_detector"])

X, Y = make_set(test_det, N, 100, fixed_drift=0)
s = cnn_d.score(X) > cut["CNN trained with drift"]
f = fit_scores(train_det, X, SCAN) > cut["template fit + gain scan"]
results["per_isotope_found"] = {
    n: {"CNN trained with drift": float(s[Y[:, k] == 1, k].mean()),
        "template fit + gain scan": float(f[Y[:, k] == 1, k].mean())}
    for k, n in enumerate(test_det.names[:-1])}
print("\nfound per isotope, no shift")
for n, v in results["per_isotope_found"].items():
    print(f"  {n:7s}", "  ".join(f"{a}: {100*b:.0f}%" for a, b in v.items()))
json.dump(results, open("results.json", "w"), indent=1)

# --- figures ---
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True,
                     "font.size": 11, "savefig.dpi": 160})
COLOR = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
x = [float(k[:-1]) for k in results["drift"]]
for ax, key, title in zip(axes, ("found", "false"), ("isotopes found", "false alarms")):
    for (name, c), mark in zip(COLOR.items(), "osD^v"):
        ax.plot(x, [100 * r[name][key] for r in results["drift"].values()],
                color=c, lw=2, marker=mark, label=name)
    ax.set(xlabel="gain shift (%)", ylabel="%", title=title, ylim=0)
axes[1].axhline(100 * FALSE_ALARM, color="#8a8a85", lw=1, ls="--")
axes[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig("figures/drift.png")
