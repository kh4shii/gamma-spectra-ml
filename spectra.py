"""Turn the templates into noisy spectra with a chosen gain and count level."""
import numpy as np
from scipy.special import erf

BINS = 256
EDGES = np.linspace(20, 1600, BINS + 1)            # what we think are keV
GAINS = np.arange(0.86, 1.1401, 0.0025)


class Detector:
    """Expected spectra for a set of templates, for every gain on a grid."""
    def __init__(self, file, resolution=0.07):
        data = np.load(file)
        self.names = [str(n) for n in data["names"]]
        self.n_iso = len(self.names) - 1           # the last one is background
        self.table = np.array([self._smear(data["mid"], data["hist"], g, resolution)
                               for g in GAINS])

    @staticmethod
    def _smear(mid, hist, gain, resolution):
        # resolution = FWHM / E at 662 keV, and FWHM grows like sqrt(E)
        sigma = resolution * 662 / 2.355 * np.sqrt(mid / 662) * gain
        cdf = 0.5 * (1 + erf((EDGES[:, None] - mid * gain) / (np.sqrt(2) * sigma)))
        return hist @ np.diff(cdf, axis=0).T

    def at(self, gain):
        return self.table[np.abs(GAINS - gain).argmin()]


def make_set(det, n, seed, counts=(20, 3000), drift=0.0, fixed_drift=None):
    """n spectra with 0 to 3 isotopes. Returns spectra and 0/1 labels.

    counts: range of counts per isotope (log-uniform), or one number
    drift:  gain drawn evenly from 1 - drift to 1 + drift
    fixed_drift: size of the shift, with a random sign
    """
    rng = np.random.default_rng(seed)
    X = np.empty((n, BINS), np.float32)
    Y = np.zeros((n, det.n_iso), np.int8)
    for i in range(n):
        if fixed_drift is None:
            gain = 1 + rng.uniform(-drift, drift)
        else:
            gain = 1 + fixed_drift * rng.choice([-1, 1])
        t = det.at(gain)
        mean = rng.uniform(500, 1500) * t[-1]      # background counts
        for k in rng.choice(det.n_iso, rng.integers(0, 4), replace=False):
            c = counts if np.isscalar(counts) else np.exp(rng.uniform(*np.log(counts)))
            mean = mean + c * t[k]
            Y[i, k] = 1
        X[i] = rng.poisson(mean)
    return X, Y
