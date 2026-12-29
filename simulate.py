"""Small Monte Carlo of a 3x3 inch NaI detector.

Each photon starts from a point source 10 cm in front of the crystal and is
followed until it is absorbed or leaves. Compton scattering uses the
Klein-Nishina formula, the photoelectric part uses tabulated NaI values.
Not included: pair production, the housing, X-ray escape, coincidence
summing and scattering in the room.
The output is the energy left in the crystal, before the detector smears it.
"""
import numpy as np
import xraydb

RADIUS, LENGTH, DISTANCE = 3.81, 7.62, 10.0        # cm
RHO, ME = 3.67, 511.0                              # g/cm3, keV
E_STEP, E_MAX = 2.0, 1700.0                        # grid of deposited energy

# gamma lines: energy in keV, photons per 100 decays (rounded)
ISOTOPES = {
    "Am-241": [(59.5, 35.9)],
    "Co-57": [(122.1, 85.5), (136.5, 10.7)],
    "Ba-133": [(81.0, 33.0), (276.4, 7.2), (302.9, 18.3), (356.0, 62.0), (383.8, 8.9)],
    "Cs-137": [(661.7, 85.0)],
    "Mn-54": [(834.8, 100.0)],
    "Na-22": [(511.0, 180.0), (1274.5, 99.9)],
    "Co-60": [(1173.2, 99.9), (1332.5, 100.0)],
    "Eu-152": [(121.8, 28.4), (244.7, 7.6), (344.3, 26.6), (778.9, 13.0),
               (964.1, 14.5), (1112.1, 13.4), (1408.0, 20.9)],
}
POTASSIUM = [(1460.8, 100.0)]                      # natural background

# --- attenuation, 1/cm ---
_e = np.geomspace(20, 700, 150)
_w = {"Na": 22.99 / 149.89, "I": 126.90 / 149.89}  # weight fractions
_photo = RHO * sum(w * xraydb.mu_elam(s, _e * 1000, kind="photo") for s, w in _w.items())
_slope = np.polyfit(np.log(_e[-40:]), np.log(_photo[-40:]), 1)


def mu_photo(e):
    inside = np.exp(np.interp(np.log(e), np.log(_e), np.log(_photo)))
    return np.where(e < _e[-1], inside, np.exp(np.polyval(_slope, np.log(e))))


def mu_compton(e):
    k = e / ME
    a = np.log(1 + 2 * k)
    sigma = 2 * np.pi * 2.8179e-13**2 * (
        (1 + k) / k**2 * (2 * (1 + k) / (1 + 2 * k) - a / k)
        + a / (2 * k) - (1 + 3 * k) / (1 + 2 * k)**2)
    electrons = RHO * 6.022e23 * 64 / 149.89       # NaI has 64 electrons
    return sigma * electrons


def compton_cosine(e, rng):
    """Sample cos(theta) from Klein-Nishina by rejection."""
    cos = np.empty_like(e)
    todo = np.arange(len(e))
    while len(todo):
        c = rng.uniform(-1, 1, len(todo))
        p = 1 / (1 + e[todo] / ME * (1 - c))
        ok = rng.uniform(0, 2, len(todo)) < p**2 * (p + 1/p - 1 + c**2)
        cos[todo[ok]] = c[ok]
        todo = todo[~ok]
    return cos


def turn(d, cos, rng):
    """Rotate the unit vectors d by the angle theta, random azimuth."""
    phi = rng.uniform(0, 2 * np.pi, len(cos))
    sin = np.sqrt(1 - cos**2)
    helper = np.where(np.abs(d[:, 2:3]) < 0.9, [[0., 0., 1.]], [[1., 0., 0.]])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(d, u)
    return cos[:, None] * d + sin[:, None] * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)


def exit_distance(x, d):
    a = d[:, 0]**2 + d[:, 1]**2 + 1e-15
    b = x[:, 0] * d[:, 0] + x[:, 1] * d[:, 1]
    c = x[:, 0]**2 + x[:, 1]**2 - RADIUS**2
    side = (-b + np.sqrt(np.maximum(b**2 - a * c, 0))) / a
    dz = np.where(np.abs(d[:, 2]) < 1e-12, 1e-12, d[:, 2])
    end = np.where(dz > 0, (LENGTH - x[:, 2]) / dz, -x[:, 2] / dz)
    return np.minimum(side, end)


def deposit(energy, n, rng):
    """Energy left in the crystal by n photons that hit the front face."""
    cos_max = DISTANCE / np.hypot(DISTANCE, RADIUS)
    cos = rng.uniform(cos_max, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    sin = np.sqrt(1 - cos**2)
    d = np.column_stack([sin * np.cos(phi), sin * np.sin(phi), cos])
    x = d * (DISTANCE / cos)[:, None]
    x[:, 2] = 0.0                                  # front face of the crystal
    e, left = np.full(n, float(energy)), np.zeros(n)
    alive = np.arange(n)
    while len(alive):
        ea = e[alive]
        photo, total = mu_photo(ea), mu_photo(ea) + mu_compton(ea)
        step = rng.exponential(1 / total)
        inside = step < exit_distance(x[alive], d[alive])
        alive, step = alive[inside], step[inside]
        photo, total, ea = photo[inside], total[inside], ea[inside]
        x[alive] += step[:, None] * d[alive]
        absorbed = (rng.uniform(size=len(alive)) < photo / total) | (ea < 20)
        left[alive[absorbed]] += ea[absorbed]
        alive, ea = alive[~absorbed], ea[~absorbed]
        cos = compton_cosine(ea, rng)
        after = ea / (1 + ea / ME * (1 - cos))
        left[alive] += ea - after
        e[alive] = after
        d[alive] = turn(d[alive], cos, rng)
    return left


def make_templates(n_photons, seed):
    """Deposited-energy histogram for each isotope and the background."""
    rng = np.random.default_rng(seed)
    edges = np.arange(0, E_MAX + E_STEP, E_STEP)
    out = {}
    for name, lines in {**ISOTOPES, "K-40": POTASSIUM}.items():
        h = np.zeros(len(edges) - 1)
        for energy, intensity in lines:
            got = deposit(energy, n_photons, rng)
            h += intensity * np.histogram(got[got > 0], edges)[0]
        out[name] = h / h.sum()
    mid = (edges[1:] + edges[:-1]) / 2
    smooth = np.exp(-mid / 250) * (mid > 30)       # simple continuum shape
    out["background"] = 0.85 * smooth / smooth.sum() + 0.15 * out.pop("K-40")
    return mid, out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("check: share of detected photons in the full-energy peak")
    for e in (122.1, 661.7, 1332.5):
        got = deposit(e, 200_000, rng)
        got = got[got > 0]
        print(f"  {e:7.1f} keV: {np.mean(got > e - 0.5):.2f}")
    for name, seed in (("train", 1), ("test", 2)):  # separate simulations
        mid, t = make_templates(200_000, seed)
        np.savez(f"templates_{name}.npz", mid=mid, names=list(t), hist=np.array(list(t.values())))
    print("templates saved")
