# Isotope identification in NaI spectra with gain drift

The gain of a NaI detector changes with temperature and voltage, and all the peaks move with it. I wanted to know whether a neural network can still name the isotopes in a weak spectrum when this happens, and whether it does better than an ordinary template fit.

It mostly does not. A template fit that also searches for the gain is as good or better, and it needs no training.

## Simulated spectra

There is no measured data in this project. `simulate.py` is a small Monte Carlo of a 3x3 inch NaI crystal that follows photons through photoelectric absorption and Compton scattering. In the simulation, 57% of the detected 662 keV photons end up in the full-energy peak.

A spectrum contains up to three of eight isotopes (Am-241, Co-57, Ba-133, Cs-137, Mn-54, Na-22, Co-60, Eu-152), with 20 to 3000 counts each on top of 500 to 1500 background counts.

## Methods

- Template fit at the nominal gain. This is the baseline.
- Template fit that tries gains from -6% to +6% and keeps the best one.
- Boosted trees and a 1D CNN, both trained without drift.
- The same CNN trained on spectra with up to 5% drift.

I set the alarm threshold of each method on validation spectra so that it gives 1% false alarms. The test spectra use templates from a separate Monte Carlo run.

## Results

Percentage of isotopes found / percentage of false alarms:

| Gain shift | fit | fit + scan | trees | CNN | CNN with drift |
|---|---|---|---|---|---|
| 0% | 86 / 1.0 | 86 / 0.9 | 86 / 0.9 | 87 / 1.2 | 86 / 0.7 |
| 2% | 87 / 8.4 | 86 / 1.0 | 87 / 5.3 | 87 / 5.7 | 86 / 1.0 |
| 5% | 87 / 31.2 | 86 / 1.0 | 80 / 16.0 | 80 / 18.6 | 83 / 1.1 |
| 8% | 78 / 40.4 | 87 / 7.4 | 63 / 20.3 | 70 / 28.2 | 79 / 6.6 |

![Drift](figures/drift.png)

A 2% shift is enough to spoil the methods that ignore drift. They still find the isotopes, but they also start to report isotopes that are not there. The gain scan and the drift-trained CNN stay at 1% false alarms up to a 5% shift. Beyond the range they were built for, both of them fail too.

The CNN has a small advantage for the weakest sources. At 30 counts per isotope and no drift it finds 48% to 50% (three training seeds), against 41% for the fit. Its false alarm rate is also a little higher there, 0.9% to 1.0% against 0.7%, which may explain part of the difference.

The trees do badly on sources stronger than anything in training: at 10000 counts they give 38% false alarms.

## Limits

The training and test spectra come from the same simulation code, so the template fit knows the exact peak shapes. With a real detector it would not. I only tested one such mismatch, a resolution of 9% where the methods expect 7%, and there the false alarms rise to between 1.6% and 2.6%.

The simulation leaves out pair production, the detector housing, X-ray escape, coincidence summing and scattering from the room. The background shape is a guess and never changes. Drift is a single scale factor, although real NaI is slightly non-linear. Each CNN in the table was trained once, so I would not read anything into differences of one or two percent.

## Running it

```
pip install -r requirements.txt
python simulate.py
python run.py
python check_seeds.py   # optional, the 30-count comparison
```

The first two scripts take about 2 minutes together on a CPU. The numbers go to `results.json`.

Photon cross-sections are the Elam tables from [xraydb](https://github.com/xraypy/XrayDB). Gamma-line intensities are rounded textbook values. MIT licence.
