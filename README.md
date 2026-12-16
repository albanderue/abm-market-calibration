# Calibrating and predicting financial markets with an agent-based model

Can a simple market model be calibrated, and can it predict returns?

This work comes from a group project in financial mathematics at CentraleSupélec (ST4, group 4): Alban Derue, Pierre-Aloyse Fuchs-Cansell, Sacha Jarnet, Baptiste Alonso and Niven Yem Enyegue. **I later redid the whole project on my own to refresh my knowledge. This repository contains that solo version**, so its data and figures differ from those of our [group presentation](docs/ABM_Project_Presentation.pdf).

## The model

A modified Chiarella model with three types of traders (fundamentalists, trend-followers and noise traders):

$$p_t = p_{t-1} + \kappa\left[(v_{t-1}-p_{t-1})^3 - (v_{t-2}-p_{t-2})^3\right] + \beta\left[\tanh(\gamma m_{t-1}) - \tanh(\gamma m_{t-2})\right] + \varepsilon_t$$

with $v_t = (1-\lambda)v_{t-1} + \lambda p_t$ (perceived value), $m_t = (1-\alpha)m_{t-1} + \alpha(p_t - p_{t-1})$ (trend) and $\varepsilon_t \sim \mathcal N(0, \sigma_n^2)$.

## Main results

| Question | Result |
|---|---|
| Can GMM recover the 6 parameters? | Only the noise volatility $\sigma_n$. The others are *sloppy*: very different values fit equally well. |
| Can a neural network replace the simulator? | About 90 times faster per evaluation, but not accurate enough: the optimum found on the surrogate is poor on the real model. |
| Fitting the price path instead of moments | Faster, and closer to the true values for most parameters. |
| Prediction on synthetic data | Hit ratio 0.57, the same as with the true parameters. |
| Prediction on the S&P 500 (2012–2026) | Hit ratio 0.512, not significantly different from 0.5. The strategy does not beat buy-and-hold. |
| Real traders (Nakamigos NFT sales) | Trend-followers and contrarians both exist, but most traders show no detectable reaction to the previous return. |

## Repository structure

```
chiarella/          model simulation, prediction and GMM functions
notebooks/
  01_calibration_gmm.ipynb     calibration, sloppiness, neural-network surrogate
  02_prediction.ipynb          path fit, signal-to-noise ratio, S&P 500 backtest
  03_trader_behaviour.ipynb    classification of real traders
docs/               slides of the original group presentation
data/               input files (not versioned, see data/README.md)
```

## Getting started

Tested with Python 3.9.

```bash
git clone https://github.com/albanderue/abm-market-calibration.git
cd abm-market-calibration
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then open the notebooks in VS Code or Jupyter and run them in order. Notebook 2 needs an internet connection, and notebook 3 needs the NFT sales file described in [data/README.md](data/README.md).
