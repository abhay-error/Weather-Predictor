<div align="center">

# 🌦️ Weather Predictor

**Linear regression built from scratch: NumPy only, no scikit-learn.**
Learn how gradient descent actually works by watching it fit a model.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![ML](https://img.shields.io/badge/ML-linear%20regression-orange)

</div>

![Results](assets/results.png)

## Why this exists

Most tutorials call `LinearRegression().fit()` and move on. This project implements the whole thing by hand so every step is visible:

- feature standardisation
- the MSE loss and its gradients
- batch gradient descent
- train/test split and evaluation (MAE, RMSE, R²)
- loss-curve, prediction and weight visualisations

## Quick start

```bash
git clone https://github.com/abhay-error/Weather-Predictor.git
cd Weather-Predictor
pip install -r requirements.txt
python weather_predictor.py
```

Output on the built-in demo data:

```
Train samples: 480  Test samples: 120
  MAE: 1.157
  RMSE: 1.488
  R2: 0.921
```

> The default dataset is **synthetic** (generated with a known formula plus noise) so the project runs with zero downloads. It is a learning demo, not a real forecast.

## Use your own data

Any CSV with numeric columns and a target column works:

```bash
python weather_predictor.py --csv my_weather.csv --target temperature --lr 0.05 --epochs 800
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--csv` | built-in synthetic data | Path to a numeric CSV |
| `--target` | `temperature` | Column to predict |
| `--lr` | `0.05` | Learning rate |
| `--epochs` | `500` | Gradient-descent iterations |
| `--out` | `assets` | Folder for the output plot |

## How it works

For standardised features `X`, weights `w` and bias `b`:

```
prediction = X·w + b
loss       = mean((prediction − y)²)
w ← w − lr · (2/n) · Xᵀ(prediction − y)
b ← b − lr · (2/n) · Σ(prediction − y)
```

The core is the ~25-line `LinearRegressionGD` class in [`weather_predictor.py`](weather_predictor.py).

## Ideas to extend

- [ ] Plug in real data (e.g. Open-Meteo or Kaggle weather history)
- [ ] Add polynomial features and compare against plain linear
- [ ] Mini-batch / stochastic gradient descent
- [ ] Ridge (L2) regularisation

## Author

Built by [Abhay Varun S](https://github.com/abhay-error). If this helped you understand gradient descent, a ⭐ is appreciated.
