"""Weather Predictor: linear regression from scratch (NumPy only) with gradient descent.

Predicts temperature (deg C) from humidity, pressure, wind speed and cloud cover.
Runs on a built-in synthetic dataset by default, or on your own CSV with --csv.

    python weather_predictor.py
    python weather_predictor.py --csv my_weather.csv --target temperature
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FEATURES = ["humidity", "pressure", "wind_speed", "cloud_cover"]


def make_synthetic_data(n: int = 600, seed: int = 42):
    """Synthetic weather with a known relationship plus noise (demo only, not real observations)."""
    rng = np.random.default_rng(seed)
    humidity = rng.uniform(20, 100, n)
    pressure = rng.normal(1013, 8, n)
    wind = rng.gamma(2.0, 2.5, n)
    cloud = rng.uniform(0, 100, n)
    temp = 38 - 0.20 * humidity + 0.05 * (pressure - 1013) - 0.45 * wind - 0.06 * cloud
    temp += rng.normal(0, 1.5, n)
    return np.column_stack([humidity, pressure, wind, cloud]), temp, FEATURES


def load_csv(path: str, target: str):
    import csv

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0] if c != target]
    X = np.array([[float(r[c]) for c in names] for r in rows])
    y = np.array([float(r[target]) for r in rows])
    return X, y, names


class LinearRegressionGD:
    """Multivariate linear regression trained with batch gradient descent."""

    def __init__(self, lr: float = 0.05, epochs: int = 500):
        self.lr, self.epochs = lr, epochs
        self.w: np.ndarray | None = None
        self.b = 0.0
        self.loss_history: list[float] = []
        self.mu = self.sigma = None

    def fit(self, X, y):
        self.mu, self.sigma = X.mean(0), X.std(0) + 1e-12
        Xs = (X - self.mu) / self.sigma  # standardise so one learning rate fits all features
        n, d = Xs.shape
        self.w, self.b, self.loss_history = np.zeros(d), 0.0, []
        for _ in range(self.epochs):
            err = Xs @ self.w + self.b - y
            self.loss_history.append(float(np.mean(err**2)))  # MSE
            self.w -= self.lr * (2 / n) * (Xs.T @ err)
            self.b -= self.lr * (2 / n) * err.sum()
        return self

    def predict(self, X):
        return ((X - self.mu) / self.sigma) @ self.w + self.b


def metrics(y, p):
    ss_res, ss_tot = np.sum((y - p) ** 2), np.sum((y - y.mean()) ** 2)
    return {"MAE": float(np.mean(np.abs(y - p))), "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "R2": float(1 - ss_res / ss_tot)}


def plot_all(model, names, y_te, p_te, out: Path):
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(model.loss_history, color="#2563eb")
    ax[0].set(title="Gradient descent: loss per epoch", xlabel="Epoch", ylabel="MSE", yscale="log")
    ax[1].scatter(y_te, p_te, s=14, alpha=0.6, color="#16a34a")
    lo, hi = min(y_te.min(), p_te.min()), max(y_te.max(), p_te.max())
    ax[1].plot([lo, hi], [lo, hi], "--", color="#dc2626")
    ax[1].set(title="Predicted vs actual (test set)", xlabel="Actual temp (°C)", ylabel="Predicted temp (°C)")
    order = np.argsort(np.abs(model.w))
    ax[2].barh(np.array(names)[order], model.w[order], color="#f59e0b")
    ax[2].set(title="Learned weights (standardised features)", xlabel="Weight")
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="CSV file with numeric columns")
    ap.add_argument("--target", default="temperature", help="target column name for --csv")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--out", default="assets")
    a = ap.parse_args()

    X, y, names = load_csv(a.csv, a.target) if a.csv else make_synthetic_data()
    idx = np.random.default_rng(0).permutation(len(y))
    cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]

    model = LinearRegressionGD(a.lr, a.epochs).fit(X[tr], y[tr])
    m = metrics(y[te], model.predict(X[te]))
    print(f"Train samples: {len(tr)}  Test samples: {len(te)}")
    for k, v in m.items():
        print(f"  {k}: {v:.3f}")
    for n, w in zip(names, model.w):
        print(f"  weight[{n}] = {w:+.3f}")
    plot_all(model, names, y[te], model.predict(X[te]), Path(a.out))
    print(f"Saved plot to {Path(a.out) / 'results.png'}")


if __name__ == "__main__":
    main()
