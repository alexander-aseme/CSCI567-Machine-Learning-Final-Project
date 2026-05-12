from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from src.gmm_baselines import select_gmm_by_information_criterion
from src.xmeans import XMeans


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray | None
    X_plot: np.ndarray | None = None

    @property
    def plot_X(self) -> np.ndarray:
        return self.X if self.X_plot is None else self.X_plot


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def safe_silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if len(unique) < 2 or len(x) < len(unique):
        return float("nan")
    try:
        return float(silhouette_score(x, labels))
    except Exception:
        return float("nan")


def clustering_metrics(x: np.ndarray, y_true: np.ndarray | None, y_pred: np.ndarray) -> dict:
    out = {
        "silhouette": safe_silhouette_score(x, y_pred),
        "n_clusters": int(len(np.unique(y_pred))),
    }
    if y_true is not None:
        out["ari"] = float(adjusted_rand_score(y_true, y_pred))
        out["nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
    return out


# -----------------------------------------------------------------------------
# Randomized synthetic data generation
# -----------------------------------------------------------------------------

def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _random_centers(rng: np.random.Generator, n_clusters: int, ndim: int, separation: float) -> np.ndarray:
    """Random centers with a reasonable amount of separation."""
    raw = rng.normal(size=(n_clusters, ndim))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12
    radii = separation * (1.0 + 0.15 * rng.normal(size=(n_clusters, 1)))
    jitter = 0.25 * rng.normal(size=(n_clusters, ndim))
    return raw * radii + jitter


def _sample_cluster(
    rng: np.random.Generator,
    center: np.ndarray,
    n_samples: int,
    scales: float | np.ndarray,
    transform: np.ndarray | None = None,
) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    d = center.shape[0]
    if np.isscalar(scales):
        scale_vec = np.full(d, float(scales), dtype=float)
    else:
        scale_vec = np.asarray(scales, dtype=float)
        if scale_vec.shape != (d,):
            raise ValueError(f"scales must have shape {(d,)}, got {scale_vec.shape}")

    z = rng.normal(size=(n_samples, d)) * scale_vec
    x = z + center
    if transform is not None:
        x = x @ np.asarray(transform, dtype=float).T
    return x


def _shuffle_xy(rng: np.random.Generator, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def _random_rotation(rng: np.random.Generator, ndim: int) -> np.ndarray:
    a = rng.normal(size=(ndim, ndim))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    return q


def _random_full_transform(rng: np.random.Generator, ndim: int, scale_low: float = 0.35, scale_high: float = 2.2) -> np.ndarray:
    rot = _random_rotation(rng, ndim)
    diag = np.diag(rng.uniform(scale_low, scale_high, size=ndim))
    return rot @ diag


def _random_projection_to_3d(rng: np.random.Generator, ndim: int) -> np.ndarray:
    """Return an orthonormal projection matrix from ndim -> 3."""
    a = rng.normal(size=(ndim, ndim))
    q, _ = np.linalg.qr(a)
    return q[:, :3]


def _make_family(
    *,
    seed: int | None,
    ndim: int,
    plot_projection_dim: int | None = None,
) -> list[Dataset]:
    """Create 6 types of datasets in an arbitrary dimensionality.

    The order goes:
      1) shared isotropic
      2) unshared isotropic
      3) shared diagonal non-isotropic
      4) unshared diagonal non-isotropic
      5) shared full covariance
      6) unshared full covariance

    Randomization is injected via the RNG, so repeated runs vary unless a seed
    is explicitly passed.
    """
    rng = _rng(seed)
    datasets: list[Dataset] = []

    n_clusters = 3
    n_per_cluster = 170 if ndim >= 3 else 150
    total_shared = n_per_cluster * n_clusters
    total_unshared = n_per_cluster * n_clusters

    centers = _random_centers(rng, n_clusters=n_clusters, ndim=ndim, separation=4.5 if ndim <= 3 else 6.5)

    # 1) Shared isotropic covariance.
    x_parts, y_parts = [], []
    shared_iso = float(rng.uniform(0.45, 0.9))
    for i in range(n_clusters):
        Xi = _sample_cluster(rng, centers[i], n_per_cluster, shared_iso)
        x_parts.append(Xi)
        y_parts.append(np.full(n_per_cluster, i, dtype=int))
    X, y = _shuffle_xy(rng, np.vstack(x_parts), np.concatenate(y_parts))
    datasets.append(Dataset(f"_shared_ isotropic", X.astype(float), y.astype(int)))

    # 2) Unshared isotropic covariance.
    x_parts, y_parts = [], []
    iso_scales = rng.uniform(0.25, 1.8, size=n_clusters)
    for i in range(n_clusters):
        Xi = _sample_cluster(rng, centers[i], n_per_cluster, float(iso_scales[i]))
        x_parts.append(Xi)
        y_parts.append(np.full(n_per_cluster, i, dtype=int))
    X, y = _shuffle_xy(rng, np.vstack(x_parts), np.concatenate(y_parts))
    datasets.append(Dataset(f"_unshared_ isotropic", X.astype(float), y.astype(int)))

    # 3) Shared diagonal non-isotropic covariance.
    x_parts, y_parts = [], []
    shared_diag = rng.uniform(0.25, 1.1, size=ndim)
    for i in range(n_clusters):
        Xi = _sample_cluster(rng, centers[i], n_per_cluster, shared_diag)
        x_parts.append(Xi)
        y_parts.append(np.full(n_per_cluster, i, dtype=int))
    X, y = _shuffle_xy(rng, np.vstack(x_parts), np.concatenate(y_parts))
    datasets.append(Dataset(f"_shared_ diagonal non-isotropic", X.astype(float), y.astype(int)))

    # 4) Unshared diagonal non-isotropic covariance.
    x_parts, y_parts = [], []
    for i in range(n_clusters):
        diag = rng.uniform(0.15, 1.2, size=ndim)
        Xi = _sample_cluster(rng, centers[i], n_per_cluster, diag)
        x_parts.append(Xi)
        y_parts.append(np.full(n_per_cluster, i, dtype=int))
    X, y = _shuffle_xy(rng, np.vstack(x_parts), np.concatenate(y_parts))
    datasets.append(Dataset(f"_unshared_ diagonal non-isotropic", X.astype(float), y.astype(int)))

    # 5) Shared full covariance.
    x_parts, y_parts = [], []
    A_shared = _random_full_transform(rng, ndim)
    for i in range(n_clusters):
        Xi = _sample_cluster(rng, centers[i], n_per_cluster, 0.75, transform=A_shared)
        x_parts.append(Xi)
        y_parts.append(np.full(n_per_cluster, i, dtype=int))
    X, y = _shuffle_xy(rng, np.vstack(x_parts), np.concatenate(y_parts))
    datasets.append(Dataset(f"_shared_ full covariance", X.astype(float), y.astype(int)))

    # 6) Unshared full covariance.
    x_parts, y_parts = [], []
    for i in range(n_clusters):
        A_i = _random_full_transform(rng, ndim)
        Xi = _sample_cluster(rng, centers[i], n_per_cluster, 0.75, transform=A_i)
        x_parts.append(Xi)
        y_parts.append(np.full(n_per_cluster, i, dtype=int))
    X, y = _shuffle_xy(rng, np.vstack(x_parts), np.concatenate(y_parts))
    datasets.append(Dataset(f"_unshared_ full covariance", X.astype(float), y.astype(int)))

    if plot_projection_dim == 3 and ndim > 3:
        P = _random_projection_to_3d(rng, ndim)
        datasets = [Dataset(ds.name, ds.X, ds.y, ds.X @ P) for ds in datasets]
    elif plot_projection_dim == 3 and ndim == 3:
        datasets = [Dataset(ds.name, ds.X, ds.y, ds.X.copy()) for ds in datasets]
    else:
        datasets = [Dataset(ds.name, ds.X, ds.y, None) for ds in datasets]

    return datasets


def make_synthetic_2d(seed: int | None = None) -> list[Dataset]:
    return _make_family(seed=seed, ndim=2, plot_projection_dim=2)


def make_synthetic_3d(seed: int | None = None) -> list[Dataset]:
    return _make_family(seed=seed, ndim=3, plot_projection_dim=3)

# -----------------------------------------------------------------------------
# Real data
# -----------------------------------------------------------------------------

def load_real_datasets() -> list[Dataset]:
    iris = load_iris()
    wine = load_wine()
    cancer = load_breast_cancer()

    datasets = [
        Dataset("iris", StandardScaler().fit_transform(iris.data), iris.target.astype(int)),
        Dataset("wine", StandardScaler().fit_transform(wine.data), wine.target.astype(int)),
        Dataset("breast_cancer", StandardScaler().fit_transform(cancer.data), cancer.target.astype(int)),
    ]
    return datasets