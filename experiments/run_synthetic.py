from __future__ import annotations

import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

from src.data import make_synthetic_2d, make_synthetic_3d
from src.metrics import clustering_metrics
from src.xmeans import XMeans
from src.gmm_baselines import select_gmm_by_information_criterion


METHOD_TITLES = ["X-means shared", "X-means per cluster", "GMM fixed", "GMM IC"]


def _resolve_seed(seed: int | None) -> int:
    if seed is None:
        return int(np.random.default_rng().integers(0, 2**32 - 1))
    return int(seed)


def _fit_methods(X: np.ndarray, seed: int | None = None, criterion: str = "bic"):
    rs = _resolve_seed(seed)
    criterion = criterion.lower()
    methods = []

    xm_shared = XMeans(
        k_init=2,
        k_max=10,
        variance_mode="shared",
        criterion=criterion,
        random_state=rs,
    )
    t0 = time.perf_counter()
    xm_shared.fit(X)
    t1 = time.perf_counter()
    methods.append(("xmeans_shared", xm_shared.labels_, t1 - t0, xm_shared.n_clusters_))

    xm_pc = XMeans(
        k_init=2,
        k_max=10,
        variance_mode="per_cluster",
        criterion=criterion,
        random_state=rs,
    )
    t0 = time.perf_counter()
    xm_pc.fit(X)
    t1 = time.perf_counter()
    methods.append(("xmeans_per_cluster", xm_pc.labels_, t1 - t0, xm_pc.n_clusters_))

    gmm_fixed = GaussianMixture(n_components=3, covariance_type="full", random_state=rs, n_init=5)
    t0 = time.perf_counter()
    gmm_fixed.fit(X)
    y_fixed = gmm_fixed.predict(X)
    t1 = time.perf_counter()
    methods.append(("gmm_fixed_k=3", y_fixed, t1 - t0, 3))

    gmm_ic, _ = select_gmm_by_information_criterion(
        X,
        range(1, 8),
        covariance_type="full",
        criterion=criterion,
        random_state=rs,
    )
    t0 = time.perf_counter()
    y_ic = gmm_ic.predict(X)
    t1 = time.perf_counter()
    methods.append((f"gmm_{criterion}_k={gmm_ic.n_components}", y_ic, t1 - t0, gmm_ic.n_components))

    return methods


def _is_3d_dataset(ds) -> bool:
    Xp = ds.X_plot if getattr(ds, "X_plot", None) is not None else ds.X
    return Xp.shape[1] == 3


def _plot_row(ax_row, ds, methods):
    Xp = ds.X_plot if getattr(ds, "X_plot", None) is not None else ds.X
    is_3d = Xp.shape[1] == 3

    for j, (_, labels, _, _) in enumerate(methods):
        ax = ax_row[j]

        if is_3d:
            ax.scatter(Xp[:, 0], Xp[:, 1], Xp[:, 2], c=labels, s=24)
            ax.view_init(elev=25, azim=-55)
            ax.set_box_aspect((1, 1, 1))
            ax.set_zticks([])
        else:
            ax.scatter(Xp[:, 0], Xp[:, 1], c=labels, s=24)
            ax.set_box_aspect(1)
            ax.set_aspect("auto")

        ax.set_xticks([])
        ax.set_yticks([])


def _plot_page(datasets, page_title: str, seed: int | None = None, criterion: str = "bic"):
    if len(datasets) != 3:
        raise ValueError("Each page should contain exactly 3 datasets.")

    rows = []
    fig = plt.figure(figsize=(22, 10))
    fig.suptitle(f"{page_title} ({criterion.upper()})", fontsize=18, y=0.98)

    left = 0.10
    right = 0.99
    top = 0.87
    bottom = 0.06

    gs = fig.add_gridspec(
        3, 4,
        left=left, right=right,
        top=top, bottom=bottom,
        wspace=0.16, hspace=0.34,
    )

    first_row_axes = None
    row_label_x = 0.045
    row_label_positions = []

    for i, ds in enumerate(datasets):
        print(f"\n=== {ds.name} ===")
        methods = _fit_methods(ds.X, seed=seed, criterion=criterion)

        for name, labels, runtime, k in methods:
            metrics = clustering_metrics(ds.X, ds.y, labels)
            row = {
                "dataset": ds.name,
                "method": name,
                "runtime_sec": runtime,
                "k": k,
                **metrics,
            }
            rows.append(row)
            print(row)

        is_3d = _is_3d_dataset(ds)
        ax_row = []
        for j in range(4):
            ax = fig.add_subplot(gs[i, j], projection="3d" if is_3d else None)
            ax_row.append(ax)

        _plot_row(ax_row, ds, methods)

        if first_row_axes is None:
            first_row_axes = ax_row

        bbox = ax_row[0].get_position()
        row_label_positions.append((bbox.y0 + bbox.y1) / 2.0)

    if first_row_axes is not None:
        for j, title in enumerate(METHOD_TITLES):
            bbox = first_row_axes[j].get_position()
            x = (bbox.x0 + bbox.x1) / 2.0
            y = bbox.y1 + 0.018
            fig.text(x, y, title, ha="center", va="bottom", fontsize=12)

    for i, ds in enumerate(datasets):
        clean_name = ds.name.replace("_shared_", "_").replace("_unshared_", "_")
        clean_name = clean_name.replace("_", " ")

        fig.text(
            row_label_x,
            row_label_positions[i],
            clean_name,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10,
        )

    plt.show()
    return rows


def _split_pages(datasets):
    shared = [ds for ds in datasets if "_shared_" in ds.name and "_unshared_" not in ds.name]
    unshared = [ds for ds in datasets if "_unshared_" in ds.name]

    if len(shared) != 3 or len(unshared) != 3:
        raise ValueError(
            f"Expected 3 shared and 3 unshared datasets, got {len(shared)} shared and {len(unshared)} unshared."
        )

    return shared, unshared


def _run_family(datasets, family_name: str, seed: int | None = None, criterion: str = "bic"):
    shared, unshared = _split_pages(datasets)
    rows = []
    rows.extend(_plot_page(shared, f"{family_name} — Datasets with Shared Covariance", seed=seed, criterion=criterion))
    rows.extend(_plot_page(unshared, f"{family_name} — Datasets with Unshared Covariance", seed=seed, criterion=criterion))
    return rows


def run(criterion: str = "bic"):
    rows = []
    rows.extend(_run_family(make_synthetic_2d(seed=None), "2D Synthetic Data", seed=None, criterion=criterion))
    rows.extend(_run_family(make_synthetic_3d(seed=None), "3D Synthetic Data", seed=None, criterion=criterion))
    return rows


if __name__ == "__main__":
    for crit in ("bic", "aic"):
        run(criterion=crit)