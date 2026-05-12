from __future__ import annotations

import time

from src.data import load_real_datasets
from src.metrics import clustering_metrics
from src.xmeans import XMeans
from src.gmm_baselines import select_gmm_by_information_criterion


def run(criterion: str = "bic"):
    criterion = criterion.lower()
    datasets = load_real_datasets()
    rows = []

    for ds in datasets:
        print(f"\n=== {ds.name} ===")

        xm_shared = XMeans(
            k_init=2,
            k_max=12,
            variance_mode="shared",
            criterion=criterion,
            random_state=7,
        )
        t0 = time.perf_counter()
        xm_shared.fit(ds.X)
        t1 = time.perf_counter()
        print(
            "xmeans_shared",
            clustering_metrics(ds.X, ds.y, xm_shared.labels_),
            "time",
            t1 - t0,
            "k",
            xm_shared.n_clusters_,
        )
        rows.append(
            {
                "dataset": ds.name,
                "method": "xmeans_shared",
                "time": t1 - t0,
                "k": xm_shared.n_clusters_,
            }
        )

        xm_pc = XMeans(
            k_init=2,
            k_max=12,
            variance_mode="per_cluster",
            criterion=criterion,
            random_state=7,
        )
        t0 = time.perf_counter()
        xm_pc.fit(ds.X)
        t1 = time.perf_counter()
        print(
            "xmeans_per_cluster",
            clustering_metrics(ds.X, ds.y, xm_pc.labels_),
            "time",
            t1 - t0,
            "k",
            xm_pc.n_clusters_,
        )
        rows.append(
            {
                "dataset": ds.name,
                "method": "xmeans_per_cluster",
                "time": t1 - t0,
                "k": xm_pc.n_clusters_,
            }
        )

        gmm_ic, _score = select_gmm_by_information_criterion(
            ds.X,
            range(1, 11),
            covariance_type="full",
            criterion=criterion,
            random_state=7,
        )
        y = gmm_ic.predict(ds.X)
        print(
            f"gmm_{criterion}",
            clustering_metrics(ds.X, ds.y, y),
            "k",
            gmm_ic.n_components,
        )
        rows.append(
            {
                "dataset": ds.name,
                "method": f"gmm_{criterion}_k={gmm_ic.n_components}",
                "time": None,
                "k": gmm_ic.n_components,
            }
        )

    return rows


if __name__ == "__main__":
    run()