from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from sklearn.cluster import KMeans


@dataclass
class ClusterModel:
    indices: np.ndarray
    center: np.ndarray
    rss: float
    n: int


class XMeans:
    """X-means Clustering implementation.

    Parameters
    ----------
    k_init:
        Initial number of clusters.
    k_max:
        Maximum number of clusters allowed.
    variance_mode:
        'shared' uses one spherical variance for all clusters.
        'per_cluster' uses one spherical variance per cluster.
    """

    def __init__(
        self,
        k_init: int = 2,
        k_max: int = 20,
        variance_mode: str = 'shared',
        criterion: str = 'bic',
        random_state: int = 0,
        n_init: int = 10,
        max_iter: int = 100,
    ):

        self.k_init = k_init
        self.k_max = k_max
        self.variance_mode = variance_mode
        self.criterion = criterion.lower()
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter

    def fit(self, x: np.ndarray):
        x = np.asarray(x, dtype=float)
        if self.k_init < 1:
            raise ValueError('k_init must be at least 1')
        if self.k_max < self.k_init:
            raise ValueError('k_max must be >= k_init')
        if self.variance_mode not in {'shared', 'per_cluster'}:
            raise ValueError("variance_mode must be 'shared' or 'per_cluster'")
        if self.criterion not in {"bic", "aic"}:
            raise ValueError("criterion must be one of {'bic', 'aic'}")

        centers = self._fit_kmeans_centers(x, self.k_init, init='k-means++')

        while True:
            labels = self._assign_labels(x, centers)
            current_clusters = self._clusters_from_labels(labels)
            current_score = self._ic_from_clusters(x, current_clusters)

            next_clusters: list[np.ndarray] = []
            improved = False
            k_now = len(current_clusters)

            for idxs in current_clusters:
                # Stop splitting if we've hit the cap.
                if k_now >= self.k_max:
                    next_clusters.append(idxs)
                    continue

                # Very small clusters are not worth splitting.
                if len(idxs) < 4:
                    next_clusters.append(idxs)
                    continue

                child_a, child_b = self._try_split_cluster(x, idxs)
                if child_a is None:
                    next_clusters.append(idxs)
                    continue

                candidate_clusters = [c for c in current_clusters if not np.array_equal(c, idxs)] + [child_a, child_b]
                candidate_score = self._ic_from_clusters(x, candidate_clusters)

                if candidate_score > current_score + 1e-9 and len(candidate_clusters) <= self.k_max:
                    next_clusters.extend([child_a, child_b])
                    k_now += 1
                    improved = True
                else:
                    next_clusters.append(idxs)

            if not improved:
                break

            centers = np.array([x[idxs].mean(axis=0) for idxs in next_clusters])
            centers = self._fit_kmeans_centers(x, len(next_clusters), init=centers)

        final_labels = self._assign_labels(x, centers)
        final_clusters = self._clusters_from_labels(final_labels)
        final_centers = np.array([x[idxs].mean(axis=0) for idxs in final_clusters])

        self.labels_ = final_labels
        self.cluster_centers_ = final_centers
        self.n_clusters_ = len(final_clusters)
        self.score_ = self._ic_from_clusters(x, final_clusters)
        self.bic_ = self.score_ 
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError('Call fit first.')
        return self._assign_labels(np.asarray(x, dtype=float), self.cluster_centers_)

    def _fit_kmeans_centers(self, x: np.ndarray, k: int, init='k-means++') -> np.ndarray:
        if isinstance(init, np.ndarray):
            km = KMeans(
                n_clusters=k,
                init=init,
                n_init=1,
                random_state=self.random_state,
                max_iter=self.max_iter,
            )
        else:
            km = KMeans(
                n_clusters=k,
                init=init,
                n_init=self.n_init,
                random_state=self.random_state,
                max_iter=self.max_iter,
            )
        km.fit(x)
        return km.cluster_centers_

    def _assign_labels(self, x: np.ndarray, centers: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def _clusters_from_labels(self, labels: np.ndarray) -> list[np.ndarray]:
        return [np.where(labels == lab)[0] for lab in np.unique(labels)]

    def _try_split_cluster(self, x: np.ndarray, idxs: np.ndarray):
        subset = x[idxs]
        if subset.shape[0] < 4:
            return None, None

        km2 = KMeans(
            n_clusters=2,
            init='k-means++',
            n_init=self.n_init,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )
        km2.fit(subset)
        if len(np.unique(km2.labels_)) < 2:
            return None, None

        child_a = idxs[km2.labels_ == 0]
        child_b = idxs[km2.labels_ == 1]
        if len(child_a) == 0 or len(child_b) == 0:
            return None, None
        return child_a, child_b

    def _cluster_stats(self, x: np.ndarray, idxs: np.ndarray):
        subset = x[idxs]
        center = subset.mean(axis=0)
        rss = float(np.sum((subset - center) ** 2))
        return ClusterModel(indices=idxs, center=center, rss=rss, n=len(idxs))

    def _ic_from_clusters(self, x: np.ndarray, clusters: list[np.ndarray]) -> float:
        models = [self._cluster_stats(x, idxs) for idxs in clusters]
        n_total = sum(m.n for m in models)
        k = len(models)
        m = x.shape[1]

        if n_total <= k:
            return float('-inf')

        if self.variance_mode == 'shared':
            total_rss = sum(mo.rss for mo in models)
            sigma2 = total_rss / max(n_total - k, 1)
            sigma2 = max(sigma2, 1e-12)

            ll = 0.0
            for mo in models:
                pi_i = mo.n / n_total
                ll += mo.n * math.log(pi_i)
                ll += -0.5 * mo.n * m * math.log(2.0 * math.pi * sigma2)
                ll += -0.5 * mo.rss / sigma2

            p = (k - 1) + m * k + 1

        else:
            ll = 0.0
            for mo in models:
                if mo.n <= 1:
                    return float('-inf')
                pi_i = mo.n / n_total
                sigma2_i = mo.rss / max(mo.n - 1, 1)
                sigma2_i = max(sigma2_i, 1e-12)
                ll += mo.n * math.log(pi_i)
                ll += -0.5 * mo.n * m * math.log(2.0 * math.pi * sigma2_i)
                ll += -0.5 * mo.rss / sigma2_i

            p = (k - 1) + m * k + k

        if self.criterion == "aic":
            return ll - p

        # bic
        return ll - 0.5 * p * math.log(n_total)
