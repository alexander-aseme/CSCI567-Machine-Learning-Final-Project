from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def safe_silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if len(unique) < 2 or len(x) < len(unique):
        return float('nan')
    try:
        return float(silhouette_score(x, labels))
    except Exception:
        return float('nan')


def clustering_metrics(x: np.ndarray, y_true: np.ndarray | None, y_pred: np.ndarray) -> dict:
    out = {
        'silhouette': safe_silhouette_score(x, y_pred),
        'n_clusters': int(len(np.unique(y_pred))),
    }
    if y_true is not None:
        out['ari'] = float(adjusted_rand_score(y_true, y_pred))
        out['nmi'] = float(normalized_mutual_info_score(y_true, y_pred))
    return out
