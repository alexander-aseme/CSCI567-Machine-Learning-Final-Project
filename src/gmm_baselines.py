from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture


def _ic_score(model: GaussianMixture, x: np.ndarray, criterion: str) -> float:
    criterion = criterion.lower()
    if criterion == "bic":
        return float(model.bic(x))
    if criterion == "aic":
        return float(model.aic(x))
    raise ValueError("criterion must be one of {'bic', 'aic'}")


def select_gmm_by_information_criterion(
    x: np.ndarray,
    k_range: range,
    covariance_type: str = "full",
    criterion: str = "bic",
    random_state: int = 0,
):
    best_model = None
    best_score = float("inf")

    for k in k_range:
        model = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            n_init=5,
        )
        model.fit(x)
        score = _ic_score(model, x, criterion)
        if score < best_score:
            best_score = score
            best_model = model

    return best_model, best_score