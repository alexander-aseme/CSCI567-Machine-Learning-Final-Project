# X-means Project Scaffold

This project implements and extends the X-means clustering algorithm from Pelleg & Moore (2000), with a focus on relaxing the spherical covariance assumption and comparing different model selection criteria.

## What is included
- `src/xmeans.py`: X-means implementation with support for multiple variance models and criteria
- `src/gmm_baselines.py`: GMM baseline with BIC/AIC model selection
- `src/data.py`: synthetic and real dataset helpers
- `src/metrics.py`: clustering evaluation metrics (silhouette, ARI, NMI)
- `experiments/run_synthetic.py`: synthetic experiments and visualization
- `experiments/run_real.py`: real dataset experiments
- `run_all.py`: runs all experiments (BIC, AIC, MDL)

## Setup on Mac
```bash
cd path/to/xmeans_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m experiments.run_synthetic
python -m experiments.run_real
```

## Notes
- The baseline X-means here uses sklearn KMeans for the K-means subroutine.
- It supports two variance modes:
  - `shared`: one spherical variance shared across clusters
  - `per_cluster`: one spherical variance per cluster
- GMM baselines use `sklearn.mixture.GaussianMixture`.
