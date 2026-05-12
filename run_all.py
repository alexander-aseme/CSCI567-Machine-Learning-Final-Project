from experiments.run_synthetic import run as run_synth
from experiments.run_real import run as run_real

if __name__ == "__main__":
    for criterion in ("bic", "aic"):
        print(f"\n\n===== {criterion.upper()} =====")
        run_synth(criterion=criterion)
        run_real(criterion=criterion)