"""第8章　小さな関数で探索と再開を試す。"""
import optuna
from optuna.trial import TrialState


def objective(trial):
    x = trial.suggest_int("x", -4, 6)
    return (x - 2) ** 2 + 1


def main():
    study = optuna.create_study(
        study_name="parabola-v1",
        storage="sqlite:///practice-study.db",
        direction="minimize",
        sampler=optuna.samplers.RandomSampler(),
        load_if_exists=True,
    )
    if not study.trials:
        for x in (-2, 5, 2):
            study.enqueue_trial({"x": x})
    study.optimize(objective, n_trials=3)
    done = study.get_trials(states=(TrialState.COMPLETE,))
    for t in done:
        print(t.number, t.params["x"], t.value)
    if done:
        print("best", study.best_params, study.best_value)


if __name__ == "__main__":
    main()
