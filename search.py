"""第9章　探索値をHydraの基準設定に重ねる。"""
import hydra
import mlflow
import optuna
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf
from optuna.trial import TrialState

from track import record, restore


def objective(trial, base):
    lr = trial.suggest_float("lr", 0.0005, 0.005, log=True)
    cfg = OmegaConf.merge(base, {"lr": lr})
    run_id, score = record(cfg)
    trial.set_user_attr("run_id", run_id)
    mlflow.MlflowClient().set_tag(
        run_id, "trial_number", str(trial.number)
    )
    return score


@hydra.main(version_base=None, config_path=".",
            config_name="config")
def main(base):
    mlflow.set_experiment("fashion")
    with mlflow.start_run(run_name="search") as parent:
        sampler = optuna.samplers.TPESampler(
            seed=17, n_startup_trials=2
        )
        study = optuna.create_study(
            direction="maximize", sampler=sampler,
            study_name=parent.info.run_id,
        )
        study.optimize(
            lambda t: objective(t, base), n_trials=4, n_jobs=1
        )
        done = study.get_trials(states=(TrialState.COMPLETE,))
        if not done:
            raise RuntimeError("No completed trials")
        source = study.best_trial.user_attrs["run_id"]
        cfg = restore(source)
        path = to_absolute_path("best.yaml")
        OmegaConf.save(cfg, path, resolve=True)
        mlflow.log_artifact(path)
        mlflow.set_tag("best_run_id", source)
        _, replay = record(cfg, parent=source)
        print("best", source, study.best_value, "replay", replay)


if __name__ == "__main__":
    main()
