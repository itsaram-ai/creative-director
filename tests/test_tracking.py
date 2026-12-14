import pytest

from evals import run_evals

mlflow = pytest.importorskip("mlflow")


def test_offline_eval_logs_to_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("CD_MLFLOW_EXPERIMENT", "test")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    assert run_evals.main(["--offline", "--limit", "2", "--mlflow"]) == 0
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name("test")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["pass_rate"] == 1.0
    assert runs[0].data.params["prompt_writer"] == "writer_v3"
