"""Experiment logging: every run goes to an append-only jsonl (source of truth for the report)
and, if available, to MLflow."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)


def mlflow_key(k: str) -> str:
    """MLflow forbids '@' in names: ndcg@10 -> ndcg_at_10."""
    return k.replace("@", "_at_")


class Tracker:
    def __init__(self, cfg: dict, results_dir: Path):
        self.results_dir = results_dir
        mcfg = cfg.get("mlflow", {})
        self.enabled = bool(mcfg.get("enabled", True))
        self.experiment = mcfg.get("experiment", "10k-peer-search")
        if self.enabled:
            try:
                import mlflow

                mlflow.set_tracking_uri(mcfg.get("tracking_uri", "file:./mlruns"))
                mlflow.set_experiment(self.experiment)
                self.mlflow = mlflow
            except Exception as e:  # noqa: BLE001
                log.warning("MLflow disabled: %s", e)
                self.enabled = False

    def log(self, table: str, run_name: str, params: dict, metrics: dict, tags: dict | None = None,
            artifacts: list[Path] | None = None):
        rec = {"table": table, "run": run_name, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
               **{f"param.{k}": v for k, v in params.items()}, **metrics, **(tags or {})}
        with open(self.results_dir / f"{table}.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if self.enabled:
            try:
                with self.mlflow.start_run(run_name=run_name):
                    self.mlflow.set_tags({"table": table, **{k: str(v) for k, v in (tags or {}).items()}})
                    self.mlflow.log_params({mlflow_key(k): str(v)[:250] for k, v in params.items()})
                    self.mlflow.log_metrics({mlflow_key(k): float(v) for k, v in metrics.items()
                                             if isinstance(v, (int, float)) and v == v})
                    for a in artifacts or []:
                        if Path(a).exists():
                            self.mlflow.log_artifact(str(a))
            except Exception as e:  # noqa: BLE001  never let tracking kill an experiment
                log.warning("MLflow logging failed (%s); run kept in jsonl", e)
        log.info("[%s] %s %s", table, run_name,
                 {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
