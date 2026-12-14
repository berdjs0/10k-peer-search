"""Load every logged run from data/results/*.jsonl into MLflow (e.g. after enabling MLflow later).

    python scripts/backfill_mlflow.py [configs/default.yaml]
    make mlflow-ui    # http://localhost:5000
"""

import json
import sys
from pathlib import Path

import mlflow

from peersearch.config import Paths, load_config
from peersearch.tracking import mlflow_key

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml")
m = cfg.get("mlflow", {})
mlflow.set_tracking_uri(m.get("tracking_uri", "sqlite:///mlflow.db"))
mlflow.set_experiment(m.get("experiment", "10k-peer-search"))
res = Paths(cfg).results
n = 0
for f in sorted(Path(res).glob("*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        params = {mlflow_key(k[6:]): str(v)[:250] for k, v in r.items() if k.startswith("param.")}
        metrics = {mlflow_key(k): float(v) for k, v in r.items()
                   if not k.startswith("param.") and isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
        tags = {"table": r["table"], "logged_at": r.get("ts", ""), "iteration": str(r.get("iteration", ""))}
        with mlflow.start_run(run_name=r["run"]):
            mlflow.set_tags(tags)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
        n += 1
print(f"backfilled {n} runs into {mlflow.get_tracking_uri()}")
