"""Command line: peersearch <stage> [--config configs/default.yaml] [--iteration N] [--only a,b]"""

from __future__ import annotations

import argparse
import logging
import os

from peersearch.config import load_config

STAGES = ["prepare", "embed", "analyze", "eval-encoders", "eval-indexes", "comovement", "report", "serve", "all",
          "judged-run", "judge", "judged-eval", "scale", "significance"]


def main(argv=None):
    ap = argparse.ArgumentParser("peersearch")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=os.environ.get("PEERSEARCH_CONFIG", "configs/default.yaml"))
    ap.add_argument("--iteration", type=int, default=None, help="run only specs of this iteration")
    ap.add_argument("--only", default=None, help="comma-separated spec names")
    ap.add_argument("--force", action="store_true", help="eval-indexes: redo already evaluated pairs")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config)
    only = a.only.split(",") if a.only else None

    from peersearch import pipeline as pl

    if a.stage in ("prepare", "all"):
        pl.prepare(cfg)
    if a.stage in ("embed", "all"):
        pl.embed(cfg, a.iteration, only)
    if a.stage in ("analyze", "all"):
        pl.analyze(cfg, only)
    if a.stage in ("eval-encoders", "all"):
        pl.evaluate_encoders(cfg, a.iteration, only)
    if a.stage in ("eval-indexes", "all"):
        pl.evaluate_indexes(cfg, a.iteration, only, a.force)
    if a.stage == "comovement":
        pl.comovement_stage(cfg)
    if a.stage in ("judged-run", "judge", "judged-eval"):
        from peersearch import judged

        {"judged-run": judged.judged_run, "judge": judged.judge, "judged-eval": judged.judged_eval}[a.stage](cfg)
    if a.stage in ("scale", "significance"):
        from peersearch import scale

        (scale.scale_stage if a.stage == "scale" else scale.significance_stage)(cfg)
    if a.stage in ("report", "all"):
        from peersearch.report import build_report

        print("report ->", build_report(cfg))
    if a.stage == "serve":
        import uvicorn

        os.environ["PEERSEARCH_CONFIG"] = a.config
        uvicorn.run("peersearch.api.app:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
