"""Command line entry points. Heavy modules load only for the requested phase."""

import argparse
import logging
from pathlib import Path

from threadpoolctl import threadpool_limits

from .config import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Credit Risk Intelligence")
    parser.add_argument(
        "action",
        choices=["data", "eda", "baseline", "experiments", "tune", "train", "evaluate", "monitor"],
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--archive", type=Path, help="Previously downloaded original UCI archive")
    parser.add_argument("--incoming", type=Path, help="Incoming financial CSV for monitoring")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = config()
    with threadpool_limits(limits=cfg["workers"]):
        if args.action == "data":
            from .data import ingest

            result = ingest(cfg, args.archive)
            print(result["shape"], result["target"], result["sha256"])
        elif args.action == "eda":
            from .eda import eda

            eda(cfg)
        elif args.action == "baseline":
            from .experiments import baselines

            baselines(cfg, args.mode)
        elif args.action in ("experiments", "tune"):
            from .tuning import experiments, tune

            (experiments if args.action == "experiments" else tune)(cfg, args.mode)
        elif args.action == "train":
            from .experiments import cached_stage
            from .release import freeze

            if cached_stage(cfg, args.mode, "tuned") is None:
                from .tuning import tune

                tune(cfg, args.mode)
            print(freeze(cfg, args.mode)["version"])
        elif args.action == "evaluate":
            from .evaluation import evaluate

            print(evaluate(cfg))
        else:
            from .monitor import monitor

            print(monitor(cfg, args.incoming))


if __name__ == "__main__":
    main()
