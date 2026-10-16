import argparse
import json
from pathlib import Path

from .engine import analyze, collect


def main():
    parser = argparse.ArgumentParser(description="Frozen-policy branching pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("collect")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--resume", action="store_true")
    report = sub.add_parser("analyze")
    report.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "analyze":
        result = analyze(args.output)
    else:
        config = json.loads(Path(args.config).read_text())
        if config["backend"] == "fixture":
            from .fixture_backend import FixtureBackend
            backend = FixtureBackend()
        elif config["backend"] == "robomimic":
            from .robomimic_backend import RobomimicBackend
            backend = RobomimicBackend(config["checkpoint"], device=config.get("device", "cpu"))
        elif config["backend"] == "diffusion":
            from .diffusion_backend import DiffusionBackend
            backend = DiffusionBackend(config["checkpoint"], config["upstream"], config["env_metadata"],
                                       device=config.get("device", "cpu"), difficulty=config.get("difficulty"))
        else:
            raise ValueError("Unknown backend")
        try:
            result = collect(backend, config, args.output, resume=args.resume)
        finally:
            backend.close()
    print(json.dumps(result, indent=2, allow_nan=False))
