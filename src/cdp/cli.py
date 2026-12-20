"""Command line entry point for reproducible CDP experiments."""

import argparse
import json
import signal
import sys
from pathlib import Path

import yaml

from . import __version__
from .experiments.comparison import compare, run_path
from .experiments.configuration import load_config
from .experiments.datasets import prepare_reference
from .experiments.runner import (
    current_status,
    refresh_report,
    resume_batch,
    resume_run,
    run_experiment,
)
from .experiments.storage import read_json, storage_root


def parser():
    cli = argparse.ArgumentParser(prog="cdp", description=__doc__)
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    cli.add_argument("--root", type=Path, help="Storage root (default CDP_HOME)")
    cmd = cli.add_subparsers(dest="command", required=True)
    prep = cmd.add_parser("prepare-data", help="Acquire and validate pinned inputs")
    prep.add_argument("--reference", type=Path, help="Existing detached reference checkout")
    run = cmd.add_parser("run", help="Run a YAML experiment")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument(
        "--dry-run", action="store_true", help="Validate settings and estimate disk only"
    )
    cmd.add_parser("list", help="List all runs")
    for name, description in (
        ("status", "Show run state, checkpoint positions and errors"),
        ("resume", "Continue one fit or all incomplete members of a batch"),
        ("report", "Print a saved run report"),
    ):
        command = cmd.add_parser(name, help=description)
        command.add_argument("run_id", metavar="RUN_OR_BATCH_ID" if name == "resume" else "RUN_ID")
        if name == "report":
            command.add_argument(
                "--refresh",
                action="store_true",
                help="Regenerate the saved report, scores and figures using the installed code",
            )
    cmd.add_parser("compare", help="Write a comparison of two completed fits").add_argument(
        "run_ids", nargs=2
    )
    return cli


def _notice(key, batch):
    print(f"Batch {key}", flush=True)
    for run_id in batch["run_ids"]:
        print(run_id, flush=True)
    for item in batch["excluded"]:
        print(
            f"Excluded {item['dataset_id']} — {', '.join(item['errors'])}",
            file=sys.stderr,
            flush=True,
        )


def _batch_exit(directory):
    result = read_json(directory / "summary.json")
    print(directory / "report.md")
    incomplete = [row for row in result["runs"] if row["status"] != "completed"]
    for row in incomplete:
        print(row["run_id"], row["status"], row.get("error") or "", file=sys.stderr)
    return int(not result["runs"] or bool(incomplete))


def command(args):
    home = storage_root(args.root)
    if args.command == "prepare-data":
        records = prepare_reference(home, args.reference)
        excluded = [r for r in records.values() if not r["valid"]]
        print(f"{len(records) - len(excluded)} valid, {len(excluded)} excluded")
        for item in excluded:
            print(item["dataset_id"], *item["errors"])
    elif args.command == "run":
        cfg = load_config(args.config)
        print(
            f"Planned fits {len(cfg.sizes) * len(cfg.replicates)}, estimated disk {cfg.disk_estimate() / 2**20:.2f} MiB"
        )
        if args.dry_run:
            return 0
        directory = run_experiment(cfg, home, progress=_notice)
        return _batch_exit(directory)
    elif args.command == "list":
        for path in sorted((home / "runs").glob("run-*/status.json")):
            status = current_status(path.parent)
            print(path.parent.name, status["status"], *status.get("iterations", []))
    elif args.command == "compare":
        print(compare(home, args.run_ids))
    elif args.command == "resume" and args.run_id.startswith("batch-"):
        resume_batch(home, args.run_id)
        return _batch_exit(home / "comparisons" / args.run_id)
    else:
        folder = run_path(home, args.run_id)
        if args.command == "status":
            print(json.dumps(current_status(folder), indent=2))
        elif args.command == "resume":
            status = resume_run(home, args.run_id)
            print(json.dumps(status, indent=2))
            return int(status["status"] != "completed")
        else:
            if args.refresh:
                refresh_report(home, args.run_id)
            print((folder / "report.md").read_text())
    return 0


def _terminate(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None):
    args = parser().parse_args(argv)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        return command(args)
    except KeyboardInterrupt:
        print("Interrupted. Use cdp resume with a recorded run or batch ID.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"cdp: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
