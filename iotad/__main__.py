"""Command line: python -m iotad {simulate,detect,evaluate,benchmark,serve} ..."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .evaluate import evaluate
from .pipeline import DETECTORS, detect, make_detector
from .simulate import simulate


def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=False)
    df["is_anomaly"] = df["is_anomaly"].astype(str).str.lower() == "true"
    return df


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="iotad", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="write a synthetic sensor CSV")
    s.add_argument("--out", default="out/sensors.csv")
    s.add_argument("--devices", type=int, default=3)
    s.add_argument("--days", type=int, default=28)
    s.add_argument("--seed", type=int, default=42)

    d = sub.add_parser("detect", help="score and flag every series")
    d.add_argument("--data", default="out/sensors.csv")
    d.add_argument("--detector", choices=sorted(DETECTORS), default="ensemble")
    d.add_argument("--out", default="out/flagged.csv")

    e = sub.add_parser("evaluate", help="compare flags with the labels")
    e.add_argument("--flagged", default="out/flagged.csv")

    b = sub.add_parser("benchmark", help="compare all detectors over several seeds")
    b.add_argument("--seeds", type=int, default=5)
    b.add_argument("--write", action="store_true", help="write docs/results.md")

    v = sub.add_parser("serve", help="run the Flask dashboard over a flagged CSV")
    v.add_argument("--flagged", default="out/flagged.csv")
    v.add_argument("--port", type=int, default=5000)

    args = p.parse_args(argv)
    from pathlib import Path

    if args.command == "simulate":
        df = simulate(n_devices=args.devices, days=args.days, seed=args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df)} readings, {df['is_anomaly'].sum()} anomalous, to {args.out}")
    elif args.command == "detect":
        out = detect(_read(args.data), make_detector(args.detector))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)
        print(f"{args.detector}: flagged {int(out['flag'].sum())} of {len(out)} readings -> {args.out}")
    elif args.command == "evaluate":
        df = _read(args.flagged)
        df["flag"] = df["flag"].astype(str).str.lower() == "true"
        print(json.dumps(evaluate(df), indent=2))
    elif args.command == "benchmark":
        from .benchmark import benchmark, to_markdown

        md = to_markdown(benchmark(seeds=range(1, args.seeds + 1)))
        if args.write:
            out = Path(__file__).resolve().parent.parent / "docs" / "results.md"
            out.parent.mkdir(exist_ok=True)
            out.write_text(md, encoding="utf-8")
            print(f"wrote {out}")
        print(md)
    elif args.command == "serve":
        from .dashboard import create_app

        df = _read(args.flagged)
        df["flag"] = df["flag"].astype(str).str.lower() == "true"
        create_app(df).run(port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
