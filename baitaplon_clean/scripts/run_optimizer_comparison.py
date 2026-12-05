"""Chạy toàn bộ thí nghiệm so sánh LSTM vs GRU qua 3 Optimizer (Adam, SGD+Momentum, RMSprop).

    python scripts/run_optimizer_comparison.py
    python scripts/run_optimizer_comparison.py --epochs 10
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    ("lstm_adam", "configs/lstm_adam.yaml"),
    ("lstm_sgd", "configs/lstm_sgd.yaml"),
    ("lstm_rmsprop", "configs/lstm_rmsprop.yaml"),
    ("gru_adam", "configs/gru_adam.yaml"),
    ("gru_sgd", "configs/gru_sgd.yaml"),
    ("gru_rmsprop", "configs/gru_rmsprop.yaml"),
]


def run(*args: str) -> None:
    cmd = [sys.executable, *args]
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run LSTM vs GRU across Adam, SGD+Momentum, RMSprop.")
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs for all 6 runs")
    ap.add_argument("--raw-dir", default=None, help="Override aclImdb path")
    args = ap.parse_args(argv)

    for name, cfg_path in CONFIGS:
        train_args = ["-m", "src.train", "--config", cfg_path]
        if args.epochs:
            train_args.extend(["--epochs", str(args.epochs)])
        if args.raw_dir:
            train_args.extend(["--raw-dir", args.raw_dir])
        run(*train_args)

        eval_args = ["-m", "src.evaluate", "--model", name]
        if args.raw_dir:
            eval_args.extend(["--raw-dir", args.raw_dir])
        run(*eval_args)

    run("scripts/generate_reports.py")
    if (ROOT / "scripts" / "build_pro_report.py").exists():
        run("scripts/build_pro_report.py")
    print("\n[optimizer_comparison] HOAN TAT 6 MO HINH (LSTM & GRU x Adam/SGD/RMSprop).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
