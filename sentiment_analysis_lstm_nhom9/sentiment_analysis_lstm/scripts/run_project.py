"""Điều phối toàn bộ pipeline bằng một lệnh.

    python scripts/run_project.py smoke            # kiểm tra nhanh trên dữ liệu mẫu giả (không cần tải IMDb)
    python scripts/run_project.py data             # tải IMDb + audit/EDA
    python scripts/run_project.py train --models lstm gru bilstm
    python scripts/run_project.py evaluate --models baseline lstm gru bilstm
    python scripts/run_project.py report
    python scripts/run_project.py all              # data -> baseline -> train -> evaluate -> report
    python scripts/run_project.py tensorboard      # xem log huấn luyện tại http://localhost:6006
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NEURAL = ["lstm", "gru", "bilstm", "glove"]


def run(*cmd: str) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def step_data(raw: str, limit=None) -> None:
    run("-m", "src.data.download", "--dest", str(Path(raw).parent))
    extra = ["--limit-per-class", str(limit)] if limit else []
    run("scripts/run_data_audit.py", "--root", raw, *extra)


def step_train(models, raw=None, extra=()):
    for m in models:
        cmd = ["-m", "src.train", "--config", f"configs/{m}.yaml", *extra]
        if raw:
            cmd += ["--raw-dir", raw]
        run(*cmd)


def step_evaluate(models, raw=None, limit=None):
    for m in models:
        cmd = ["-m", "src.evaluate", "--model", m]
        if raw:
            cmd += ["--raw-dir", raw]
        if limit:
            cmd += ["--limit-per-class", str(limit)]
        run(*cmd)


def step_smoke() -> None:
    """Dữ liệu GIẢ trong thư mục tạm: chỉ kiểm tra code chạy thông, không ghi vào reports/ chính."""
    from src.data.sample_data import make_sample_imdb

    with tempfile.TemporaryDirectory() as tmp:
        raw = str(make_sample_imdb(Path(tmp) / "aclImdb", per_class=100))
        run("scripts/run_data_audit.py", "--root", raw, "--out", str(Path(tmp) / "audit"),
            "--limit-per-class", "100")
        run("-m", "src.train", "--config", "configs/smoke.yaml", "--raw-dir", raw)
        run("-m", "src.evaluate", "--model", "smoke", "--raw-dir", raw, "--reports-dir", "reports/smoke_tests")
    print("\n[smoke] OK - kết quả smoke nằm ở reports/smoke_tests/smoke (dữ liệu giả, không dùng để báo cáo).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the sentiment-analysis project pipeline")
    ap.add_argument("step", choices=["smoke", "data", "train", "evaluate", "report", "all", "tensorboard"])
    ap.add_argument("--models", nargs="+", default=["lstm"], choices=NEURAL + ["baseline"])
    ap.add_argument("--raw-dir", default="data/raw/aclImdb")
    ap.add_argument("--limit-per-class", type=int, default=None, help="chạy trên subset")
    args = ap.parse_args(argv)
    try:
        if args.step == "smoke":
            step_smoke()
        elif args.step == "data":
            step_data(args.raw_dir, args.limit_per_class)
        elif args.step == "train":
            extra = ["--limit-per-class", str(args.limit_per_class)] if args.limit_per_class else []
            step_train([m for m in args.models if m != "baseline"], args.raw_dir, extra)
            if "baseline" in args.models:
                run("-m", "src.models.baseline", "--raw-dir", args.raw_dir,
                    *(["--limit-per-class", str(args.limit_per_class)] if args.limit_per_class else []))
        elif args.step == "evaluate":
            step_evaluate(args.models, args.raw_dir, args.limit_per_class)
        elif args.step == "report":
            run("scripts/generate_reports.py")
        elif args.step == "tensorboard":
            run("-m", "tensorboard.main", "--logdir", "runs")
        else:  # all
            step_data(args.raw_dir, args.limit_per_class)
            run("-m", "src.models.baseline", "--raw-dir", args.raw_dir)
            step_train(["lstm", "gru", "bilstm"], args.raw_dir)
            step_evaluate(["lstm", "gru", "bilstm"], args.raw_dir)
            run("scripts/generate_reports.py")
    except subprocess.CalledProcessError as exc:
        print(f"[run_project] step failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
