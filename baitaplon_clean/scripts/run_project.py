"""Chạy trọn bộ project từ gốc repo (không cần tải/cài thủ công rải rác).

    python scripts/run_project.py smoke            # kiểm tra nhanh trên dữ liệu mẫu giả (không cần tải IMDb)
    python scripts/run_project.py data             # tải IMDb + chạy Data Audit + EDA
    python scripts/run_project.py train            # train baseline + lstm + gru + bilstm + các optimizer
    python scripts/run_project.py optimizers       # chỉ chạy 6 thử nghiệm LSTM/GRU x (Adam, SGD+Momentum, RMSprop)
    python scripts/run_project.py evaluate         # đánh giá các model đã train trên tập test 25.000 mẫu
    python scripts/run_project.py report           # sinh lại reports/data_audit/data_report.html & final_report.*
    python scripts/run_project.py all              # data -> train -> evaluate -> report
    python scripts/run_project.py tensorboard      # bật TensorBoard xem loss/accuracy trong runs/
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEURAL = ["lstm", "gru", "bilstm"]
OPTIMIZER_RUNS = ["lstm_adam", "lstm_sgd", "lstm_rmsprop", "gru_adam", "gru_sgd", "gru_rmsprop"]


def run(*args: str) -> None:
    cmd = [sys.executable, *args]
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def step_data() -> None:
    run("-m", "src.data.download", "--dest", "data/raw")
    run("scripts/run_data_audit.py", "--root", "data/raw/aclImdb")


def step_train() -> None:
    run("-m", "src.models.baseline", "--config", "configs/baseline.yaml")
    for m in [*NEURAL, *OPTIMIZER_RUNS]:
        run("-m", "src.train", "--config", f"configs/{m}.yaml")


def step_optimizers() -> None:
    run("scripts/run_optimizer_comparison.py")


def step_evaluate() -> None:
    if (ROOT / "models" / "baseline" / "model.joblib").exists():
        run("-m", "src.evaluate", "--model", "baseline")
    for m in [*NEURAL, *OPTIMIZER_RUNS]:
        if (ROOT / "models" / m / "best.pt").exists():
            run("-m", "src.evaluate", "--model", m)


def step_report() -> None:
    run("scripts/generate_reports.py")
    if (ROOT / "scripts" / "build_pro_report.py").exists():
        run("scripts/build_pro_report.py")


def step_smoke() -> None:
    sys.path.insert(0, str(ROOT))
    from src.data.sample_data import make_sample_imdb  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="imdb_smoke_") as tmp:
        raw = str(make_sample_imdb(Path(tmp) / "aclImdb", per_class=40, seed=42))
        run("scripts/run_data_audit.py", "--root", raw, "--out", "reports/smoke_tests/data_audit")
        run("-m", "src.models.baseline", "--config", "configs/baseline.yaml",
            "--raw-dir", raw, "--limit-per-class", "40")
        run("-m", "src.train", "--config", "configs/smoke.yaml", "--raw-dir", raw)
        run("-m", "src.evaluate", "--model", "smoke", "--raw-dir", raw, "--reports-dir", "reports/smoke_tests")
    print("\n[smoke] OK - kết quả smoke nằm ở reports/smoke_tests/smoke (dữ liệu giả, không dùng để báo cáo).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Project runner")
    ap.add_argument("step", choices=["smoke", "data", "train", "optimizers", "evaluate", "report", "all", "tensorboard"])
    args = ap.parse_args(argv)
    try:
        if args.step == "smoke":
            step_smoke()
        elif args.step == "data":
            step_data()
        elif args.step == "train":
            step_train()
        elif args.step == "optimizers":
            step_optimizers()
        elif args.step == "evaluate":
            step_evaluate()
        elif args.step == "report":
            step_report()
        elif args.step == "all":
            step_data()
            step_train()
            step_evaluate()
            step_report()
        elif args.step == "tensorboard":
            run("-m", "tensorboard.main", "--logdir", "runs")
    except subprocess.CalledProcessError as exc:
        print(f"\n[run_project] stopped: command failed with code {exc.returncode}", file=sys.stderr)
        return exc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
