"""Dự đoán cảm xúc cho một review (CLI).

    python -m src.predict --model lstm --text "A wonderful, moving film!"
"""

import argparse
import json
from typing import Optional

from .demo.predict_service import PredictService


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Predict the sentiment of one review")
    ap.add_argument("--model", default="lstm", help="lstm | gru | bilstm | lstm_adam | lstm_sgd | lstm_rmsprop | gru_adam | gru_sgd | gru_rmsprop")
    ap.add_argument("--checkpoint", default=None, help="mặc định models/<model>/best.pt")
    ap.add_argument("--text", required=True)
    args = ap.parse_args(argv)
    service = PredictService.from_checkpoint(args.checkpoint or f"models/{args.model}/best.pt")
    result = service.predict(args.text)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
