"""CLI evaluasi model YOLO.

Contoh:
    python evaluate.py
    python evaluate.py --weights runs/detect/train-2/weights/best.pt \
        --data /home/adikyo/RTI/bisindo/bisindo.yaml
"""

from __future__ import annotations

import argparse

import config
from signlang.metrics import evaluate_model, print_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi model Sign Language")
    parser.add_argument("--weights", default=str(config.WEIGHTS))
    parser.add_argument("--data", default=str(config.DATA_YAML))
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate_model(
        weights=args.weights,
        data=args.data,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        plots=not args.no_plots,
    )
    print_evaluation(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
