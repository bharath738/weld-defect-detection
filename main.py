"""
Weld Defect Detection — Entry Point
Usage:
  python main.py --mode train
  python main.py --mode evaluate
  python main.py --mode predict --image path/to/image.png
"""

import argparse
from src.train import train
from src.evaluate import evaluate
from src.predict import predict


def main():
    parser = argparse.ArgumentParser(description="Weld Defect Detection")
    parser.add_argument("--mode", choices=["train", "evaluate", "predict"], required=True)
    parser.add_argument("--image", type=str, help="Image path for predict mode")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default="models/best_model.h5")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.config)
    elif args.mode == "evaluate":
        evaluate(args.model, args.config)
    elif args.mode == "predict":
        if not args.image:
            raise ValueError("--image required for predict mode")
        predict(args.image, args.model, args.config)


if __name__ == "__main__":
    main()
