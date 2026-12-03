
"""Evaluate the trained ShelfSense AI retail detection model."""

import argparse
import multiprocessing
from pathlib import Path

import torch
from ultralytics import YOLO


def main():

    base_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="ShelfSense AI - Model Evaluation"
    )

    parser.add_argument("data")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=4)

    args = parser.parse_args()

    dataset_path = Path(args.data).resolve()
    model_path = base_dir / "models" / "best.pt"

    # Check dataset
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # Check trained model
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    # Check GPU availability
    device = args.device

    if device != "cpu" and not torch.cuda.is_available():
        print("CUDA unavailable. Switching to CPU.")
        device = "cpu"

    print("\n========================================")
    print("      SHELFSENSE AI - MODEL EVALUATION")
    print("========================================")

    print(f"Model   : {model_path}")
    print(f"Dataset : {dataset_path}")
    print(f"Device  : {device}")

    if device != "cpu":
        print(f"GPU     : {torch.cuda.get_device_name(0)}")
        print(f"CUDA    : {torch.version.cuda}")

    print("========================================\n")

    # Load trained model
    model = YOLO(str(model_path))

    # Evaluate on test dataset
    results = model.val(
        data=str(dataset_path),
        split="test",
        imgsz=640,
        batch=args.batch,
        device=device,
        workers=0,
        plots=True,
        verbose=True,
        project=str(base_dir / "evaluation"),
        name="retail_test",
        exist_ok=False
    )

    # Extract evaluation metrics
    precision = float(results.box.mp)
    recall = float(results.box.mr)
    map50 = float(results.box.map50)
    map5095 = float(results.box.map)

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    print("\n========================================")
    print("       FINAL MODEL PERFORMANCE")
    print("========================================")

    print(f"Precision   : {precision * 100:.2f}%")
    print(f"Recall      : {recall * 100:.2f}%")
    print(f"mAP50       : {map50 * 100:.2f}%")
    print(f"mAP50-95    : {map5095 * 100:.2f}%")
    print(f"F1 Score*   : {f1_score * 100:.2f}%")

    print("\n*F1 calculated from mean precision and recall.")
    print(f"Results saved in: {results.save_dir}")

    print("========================================")
    print("     EVALUATION COMPLETED SUCCESSFULLY")
    print("========================================\n")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
