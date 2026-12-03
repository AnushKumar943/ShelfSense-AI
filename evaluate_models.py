
from pathlib import Path
from multiprocessing import freeze_support
from ultralytics import YOLO
import torch
import argparse

ROOT = Path(__file__).resolve().parent


def evaluate(model_type):

    if model_type == "product":

        model_path = ROOT / "models" / "product_best.pt"

        dataset_path = (
            ROOT / "combined_dataset" / "data.yaml"
        )

    else:

        model_path = ROOT / "models" / "shelf_best.pt"

        dataset_path = (
            ROOT / "shelf_dataset" / "data.yaml"
        )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(model_path))

    print("\nEvaluating:", model_type)
    print("Device:", device)
    print("Classes:", model.names)

    results = model.val(

        data=str(dataset_path),

        split="test",

        imgsz=640,

        batch=4,

        device=device,

        workers=0,

        plots=True,

        verbose=True,

        project=str(ROOT / "evaluation"),

        name=model_type,

        exist_ok=False

    )

    precision = float(results.box.mp)
    recall = float(results.box.mr)

    map50 = float(results.box.map50)
    map5095 = float(results.box.map)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    print("\n" + "=" * 55)

    print("MODEL EVALUATION:", model_type.upper())

    print("=" * 55)

    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")
    print(f"mAP50     : {map50 * 100:.2f}%")
    print(f"mAP50-95  : {map5095 * 100:.2f}%")

    print("\nResults saved in:", results.save_dir)

    print("=" * 55)


if __name__ == "__main__":

    freeze_support()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["product", "shelf"],
        required=True
    )

    args = parser.parse_args()

    evaluate(args.model)
