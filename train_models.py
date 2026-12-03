
from pathlib import Path
import argparse
import shutil
import multiprocessing
import torch

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["product", "shelf"],
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    args = parser.parse_args()

    if args.model == "product":

        dataset = ROOT / "combined_dataset" / "data.yaml"

        output_name = "product_best.pt"

    else:

        dataset = ROOT / "shelf_dataset" / "data.yaml"

        output_name = "shelf_best.pt"

    if not dataset.exists():

        raise FileNotFoundError(dataset)

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Training model:", args.model)
    print("Dataset:", dataset)
    print("Device:", device)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    model = YOLO("yolov8n.pt")

    model.train(

        data=str(dataset),

        epochs=args.epochs,

        imgsz=args.imgsz,

        batch=args.batch,

        device=device,

        workers=0,

        optimizer="auto",

        patience=10,

        pretrained=True,

        amp=device != "cpu",

        cache=False,

        plots=True,

        val=True,

        save=True,

        save_period=5,

        seed=42,

        project=str(ROOT / "training"),

        name=args.model,

        exist_ok=False

    )

    best = Path(model.trainer.best)

    models_dir = ROOT / "models"

    models_dir.mkdir(exist_ok=True)

    destination = models_dir / output_name

    if best.exists():

        shutil.copy2(best, destination)

        print("\nTraining completed successfully!")

        print("Model saved to:", destination)

    else:

        print("Error: best.pt was not generated.")


if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()
