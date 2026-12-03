
"""Fine-tune a retail SKU detector and export its best checkpoint."""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main():

    # Project directory
    base_dir = Path(__file__).resolve().parent

    # Training arguments
    parser = argparse.ArgumentParser(
        description="ShelfSense AI - YOLOv8 Training"
    )

    parser.add_argument('--data', required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', default='0')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--workers', type=int, default=2)

    args = parser.parse_args()

    # Verify dataset
    dataset = Path(args.data).resolve()

    if not dataset.is_file():
        parser.error(f'Dataset YAML not found: {dataset}')

    # Check GPU availability
    if args.device != 'cpu' and not torch.cuda.is_available():
        parser.error(
            "CUDA is not available. Use --device cpu "
            "or check your PyTorch installation."
        )

    print("\n========================================")
    print("       SHELFSENSE AI - MODEL TRAINING")
    print("========================================")

    print(f"Dataset    : {dataset}")
    print(f"Epochs     : {args.epochs}")
    print(f"Batch size : {args.batch}")
    print(f"Image size : {args.imgsz}")
    print(f"Device     : {args.device}")

    if args.device != 'cpu':
        print(f"GPU        : {torch.cuda.get_device_name(0)}")
        print(f"CUDA       : {torch.version.cuda}")

    print("========================================\n")

    # Load pretrained YOLOv8 Nano model
    model = YOLO('yolov8n.pt')

    # Start model training
    model.train(
        data=str(dataset),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,

        # Training optimization
        optimizer='auto',
        patience=10,
        amp=args.device != 'cpu',
        pretrained=True,
        cache=False,

        # Validation and performance graphs
        val=True,
        plots=True,

        # Checkpoint saving
        save=True,
        save_period=5,

        # Training output directory
        project=str(base_dir / 'training'),
        name='retail',
        exist_ok=False,

        verbose=True,
        seed=42
    )

    # Locate best trained model
    best_model = Path(model.trainer.best)

    if not best_model.is_file():
        raise FileNotFoundError(
            f"Best model checkpoint not found: {best_model}"
        )

    # Export trained model
    destination = base_dir / 'models' / 'best.pt'
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(best_model, destination)

    print("\n========================================")
    print("       TRAINING COMPLETED SUCCESSFULLY")
    print("========================================")
    print(f"Best model saved: {destination}")
    print(f"Training results: {model.trainer.save_dir}")
    print("========================================\n")

    # Release unused GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
