from pathlib import Path
from collections import Counter
import yaml

ROOT = Path(__file__).resolve().parent

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".webp", ".bmp"
}

dataset_files = []

# Find original dataset
original = ROOT / "dataset" / "data.yaml"

if original.exists():
    dataset_files.append(original)

# Find all additional datasets
additional = ROOT / "additional_datasets"

if additional.exists():
    dataset_files.extend(
        sorted(additional.rglob("data.yaml"))
    )

report = []


def log(message=""):
    print(message)
    report.append(str(message))


log("=" * 65)
log("SHELFSENSE AI - DATASET INSPECTION")
log("=" * 65)

log(f"Total datasets found: {len(dataset_files)}")

total_images = 0
total_annotations = 0

for index, yaml_file in enumerate(dataset_files, 1):

    log("\n" + "=" * 65)

    log(f"DATASET {index}: {yaml_file.parent.name}")

    log("=" * 65)

    with open(yaml_file, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data.get("names", [])

    if isinstance(names, list):
        names = dict(enumerate(names))
    else:
        names = {
            int(key): value
            for key, value in names.items()
        }

    log(f"Number of classes: {len(names)}")

    log("\nCLASS NAMES:")

    for class_id, name in names.items():
        log(f"  {class_id}: {name}")

    class_counts = Counter()

    dataset_images = 0
    dataset_annotations = 0

    box_count = 0
    polygon_count = 0
    invalid_count = 0

    log("\nSPLIT INFORMATION:")

    for split in ["train", "valid", "val", "test"]:

        image_dir = yaml_file.parent / split / "images"

        label_dir = yaml_file.parent / split / "labels"

        if not image_dir.exists():
            continue

        images = [
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        split_annotations = 0
        empty_labels = 0
        missing_labels = 0

        for image in images:

            relative = image.relative_to(image_dir)

            label = (
                label_dir / relative
            ).with_suffix(".txt")

            if not label.exists():
                missing_labels += 1
                continue

            lines = label.read_text(
                encoding="utf-8"
            ).splitlines()

            lines = [
                line.strip()
                for line in lines
                if line.strip()
            ]

            if not lines:
                empty_labels += 1

            for line in lines:

                parts = line.split()

                try:
                    class_id = int(parts[0])

                    coordinates = [
                        float(value)
                        for value in parts[1:]
                    ]

                    if class_id not in names:
                        invalid_count += 1
                        continue

                    if len(parts) == 5:
                        box_count += 1

                    elif (
                        len(parts) >= 7
                        and len(parts) % 2 == 1
                    ):
                        polygon_count += 1

                    else:
                        invalid_count += 1
                        continue

                    class_counts[class_id] += 1
                    split_annotations += 1

                except (ValueError, IndexError):
                    invalid_count += 1

        dataset_images += len(images)
        dataset_annotations += split_annotations

        log(f"\n  {split.upper()}:")

        log(f"    Images: {len(images)}")

        log(f"    Annotations: {split_annotations}")

        log(f"    Empty labels: {empty_labels}")

        log(f"    Missing labels: {missing_labels}")

    log("\nANNOTATIONS PER CLASS:")

    for class_id, name in names.items():

        count = class_counts[class_id]

        log(f"  {name}: {count}")

    log("\nANNOTATION FORMATS:")

    log(f"  Bounding boxes: {box_count}")

    log(f"  Segmentation polygons: {polygon_count}")

    log(f"  Invalid annotations: {invalid_count}")

    log("\nDATASET SUMMARY:")

    log(f"  Total images: {dataset_images}")

    log(f"  Total annotations: {dataset_annotations}")

    total_images += dataset_images
    total_annotations += dataset_annotations


log("\n" + "=" * 65)

log("FINAL SUMMARY")

log("=" * 65)

log(f"Total datasets: {len(dataset_files)}")

log(f"Total images: {total_images}")

log(f"Total annotations: {total_annotations}")

log("\nInspection completed successfully.")

report_path = ROOT / "dataset_report.txt"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nReport saved to: {report_path}")