
from pathlib import Path
from collections import Counter
import shutil
import hashlib
import math
import re
import yaml

ROOT = Path(__file__).resolve().parent

PRODUCT_OUTPUT = ROOT / "combined_dataset"
SHELF_OUTPUT = ROOT / "shelf_dataset"

PRODUCT_NAMES = {
    0: "Coca-Cola",
    1: "Pepsi",
    2: "Fanta",
    3: "Sprite"
}

SHELF_NAMES = {
    0: "empty_space",
    1: "occupied_product"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".webp", ".bmp"
}


def normalize(name):
    name = name.lower().strip()
    return re.sub(r"[^a-z0-9]+", " ", name).strip()


def product_class(name):

    name = normalize(name)

    # Exclude multipacks
    if "pack" in name:
        return None

    if re.search(r"\bx\s*[2-9]\d*\b", name):
        return None

    if (
        "coca cola" in name
        or "coco cola" in name
        or "coke" in name
    ):
        return 0

    if "pepsi" in name:
        return 1

    if "fanta" in name:
        return 2

    if "sprite" in name:
        return 3

    return None


def shelf_class(name):

    name = normalize(name)

    if name in ["empty", "missing", "empty space"]:
        return 0

    if name == "product":
        return 1

    return None


def convert_box(values):

    if not all(math.isfinite(v) for v in values):
        return None

    # Standard YOLO bounding box
    if len(values) == 4:

        x, y, w, h = values

        xmin = x - w / 2
        xmax = x + w / 2
        ymin = y - h / 2
        ymax = y + h / 2

    # Segmentation polygon
    elif len(values) >= 6 and len(values) % 2 == 0:

        xs = values[0::2]
        ys = values[1::2]

        xmin = min(xs)
        xmax = max(xs)
        ymin = min(ys)
        ymax = max(ys)

    else:
        return None

    xmin = max(0.0, xmin)
    ymin = max(0.0, ymin)

    xmax = min(1.0, xmax)
    ymax = min(1.0, ymax)

    width = xmax - xmin
    height = ymax - ymin

    if width <= 0 or height <= 0:
        return None

    x = (xmin + xmax) / 2
    y = (ymin + ymax) / 2

    return x, y, width, height


def create_folders(output):

    if output.exists():
        raise FileExistsError(
            f"{output} already exists. "
            "Rename it before running again."
        )

    for split in ["train", "valid", "test"]:

        (output / split / "images").mkdir(
            parents=True, exist_ok=True
        )

        (output / split / "labels").mkdir(
            parents=True, exist_ok=True
        )


def write_yaml(output, names):

    data = {
        "path": output.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(names),
        "names": names
    }

    if any((output / "test" / "images").iterdir()):
        data["test"] = "test/images"

    with open(
        output / "data.yaml",
        "w",
        encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            data,
            file,
            sort_keys=False
        )


def image_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def prepare(output, names, sources, mapper):

    create_folders(output)

    seen = set()
    image_counts = Counter()
    class_counts = Counter()
    skipped = Counter()

    # Process test and validation first to prevent
    # exact duplicates from entering training.
    split_order = [
        ("test", "test"),
        ("valid", "valid"),
        ("val", "valid"),
        ("train", "train")
    ]

    for source_split, target_split in split_order:

        for yaml_path in sources:

            source = yaml_path.parent

            with open(
                yaml_path, encoding="utf-8"
            ) as file:

                data = yaml.safe_load(file)

            old_names = data["names"]

            if isinstance(old_names, list):
                old_names = dict(enumerate(old_names))
            else:
                old_names = {
                    int(k): v
                    for k, v in old_names.items()
                }

            image_dir = source / source_split / "images"
            label_dir = source / source_split / "labels"

            if not image_dir.exists():
                continue

            print(
                f"Processing {source.name} "
                f"({source_split})"
            )

            for image in sorted(image_dir.rglob("*")):

                if not image.is_file():
                    continue

                if image.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                relative = image.relative_to(image_dir)

                label = (
                    label_dir / relative
                ).with_suffix(".txt")

                if not label.exists():

                    skipped["missing_labels"] += 1
                    continue

                lines = label.read_text(
                    encoding="utf-8"
                ).splitlines()

                new_labels = []
                current_counts = Counter()
                invalid = False

                for line in lines:

                    parts = line.split()

                    if not parts:
                        continue

                    try:

                        old_id = int(parts[0])

                        if old_id not in old_names:
                            invalid = True
                            break

                        new_id = mapper(old_names[old_id])

                        if new_id is None:
                            continue

                        coordinates = [
                            float(v) for v in parts[1:]
                        ]

                        box = convert_box(coordinates)

                        if box is None:
                            invalid = True
                            break

                        formatted = " ".join(
                            f"{v:.6f}" for v in box
                        )

                        new_labels.append(
                            f"{new_id} {formatted}"
                        )

                        current_counts[new_id] += 1

                    except (ValueError, IndexError):

                        invalid = True
                        break

                if invalid:

                    skipped["invalid_labels"] += 1
                    continue

                # Do not assume unlabelled images
                # are genuine empty shelves.
                if not new_labels:

                    skipped["no_target_annotations"] += 1
                    continue

                digest = image_hash(image)

                if digest in seen:

                    skipped["duplicates"] += 1
                    continue

                seen.add(digest)

                filename = digest + image.suffix.lower()

                destination = (
                    output
                    / target_split
                    / "images"
                    / filename
                )

                destination_label = (
                    output
                    / target_split
                    / "labels"
                    / (digest + ".txt")
                )

                shutil.copy2(image, destination)

                destination_label.write_text(
                    "\n".join(new_labels) + "\n",
                    encoding="utf-8"
                )

                image_counts[target_split] += 1

                for class_id, count in current_counts.items():

                    class_counts[
                        (target_split, class_id)
                    ] += count

    write_yaml(output, names)

    print("\n" + "=" * 60)
    print("DATASET:", output.name)
    print("=" * 60)

    for split in ["train", "valid", "test"]:

        print(f"\n{split.upper()}")

        print("Images:", image_counts[split])

        for class_id, name in names.items():

            print(
                name,
                ":",
                class_counts[(split, class_id)]
            )

    print("\nSkipped images:", dict(skipped))

    print("\nTotal images:", sum(image_counts.values()))

    print("YAML:", output / "data.yaml")


def main():

    all_sources = sorted(
        (ROOT / "additional_datasets").rglob("data.yaml")
    )

    original = ROOT / "dataset" / "data.yaml"

    if original.exists():
        all_sources.append(original)

    product_sources = []
    shelf_sources = []

    for source in all_sources:

        name = source.parent.name.lower()

        if (
            "empty shelf" in name
            or "empty shelves" in name
        ):

            shelf_sources.append(source)

        elif "coca cola bottle" in name:

            print(
                "Skipping manufacturing defect dataset:",
                source.parent.name
            )

        else:

            product_sources.append(source)

    if not product_sources or not shelf_sources:
        raise RuntimeError(
            "Required datasets were not found."
        )

    if PRODUCT_OUTPUT.exists() or SHELF_OUTPUT.exists():
        raise FileExistsError(
            "Rename existing generated dataset folders "
            "before running again."
        )

    print("\nPreparing product detection dataset...")

    prepare(
        PRODUCT_OUTPUT,
        PRODUCT_NAMES,
        product_sources,
        product_class
    )

    print("\nPreparing shelf detection dataset...")

    prepare(
        SHELF_OUTPUT,
        SHELF_NAMES,
        shelf_sources,
        shelf_class
    )

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
