

#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path
import statistics

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18


IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_classifier(checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    classes = checkpoint["classes"]

    if isinstance(classes, dict):
        classes = sorted(classes, key=classes.get)

    classes = list(classes)

    model = resnet18(
        weights=None,
        num_classes=len(classes)
    )

    state = checkpoint["model_state_dict"]

    if state and all(k.startswith("module.") for k in state):
        state = {
            k.removeprefix("module."): v
            for k, v in state.items()
        }

    model.load_state_dict(state)
    model.eval()
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model, classes


def calculate_metrics(sr_path, hr_path):

    with Image.open(sr_path) as image:
        sr = np.asarray(
            image.convert("RGB"), dtype=np.float32
        ) / 255.0

    with Image.open(hr_path) as image:
        hr = np.asarray(
            image.convert("RGB"), dtype=np.float32
        ) / 255.0

    if sr.shape != hr.shape:
        raise ValueError(
            f"Image dimensions differ: {sr_path} and {hr_path}"
        )

    mse = np.mean((sr - hr) ** 2)

    psnr = (
        float("inf") if mse == 0
        else -10.0 * np.log10(mse)
    )

    ssim = structural_similarity(
        hr,
        sr,
        data_range=1.0,
        channel_axis=-1
    )

    return float(psnr), float(ssim)


def make_transform():

    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])


class ReconstructionDataset(Dataset):

    def __init__(
        self,
        test_root,
        reconstruction_root,
        class_to_idx,
        transform
    ):

        self.samples = []
        self.transform = transform

        hr_files = sorted(
            p for p in test_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not hr_files:
            raise RuntimeError(
                f"No HR test images found in {test_root}"
            )

        for hr_path in hr_files:

            relative = hr_path.relative_to(test_root)
            class_name = relative.parts[0]

            if class_name not in class_to_idx:
                raise ValueError(
                    f"Unknown class: {class_name}"
                )

            sr_path = reconstruction_root / relative

            if not sr_path.is_file():
                raise FileNotFoundError(
                    f"Missing SR image: {sr_path}"
                )

            psnr, ssim = calculate_metrics(
                sr_path, hr_path
            )

            self.samples.append((
                sr_path,
                class_to_idx[class_name],
                str(relative),
                psnr,
                ssim
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label, relative, psnr, ssim = (
            self.samples[index]
        )

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, label, relative, psnr, ssim


@torch.inference_mode()
def evaluate_model(
    classifier,
    loader,
    device,
    num_classes
):

    labels = []
    predictions = []
    psnr_values = []
    ssim_values = []
    image_results = []

    for images, targets, paths, psnr, ssim in loader:

        images = images.to(device)

        logits = classifier(images)
        predicted = logits.argmax(dim=1).cpu().tolist()

        target_list = targets.tolist()

        labels.extend(target_list)
        predictions.extend(predicted)

        psnr_values.extend(psnr.tolist())
        ssim_values.extend(ssim.tolist())

        for i, path in enumerate(paths):
            image_results.append({
                "image": path,
                "true_class": target_list[i],
                "predicted_class": predicted[i],
                "correct": int(
                    target_list[i] == predicted[i]
                ),
                "psnr_db": psnr[i].item(),
                "ssim": ssim[i].item()
            })

    accuracy = accuracy_score(
        labels, predictions
    ) * 100.0

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    ) * 100.0

    return {
        "psnr_db": statistics.mean(psnr_values),
        "ssim": statistics.mean(ssim_values),
        "accuracy_pct": accuracy,
        "macro_f1_pct": macro_f1,
        "num_images": len(labels)
    }, image_results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/edsr_data")
    )

    parser.add_argument(
        "--classifier",
        type=Path,
        default=Path(
            "weights/resnet18_ucmerced_x1_best.pth"
        )
    )

    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("outputs/x4_semantic_sweep")
    )

    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=[0, 10, 50, 70, 100]
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    args = parser.parse_args()

    device = get_device()

    print("=" * 70)
    print("LW-EDSR x4 SEMANTIC WEIGHT EVALUATION")
    print("=" * 70)
    print("Device:", device)

    test_root = args.data_dir / "x1" / "test"

    if not args.classifier.is_file():
        raise FileNotFoundError(args.classifier)

    classifier, classes = load_classifier(
        args.classifier, device
    )

    class_to_idx = {
        name: index
        for index, name in enumerate(classes)
    }

    transform = make_transform()

    summary = []
    all_image_results = []

    for weight in args.weights:

        experiment = (
            args.experiment_root /
            f"x4_lambda_{weight:g}"
        )

        reconstruction_root = (
            experiment / "reconstructions" / "test"
        )

        checkpoint = experiment / "best_model.pth"

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing model checkpoint: {checkpoint}"
            )

        if not reconstruction_root.is_dir():
            raise FileNotFoundError(
                f"Missing reconstructed images: "
                f"{reconstruction_root}"
            )

        print("\n" + "-" * 70)
        print(f"Semantic weight: {weight:g}")
        print("Reconstruction:", reconstruction_root)

        dataset = ReconstructionDataset(
            test_root,
            reconstruction_root,
            class_to_idx,
            transform
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers
        )

        metrics, image_results = evaluate_model(
            classifier,
            loader,
            device,
            len(classes)
        )

        metrics["semantic_weight"] = weight

        summary.append(metrics)

        for row in image_results:
            row["semantic_weight"] = weight
            all_image_results.append(row)

        print(
            f"PSNR       : {metrics['psnr_db']:.4f} dB"
        )
        print(
            f"SSIM       : {metrics['ssim']:.6f}"
        )
        print(
            f"Accuracy   : {metrics['accuracy_pct']:.2f}%"
        )
        print(
            f"Macro-F1   : {metrics['macro_f1_pct']:.2f}%"
        )
        print(
            f"Images     : {metrics['num_images']}"
        )

    # Save aggregate results.

    output_dir = args.experiment_root
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "x4_semantic_summary.csv"

    fields = [
        "semantic_weight",
        "psnr_db",
        "ssim",
        "accuracy_pct",
        "macro_f1_pct",
        "num_images"
    ]

    with summary_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(summary)

    # Save per-image results.

    image_path = output_dir / "x4_semantic_per_image.csv"

    with image_path.open("w", newline="") as file:

        fields = [
            "semantic_weight",
            "image",
            "true_class",
            "predicted_class",
            "correct",
            "psnr_db",
            "ssim"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(all_image_results)

    # Print final comparison table.

    print("\n")
    print("=" * 100)
    print("FINAL x4 SEMANTIC WEIGHT COMPARISON")
    print("=" * 100)

    print(
        f"{'Weight':<12}"
        f"{'PSNR (dB)':<18}"
        f"{'SSIM':<16}"
        f"{'Accuracy (%)':<20}"
        f"{'Macro-F1 (%)':<18}"
    )

    print("-" * 100)

    for row in summary:

        print(
            f"{row['semantic_weight']:<12g}"
            f"{row['psnr_db']:<18.4f}"
            f"{row['ssim']:<16.6f}"
            f"{row['accuracy_pct']:<20.2f}"
            f"{row['macro_f1_pct']:<18.2f}"
        )

    print("=" * 100)

    print("\nSaved files:")
    print(summary_path)
    print(image_path)


if __name__ == "__main__":
    main()
