"""Face-image clustering with memory-efficient Fuzzy C-Means.

Install: pip install numpy opencv-python matplotlib
Run: python faceclustering.py --dataset Dataset --clusters 3
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_dataset(directory: Path, size: tuple[int, int] = (32, 32)):
    """Load grayscale images and normalized float32 feature vectors."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ Dataset: {directory}")
    if len(size) != 2 or any(x <= 0 for x in size):
        raise ValueError("size ต้องเป็น (width, height) ที่มากกว่า 0")

    pictures, filenames, features = [], [], []
    for image_path in sorted(directory.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_TYPES:
            continue
        picture = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if picture is None:
            print(f"คำเตือน: อ่านภาพไม่ได้ ข้าม {image_path.name}")
            continue
        resized = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        pictures.append(picture)
        filenames.append(image_path.name)
        features.append(resized.reshape(-1).astype(np.float32) / 255.0)

    if not features:
        raise FileNotFoundError(f"ไม่พบไฟล์ภาพที่อ่านได้ใน {directory}")
    return pictures, filenames, np.stack(features)


def fuzzy_c_means(
    data: np.ndarray,
    clusters: int,
    fuzziness: float = 2.0,
    tolerance: float = 1e-5,
    max_iterations: int = 300,
    seed: int = 42,
):
    """Return (centers, memberships) using a vectorized FCM update.

    Distance is computed via dot products, avoiding an N x C x D array.
    Exact matches to centers get equal membership among matching centers.
    """
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("data ต้องเป็นอาร์เรย์ 2 มิติที่ไม่ว่าง")
    if not np.isfinite(x).all():
        raise ValueError("data มี NaN หรือ Infinity")
    if not isinstance(clusters, (int, np.integer)) or not 1 <= clusters <= len(x):
        raise ValueError("clusters ต้องอยู่ระหว่าง 1 ถึงจำนวนภาพ")
    if not np.isfinite(fuzziness) or fuzziness <= 1:
        raise ValueError("fuzziness ต้องมากกว่า 1")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance ต้องมากกว่า 0")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations ต้องมากกว่า 0")

    if clusters == 1:
        return x.mean(axis=0, keepdims=True), np.ones((len(x), 1), dtype=np.float64)

    rng = np.random.default_rng(seed)
    membership = rng.random((len(x), clusters))
    membership /= membership.sum(axis=1, keepdims=True)
    x_norm2 = np.einsum("ij,ij->i", x, x)[:, None]
    exponent = -1.0 / (fuzziness - 1.0)  # squared distances

    def calculate_centers(u: np.ndarray) -> np.ndarray:
        weights = u ** fuzziness
        denom = weights.sum(axis=0)
        centers = np.empty((clusters, x.shape[1]), dtype=np.float64)
        active = denom > 1e-300
        if active.any():
            centers[active] = (weights[:, active].T @ x) / denom[active, None]
        if (~active).any():
            # Avoid NaNs when a cluster receives essentially zero weight.
            centers[~active] = x.mean(axis=0)
        return centers

    for _ in range(max_iterations):
        centers = calculate_centers(membership)
        # O(N*C) auxiliary memory rather than O(N*C*D).
        dist2 = x_norm2 + np.einsum("ij,ij->i", centers, centers)[None, :] - 2.0 * (x @ centers.T)
        np.maximum(dist2, 0.0, out=dist2)
        # Dot-product distance can suffer cancellation near exact matches.
        # Recompute potentially zero distances directly to distinguish them.
        near_zero = dist2 <= 1e-12 * np.maximum(x_norm2, 1.0)
        if near_zero.any():
            rr, cc = np.nonzero(near_zero)
            delta = x[rr] - centers[cc]
            dist2[rr, cc] = np.einsum("ij,ij->i", delta, delta)

        exact = dist2 == 0.0
        exact_rows = exact.any(axis=1)
        updated = np.empty_like(membership)
        if exact_rows.any():
            exact_matches = exact[exact_rows]
            updated[exact_rows] = exact_matches / exact_matches.sum(axis=1, keepdims=True)

        ordinary_rows = ~exact_rows
        if ordinary_rows.any():
            d = dist2[ordinary_rows]
            # Log-sum-exp style normalization avoids power overflow/underflow.
            log_w = exponent * np.log(d)
            log_w -= log_w.max(axis=1, keepdims=True)
            w = np.exp(log_w)
            updated[ordinary_rows] = w / w.sum(axis=1, keepdims=True)

        change = np.max(np.abs(updated - membership))
        membership = updated
        if change < tolerance:
            break
    else:
        print(f"คำเตือน: ยังไม่ converged ภายใน {max_iterations} รอบ")

    # Return centers consistent with the final membership (not the previous step).
    return calculate_centers(membership), membership


def show_results(
    images, filenames, labels, cluster_count: int,
    save_path: Path | None = None, show: bool = True, max_preview: int = 60,
    membership: np.ndarray | None = None,
):
    if not images:
        raise ValueError("ไม่มีภาพสำหรับแสดงผล")
    if max_preview < 1:
        raise ValueError("max_preview ต้องมากกว่า 0")
    if len(filenames) != len(images) or len(labels) != len(images):
        raise ValueError("จำนวนภาพ ชื่อไฟล์ และ labels ต้องเท่ากัน")
    if cluster_count < 1:
        raise ValueError("cluster_count ต้องมากกว่า 0")
    if membership is not None and membership.shape != (len(images), cluster_count):
        raise ValueError("ขนาด membership ไม่ตรงกับจำนวนภาพและคลัสเตอร์")

    groups = [[] for _ in range(cluster_count)]
    for index, label in enumerate(labels):
        group = int(label)
        if not 0 <= group < cluster_count:
            raise ValueError(f"label ต้องอยู่ระหว่าง 0 ถึง {cluster_count - 1}")
        groups[group].append(index)
    for group in groups:
        group.sort(key=lambda index: filenames[index].casefold())

    selected = [[] for _ in groups]
    remaining = max_preview
    depth = 0
    while remaining:
        added = False
        for group_index, group in enumerate(groups):
            if depth < len(group):
                selected[group_index].append(group[depth])
                remaining -= 1
                added = True
                if remaining == 0:
                    break
        if not added:
            break
        depth += 1

    print("\nสมาชิกในแต่ละ Cluster:")
    for group_index, group in enumerate(groups):
        print(f"\nCluster {group_index + 1} ({len(group)} คน)")
        for index in group:
            print(f"  - {filenames[index]}")

    columns = min(cluster_count, 3)
    panel_rows = (cluster_count + columns - 1) // columns
    panel_heights = []
    for row in range(panel_rows):
        first_group = row * columns
        last_group = min(first_group + columns, cluster_count)
        image_rows = max(
            1,
            max((len(selected[group]) + 1) // 2 for group in range(first_group, last_group)),
        )
        panel_heights.append(0.5 + image_rows * 2.6)

    figure = plt.figure(figsize=(columns * 5, sum(panel_heights)))
    outer_grid = figure.add_gridspec(
        panel_rows, columns, height_ratios=panel_heights, hspace=0.18, wspace=0.16
    )
    header_colors = plt.get_cmap("Pastel1")
    for group_index in range(cluster_count):
        panel_row, panel_column = divmod(group_index, columns)
        group_grid_rows = max(1, (len(selected[group_index]) + 1) // 2)
        group_grid = outer_grid[panel_row, panel_column].subgridspec(
            group_grid_rows + 1, 2, height_ratios=[0.35] + [1] * group_grid_rows,
            hspace=0.48, wspace=0.15,
        )

        header = figure.add_subplot(group_grid[0, :])
        header.set_facecolor(header_colors(group_index % 9))
        header.text(
            0.5, 0.5, f"Cluster {group_index + 1}  |  {len(groups[group_index])} members",
            ha="center", va="center", fontsize=12, fontweight="bold",
        )
        header.set_xticks([])
        header.set_yticks([])
        for spine in header.spines.values():
            spine.set_visible(False)

        for position, image_index in enumerate(selected[group_index]):
            axis = figure.add_subplot(
                group_grid[1 + position // 2, position % 2]
            )
            axis.imshow(images[image_index], cmap="gray", vmin=0, vmax=255)
            axis.set_title(filenames[image_index], fontsize=8, wrap=True, pad=3)
            axis.set_xticks([])
            axis.set_yticks([])
            if membership is not None:
                score = float(membership[image_index, group_index])
                axis.set_xlabel(f"Membership {score:.1%}", fontsize=8, labelpad=2)
            for spine in axis.spines.values():
                spine.set_color("#cccccc")

        for position in range(len(selected[group_index]), group_grid_rows * 2):
            empty_axis = figure.add_subplot(
                group_grid[1 + position // 2, position % 2]
            )
            empty_axis.axis("off")

    figure.suptitle("Face Image Clusters", fontsize=16, fontweight="bold", y=0.98)
    figure.subplots_adjust(left=0.025, right=0.975, bottom=0.025, top=0.93)
    if len(images) > max_preview:
        print(f"แสดงตัวอย่าง {max_preview}/{len(images)} ภาพ; รายชื่อทั้งหมดแสดงในคอนโซลและ CSV")
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=150, bbox_inches="tight")
        print(f"บันทึกกราฟ: {target}")
    if show:
        plt.show()
    plt.close(figure)


def export_assignments(path: Path, filenames, membership: np.ndarray) -> None:
    """Export each image label and per-cluster membership to UTF-8 CSV."""
    if len(filenames) != len(membership):
        raise ValueError("จำนวนชื่อภาพไม่ตรงกับ membership")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["filename", "cluster", "confidence",
                         *[f"membership_{i + 1}" for i in range(membership.shape[1])]])
        order = sorted(
            range(len(filenames)),
            key=lambda index: (int(np.argmax(membership[index])), filenames[index].casefold()),
        )
        for index in order:
            filename = filenames[index]
            probabilities = membership[index]
            label = int(np.argmax(probabilities))
            writer.writerow([filename, label + 1, f"{probabilities[label]:.8f}",
                             *[f"{value:.8f}" for value in probabilities]])


def main():
    parser = argparse.ArgumentParser(description="Cluster face images using Fuzzy C-Means")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "Dataset")
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--fuzziness", type=float, default=2.0)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--csv", type=Path, help="Save cluster assignments to CSV")
    parser.add_argument("--max-preview", type=int, default=60, help="Maximum images in montage")
    parser.add_argument("--save", type=Path, help="Save montage image (PNG, etc.)")
    parser.add_argument("--no-show", action="store_true", help="Do not open a plot window")
    args = parser.parse_args()

    images, filenames, data = read_dataset(args.dataset, (args.width, args.height))
    centers, membership = fuzzy_c_means(
        data, clusters=args.clusters, seed=args.seed, max_iterations=args.max_iterations,
        fuzziness=args.fuzziness, tolerance=args.tolerance
    )
    labels = np.argmax(membership, axis=1)
    print(f"ภาพทั้งหมด {len(images)} ภาพ, {len(centers)} กลุ่ม")
    if args.csv is not None:
        export_assignments(args.csv, filenames, membership)
        print(f"บันทึกผล CSV: {args.csv}")
    if args.save is not None or not args.no_show:
        show_results(images, filenames, labels, args.clusters, args.save,
                     show=not args.no_show, max_preview=args.max_preview,
                     membership=membership)


if __name__ == "__main__":
    main()
