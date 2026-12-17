"""Generate synthetic automotive metal washer/gasket dataset for OpenVision-Lite.

Outputs under workspace/datasets/demo_part/:
- train/good/   : 20 normal 256x256 images
- test/good/    : 5 normal 256x256 images
- test/defect/  : 5 defective 256x256 images (scratches, pits, or edge chips)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _make_base_washer(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    """Create a realistic synthetic metallic circular washer image (BGR, uint8)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # Slight position jitter to simulate fixture tolerance on a production line
    cx = size * 0.5 + float(rng.uniform(-3.0, 3.0))
    cy = size * 0.5 + float(rng.uniform(-3.0, 3.0))
    r_outer = size * 0.37 + float(rng.uniform(-1.0, 1.0))
    r_inner = size * 0.16 + float(rng.uniform(-0.8, 0.8))

    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dy, dx)

    # Dark matte conveyor background
    bg = np.full((size, size), 32.0, dtype=np.float32)
    bg_grad_x = float(rng.uniform(-6.0, 6.0)) * (xx / size - 0.5)
    bg_grad_y = float(rng.uniform(-6.0, 6.0)) * (yy / size - 0.5)
    img = bg + bg_grad_x + bg_grad_y

    # Brushed metal ring mask
    ring_mask = (dist <= r_outer) & (dist >= r_inner)

    # Concentric machining grooves + subtle directional lighting gradient
    light_angle = float(rng.uniform(-0.35, 0.35))
    light_grad = 18.0 * (
        np.cos(light_angle) * (dx / size) + np.sin(light_angle) * (dy / size)
    )
    radial_tex = 5.5 * np.sin(dist * 0.95 + float(rng.uniform(0, 2 * np.pi)))
    anisotropic = 7.0 * np.cos(2.0 * angle + float(rng.uniform(-0.2, 0.2)))
    metal_base = 178.0 + float(rng.uniform(-6.0, 6.0))
    metal_val = metal_base + light_grad + radial_tex + anisotropic

    img[ring_mask] = metal_val[ring_mask]

    # Subtle chamfer highlights along outer and inner edges
    outer_edge = np.abs(dist - r_outer) <= 2.2
    inner_edge = np.abs(dist - r_inner) <= 2.0
    img[outer_edge] = np.clip(img[outer_edge] - 28.0, 0, 255)
    img[inner_edge] = np.clip(img[inner_edge] - 24.0, 0, 255)

    # Inner bore shadow
    bore_mask = dist < (r_inner - 1.5)
    img[bore_mask] = 24.0 + bg_grad_x[bore_mask] * 0.5

    # Camera sensor Gaussian noise
    noise = rng.normal(0.0, 3.2, size=(size, size)).astype(np.float32)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)

    # Convert to 3-channel BGR with slight cool metallic tint
    bgr = cv2.merge(
        [
            np.clip(img.astype(np.int16) + 4, 0, 255).astype(np.uint8),
            img,
            np.clip(img.astype(np.int16) - 3, 0, 255).astype(np.uint8),
        ]
    )
    # Slight optical blur to match industrial lens MTF
    bgr = cv2.GaussianBlur(bgr, (3, 3), 0.6)
    return bgr


def _add_defect(img: np.ndarray, defect_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Inject obvious scratches, pits, or dark stains onto the metallic ring."""
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2

    defect_type = defect_idx % 3
    if defect_type == 0:
        # Deep dark scratch across the ring
        angle = float(rng.uniform(0, 2 * np.pi))
        r1 = float(rng.uniform(w * 0.19, w * 0.24))
        r2 = float(rng.uniform(w * 0.31, w * 0.35))
        p1 = (int(cx + r1 * np.cos(angle)), int(cy + r1 * np.sin(angle)))
        p2 = (
            int(cx + r2 * np.cos(angle + 0.38)),
            int(cy + r2 * np.sin(angle + 0.38)),
        )
        cv2.line(out, p1, p2, (20, 20, 25), thickness=4, lineType=cv2.LINE_AA)
        cv2.line(out, (p1[0] + 2, p1[1] + 2), (p2[0] + 2, p2[1] + 2), (240, 240, 245), thickness=1, lineType=cv2.LINE_AA)
    elif defect_type == 1:
        # Bright gouge + dark pit cluster on ring surface
        angle = float(rng.uniform(0, 2 * np.pi))
        r = float(rng.uniform(w * 0.23, w * 0.31))
        px = int(cx + r * np.cos(angle))
        py = int(cy + r * np.sin(angle))
        cv2.circle(out, (px, py), 9, (18, 18, 22), -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (px + 10, py - 6), 5, (245, 245, 250), -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (px - 8, py + 7), 4, (25, 25, 30), -1, lineType=cv2.LINE_AA)
    else:
        # Multi-segment bright/dark scuff + dent
        angle = float(rng.uniform(0, 2 * np.pi))
        r = float(rng.uniform(w * 0.22, w * 0.30))
        px = int(cx + r * np.cos(angle))
        py = int(cy + r * np.sin(angle))
        cv2.ellipse(
            out,
            (px, py),
            (14, 6),
            float(np.degrees(angle)),
            0,
            360,
            (15, 18, 24),
            -1,
            lineType=cv2.LINE_AA,
        )
        cv2.line(
            out,
            (px - 14, py - 8),
            (px + 16, py + 10),
            (250, 250, 255),
            thickness=3,
            lineType=cv2.LINE_AA,
        )
    return out


def generate_dataset(
    output_root: Path,
    train_good: int = 20,
    test_good: int = 5,
    test_defect: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Generate the full demo_part dataset and return counts per split."""
    rng = np.random.default_rng(seed)
    dirs = {
        "train_good": output_root / "train" / "good",
        "test_good": output_root / "test" / "good",
        "test_defect": output_root / "test" / "defect",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for old_file in d.glob("*.png"):
            old_file.unlink()

    for i in range(train_good):
        img = _make_base_washer(rng)
        cv2.imwrite(str(dirs["train_good"] / f"good_{i:03d}.png"), img)

    for i in range(test_good):
        img = _make_base_washer(rng)
        cv2.imwrite(str(dirs["test_good"] / f"test_good_{i:03d}.png"), img)

    for i in range(test_defect):
        img = _make_base_washer(rng)
        img = _add_defect(img, i, rng)
        cv2.imwrite(str(dirs["test_defect"] / f"defect_{i:03d}.png"), img)

    return {
        "train_good": train_good,
        "test_good": test_good,
        "test_defect": test_defect,
        "total": train_good + test_good + test_defect,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    default_out = project_root / "workspace" / "datasets" / "demo_part"

    parser = argparse.ArgumentParser(description="Generate synthetic automotive washer dataset.")
    parser.add_argument("--out", type=Path, default=default_out, help="Output dataset root directory")
    parser.add_argument("--train-good", type=int, default=20)
    parser.add_argument("--test-good", type=int, default=5)
    parser.add_argument("--test-defect", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = generate_dataset(
        output_root=args.out,
        train_good=args.train_good,
        test_good=args.test_good,
        test_defect=args.test_defect,
        seed=args.seed,
    )
    print(f"Generated dataset at: {args.out}")
    print(
        f"  train/good: {counts['train_good']}, "
        f"test/good: {counts['test_good']}, "
        f"test/defect: {counts['test_defect']} "
        f"(total: {counts['total']})"
    )


if __name__ == "__main__":
    main()
