"""OpenCV, NumPy, and Pillow leaf image processing pipeline for SmartAgri AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class ProcessedImageResult:
    """Container for intermediate and visual outputs of leaf image processing."""

    rgb_resized: np.ndarray
    rgb_denoised: np.ndarray
    hsv: np.ndarray
    leaf_mask: np.ndarray
    green_mask: np.ndarray
    yellow_mask: np.ndarray
    brown_mask: np.ndarray
    segmented_overlay: np.ndarray
    original_width: int
    original_height: int


def validate_and_load_rgb(image_path: str | Path) -> tuple[np.ndarray, int, int]:
    """Validate an image file with Pillow and return an RGB uint8 array plus original dimensions."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            width, height = img.size
            if width < 32 or height < 32:
                raise ValueError(
                    f"Image resolution ({width}x{height}) is too small. Minimum supported is 32x32."
                )
            rgb = np.array(img, dtype=np.uint8)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    return rgb, width, height


def process_leaf_image(
    image_path: str | Path,
    target_size: tuple[int, int] = (256, 256),
) -> ProcessedImageResult:
    """Run the standardized preprocessing, noise reduction, HSV conversion, and color segmentation.

    This exact pipeline is shared between offline training and live prediction so extracted
    numerical features remain consistent.
    """
    rgb, orig_w, orig_h = validate_and_load_rgb(image_path)
    rgb_resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)

    # Mild edge-preserving noise reduction before HSV segmentation and GLCM
    rgb_denoised = cv2.GaussianBlur(rgb_resized, (5, 5), 0)
    hsv = cv2.cvtColor(rgb_denoised, cv2.COLOR_RGB2HSV)

    # Leaf foreground mask: separate foliage from plain/bright/dark backgrounds
    # Combine saturation thresholding + Otsu thresholding on inverted green-excess / grayscale
    gray = cv2.cvtColor(rgb_denoised, cv2.COLOR_RGB2GRAY)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Otsu threshold on saturation helps isolate colored plant tissue from neutral gray/white backgrounds
    _, sat_otsu = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Also retain dark necrotic/brown regions that have moderate saturation or non-white intensity
    color_fg = ((sat >= 22) & (val >= 20) & (val <= 245)).astype(np.uint8) * 255
    # Green-excess index (2G - R - B) highlights healthy/stressed leaf structure
    r_f = rgb_denoised[:, :, 0].astype(np.int16)
    g_f = rgb_denoised[:, :, 1].astype(np.int16)
    b_f = rgb_denoised[:, :, 2].astype(np.int16)
    exg = np.clip(2 * g_f - r_f - b_f, 0, 255).astype(np.uint8)
    _, exg_otsu = cv2.threshold(exg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    raw_mask = cv2.bitwise_or(cv2.bitwise_and(sat_otsu, color_fg), exg_otsu)
    # Exclude pure near-black borders (common in segmented/padded images)
    non_black = ((gray > 10) | (sat > 25)).astype(np.uint8) * 255
    leaf_mask = cv2.bitwise_and(raw_mask, non_black)

    # Morphological opening & closing to remove speckle noise and fill small interior holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Fallback: if background segmentation yields almost nothing (<1.5% pixels), use non-white/non-black mask
    if np.count_nonzero(leaf_mask) < 0.015 * leaf_mask.size:
        leaf_mask = color_fg

    # HSV Color Region Segmentation (OpenCV Hue range is 0..179)
    # Green foliage: H in [33, 95], S >= 28, V >= 25
    green_mask = cv2.inRange(hsv, np.array([33, 28, 25]), np.array([95, 255, 255]))
    # Yellow / chlorosis: H in [18, 32], S >= 35, V >= 40
    yellow_mask = cv2.inRange(hsv, np.array([18, 35, 40]), np.array([32, 255, 255]))
    # Brown / necrotic spots: H in [0, 17] or [165, 179] with lower value/moderate saturation
    brown_low = cv2.inRange(hsv, np.array([0, 25, 20]), np.array([17, 255, 210]))
    brown_high = cv2.inRange(hsv, np.array([165, 25, 20]), np.array([179, 255, 210]))
    brown_mask = cv2.bitwise_or(brown_low, brown_high)

    # Restrict color region masks to foreground leaf mask when leaf_mask has enough coverage
    if np.count_nonzero(leaf_mask) > 0:
        green_mask = cv2.bitwise_and(green_mask, leaf_mask)
        yellow_mask = cv2.bitwise_and(yellow_mask, leaf_mask)
        brown_mask = cv2.bitwise_and(brown_mask, leaf_mask)

    # Build visual color-segmented overlay for UI & report display
    segmented_overlay = np.zeros_like(rgb_resized)
    # Dim background slightly using masked original
    bg_dim = (rgb_resized * 0.25).astype(np.uint8)
    segmented_overlay[:] = bg_dim
    # Paint leaf foreground with subtle original texture, then color-code regions
    leaf_bool = leaf_mask > 0
    segmented_overlay[leaf_bool] = (rgb_resized[leaf_bool] * 0.55).astype(np.uint8)
    segmented_overlay[green_mask > 0] = [46, 160, 67]     # Healthy green highlight
    segmented_overlay[yellow_mask > 0] = [234, 179, 8]    # Yellow chlorosis highlight
    segmented_overlay[brown_mask > 0] = [180, 83, 45]     # Brown lesion highlight

    # Draw largest detected leaf contour outline in crisp white/cyan for visual clarity
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 50:
            cv2.drawContours(segmented_overlay, [largest], -1, (220, 255, 230), 2)

    return ProcessedImageResult(
        rgb_resized=rgb_resized,
        rgb_denoised=rgb_denoised,
        hsv=hsv,
        leaf_mask=leaf_mask,
        green_mask=green_mask,
        yellow_mask=yellow_mask,
        brown_mask=brown_mask,
        segmented_overlay=segmented_overlay,
        original_width=orig_w,
        original_height=orig_h,
    )


def save_processing_artifacts(
    result: ProcessedImageResult,
    output_dir: str | Path,
    stem: str,
) -> dict[str, str]:
    """Save original resized, denoised/processed, and color-segmented images as PNGs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_name = f"{stem}_original.png"
    proc_name = f"{stem}_processed.png"
    seg_name = f"{stem}_segmented.png"

    # Processed visualization: leaf foreground isolated against dark slate background
    processed_vis = np.full_like(result.rgb_denoised, 18)
    mask_bool = result.leaf_mask > 0
    processed_vis[mask_bool] = result.rgb_denoised[mask_bool]

    Image.fromarray(result.rgb_resized).save(out_dir / orig_name)
    Image.fromarray(processed_vis).save(out_dir / proc_name)
    Image.fromarray(result.segmented_overlay).save(out_dir / seg_name)

    return {
        "original_image": orig_name,
        "processed_image": proc_name,
        "segmented_image": seg_name,
    }


def summarize_visual_quality(result: ProcessedImageResult) -> dict[str, Any]:
    """Compute basic leaf coverage diagnostics to detect blank or non-leaf uploads."""
    total_px = float(result.leaf_mask.size)
    leaf_px = float(np.count_nonzero(result.leaf_mask))
    green_px = float(np.count_nonzero(result.green_mask))
    yellow_px = float(np.count_nonzero(result.yellow_mask))
    brown_px = float(np.count_nonzero(result.brown_mask))
    plant_color_px = green_px + yellow_px + brown_px

    return {
        "original_resolution": f"{result.original_width}x{result.original_height}",
        "leaf_coverage_pct": round((leaf_px / total_px) * 100.0, 2),
        "plant_signal_pct": round((plant_color_px / total_px) * 100.0, 2),
    }
