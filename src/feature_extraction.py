"""Unified feature extraction (Color, GLCM Texture, Shape) for SmartAgri AI."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from src.image_processing import ProcessedImageResult, process_leaf_image

# Ordered list of all numerical features produced by extract_features_from_processed()
COLOR_FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "mean_h",
    "mean_s",
    "mean_v",
    "std_h",
    "std_s",
    "std_v",
    "green_pct",
    "yellow_pct",
    "brown_pct",
    "other_pct",
]

HIST_H_BINS = 8
HIST_S_BINS = 4
HIST_V_BINS = 4
HIST_FEATURE_NAMES = (
    [f"hist_h_{i}" for i in range(HIST_H_BINS)]
    + [f"hist_s_{i}" for i in range(HIST_S_BINS)]
    + [f"hist_v_{i}" for i in range(HIST_V_BINS)]
)

TEXTURE_FEATURE_NAMES = [
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "glcm_dissimilarity",
]

SHAPE_FEATURE_NAMES = [
    "leaf_area",
    "leaf_perimeter",
    "contour_area",
    "aspect_ratio",
    "solidity",
    "circularity",
]

FEATURE_NAMES = (
    COLOR_FEATURE_NAMES + HIST_FEATURE_NAMES + TEXTURE_FEATURE_NAMES + SHAPE_FEATURE_NAMES
)


def extract_features_from_processed(result: ProcessedImageResult) -> dict[str, float]:
    """Extract Color, HSV histogram, GLCM texture, and Shape features from ProcessedImageResult."""
    rgb = result.rgb_denoised
    hsv = result.hsv
    leaf_mask = result.leaf_mask

    leaf_bool = leaf_mask > 0
    leaf_count = int(np.count_nonzero(leaf_bool))

    # Use leaf pixels when reliably segmented; otherwise fall back to full image
    if leaf_count >= 100:
        rgb_pixels = rgb[leaf_bool]
        hsv_pixels = hsv[leaf_bool]
        denom = float(leaf_count)
    else:
        rgb_pixels = rgb.reshape(-1, 3)
        hsv_pixels = hsv.reshape(-1, 3)
        denom = float(rgb.shape[0] * rgb.shape[1])

    mean_rgb = rgb_pixels.mean(axis=0)
    std_rgb = rgb_pixels.std(axis=0)
    mean_hsv = hsv_pixels.mean(axis=0)
    std_hsv = hsv_pixels.std(axis=0)

    green_count = float(np.count_nonzero(result.green_mask))
    yellow_count = float(np.count_nonzero(result.yellow_mask))
    brown_count = float(np.count_nonzero(result.brown_mask))

    green_pct = (green_count / denom) * 100.0
    yellow_pct = (yellow_count / denom) * 100.0
    brown_pct = (brown_count / denom) * 100.0
    other_pct = max(0.0, 100.0 - (green_pct + yellow_pct + brown_pct))

    # Normalized HSV histograms over active pixels
    mask_arg = leaf_mask if leaf_count >= 100 else None
    hist_h = cv2.calcHist([hsv], [0], mask_arg, [HIST_H_BINS], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], mask_arg, [HIST_S_BINS], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], mask_arg, [HIST_V_BINS], [0, 256]).flatten()

    hist_h = hist_h / (hist_h.sum() + 1e-8)
    hist_s = hist_s / (hist_s.sum() + 1e-8)
    hist_v = hist_v / (hist_v.sum() + 1e-8)

    # GLCM Texture Features (quantize grayscale to 32 levels for speed & stability)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_q = (gray // 8).astype(np.uint8)  # 0..31
    glcm = graycomatrix(
        gray_q,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(graycoprops(glcm, "contrast").mean())
    glcm_homogeneity = float(graycoprops(glcm, "homogeneity").mean())
    glcm_energy = float(graycoprops(glcm, "energy").mean())
    glcm_correlation = float(graycoprops(glcm, "correlation").mean())
    glcm_dissimilarity = float(graycoprops(glcm, "dissimilarity").mean())

    # Shape Features from largest external contour of leaf mask
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_area = float(leaf_count)
    leaf_perimeter = 0.0
    contour_area = 0.0
    aspect_ratio = 1.0
    solidity = 0.0
    circularity = 0.0

    if contours:
        largest = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(largest))
        leaf_perimeter = float(cv2.arcLength(largest, True))
        if contour_area > 25.0:
            _, _, w, h = cv2.boundingRect(largest)
            aspect_ratio = float(w) / float(max(h, 1))
            hull = cv2.convexHull(largest)
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 0:
                solidity = contour_area / hull_area
            if leaf_perimeter > 0:
                circularity = (4.0 * np.pi * contour_area) / (leaf_perimeter**2)

    features: dict[str, float] = {
        "mean_r": float(mean_rgb[0]),
        "mean_g": float(mean_rgb[1]),
        "mean_b": float(mean_rgb[2]),
        "std_r": float(std_rgb[0]),
        "std_g": float(std_rgb[1]),
        "std_b": float(std_rgb[2]),
        "mean_h": float(mean_hsv[0]),
        "mean_s": float(mean_hsv[1]),
        "mean_v": float(mean_hsv[2]),
        "std_h": float(std_hsv[0]),
        "std_s": float(std_hsv[1]),
        "std_v": float(std_hsv[2]),
        "green_pct": float(green_pct),
        "yellow_pct": float(yellow_pct),
        "brown_pct": float(brown_pct),
        "other_pct": float(other_pct),
    }

    for i, val in enumerate(hist_h):
        features[f"hist_h_{i}"] = float(val)
    for i, val in enumerate(hist_s):
        features[f"hist_s_{i}"] = float(val)
    for i, val in enumerate(hist_v):
        features[f"hist_v_{i}"] = float(val)

    features.update(
        {
            "glcm_contrast": glcm_contrast,
            "glcm_homogeneity": glcm_homogeneity,
            "glcm_energy": glcm_energy,
            "glcm_correlation": glcm_correlation,
            "glcm_dissimilarity": glcm_dissimilarity,
            "leaf_area": leaf_area,
            "leaf_perimeter": leaf_perimeter,
            "contour_area": contour_area,
            "aspect_ratio": aspect_ratio,
            "solidity": solidity,
            "circularity": circularity,
        }
    )

    return features


def extract_features_from_path(
    image_path: str | Path,
    target_size: tuple[int, int] = (256, 256),
) -> tuple[dict[str, float], ProcessedImageResult]:
    """Convenience helper: preprocess an image file and extract its ordered features."""
    processed = process_leaf_image(image_path, target_size=target_size)
    features = extract_features_from_processed(processed)
    return features, processed


def features_dict_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert feature dictionary to an ordered 1D numpy float64 vector."""
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)
