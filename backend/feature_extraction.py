import numpy as np

from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog
from scipy.ndimage import gaussian_filter

from backend.config import (
    TARGET_SIZE,
    HSV_BINS,
    ORIENTATIONS,
    PIXELS_PER_CELL,
    CELLS_PER_BLOCK,
    DOG_SIGMA_PAIRS,
    DOG_BINS
)


def extract_hsv_features(image, mask):

    hsv_image = rgb2hsv(image)

    histogram, _ = np.histogramdd(
        hsv_image[mask],
        bins=HSV_BINS,
        range=[(0, 1)] * 3
    )

    histogram = histogram.ravel()

    return histogram / (histogram.sum() + 1e-8)


def extract_hog_features(gray_image):

    return hog(
        gray_image,
        orientations=ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    ).astype(np.float32)


def extract_dog_features(gray_image, mask):

    histograms = []

    for small, large in DOG_SIGMA_PAIRS:

        dog = (
            gaussian_filter(gray_image, sigma=large)
            - gaussian_filter(gray_image, sigma=small)
        )

        histogram, _ = np.histogram(
            dog[mask],
            bins=DOG_BINS,
            range=(-1, 1)
        )

        histogram = histogram.astype(np.float32)

        histogram /= histogram.sum() + 1e-8

        histograms.append(histogram)

    return np.concatenate(histograms)


def l2_normalize(features):

    return features / (
        np.linalg.norm(features) + 1e-8
    )


def extract_features(image, mask):

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    image = image.convert("RGB").resize(
        TARGET_SIZE,
        Image.Resampling.LANCZOS
    )

    mask = Image.fromarray(
        (np.asarray(mask) > 0).astype(np.uint8) * 255
    ).resize(
        TARGET_SIZE,
        Image.Resampling.NEAREST
    )

    mask = np.asarray(mask) > 0

    if not np.any(mask):
        raise ValueError("Empty foreground mask")

    rgb = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    gray = np.asarray(
        image.convert("L"),
        dtype=np.float32
    ) / 255.0

    feature_groups = [
        extract_hsv_features(rgb, mask),
        extract_hog_features(gray),
        extract_dog_features(gray, mask)
    ]

    return np.concatenate([
        l2_normalize(group)
        for group in feature_groups
    ]).astype(np.float32)