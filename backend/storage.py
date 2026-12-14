import joblib
import numpy as np

from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

from backend.config import REPO_ID, HF_TOKEN


def download_hg_file(filename, directory):

    return hf_hub_download(
        repo_id=REPO_ID,
        filename=f"{directory}/{filename}",
        repo_type="dataset",
        token=HF_TOKEN or False
    )


def load_hg(filename, directory):

    file_path = download_hg_file(
        filename,
        directory
    )

    extension = Path(filename).suffix.lower()

    if extension == ".npy":

        return np.load(
            file_path,
            allow_pickle=False
        )

    elif extension in [".pkl", ".joblib"]:

        return joblib.load(file_path)

    elif extension in [".jpg", ".jpeg", ".png"]:

        with Image.open(file_path) as image:
            return image.copy()

    else:

        raise ValueError(
            f"Unsupported file type: {extension}"
        )


def load_hg_image(
    image_id,
    directory="segmented_images" # or original_images
):

    return load_hg(
        f"{image_id}.jpg",
        directory
    ).convert("RGB")


def load_hg_mask(image_id):

    image = load_hg(
        f"{image_id}.png",
        "masks"
    )

    return np.asarray(image.convert("L")) > 0