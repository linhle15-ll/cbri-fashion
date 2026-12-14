import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    AutoImageProcessor,
    SegformerForSemanticSegmentation
)

from backend.config import MODEL_ID


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

processor = AutoImageProcessor.from_pretrained(
    MODEL_ID
)

model = SegformerForSemanticSegmentation.from_pretrained(
    MODEL_ID
).to(device)

model.eval()

label2id = model.config.label2id

EXCLUDED_LABELS = [
    label2id["Background"],
    label2id["Hair"],
    label2id["Face"],
    label2id["Left-arm"],
    label2id["Right-arm"],
    label2id["Left-leg"],
    label2id["Right-leg"]
]


def segment_image(image):

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model(**inputs)

        logits = F.interpolate(
            outputs.logits,
            size=image.size[::-1],
            mode="bilinear",
            align_corners=False
        )

        seg_map = (
            logits.argmax(dim=1)[0]
            .cpu()
            .numpy()
        )

    mask = ~np.isin(
        seg_map,
        EXCLUDED_LABELS
    )

    segmented_image = np.array(image).copy()

    segmented_image[~mask] = 0

    return seg_map, mask, segmented_image