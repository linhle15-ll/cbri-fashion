import io
import numpy as np

from PIL import Image
from sklearn.preprocessing import normalize

from backend.storage import load_hg
from backend.segmentation import segment_image
from backend.feature_extraction import extract_features

from backend.config import FEATURE_DIMENSION


def reduce_features(features, scaler, pca):

    features = np.atleast_2d(features)

    scaled = scaler.transform(features)

    reduced = pca.transform(scaled)

    normalized = normalize(reduced, norm="l2")

    return reduced, normalized

# retrieval engine
class RetrievalEngine:

    def __init__(self):

        self.scaler = load_hg(
            "scaler.pkl",
            "models"
        )

        self.pca = load_hg(
            "pca.pkl",
            "models"
        )

        self.X_pca_normalized = load_hg(
            "features_pca_normalized.npy",
            "features"
        )

        self.feature_valid_ids = load_hg(
            "valid_ids.npy",
            "features"
        )

        self.samples = load_hg(
            "samples.pkl",
            "metadata"
        )

        self.valid_metadata = (
            self.samples
            .set_index("id")
            .loc[self.feature_valid_ids]
            .reset_index()
        )

        self.article_types = sorted(
            self.valid_metadata["articleType"]
            .dropna()
            .unique()
            .tolist()
        )

        self.valid_id_set = set(
            self.feature_valid_ids.tolist()
        )

        self.validate_artifacts()

        print("Retrieval engine initialized")
        print("Indexed images:", len(self.feature_valid_ids))
        print("PCA dimensions:", self.pca.n_components_)


    def validate_artifacts(self):

        if len(self.feature_valid_ids) != len(
            self.X_pca_normalized
        ):
            raise ValueError(
                "Feature matrix and IDs are misaligned"
            )

        if self.X_pca_normalized.shape[1] != (
            self.pca.n_components_
        ):
            raise ValueError(
                "PCA dimensions do not match"
            )

        if self.scaler.n_features_in_ != FEATURE_DIMENSION:
            raise ValueError(
                "Feature extraction configuration mismatch"
            )

        if not np.array_equal(
            self.valid_metadata["id"].to_numpy(),
            self.feature_valid_ids
        ):
            raise ValueError("Metadata is misaligned")
        
    
    def process_query_image(self, image):

        _, mask, segmented_image = segment_image(image)

        if not np.any(mask):
            raise ValueError("No clothing detected")

        # Match the JPEG format used during offline processing
        buffer = io.BytesIO()

        Image.fromarray(segmented_image).save(
            buffer,
            format="JPEG"
        )

        buffer.seek(0)

        with Image.open(buffer) as img:
            segmented_image = img.convert("RGB")

        features = extract_features(
            segmented_image,
            mask
        )

        if not np.isfinite(features).all():
            raise ValueError("Invalid query features")

        _, normalized = reduce_features(
            features,
            self.scaler,
            self.pca
        )

        if (
            not np.isfinite(normalized).all()
            or np.linalg.norm(normalized) == 0
        ):
            raise ValueError("Invalid reduced query vector")

        return normalized
    
    def retrieve_similar_images(
        self,
        query_features,
        article_type="All",
        top_k=5,
        metric="cosine"
    ):

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if article_type == "All":

            indices = np.arange(
                len(self.feature_valid_ids)
            )

        else:

            indices = np.flatnonzero(
                self.valid_metadata["articleType"].to_numpy()
                == article_type
            )

        if len(indices) == 0:
            return []

        candidates = self.X_pca_normalized[indices]

        if metric == "cosine":

            scores = (
                candidates @ query_features.T
            ).ravel()

            ranked = np.argsort(-scores)

        elif metric == "euclidean":

            scores = np.linalg.norm(
                candidates - query_features,
                axis=1
            )

            ranked = np.argsort(scores)

        else:
            raise ValueError("Unsupported metric")

        results = []

        for rank, idx in enumerate(
            ranked[:top_k],
            start=1
        ):

            original_idx = indices[idx]

            image_id = int(
                self.feature_valid_ids[original_idx]
            )

            row = self.valid_metadata.iloc[original_idx]

            results.append({
                "rank": rank,
                "id": image_id,
                "articleType": str(row["articleType"]),
                "score": float(scores[idx]),
                "metric": metric,
                "image_url": f"/images/{image_id}"
            })

        return results
    
    def search(
        self,
        image,
        article_type="All",
        top_k=5,
        metric="cosine"
    ):

        query_features = self.process_query_image(
            image
        )

        return self.retrieve_similar_images(
            query_features,
            article_type=article_type,
            top_k=top_k,
            metric=metric
        )
        
    