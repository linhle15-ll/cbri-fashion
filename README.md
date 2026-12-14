# Fashion CBIR — Content-Based Image Retrieval

A computer vision search engine that retrieves visually similar fashion products from an image rather than relying solely on text labels. The project combines semantic segmentation, handcrafted visual descriptors, principal component analysis (PCA), and similarity search with a FastAPI service.

## Motivation

Traditional keyword-based fashion search depends on product descriptions and category labels, which may not capture subtle differences in color, shape, and texture. This project explores how visual features can complement metadata to retrieve clothing that resembles a user's query image.

## Dataset and methodology

The project uses the [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset), focusing on a sample of approximately 1,000 apparel images. The actual indexed count depends on successful segmentation and feature extraction.

For model experimenting purpose for everyone, I made my dataset on Hugging Face public. Please give it a ❤️ if you think it's useful ^^ [Hugging Face Fashion CBIR Processed Data](https://huggingface.co/datasets/linhle1502/fashion-cbir-features/settings)


- **Semantic segmentation:** SegFormer (`mattmdjaga/segformer_b0_clothes`) removes background and selected human body parts.
- **HSV color histogram:** 512 dimensions describing foreground color distribution.
- **Histogram of Oriented Gradients (HOG):** 8,100 dimensions describing edges and shape.
- **Difference of Gaussians (DoG):** 96 dimensions summarizing multiscale filter responses as texture histograms.
- **Feature fusion:** Independently L2-normalize each descriptor and concatenate them into an 8,708-dimensional vector using 128 × 128 images.
- **Dimensionality reduction:** Fit StandardScaler and PCA on database features, then L2-normalize the reduced vectors. The number of retained components depends on the saved PCA model.
- **Retrieval:** Rank candidates using cosine similarity or Euclidean distance, optionally filtering by `articleType`.

## System architecture

```mermaid
flowchart TD
    subgraph Offline[Offline processing — Google Colab]
        A[Kaggle fashion dataset] --> B[Sample apparel images]
        B --> C[Semantic segmentation]
        C --> D[HSV + HOG + DoG]
        D --> E[Fit scaler and PCA]
        E --> F[L2-normalized feature index]
    end
    C --> H[(Hugging Face Dataset)]
    F --> H
    E --> H
    subgraph Online[Online retrieval — FastAPI]
        U[User / Web interface] --> Q[Upload query image]
        Q --> S[Semantic segmentation]
        S --> V[Extract visual features]
        V --> P[Apply fitted scaler and PCA]
        P --> N[L2 normalization]
        N --> R[Filter and rank candidates]
        R --> T[Top-K results]
        T --> U
    end
    H -->|Load artifacts at startup| P
    H -->|Feature index and metadata| R
    H -->|Product images| T
```

Offline processing is performed in `Image_Search_Engine_Large_Dataset.ipynb`. Online inference reuses the fitted models; it does not fit PCA again or reprocess the entire dataset for each request.

## Application structure

The following is the intended application layout alongside the research notebook:

```text
cbri-fashion/
├── Image_Search_Engine_Large_Dataset.ipynb
├── backend/
│   ├── __init__.py
│   ├── config.py              # Environment and feature parameters
│   ├── storage.py             # Hugging Face artifact loading
│   ├── segmentation.py        # SegFormer inference
│   ├── feature_extraction.py  # HSV, HOG, DoG descriptors
│   ├── retrieval.py           # Query transformation and ranking
│   └── main.py                # FastAPI endpoints
├── frontend/                  # Web interface (when implemented)
│   ├── index.html
│   ├── style.css
│   └── script.js
├── requirements.txt
├── Dockerfile                 # Optional deployment configuration
├── .env                       # Local secrets; never commit
├── .gitignore
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/linhle15-ll/cbri-fashion.git
cd cbri-fashion
```

### 2. Create a Python environment

Use a Python version compatible with the notebook's dependencies and saved models (Python 3.11 is a suggested starting point).

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

The application requires FastAPI, Uvicorn, python-multipart, python-dotenv, PyTorch, Transformers, huggingface_hub, NumPy, pandas, SciPy, scikit-image, scikit-learn, Pillow, and joblib. Pin versions to match the offline environment, especially scikit-learn, NumPy and pandas, for serialized model compatibility.

### 3. Configure Hugging Face access

The processed artifacts are stored in the private dataset repository [`linhle1502/fashion-cbir-features`](https://huggingface.co/datasets/linhle1502/fashion-cbir-features). Obtain a read token with permission to access this repository from [Hugging Face token settings](https://huggingface.co/settings/tokens).

Create `.env` in the project root:

```dotenv
HF_REPO_ID=linhle1502/fashion-cbir-features
HF_TOKEN=your_read_access_token
```

Ensure `.gitignore` contains:

```gitignore
.env
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store
```

Never commit access tokens, including in notebook cells or outputs. Only load pickle/joblib artifacts from trusted sources.

### 4. Verify required artifacts

| Hugging Face path | Purpose |
|---|---|
| `metadata/samples.pkl` | Sample metadata and article types |
| `features/valid_ids.npy` | Image IDs aligned with feature rows |
| `features/features_pca_normalized.npy` | Normalized search index |
| `models/scaler.pkl` | Fitted StandardScaler |
| `models/pca.pkl` | Fitted PCA model |
| `segmented_images/{id}.jpg` | Retrieved product image |

Optional offline artifacts include masks, original and individual feature matrices, unnormalized PCA vectors, and `models/config.pkl`.

If required files are missing, run the relevant feature extraction, PCA and upload cells in the Colab notebook. Existing segmented images and masks can be reused. Keep the feature index, IDs, metadata and fitted models from the same processing run.

### 5. Start the API

Once the backend files are implemented, run from the project root:

```bash
uvicorn backend.main:app --reload --port 8000
```

The first startup downloads the segmentation model and required artifacts. Subsequent runs can reuse the Hugging Face cache. The full Kaggle dataset is not required for online retrieval.

## API reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Model readiness, indexed count and PCA dimensions |
| GET | `/categories` | Available indexed article types, including `All` |
| POST | `/search` | Upload a query and retrieve similar images |
| GET | `/images/{image_id}` | Serve a stored segmented product image |
| GET | `/docs` | Interactive Swagger API documentation |
| GET | `/` | Web interface, once frontend is mounted |

### Search parameters

Send a `multipart/form-data` request to `/search`.

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | Image file | Required | Query clothing image |
| `article_type` | String | `All` | Category from `/categories` |
| `top_k` | Integer | `5` | Number of results (1–20) |
| `metric` | String | `cosine` | `cosine` or `euclidean` |

Cosine similarity ranks higher scores first; Euclidean distance ranks lower scores first. Because the indexed and query vectors are L2-normalized, both metrics yield equivalent rankings apart from ties and numerical effects.

Example response (illustrative values):

```json
{
  "total_results": 1,
  "processing_time": 0.842,
  "results": [
    {
      "rank": 1,
      "id": 53123,
      "articleType": "Tshirts",
      "score": 0.942,
      "metric": "cosine",
      "image_url": "/images/53123"
    }
  ]
}
```

## Testing the API

### Health and categories

```bash
curl http://localhost:8000/health
curl http://localhost:8000/categories
```

### Search using Swagger UI

1. Open [localhost:8000/docs](http://localhost:8000/docs).
2. Expand `POST /search` and select **Try it out**.
3. Upload a local clothing image.
4. Choose an available article type (or `All`), set `top_k`, and select a metric.
5. Click **Execute** and inspect the JSON response.
6. Open a returned `image_url` using the local base URL.

### Search using curl

Replace `test_image.jpg` with the path to an actual query image and use a category returned by `/categories`.

```bash
curl -X POST http://localhost:8000/search \
  -F 'file=@test_image.jpg' \
  -F 'article_type=Tshirts' \
  -F 'top_k=5' \
  -F 'metric=cosine'
```

### Suggested validation cases

- Check that the feature matrix row count equals the number of indexed IDs.
- Search with an indexed image and verify that it ranks near the top. Comparing its stored nonzero vector with itself should yield cosine similarity approximately 1.
- Verify that category filtering returns only the requested article type.
- Test invalid image files, unsupported categories, and out-of-range `top_k` values.
- Compare retrieval quality and latency across feature combinations and PCA settings. Use held-out queries for meaningful evaluation; self-matching alone is not an accuracy benchmark.

## Web interface and deployment

The intended frontend allows users to upload and preview an image, choose an article type from a dynamic dropdown populated by `/categories`, select a similarity metric, and display ranked results with images and scores. Serving the frontend through FastAPI keeps requests on the same origin.

For public deployment, a [Hugging Face Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker) can host the backend and frontend together. Configure `HF_TOKEN` as a Space secret, use the same dependency versions as local testing, and start Uvicorn on port 7860:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 7860
```

A public image endpoint exposes the indexed images it serves even when the underlying dataset repository is private. Verify dataset redistribution permissions before publishing the application.

## Limitations and future work

- Segmentation can retain unrelated clothing or accessories and may misclassify isolated products.
- Resizing can distort garment proportions; handcrafted descriptors are sensitive to pose and viewpoint.
- PCA preserves variance, not necessarily semantic relevance; retrieval quality must be evaluated empirically.
- The current sample may not represent all fashion categories equally.
- Future work includes descriptor weighting, larger indexes, quantitative evaluation with Precision@K, improved image preprocessing, and approximate nearest-neighbor indexing when scale warrants it.

## Acknowledgments

This project uses the Fashion Product Images Dataset, the Hugging Face SegFormer clothes segmentation model, and open-source computer vision and machine learning libraries. See the linked dataset and model documentation for applicable usage terms.
