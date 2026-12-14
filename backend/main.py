import io
import time

from contextlib import asynccontextmanager
from typing import Literal

from PIL import Image, UnidentifiedImageError

from fastapi import (
    FastAPI,
    Request,
    UploadFile,
    File,
    Form,
    HTTPException
)

from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.retrieval import RetrievalEngine
from backend.storage import download_hg_file

from backend.config import (
    MAX_TOP_K,
    MAX_UPLOAD_SIZE,
    BASE_DIR
)

# Connect with Frontend
from fastapi.staticfiles import StaticFiles

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.engine = RetrievalEngine()

    yield


app = FastAPI(
    title="Fashion CBIR API",
    description="Content-Based Fashion Image Retrieval",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health(request: Request):

    engine = request.app.state.engine

    return {
        "status": "healthy",
        "indexed_images": len(engine.feature_valid_ids),
        "pca_components": int(engine.pca.n_components_)
    }


@app.get("/categories")
def get_categories(request: Request):

    engine = request.app.state.engine

    return {
        "categories": [
            "All",
            *engine.article_types
        ]
    }


@app.post("/search")
async def search_images(
    request: Request,
    file: UploadFile = File(...),
    article_type: str = Form("All"),
    top_k: int = Form(5),
    metric: Literal["cosine", "euclidean"] = Form("cosine")
):

    engine = request.app.state.engine

    start = time.perf_counter()

    if not 1 <= top_k <= MAX_TOP_K:
        raise HTTPException(
            status_code=400,
            detail=f"top_k must be between 1 and {MAX_TOP_K}"
        )

    if (
        article_type != "All"
        and article_type not in engine.article_types
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid article type"
        )

    contents = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB"
        )

    try:

        with Image.open(io.BytesIO(contents)) as img:

            if img.width * img.height > 4_000_000:
                raise ValueError(
                    "Image resolution exceeds 4 megapixels"
                )

            image = img.convert("RGB")

        results = await run_in_threadpool(
            engine.search,
            image,
            article_type,
            top_k,
            metric
        )

    except (
        ValueError,
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError
    ) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    return {
        "total_results": len(results),
        "processing_time": round(
            time.perf_counter() - start,
            3
        ),
        "results": results
    }

@app.get("/images/{image_id}")
def get_image(
    image_id: int,
    request: Request,
    image_type: Literal["original", "segmented"] = "original"
):

    engine = request.app.state.engine

    if image_id not in engine.valid_id_set:
        raise HTTPException(
            status_code=404,
            detail="Image not found"
        )

    directory = (
        "original_images"
        if image_type == "original"
        else "segmented_images"
    )

    path = download_hg_file(
        f"{image_id}.jpg",
        directory
    )

    return FileResponse(
        path,
        media_type="image/jpeg"
    )
    
# Frontend's Homepage
FRONTEND_DIR = BASE_DIR / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static"
)


@app.get("/")
def homepage():
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )