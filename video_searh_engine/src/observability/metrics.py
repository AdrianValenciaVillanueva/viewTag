"""Business metrics exposed at /metrics.

The default Prometheus registry is shared with prometheus-fastapi-instrumentator,
so these metrics are included automatically in the /metrics response.
"""

from prometheus_client import Counter, Histogram

# --- Video processing -------------------------------------------------------

VIDEOS_PROCESSED = Counter(
    "viewtag_videos_processed_total", "Videos processed, labelled by final status.", ["status"]
)

FRAMES_EXTRACTED = Counter("viewtag_frames_extracted_total", "Frames extracted from videos.")

FRAMES_INDEXED = Counter("viewtag_frames_indexed_total", "Frame vectors persisted in Qdrant.")

VIDEO_PROCESSING_DURATION = Histogram(
    "viewtag_video_processing_duration_seconds",
    "End-to-end time to process one video.",
    buckets=(0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600),
)

EXTRACTION_DURATION = Histogram(
    "viewtag_frame_extraction_duration_seconds",
    "Time spent decoding and extracting frames from one video.",
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)

# --- Embeddings -------------------------------------------------------------

EMBEDDING_DURATION = Histogram(
    "viewtag_embedding_duration_seconds",
    "Time spent computing embeddings (cache misses only).",
    ["modality"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)

EMBEDDINGS_COMPUTED = Counter(
    "viewtag_embeddings_computed_total", "Embedding vectors computed by the model.", ["modality"]
)

CACHE_LOOKUPS = Counter(
    "viewtag_embedding_cache_lookups_total", "Per-image embedding cache lookups.", ["result"]
)

# --- Search -----------------------------------------------------------------

SEARCHES = Counter(
    "viewtag_searches_total", "Search requests, labelled by final status.", ["status"]
)

SEARCH_DURATION = Histogram(
    "viewtag_search_duration_seconds",
    "End-to-end time to answer one search request.",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)

SEARCH_RESULTS = Histogram(
    "viewtag_search_results",
    "Number of results returned per search.",
    buckets=(0, 1, 5, 10, 20, 50, 100),
)
