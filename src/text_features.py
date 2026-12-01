"""NLP feature engineering for TextLift: Sentence-BERT, TF-IDF+SVD, and BERTopic.

Enforces strict train-only fitting for all corpus-dependent transforms
(TF-IDF+SVD and BERTopic) so no test-set vocabulary, projection, or cluster
structure leaks into training features. Sentence-BERT uses a frozen pretrained
encoder (`all-MiniLM-L6-v2`) with automatic CUDA detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from umap import UMAP

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class TopicResult:
    """Outputs from train-only BERTopic fitting and test projection."""

    model: BERTopic
    train_topics: np.ndarray
    test_topics: np.ndarray
    topic_info: pd.DataFrame
    label_map: dict[int, str]


def get_compute_device(prefer_gpu: bool = True) -> str:
    """Return 'cuda' if available and requested, otherwise 'cpu'."""
    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def encode_sbert_embeddings(
    texts: Iterable[str],
    model_name: str = DEFAULT_SBERT_MODEL,
    batch_size: int = 64,
    normalize_embeddings: bool = True,
    device: str | None = None,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """Encode review texts into dense Sentence-BERT embeddings.

    Args:
        texts: Iterable of cleaned review strings.
        model_name: Hugging Face Sentence-Transformers model identifier.
        batch_size: Inference batch size (64–128 works well on a T4 GPU).
        normalize_embeddings: L2-normalize vectors (recommended for cosine/UMAP/LR).
        device: Explicit device ('cuda' or 'cpu'); auto-detected if None.
        show_progress_bar: Display tqdm encoding progress bar.

    Returns:
        Float32 NumPy array of shape (n_samples, embedding_dim).
    """
    resolved_device = device or get_compute_device(prefer_gpu=True)
    text_list = [str(t) if t is not None else "" for t in texts]

    encoder = SentenceTransformer(model_name, device=resolved_device)
    embeddings = encoder.encode(
        text_list,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def fit_transform_tfidf_svd(
    train_texts: Iterable[str],
    test_texts: Iterable[str],
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    n_components: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, Pipeline]:
    """Fit TF-IDF + TruncatedSVD strictly on train_texts and project test_texts.

    Serves as the classical bag-of-words comparison arm against Sentence-BERT.

    Args:
        train_texts: Training split review texts.
        test_texts: Held-out test split review texts.
        max_features: Vocabulary cap for TF-IDF.
        ngram_range: N-gram range for TF-IDF (unigrams + bigrams by default).
        n_components: Number of latent semantic (SVD) dimensions.
        random_state: Seed for TruncatedSVD reproducibility.

    Returns:
        Tuple of (train_svd_array, test_svd_array, fitted_sklearn_pipeline).
    """
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=5,
                    max_df=0.95,
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
            (
                "svd",
                TruncatedSVD(
                    n_components=n_components,
                    random_state=random_state,
                ),
            ),
        ]
    )

    train_list = [str(t) for t in train_texts]
    test_list = [str(t) for t in test_texts]

    train_svd = pipeline.fit_transform(train_list).astype(np.float32)
    test_svd = pipeline.transform(test_list).astype(np.float32)
    return train_svd, test_svd, pipeline


def build_topic_label_map(
    topic_model: BERTopic,
    top_n_words: int = 4,
    custom_overrides: dict[int, str] | None = None,
) -> dict[int, str]:
    """Create concise, human-readable labels for each discovered BERTopic ID.

    Args:
        topic_model: Fitted BERTopic instance.
        top_n_words: Number of top c-TF-IDF keywords to join per topic.
        custom_overrides: Optional mapping of {topic_id: "Readable Name"} to
            replace auto-generated keyword labels after manual inspection.

    Returns:
        Dictionary mapping integer topic_id -> readable string label.
    """
    info = topic_model.get_topic_info()
    label_map: dict[int, str] = {}

    for topic_id in info["Topic"].tolist():
        tid = int(topic_id)
        if tid == -1:
            label_map[tid] = "Outlier / Mixed"
            continue
        words_scores = topic_model.get_topic(tid) or []
        top_words = [w for w, _ in words_scores[:top_n_words]]
        label_map[tid] = f"T{tid}: " + ", ".join(top_words) if top_words else f"T{tid}"

    if custom_overrides:
        label_map.update({int(k): v for k, v in custom_overrides.items()})

    return label_map


def fit_transform_bertopic(
    train_texts: Iterable[str],
    train_embeddings: np.ndarray,
    test_texts: Iterable[str],
    test_embeddings: np.ndarray,
    min_topic_size: int = 120,
    nr_topics: int | str | None = 15,
    n_neighbors: int = 15,
    n_components: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> TopicResult:
    """Fit BERTopic strictly on training reviews/embeddings and project test reviews.

    Uses precomputed Sentence-BERT embeddings (avoiding redundant encoding),
    deterministic UMAP (`random_state`), and `HDBSCAN(prediction_data=True)` so
    unseen test reviews can be projected via `transform()` without refitting.

    Args:
        train_texts: Training review texts.
        train_embeddings: Precomputed SBERT embeddings for train_texts.
        test_texts: Held-out test review texts.
        test_embeddings: Precomputed SBERT embeddings for test_texts.
        min_topic_size: Minimum cluster size for HDBSCAN.
        nr_topics: Target topic count after merging (e.g., 15, 'auto', or None).
        n_neighbors: UMAP neighborhood size.
        n_components: UMAP dimensionality before HDBSCAN clustering.
        random_state: Seed for UMAP reproducibility.
        verbose: Print BERTopic progress logs.

    Returns:
        TopicResult containing the fitted model, train/test topic IDs, info table,
        and readable label mapping.
    """
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=10,
    )

    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        nr_topics=nr_topics,
        calculate_probabilities=False,
        verbose=verbose,
    )

    train_list = [str(t) for t in train_texts]
    test_list = [str(t) for t in test_texts]

    train_topics_list, _ = topic_model.fit_transform(train_list, embeddings=train_embeddings)
    test_topics_list, _ = topic_model.transform(test_list, embeddings=test_embeddings)

    train_topics = np.asarray(train_topics_list, dtype=np.int32)
    test_topics = np.asarray(test_topics_list, dtype=np.int32)
    topic_info = topic_model.get_topic_info().copy()
    label_map = build_topic_label_map(topic_model)
    topic_info["readable_label"] = topic_info["Topic"].map(label_map)

    return TopicResult(
        model=topic_model,
        train_topics=train_topics,
        test_topics=test_topics,
        topic_info=topic_info,
        label_map=label_map,
    )


def save_nlp_artifacts(
    train_indices: np.ndarray | pd.Index,
    test_indices: np.ndarray | pd.Index,
    train_sbert: np.ndarray,
    test_sbert: np.ndarray,
    train_tfidf_svd: np.ndarray,
    test_tfidf_svd: np.ndarray,
    topic_result: TopicResult,
    output_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> dict[str, Path]:
    """Persist all Phase 3 NLP features to data/processed/ for Phase 4 & 5.

    Saves dense arrays as float32 `.npy` files and topic assignments + metadata
    as `.parquet` files keyed by original DataFrame row index so alignment with
    `reviews_clean.parquet` is exact and verifiable.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "train_sbert": out / "train_sbert_embeddings.npy",
        "test_sbert": out / "test_sbert_embeddings.npy",
        "train_tfidf_svd": out / "train_tfidf_svd.npy",
        "test_tfidf_svd": out / "test_tfidf_svd.npy",
        "train_topics": out / "train_bertopic_topics.parquet",
        "test_topics": out / "test_bertopic_topics.parquet",
        "topic_info": out / "bertopic_topic_info.parquet",
    }

    np.save(paths["train_sbert"], train_sbert.astype(np.float32))
    np.save(paths["test_sbert"], test_sbert.astype(np.float32))
    np.save(paths["train_tfidf_svd"], train_tfidf_svd.astype(np.float32))
    np.save(paths["test_tfidf_svd"], test_tfidf_svd.astype(np.float32))

    train_topic_df = pd.DataFrame(
        {
            "row_idx": np.asarray(train_indices, dtype=np.int64),
            "topic_id": topic_result.train_topics,
            "topic_label": [topic_result.label_map.get(int(t), f"T{t}") for t in topic_result.train_topics],
        }
    )
    test_topic_df = pd.DataFrame(
        {
            "row_idx": np.asarray(test_indices, dtype=np.int64),
            "topic_id": topic_result.test_topics,
            "topic_label": [topic_result.label_map.get(int(t), f"T{t}") for t in topic_result.test_topics],
        }
    )

    train_topic_df.to_parquet(paths["train_topics"], index=False)
    test_topic_df.to_parquet(paths["test_topics"], index=False)
    topic_result.topic_info.to_parquet(paths["topic_info"], index=False)

    print("Saved Phase 3 NLP artifacts:")
    for key, p in paths.items():
        size_mb = p.stat().st_size / 1e6
        print(f"  - {key:<16}: {p.name} ({size_mb:.2f} MB)")
    return paths


def load_nlp_artifacts(
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> dict[str, np.ndarray | pd.DataFrame]:
    """Load persisted Phase 3 embeddings, SVD features, and BERTopic tables."""
    base = Path(processed_dir)
    return {
        "train_sbert": np.load(base / "train_sbert_embeddings.npy"),
        "test_sbert": np.load(base / "test_sbert_embeddings.npy"),
        "train_tfidf_svd": np.load(base / "train_tfidf_svd.npy"),
        "test_tfidf_svd": np.load(base / "test_tfidf_svd.npy"),
        "train_topics": pd.read_parquet(base / "train_bertopic_topics.parquet"),
        "test_topics": pd.read_parquet(base / "test_bertopic_topics.parquet"),
        "topic_info": pd.read_parquet(base / "bertopic_topic_info.parquet"),
    }
