"""Представления публикаций, поиск соседей и разметка пар."""

import re
import warnings
from collections import Counter
from contextlib import ExitStack

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


REL_FEATURES = ["semantic", "lexical", "als", "both_have_text", "both_have_als"]
ATTR_FEATURES = REL_FEATURES + ["anchor_popularity", "candidate_popularity", "candidate_like_rate"]
TOKEN = re.compile(r"\b\w{2,}\b", flags=re.UNICODE)


class ItemSpace:
    def __init__(self, history, metadata, seed, encoder_name, threads, *,
                 encoder_revision, max_tokens):
        self.items = sorted({item for rated in history.values() for item in rated})
        self.index = {item: index for index, item in enumerate(self.items)}
        self.catalog = set(self.items)
        rows = [metadata.get(item, ("", "")) for item in self.items]
        self.titles, self.texts = zip(*rows)
        self.has_text = np.asarray([bool(text.strip()) for text in self.texts])
        self.threads = threads

        counts = Counter()
        likes = Counter()
        row_ids, item_ids = [], []
        for user_index, rated in enumerate(history.values()):
            counts.update(item for item, score in rated.items() if score in (0, 1))
            for item, score in rated.items():
                if score == 1:
                    likes[item] += 1
                    row_ids.append(user_index)
                    item_ids.append(self.index[item])
        if not item_ids:
            raise ValueError("В выделенной истории отсутствуют положительные оценки")
        matrix = csr_matrix(
            (np.ones(len(item_ids), dtype=np.float32), (row_ids, item_ids)),
            shape=(len(history), len(self.items)),
        )
        self.popularity = np.array([likes[item] for item in self.items])
        total_rated = np.array([counts[item] for item in self.items])
        prior = self.popularity.sum() / total_rated.sum()
        self.like_rate = (self.popularity + 10 * prior) / (total_rated + 10)
        self.popular_order = sorted(self.items, key=lambda item: (-likes[item], item))
        self.vectors = {
            "semantic": text_vectors(self.texts, self.has_text, encoder_name, encoder_revision,
                                     max_tokens, threads),
            "lexical": lexical_vectors(self.texts, seed),
            "als": als_vectors(matrix, seed, threads),
        }
        self.available = {name: np.any(values, axis=1) for name, values in self.vectors.items()}

    def pair_features(self, anchor, candidate):
        data = {
            name: np.einsum("ij,ij->i", vectors[anchor], vectors[candidate])
            for name, vectors in self.vectors.items()
        }
        data["both_have_text"] = self.has_text[anchor] & self.has_text[candidate]
        data["both_have_als"] = self.available["als"][anchor] & self.available["als"][candidate]
        data["anchor_popularity"] = np.log1p(self.popularity[anchor])
        data["candidate_popularity"] = np.log1p(self.popularity[candidate])
        data["candidate_like_rate"] = self.like_rate[candidate]
        return pd.DataFrame(data, dtype=np.float32)

    def features_for(self, pairs, batch_size=4096):
        anchor = pairs["anchor"].to_numpy()
        candidate = pairs["candidate"].to_numpy()
        return pd.concat([
            self.pair_features(anchor[start:start + batch_size], candidate[start:start + batch_size])
            for start in range(0, len(pairs), batch_size)
        ], ignore_index=True)

    def neighbors(self, anchors, per_source):
        import faiss

        anchor_ids = np.array(sorted({self.index[item] for item in anchors}), dtype=np.int32)
        if not len(anchor_ids):
            raise ValueError("Нет опорных публикаций с положительной оценкой")
        all_pairs = []
        source_counts = {}
        for name, vectors in self.vectors.items():
            available_ids = np.flatnonzero(self.available[name])
            queries = anchor_ids[self.available[name][anchor_ids]]
            if not len(available_ids) or not len(queries):
                source_counts[name] = 0
                continue
            faiss.omp_set_num_threads(1)
            index = faiss.IndexHNSWFlat(vectors.shape[1], 24, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 80
            index.hnsw.efSearch = max(96, per_source + 1)
            index.add(np.ascontiguousarray(vectors[available_ids]))
            faiss.omp_set_num_threads(self.threads)
            count = min(per_source + 1, len(available_ids))
            _, offsets = index.search(np.ascontiguousarray(vectors[queries]), count)
            mapped = np.where(offsets < 0, -1, available_ids[offsets])
            ar = np.repeat(queries, count)
            it = mapped.ravel()
            part = pd.DataFrame({"anchor": ar, "candidate": it.astype(np.int32)})
            part = part[(part["anchor"] != part["candidate"]) & (part["candidate"] >= 0)]
            part = part.groupby("anchor", sort=False).head(per_source)
            all_pairs.append(part)
            source_counts[name] = len(part)
        if not all_pairs:
            raise ValueError("Не удалось найти соседей ни по одному источнику")
        pairs = pd.concat(all_pairs, ignore_index=True).drop_duplicates(ignore_index=True)
        return pairs, source_counts


def text_vectors(texts, present, encoder_name, revision, max_tokens, threads):
    inputs = [text for text, has_text in zip(texts, present) if has_text]
    known = encode_texts(inputs, encoder_name, revision, max_tokens, threads)
    vectors = np.zeros((len(texts), known.shape[1]), dtype=np.float32)
    vectors[present] = known
    return vectors


def encode_texts(texts, encoder_name, revision, max_tokens, threads):
    import torch
    from huggingface_hub import logging as hub_logging
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as transformers_logging

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(threads)
    # Диагностика скачивания и загрузки весов не относится к результатам эксперимента.
    with ExitStack() as restore:
        for library_log in (hub_logging, transformers_logging):
            restore.callback(library_log.set_verbosity, library_log.get_verbosity())
            library_log.set_verbosity_error()
        if not are_progress_bars_disabled():
            disable_progress_bars()
            restore.callback(enable_progress_bars)
        if transformers_logging.is_progress_bar_enabled():
            transformers_logging.disable_progress_bar()
            restore.callback(transformers_logging.enable_progress_bar)
        model = SentenceTransformer(encoder_name, device=device, revision=revision)
    model.max_seq_length = max_tokens
    return model.encode(
        texts,
        batch_size=64 if device == "cuda" else 24,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def lexical_vectors(texts, seed):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                           max_features=65_000, dtype=np.float32)
    matrix = tfidf.fit_transform(texts)
    dimension = min(96, matrix.shape[0] - 1, matrix.shape[1] - 1)
    if dimension < 2:
        return np.ascontiguousarray(matrix.toarray(), dtype=np.float32)
    vectors = TruncatedSVD(n_components=dimension, n_iter=5, random_state=seed).fit_transform(matrix)
    return np.ascontiguousarray(normalize(vectors), dtype=np.float32)


def als_vectors(matrix, seed, threads):
    from threadpoolctl import threadpool_limits

    # ALS работает на CPU, поэтому предупреждение о загрузке CUDA здесь лишнее.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Disabling GPU support because of .*",
            category=UserWarning, module=r"implicit\.gpu",
        )
        from implicit.cpu.als import AlternatingLeastSquares

    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(
            factors=48, regularization=0.1, alpha=20, iterations=12,
            random_state=seed, num_threads=threads,
        )
        model.fit(matrix, show_progress=False)
    vectors = normalize(model.item_factors)
    vectors[np.asarray(matrix.getnnz(axis=0)) == 0] = 0
    return np.ascontiguousarray(vectors, dtype=np.float32)


def proxy_labels(pairs, space, seed, max_pairs):
    sample = pairs.sample(min(max_pairs, len(pairs)), random_state=seed)
    features = space.features_for(sample).set_axis(sample.index)
    sample = pd.concat([sample, features], axis=1)
    anchor = sample["anchor"].to_numpy(dtype=np.uint64)
    candidate = sample["candidate"].to_numpy(dtype=np.uint64)
    # Порядок ID в паре на разбиение не влияет.
    key = np.minimum(anchor, candidate) * np.uint64(len(space.items)) + np.maximum(anchor, candidate)
    key ^= np.uint64(seed)
    key ^= key >> np.uint64(30)
    key *= np.uint64(0xBF58476D1CE4E5B9)
    key ^= key >> np.uint64(27)
    key *= np.uint64(0x94D049BB133111EB)
    fold = (key ^ (key >> np.uint64(31))) % 100
    sample["fold"] = np.select([fold < 70, fold < 85], ["train", "calibration"], default="audit")

    tokens = {index: set(TOKEN.findall(space.texts[index].lower()))
              for index in np.unique(np.concatenate((anchor, candidate)))}
    overlap = np.array([
        len(tokens[a] & tokens[b]) / max(1, len(tokens[a] | tokens[b]))
        for a, b in zip(anchor, candidate)
    ])
    train = (sample["fold"] == "train") & (sample["both_have_text"] == 1)
    if not train.any():
        raise ValueError("Нет пар с двумя текстами для разметки релевантности")
    semantic = sample["semantic"].to_numpy()
    low, high, very_high = np.quantile(semantic[train], [.30, .70, .90])
    lexical_cutoff = max(.04, float(np.quantile(overlap[train], .65)))
    has_text = sample["both_have_text"].eq(1)
    positive = has_text & (semantic > low) & (
        ((semantic >= high) & (overlap >= lexical_cutoff)) | (semantic >= very_high)
    )
    negative = has_text & (semantic <= low) & (overlap < lexical_cutoff)
    sample["label"] = np.select([positive, negative], [1, 0], default=-1)
    return sample
