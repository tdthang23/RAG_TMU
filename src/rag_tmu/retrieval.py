"""E0 baseline: lexical BM25 + BGE-M3 dense retrieval + reciprocal rank fusion."""
from __future__ import annotations
import hashlib
import math
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Sequence

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    # Transparent word-level baseline; no Vietnamese word segmentation.
    return TOKEN_RE.findall(text.casefold())


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.k1, self.b = k1, b
        self.lengths = [sum(v.values()) for v in self.docs]
        self.avglen = sum(self.lengths) / max(1, len(self.lengths))
        self.n = len(texts)
        doc_freq = Counter(w for doc in self.docs for w in doc)
        self.idf = {w: math.log(1 + (self.n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        unique = set(tokenize(query))
        scored = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for w in unique:
                tf = doc.get(w, 0)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / max(self.avglen, 1e-9))
                    score += self.idf.get(w, 0.0) * tf * (self.k1 + 1) / denom
            if score > 0:
                scored.append((i, score))
        return sorted(scored, key=lambda z: (-z[1], z[0]))[:k]


class DenseStore:
    """Qdrant embedded mode. Index is persisted under data/index (no Docker)."""
    def __init__(self, path: str, collection: str):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError('Chưa cài Qdrant: pip install -e ".[rag]"') from exc
        Path(path).mkdir(parents=True, exist_ok=True)
        self.db = QdrantClient(path=path)
        self.name = collection

    def create(self, embeddings, ids: list[str]) -> None:
        from qdrant_client.models import Distance, VectorParams, PointStruct
        if not ids:
            raise ValueError("Corpus rỗng, chưa thể tạo vector index")
        if self.db.collection_exists(self.name):
            self.db.delete_collection(self.name)
        self.db.create_collection(self.name, vectors_config=VectorParams(size=len(embeddings[0]), distance=Distance.COSINE))
        for i in range(0, len(ids), 64):
            batch = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, ids[j])), vector=list(map(float, embeddings[j])), payload={"passage_id": ids[j]}) for j in range(i, min(i + 64, len(ids)))]
            self.db.upsert(collection_name=self.name, points=batch)

    def search(self, vector, limit: int) -> list[str]:
        response = self.db.query_points(collection_name=self.name, query=list(map(float, vector)), limit=limit, with_payload=True)
        return [item.payload["passage_id"] for item in response.points]

    def close(self):
        self.db.close()


class Encoder:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError('Chưa cài embedding: pip install -e ".[rag]"') from exc
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str], batch_size: int = 4):
        return self.model.encode(list(texts), normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False).tolist()


def index_corpus(passages: list[dict], cfg: dict, corpus_path: str | Path, *, encoder=None, store=None):
    import json
    r = cfg["retrieval"]
    enc = encoder or Encoder(r["model"])
    owned_store = store is None
    db = store or DenseStore(r["qdrant_path"], r["collection"])
    try:
        texts = [p["text"] for p in passages]
        vecs = enc.encode(texts, batch_size=int(r.get("batch_size", 4)))
        db.create(vecs, [p["passage_id"] for p in passages])
        manifest = {"model": r["model"], "corpus_sha256": hashlib.sha256(Path(corpus_path).read_bytes()).hexdigest(), "passages": len(passages)}
        path = Path(r["qdrant_path"]).parent / "index_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest
    finally:
        if owned_store:
            db.close()


class HybridRetriever:
    def __init__(self, passages: list[dict], cfg: dict, *, encoder=None, store=None):
        import json
        self.items = passages
        self.by_id = {p["passage_id"]: p for p in passages}
        self.cfg = cfg["retrieval"]
        if not self.by_id:
            raise ValueError("Corpus không có passage")
        self.bm25 = BM25([p["text"] for p in passages])
        self.encoder = encoder or Encoder(self.cfg["model"])
        self.owned_store = store is None
        self.store = store or DenseStore(self.cfg["qdrant_path"], self.cfg["collection"])
        if self.owned_store:
            from pathlib import Path
            import hashlib
            root = Path(cfg["output_dir"]) / "passages.jsonl"
            manifest = Path(self.cfg["qdrant_path"]).parent / "index_manifest.json"
            if not manifest.exists() or not root.exists() or json.loads(manifest.read_text(encoding="utf-8")).get("corpus_sha256") != hashlib.sha256(root.read_bytes()).hexdigest():
                self.store.close()
                raise RuntimeError("Vector index chưa tạo hoặc đã cũ. Chạy 'rag-tmu index' lại.")
            if json.loads(manifest.read_text(encoding="utf-8")).get("model") != self.cfg["model"]:
                self.store.close()
                raise RuntimeError("Embedding model khác index. Chạy 'rag-tmu index' lại.")

    def retrieve(self, query: str, limit: int | None = None) -> list[dict]:
        cfg = self.cfg
        k = int(limit or cfg.get("candidate_k", 30))
        lexical = [self.items[i]["passage_id"] for i, _ in self.bm25.search(query, int(cfg.get("sparse_k", 20)))]
        vector = self.encoder.encode([query])[0]
        dense = self.store.search(vector, int(cfg.get("dense_k", 20)))
        rrf_k = int(cfg.get("rrf_k", 60))
        scores = {}
        for ranking in (lexical, dense):
            for rank, pid in enumerate(ranking, start=1):
                if pid in self.by_id:
                    scores[pid] = scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        ids = sorted(scores, key=lambda p: (-scores[p], p))[:k]
        return [{**self.by_id[pid], "retrieval_score": scores[pid]} for pid in ids]

    def close(self):
        if self.owned_store:
            self.store.close()
