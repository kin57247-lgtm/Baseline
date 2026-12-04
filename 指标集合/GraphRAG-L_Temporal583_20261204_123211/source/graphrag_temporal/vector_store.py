"""Exact cosine search through the native GraphRAG vector-store protocol."""

import json
from pathlib import Path

import faiss
import numpy as np

from graphrag.vector_stores.base import BaseVectorStore, VectorStoreDocument, VectorStoreSearchResult


class CosineFAISSStore(BaseVectorStore):
    def connect(self, **kwargs):
        if self.vector_size != 1024 or not self.index_name:
            raise ValueError("Expected an explicit 1024-dimensional named index")
        if Path(self.index_name).name != self.index_name:
            raise ValueError("Unsafe index name")
        uri = kwargs.get("url")
        if not uri or "://" in uri:
            raise ValueError("FAISS store requires a local url path")
        self.directory = Path(uri) / self.index_name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records = []
        self.index = faiss.IndexFlatIP(1024)
        index_path, records_path = self.directory / "index.faiss", self.directory / "records.json"
        if index_path.exists() != records_path.exists():
            raise ValueError("Incomplete persisted FAISS index")
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
            self.records = json.loads(records_path.read_text())
            if self.index.d != 1024 or self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("Persisted FAISS metric/dimension changed")
            if self.index.ntotal != len(self.records):
                raise ValueError("Persisted FAISS ID mapping changed")

    @staticmethod
    def checked_vectors(vectors):
        array = np.ascontiguousarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 1024 or not np.isfinite(array).all():
            raise ValueError("Expected finite FP32 dense 1024-dimensional vectors")
        if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=2e-5, rtol=0):
            raise ValueError("Cosine index requires L2-normalized vectors")
        return array

    def load_documents(self, documents, overwrite=True):
        documents = list(documents)
        incoming = self.checked_vectors([document.vector for document in documents]) if documents else np.empty((0, 1024), dtype=np.float32)
        records = [] if overwrite else list(self.records)
        existing_ids = {row["id"] for row in records}
        for document in documents:
            if not isinstance(document.id, str) or document.id in existing_ids:
                raise ValueError("Expected unique native string IDs")
            existing_ids.add(document.id)
            records.append({"id": document.id, "text": document.text, "attributes": document.attributes})
        if overwrite:
            self.index = faiss.IndexFlatIP(1024)
        if len(incoming):
            self.index.add(incoming)
        self.records = records
        faiss.write_index(self.index, str(self.directory / "index.faiss.part"))
        (self.directory / "records.json.part").write_text(json.dumps(records, ensure_ascii=False) + "\n", encoding="utf-8")
        (self.directory / "index.faiss.part").replace(self.directory / "index.faiss")
        (self.directory / "records.json.part").replace(self.directory / "records.json")

    def filter_by_id(self, include_ids):
        self.query_filter = set(include_ids) if include_ids else None
        return self.query_filter

    def _document(self, index):
        record = self.records[index]
        return VectorStoreDocument(**record, vector=self.index.reconstruct(index).tolist())

    def similarity_search_by_vector(self, query_embedding, k=10, **kwargs):
        if k < 1 or not self.index.ntotal:
            return []
        vector = self.checked_vectors([query_embedding])
        # Exact search also gives deterministic native-ID tie breaking at the K boundary.
        scores, indices = self.index.search(vector, self.index.ntotal)
        selected = [(float(score), int(index)) for score, index in zip(scores[0], indices[0], strict=True)
                    if self.query_filter is None or self.records[int(index)]["id"] in self.query_filter]
        selected.sort(key=lambda pair: (-pair[0], self.records[pair[1]]["id"]))
        return [VectorStoreSearchResult(document=self._document(index), score=score)
                for score, index in selected[:k]]

    def similarity_search_by_text(self, text, text_embedder, k=10, **kwargs):
        return self.similarity_search_by_vector(text_embedder(text), k=k, **kwargs)

    def search_by_id(self, id):
        for index, record in enumerate(self.records):
            if record["id"] == id:
                return self._document(index)
        return VectorStoreDocument(id=id, text=None, vector=None)
