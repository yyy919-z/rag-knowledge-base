"""Chroma 本地持久化向量存储及文档索引操作。"""
import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import chromadb
from openai import OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Settings, get_settings
from document_loader import LoadedDocument

logger = logging.getLogger(__name__)


def _retryable(exc: BaseException) -> bool:
    """只對限流、超時及服務端錯誤重試，避免重試永久性請求錯誤。"""
    status = getattr(exc, "status_code", None)
    return status is None or status == 429 or status >= 500


class VectorStore:
    """管理 Chroma 集合、Embedding 調用和文件覆寫索引。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = OpenAI(api_key=self.settings.api_key.get_secret_value(), base_url=self.settings.base_url, max_retries=0, timeout=60)
        self.settings.chroma_db_dir.mkdir(parents=True, exist_ok=True)
        self.chroma = chromadb.PersistentClient(path=str(self.settings.chroma_db_dir))
        self.collection = self.chroma.get_or_create_collection(
            name=self.settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            add_start_index=True,
        )

    @retry(retry=retry_if_exception(_retryable), wait=wait_exponential(multiplier=1, min=1, max=10), stop=stop_after_attempt(4), reraise=True)
    def _embed(self, texts: list[str]) -> list[list[float]]:
        """批次請求向量，失敗時由 tenacity 依錯誤類型重試。"""
        response = self.client.embeddings.create(model=self.settings.embedding_model, input=texts)
        return [item.embedding for item in response.data]

    def index_document(self, filename: str, documents: list[LoadedDocument]) -> int:
        """對單一來源文件做替換式索引，重傳同名文件不會留下舊片段。"""
        try:
            chunks: list[tuple[str, dict[str, Any]]] = []
            for document in documents:
                for chunk in self.splitter.split_text(document.text):
                    chunks.append((chunk, dict(document.metadata)))
            if not chunks:
                raise ValueError("文檔切分後沒有可索引內容")
            ids = [hashlib.sha256(f"{filename}:{i}:{text}".encode("utf-8")).hexdigest() for i, (text, _) in enumerate(chunks)]
            metadatas = []
            for i, (_, metadata) in enumerate(chunks):
                safe = {key: value for key, value in metadata.items() if isinstance(value, (str, int, float, bool))}
                safe.update({"filename": Path(filename).name, "chunk_index": i})
                metadatas.append(safe)
            embeddings = []
            for start in range(0, len(chunks), 64):
                embeddings.extend(self._embed([text for text, _ in chunks[start:start + 64]]))
            # 計算所有新資料後再刪除舊資料，讓 API 暫時故障時仍保留舊索引。
            existing = self.collection.get(where={"filename": Path(filename).name}, include=[])
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
            self.collection.add(ids=ids, documents=[text for text, _ in chunks], metadatas=metadatas, embeddings=embeddings)
            return len(chunks)
        except Exception:
            logger.exception("文件索引失敗：%s", filename)
            raise

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """返回命中原文、來源 metadata 和距離分數。"""
        try:
            vector = self._embed([query])[0]
            result = self.collection.query(query_embeddings=[vector], n_results=top_k or self.settings.top_k, include=["documents", "metadatas", "distances"])
            matches = []
            for i, text in enumerate(result["documents"][0]):
                matches.append({"chunk": text, "metadata": result["metadatas"][0][i] or {}, "distance": result["distances"][0][i]})
            return matches
        except Exception:
            logger.exception("向量檢索失敗")
            raise

    def list_documents(self) -> list[str]:
        """列出目前已索引的來源文件名稱。"""
        try:
            rows = self.collection.get(include=["metadatas"])
            return sorted({row.get("filename", "") for row in rows["metadatas"] or [] if row.get("filename")})
        except Exception:
            logger.exception("讀取文件清單失敗")
            raise
