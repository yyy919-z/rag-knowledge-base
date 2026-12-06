"""FastAPI 服务入口：文档上传、索引和 SSE 问答。"""
import logging
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import get_settings
from document_loader import DocumentLoadError, load_document
from rag_engine import RAGEngine
from vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()
app = FastAPI(title="RAG Knowledge Base API", version="1.0.0")


@lru_cache
def get_store() -> VectorStore:
    return VectorStore(settings)


@lru_cache
def get_engine() -> RAGEngine:
    return RAGEngine(get_store(), settings)


class IndexRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)


@app.get("/health")
def health():
    """提供服务存活检查，不触发外部模型调用。"""
    return {"status": "ok"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """先解析并验证上传文件，再暂存到内存待索引队列。"""
    try:
        name = file.filename or ""
        if not name:
            raise HTTPException(status_code=400, detail="缺少文件名")
        content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail="文件超过大小限制")
        # 先验证可解析性，避免把损坏或空文件放入待索引队列。
        parsed = load_document(name, content)
        uploads = app.state.pending_uploads
        uploads[name] = parsed
        return {"filename": name, "pages": len(parsed), "message": "文件已接收，等待建立索引"}
    except HTTPException:
        raise
    except DocumentLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("上传失败")
        raise HTTPException(status_code=500, detail="文件上传失败") from exc
    finally:
        await file.close()


@app.on_event("startup")
def initialize_state():
    """初始化轻量暂存区。生产多实例部署应替换为共享对象存储或任务队列。"""
    app.state.pending_uploads = {}


@app.post("/documents/index")
def index_document(request: IndexRequest):
    """建立或更新指定已上传文档的向量索引。"""
    try:
        docs = app.state.pending_uploads.get(request.filename)
        if docs is None:
            raise HTTPException(status_code=404, detail="找不到待索引文件，请先上传")
        count = get_store().index_document(request.filename, docs)
        del app.state.pending_uploads[request.filename]
        return {"filename": request.filename, "chunks_indexed": count}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("建立索引失败：%s", request.filename)
        raise HTTPException(status_code=502, detail="索引失败，请检查 Embedding 服务及日志") from exc


@app.get("/documents")
def list_documents():
    """返回已建立索引的文件名列表。"""
    try:
        return {"documents": get_store().list_documents()}
    except Exception as exc:
        logger.exception("读取文档列表失败")
        raise HTTPException(status_code=500, detail="无法读取文档列表") from exc


@app.post("/chat")
def chat(request: QuestionRequest):
    """普通 JSON 问答，返回答案及完整引用文本。"""
    try:
        return get_engine().answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("问答失败")
        raise HTTPException(status_code=502, detail="问答服务暂时不可用") from exc


@app.post("/chat/stream")
def chat_stream(request: QuestionRequest):
    """SSE 流式问答，事件含 citations、token、error 或 [DONE]。"""
    try:
        return StreamingResponse(get_engine().stream(request.question), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    except Exception as exc:
        logger.exception("初始化流式问答失败")
        raise HTTPException(status_code=502, detail="问答服务暂时不可用") from exc
