"""解析 PDF、纯文本和 Markdown 文件，并保留页码等来源信息。"""
from dataclasses import dataclass
from pathlib import Path
import io

import markdown
from pypdf import PdfReader


@dataclass(frozen=True)
class LoadedDocument:
    text: str
    metadata: dict[str, str | int]


class DocumentLoadError(ValueError):
    """用户上传的文档无法安全解析时抛出。"""


def load_document(filename: str, content: bytes) -> list[LoadedDocument]:
    """根据扩展名解析内容，PDF 按页输出以便引用页码。"""
    suffix = Path(filename).suffix.lower()
    if not content or not content.strip():
        raise DocumentLoadError("文件内容为空")
    try:
        if suffix == ".pdf":
            reader = PdfReader(io.BytesIO(content), strict=False)
            if reader.is_encrypted:
                try:
                    unlocked = reader.decrypt("")
                except Exception as exc:
                    raise DocumentLoadError("PDF 已加密且无法解密") from exc
                if not unlocked:
                    raise DocumentLoadError("PDF 已加密且无法解密")
            pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append(LoadedDocument(text, {"filename": Path(filename).name, "page": page_number}))
            if not pages:
                raise DocumentLoadError("PDF 中没有可提取的文本")
            return pages
        if suffix == ".txt":
            text = content.decode("utf-8-sig").strip()
        elif suffix == ".md":
            source = content.decode("utf-8-sig")
            # 使用 Markdown 解析器校验输入格式，同时保留 Markdown 原文用于检索。
            markdown.markdown(source)
            text = source.strip()
        else:
            raise DocumentLoadError("仅支持 .pdf、.txt、.md 文件")
        if not text:
            raise DocumentLoadError("文件中没有可索引的文本")
        return [LoadedDocument(text, {"filename": Path(filename).name})]
    except DocumentLoadError:
        raise
    except UnicodeDecodeError as exc:
        raise DocumentLoadError("文本文件必须使用 UTF-8 编码") from exc
    except Exception as exc:
        raise DocumentLoadError(f"文档解析失败：{exc}") from exc
