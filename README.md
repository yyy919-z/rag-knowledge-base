# RAG 知识库问答系统

基于 FastAPI、ChromaDB 本地持久化存储和 OpenAI 官方 Python SDK 的检索增强问答示例工程。支持 PDF、TXT、Markdown 文档，按文本块向量化并保存来源信息，回答时返回引用文本和元数据。模型与 Embedding 均通过 OpenAI 兼容接口调用。

## 环境要求

- Python 3.10 或更高版本
- 可访问的 OpenAI API 或兼容 OpenAI 协议的模型服务
- Embedding 模型需要支持 `/embeddings`，聊天模型需要支持 Chat Completions 流式输出

## 安装和配置

在项目根目录执行：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，至少填写 `API_KEY`。按模型服务商提供的信息设置 `BASE_URL`、`CHAT_MODEL` 和 `EMBEDDING_MODEL`。`BASE_URL` 应为 API 根地址，通常以 `/v1` 结尾。Chroma 默认写入 `./data/chroma`，该目录会在首次启动時创建。

常用配置：

| 变量 | 用途 | 默认值 |
| --- | --- | --- |
| `API_KEY` | 兼容接口密钥 | 必填 |
| `BASE_URL` | API 根地址 | `https://api.openai.com/v1` |
| `CHAT_MODEL` | 对话模型名称 | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Embedding 模型名称 | `text-embedding-3-small` |
| `CHROMA_DB_DIR` | Chroma 持久化目录 | `./data/chroma` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 切分长度和重叠 | `1000` / `150` |
| `TOP_K` | 检索数量 | `5` |
| `MAX_UPLOAD_MB` | 单文件上限 | `25` |
| `API_BASE_URL` | Streamlit 访问后端地址 | `http://127.0.0.1:8000` |

## 启动

打开两个终端并在两边激活虚拟环境。先启动 API：

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

另一个终端启动前端：

```powershell
streamlit run app.py
```

浏览器打开 Streamlit 输出的地址。左侧上传并建立索引，右侧提问。回答下方的引用来源中会显示匹配到的原文块、文件名和 PDF 页码。

## API

- `GET /health`：存活检查
- `POST /documents/upload`：multipart 字段 `file` 上传文档并暂存解析结果
- `POST /documents/index`：JSON `{"filename":"example.pdf"}` 建立或更新索引
- `GET /documents`：列出已索引文件
- `POST /chat`：JSON `{"question":"问题"}`，返回答案及引用
- `POST /chat/stream`：同样的 JSON 请求体，以 Server-Sent Events 返回 `citations`、`token`、`error` 和结束事件

Swagger 文档可在服务启动后访问 `/docs`。

## 索引和数据说明

同名文件再次上传并成功完成 Embedding 后，会删除该文件旧的文本块并写入新内容。Chroma 使用本地持久化目录，重启服务后索引仍保留。PDF 逐页解析，页码会随每个文本块保存。扫描版 PDF 没有可提取文本，需要先进行 OCR。

上传接口的待索引解析结果暂存在当前 API 进程内存中，因此上传后应请求同一服务实例的索引接口。多进程或多实例生产部署时，应将该暂存流程换成共享对象存储和任务队列，并增加认证、租户隔离、审计与备份策略。当前实现将该流程限制在单进程，便于实习项目本地运行和验证。

## 错误处理与重试

Embedding 和聊天完成请求对限流、网络异常及服务端错误最多重试 4 次，并使用指数退避。格式错误、无效密钥等客户端错误不会无限重试。API 返回适当 HTTP 状态码，并在服务端日志记录异常。不要提交 `.env` 或将 API 密钥写入代码。
