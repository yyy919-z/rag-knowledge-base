"""Streamlit 知识库界面，调用本地 FastAPI 服务。"""
import json

import requests
import streamlit as st

from config import get_settings

settings = get_settings()
st.set_page_config(page_title="知识库问答", page_icon="📚", layout="wide")
st.title("📚 RAG 知识库问答")

with st.sidebar:
    st.header("知识库管理")
    uploaded = st.file_uploader("上传 PDF、TXT 或 Markdown", type=["pdf", "txt", "md"])
    if uploaded is not None and st.button("上传并建立索引", type="primary"):
        try:
            with st.spinner("正在上传并索引…"):
                upload_response = requests.post(
                    f"{settings.api_base_url}/documents/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
                    timeout=120,
                )
                upload_response.raise_for_status()
                index_response = requests.post(
                    f"{settings.api_base_url}/documents/index",
                    json={"filename": uploaded.name},
                    timeout=300,
                )
                index_response.raise_for_status()
            st.success(f"已索引 {index_response.json()['chunks_indexed']} 个文本块")
        except requests.RequestException as exc:
            st.error(f"上传或索引失败：{exc}")
    try:
        response = requests.get(f"{settings.api_base_url}/documents", timeout=10)
        response.raise_for_status()
        st.caption("已入库文件")
        for filename in response.json().get("documents", []):
            st.write(f"• {filename}")
    except requests.RequestException:
        st.info("无法连接后端，请先启动 FastAPI 服务")

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            with st.expander("引用来源"):
                for index, citation in enumerate(message["citations"], start=1):
                    metadata = citation.get("metadata", {})
                    page = metadata.get("page")
                    location = f"第 {page} 页" if page else "文本片段"
                    st.markdown(f"**{index}. {metadata.get('filename', '未知文件')} · {location}**")
                    st.code(citation.get("chunk", ""), language="text")

question = st.chat_input("请输入关于知识库的问题")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        answer_area = st.empty()
        citations: list[dict] = []
        answer = ""
        try:
            with requests.post(
                f"{settings.api_base_url}/chat/stream",
                json={"question": question},
                stream=True,
                timeout=(10, 300),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    event = json.loads(payload)
                    if event.get("type") == "citations":
                        citations = event.get("citations", [])
                    elif event.get("type") == "token":
                        answer += event.get("content", "")
                        answer_area.markdown(answer + "▌")
                    elif event.get("type") == "error":
                        raise RuntimeError(event.get("message", "模型生成失败"))
            answer_area.markdown(answer or "（模型没有返回文本）")
            if citations:
                with st.expander("引用来源", expanded=True):
                    for index, citation in enumerate(citations, start=1):
                        metadata = citation.get("metadata", {})
                        page = metadata.get("page")
                        location = f"第 {page} 页" if page else "文本片段"
                        st.markdown(f"**{index}. {metadata.get('filename', '未知文件')} · {location}**")
                        st.code(citation.get("chunk", ""), language="text")
            st.session_state.messages.append({"role": "assistant", "content": answer, "citations": citations})
        except Exception as exc:
            st.error(f"问答请求失败：{exc}")
