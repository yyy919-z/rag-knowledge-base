"""集中读取和校验应用配置。"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """通过环境变量或项目根目录的 .env 文件配置服务。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    api_key: SecretStr = Field(alias="API_KEY")
    base_url: str = Field(default="https://api.openai.com/v1", alias="BASE_URL")
    chat_model: str = Field(default="gpt-4o-mini", alias="CHAT_MODEL")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    chroma_db_dir: Path = Field(default=Path("./data/chroma"), alias="CHROMA_DB_DIR")
    chroma_collection: str = Field(default="knowledge_base", alias="CHROMA_COLLECTION")
    chunk_size: int = Field(default=1000, ge=100, le=10000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, ge=0, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=5, ge=1, le=20, alias="TOP_K")
    max_upload_mb: int = Field(default=25, ge=1, le=200, alias="MAX_UPLOAD_MB")
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    """缓存配置实例，避免不同模块重复解析环境变量。"""
    return Settings()
