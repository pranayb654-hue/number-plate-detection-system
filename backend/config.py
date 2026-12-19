from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


def _discover_tesseract_cmd() -> str | None:
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd

    candidates = [
        r"C:\Users\Pranay Bhaskar\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "BharatANPR Vision API"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    MAX_UPLOAD_MB: int = 10
    MAX_BATCH_FILES: int = 20
    TESSERACT_CMD: str = ""
    TESSDATA_PREFIX: str = ""
    LOG_PLATE_TEXT: bool = False
    STORE_UPLOADS: bool = False

    @property
    def cors_origin_list(self) -> List[str]:
        raw = self.CORS_ORIGINS.strip()
        if not raw:
            return ["http://localhost:3000"]
        if raw == "*":
            return ["*"]
        return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @property
    def resolved_tesseract_cmd(self) -> str | None:
        if self.TESSERACT_CMD and Path(self.TESSERACT_CMD).exists():
            return self.TESSERACT_CMD
        return _discover_tesseract_cmd()


settings = Settings()
