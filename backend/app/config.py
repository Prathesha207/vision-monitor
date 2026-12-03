from pathlib import Path
import os
import sys
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator

from app.core.app_paths import DATABASE_PATH as _USER_DATA_DB_PATH

_ROOT = Path(__file__).parent.parent
_ENV_PATH = _ROOT / ".env"
_DEFAULT_DB_PATH = (
    _USER_DATA_DB_PATH if getattr(sys, "frozen", False) else (_ROOT / "duck_monitor.db").resolve()
)


class Settings(BaseSettings):
    DATABASE_URL: str = f"sqlite:///{_DEFAULT_DB_PATH.as_posix()}"
    APP_NAME: str = "Duck Monitor Command Center"
    DEBUG: bool = True

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, v):
        if isinstance(v, str) and v.startswith("sqlite:///"):
            raw_path = v[len("sqlite:///"):]
            # Frozen builds must always use the writable per-user data directory
            if getattr(sys, "frozen", False):
                target = Path(raw_path)
                if not target.is_absolute() or not target.parent.exists() or not os.access(target.parent, os.W_OK):
                    _DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                    return f"sqlite:///{_DEFAULT_DB_PATH.as_posix()}"
                return f"sqlite:///{target.resolve().as_posix()}"

            # If path is relative (e.g. ./duck_monitor.db or duck_monitor.db), anchor to _ROOT
            if not os.path.isabs(raw_path) or raw_path.startswith("./") or raw_path.startswith(".\\"):
                clean_path = raw_path.lstrip("./").lstrip(".\\")
                target = (_ROOT / clean_path).resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                return f"sqlite:///{target.as_posix()}"

            # Guard against stale hardcoded paths (e.g. after moving or renaming the backend folder)
            target = Path(raw_path)
            if not target.parent.exists() or not os.access(target.parent, os.W_OK):
                _DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                return f"sqlite:///{_DEFAULT_DB_PATH.as_posix()}"
        return v

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug(cls, v):
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "debug", "dev", "development")
        return bool(v)

    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
