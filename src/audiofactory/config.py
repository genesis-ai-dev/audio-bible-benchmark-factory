"""Runtime configuration and credential redaction utilities."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv

SENSITIVE_QUERY_KEYS = frozenset(
    {"key", "signature", "key-pair-id", "policy", "x-amz-signature", "x-amz-credential", "token"}
)
_KEY_PATTERN = re.compile(
    r"([?&](?:key|Signature|Key-Pair-Id|Policy|token)=)[^&\s\"']+|dc_live_[A-Za-z0-9_-]+",
    re.IGNORECASE,
)


def sanitize_url(url: str | None) -> str | None:
    """Strip API keys and CloudFront signing parameters before persisting any URL."""
    if not url:
        return url
    parts = urlsplit(url)
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in SENSITIVE_QUERY_KEYS
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(clean_query), ""))


def redact_secrets(text: str) -> str:
    """Scrub query-string credentials and bearer tokens from logs or exception messages."""
    return _KEY_PATTERN.sub(lambda m: f"{m.group(1)}REDACTED" if m.group(1) else "dc_live_REDACTED", text)


@dataclass(frozen=True)
class FactoryConfig:
    repo_root: Path
    data_dir: Path
    runs_dir: Path
    catalog_db: Path
    ebible_corpus_dir: Path | None
    api_base_url: str = "https://4.dbt.io/api"
    datacommons_base_url: str = "https://datacommons.bible/api/v1"

    @classmethod
    def load(cls, repo_root: str | Path | None = None, env_file: str | Path | None = None) -> FactoryConfig:
        root = Path(repo_root).expanduser().resolve() if repo_root else _discover_repo_root()
        dotenv_path = Path(env_file).expanduser().resolve() if env_file else (root / ".env")
        if dotenv_path.is_file():
            load_dotenv(dotenv_path, override=False)

        raw_data = os.environ.get("AUDIO_FACTORY_DATA_DIR", "").strip()
        if raw_data:
            data_dir = Path(raw_data).expanduser()
            if not data_dir.is_absolute():
                data_dir = (root / data_dir).resolve()
            else:
                data_dir = data_dir.resolve()
        else:
            data_dir = (root / "data").resolve()

        raw_ebible = os.environ.get("EBIBLE_CORPUS_DIR", "").strip()
        ebible_dir = Path(raw_ebible).expanduser().resolve() if raw_ebible else None

        runs_dir = (root / "runs").resolve()
        catalog_db = data_dir / "catalog" / "catalog.sqlite3"
        return cls(
            repo_root=root,
            data_dir=data_dir,
            runs_dir=runs_dir,
            catalog_db=catalog_db,
            ebible_corpus_dir=ebible_dir,
        )

    def require_api_key(self) -> str:
        """Load BIBLE_BRAIN_ACCESS_KEY strictly at execution time (never cached in files)."""
        key = os.environ.get("BIBLE_BRAIN_ACCESS_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "BIBLE_BRAIN_ACCESS_KEY is not set. Add it to .env (gitignored) or export it in your shell."
            )
        return key

    def require_datacommons_api_key(self) -> str:
        """Load DATA_COMMONS_API_KEY strictly at execution time (never cached in files)."""
        key = os.environ.get("DATA_COMMONS_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "DATA_COMMONS_API_KEY is not set. Create an org key at https://datacommons.bible/dashboard "
                "and add DATA_COMMONS_API_KEY=... to .env (gitignored)."
            )
        return key

    def require_langquest_read_token(self) -> str:
        """Load LANGQUEST_READ_TOKEN (or CLAUDE_READ_TOKEN) strictly at execution time."""
        key = (
            os.environ.get("LANGQUEST_READ_TOKEN", "").strip()
            or os.environ.get("CLAUDE_READ_TOKEN", "").strip()
        )
        if not key:
            raise RuntimeError(
                "LANGQUEST_READ_TOKEN (or CLAUDE_READ_TOKEN) is not set. "
                "Export it in your shell or add it to .env (gitignored)."
            )
        return key


def _discover_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "audiofactory").is_dir():
            return candidate
    return cwd
