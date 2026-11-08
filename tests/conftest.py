from __future__ import annotations

from pathlib import Path
import pytest

from fluxtomo.config import ServerConfig


@pytest.fixture
def tmp_server_cfg(tmp_path: Path) -> ServerConfig:
    data_dir = tmp_path / "fluxtomo_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return ServerConfig(
        env="test",
        data_dir=data_dir,
        db_url=f"sqlite:///{data_dir / 'test.db'}",
        max_concurrent_jobs=1,
        workers=2,
        api_key="",
    )
