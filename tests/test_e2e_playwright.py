from __future__ import annotations

from pathlib import Path
import socket
import threading
import time

import pytest
import uvicorn

from fluxtomo.config import ServerConfig
from fluxtomo.server.app import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_playwright_end_to_end_ui(tmp_path: Path) -> None:
    pw = pytest.importorskip("playwright.sync_api")
    dist_dir = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if not (dist_dir / "index.html").exists():
        pytest.skip("frontend/dist not compiled yet (run 'npm run build' in frontend/).")

    port = _free_port()
    cfg = ServerConfig(
        data_dir=tmp_path / "e2e_data",
        db_url=f"sqlite:///{tmp_path / 'e2e.db'}",
        frontend_dist=dist_dir,
        max_concurrent_jobs=1,
        workers=2,
    )
    app = create_app(srv_cfg=cfg, frontend_dist_dir=dist_dir)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(40):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)

        with pw.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            assert "FluxTomo" in page.title()

            # Launch preset from sidebar & wait for completed matrix render
            page.get_by_text("Launch SARS-CoV-2 Gillespie Demo").click()
            page.get_by_text("Pairwise Non-Equilibrium Flux Tomography").wait_for(timeout=120000)
            page.get_by_text("C4 Curl Complex").click()
            page.get_by_text("State Complex").wait_for(timeout=15000)
            page.get_by_text("3D Structure").click()
            page.get_by_text("3D Structural Flux Mapping").wait_for(timeout=15000)
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
