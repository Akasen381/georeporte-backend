"""Smoke test de compilación y renderizado end-to-end del tablero Streamlit."""

import py_compile
from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_app_compiles_loads_and_renders():
    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    py_compile.compile(str(app_path), doraise=True)
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) == 11
