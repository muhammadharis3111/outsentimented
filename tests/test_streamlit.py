from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "deploy" / "streamlit_app.py"


def test_streamlit_inference_and_stale_results():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert app.text_area[0].value == "Operating profit increased from the previous year."
    app.button[3].click().run()
    assert not app.exception
    assert len(app.metric) == 2
    assert {metric.value.lower() for metric in app.metric} <= {"negative", "neutral", "positive"}
    app.text_area[0].set_value("The company reported a decline in revenue.").run()
    assert not app.metric
    app.button[3].click().run()
    assert len(app.metric) == 2
    app.button[2].click().run()
    assert not app.metric


def test_streamlit_rejects_blank_input():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.text_area[0].set_value("   ").run()
    app.button[3].click().run()
    assert app.warning
    assert not app.metric
    assert not app.exception
