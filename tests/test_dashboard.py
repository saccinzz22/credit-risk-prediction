from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize(
    "page",
    [
        "Overview",
        "Exploratory analysis",
        "Model comparison",
        "Individual assessment",
        "Batch analysis",
        "Threshold analysis",
        "Explainability & fairness",
    ],
)
def test_dashboard_pages(page):
    app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=30).run()
    app.radio[0].set_value(page).run()
    assert not app.exception
    assert app.title[0].value == page
