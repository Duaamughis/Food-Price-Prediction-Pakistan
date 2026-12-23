"""Headless smoke test: opens every page of the Streamlit app and fails on any exception."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

PAGES = ["Overview", "Data & Quality", "City Comparison", "Historical Trends", "Statistical Analysis",
         "Price Prediction", "Affordability", "Downloads", "About & Methodology"]

def test_all_pages():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    for p in PAGES:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"{p}: {[e.value for e in at.exception]}"
        print("OK", p, "| widgets:", len(at.main))

if __name__ == "__main__":
    test_all_pages()
