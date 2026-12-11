"""End-to-end UI test + screenshots of the running SafeSpeak app.

    streamlit run app.py                     # in one terminal
    python scripts/take_screenshots.py       # in another (uses Microsoft Edge or Chrome via Playwright)

Visits every page, performs the main interactions (single analysis with LIME,
CSV batch analysis, explanations), fails if Streamlit shows an exception and
saves screenshots to docs/screenshots/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
SAMPLE = ROOT / "docs" / "sample_batch_hatecheck_es.csv"


def wait_idle(page: Page, timeout: float = 600) -> None:
    """Wait until Streamlit has finished running the script."""
    t0 = time.time()
    page.wait_for_timeout(800)
    while time.time() - t0 < timeout:
        running = page.locator('[data-testid="stStatusWidget"]').count() > 0 and \
            page.locator('[data-testid="stStatusWidget"]').first.is_visible()
        spinners = page.locator('[data-testid="stSpinner"]').count()
        if not running and spinners == 0:
            page.wait_for_timeout(1200)
            return
        page.wait_for_timeout(500)
    raise TimeoutError("Streamlit did not become idle")


def check_errors(page: Page, name: str) -> None:
    n = page.locator('[data-testid="stException"]').count()
    if n:
        txt = page.locator('[data-testid="stException"]').first.inner_text()
        raise RuntimeError(f"[{name}] Streamlit exception on page:\n{txt[:2000]}")


def shot(page: Page, name: str) -> None:
    check_errors(page, name)
    h = page.evaluate(
        "() => { const m = document.querySelector('[data-testid=\"stMain\"]') || document.body;"
        " return Math.max(m.scrollHeight, document.body.scrollHeight); }")
    page.set_viewport_size({"width": 1440, "height": min(max(900, int(h) + 40), 7000)})
    page.wait_for_timeout(900)
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
    page.set_viewport_size({"width": 1440, "height": 900})
    print(f"  saved {name}.png")


def goto(page: Page, title: str) -> None:
    page.get_by_role("link", name=title).first.click()
    wait_idle(page)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--channel", default="msedge", help="msedge | chrome | chromium")
    ap.add_argument("--model", default=None, help="'TF-IDF' or 'BETO' radio to select on analysis pages")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=None if args.channel == "chromium" else args.channel)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(args.url)
        wait_idle(page)
        print("Home")
        shot(page, "01_home")

        print("Text Analyzer")
        goto(page, "Text Analyzer")
        if args.model:
            page.get_by_text(args.model, exact=False).first.click()
            wait_idle(page)
        page.get_by_label("Spanish text").fill("Las personas merecen respeto independientemente de su origen.")
        page.get_by_role("button", name="Analyze text").click()
        wait_idle(page)
        page.get_by_text("PREDICTED CATEGORY").wait_for(timeout=600_000)
        shot(page, "02_text_analyzer")

        print("Batch Analysis")
        goto(page, "Batch Analysis")
        page.locator('input[type="file"]').set_input_files(str(SAMPLE))
        wait_idle(page)
        page.get_by_role("button", name="Analyze").first.click()
        wait_idle(page)
        page.get_by_role("button", name="Download results (CSV)").wait_for(timeout=600_000)
        shot(page, "03_batch_analysis")

        print("Explainable AI")
        goto(page, "Explainable AI")
        page.get_by_label("Spanish text").fill("No pienso que las mujeres sean inferiores a nadie.")
        page.get_by_role("button", name="Explain", exact=True).click()
        wait_idle(page)
        page.get_by_text("LIME word contributions").first.wait_for(timeout=900_000)
        shot(page, "04_explainable_ai")
        page.get_by_role("tab", name="Global view (Logistic Regression)").click()
        wait_idle(page)
        shot(page, "05_explainable_ai_global")

        for title, name in (("Analytics Dashboard", "06_analytics"), ("Model Evaluation", "07_model_evaluation"),
                            ("About SafeSpeak", "08_about")):
            print(title)
            goto(page, title)
            shot(page, name)
        browser.close()
    print("All pages rendered without Streamlit exceptions.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {exc}")
        sys.exit(1)
