"""Download raw law HTML from mevzuat.gov.tr into data/raw/.

Files are cached: an existing file is not downloaded again (use --force).
Run: uv run python -m mevzuat_rag.fetch
"""

import argparse
import time
from pathlib import Path

import httpx

from mevzuat_rag.laws import LAWS

RAW_DIR = Path("data/raw")
HEADERS = {"User-Agent": "mevzuat-rag (personal research project)"}


def fetch_all(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers=HEADERS, timeout=60, follow_redirects=True) as client:
        for law in LAWS:
            out = RAW_DIR / f"{law.no}.html"
            if out.exists() and not force:
                print(f"skip  {law.no} {law.short} (cached)")
                continue
            resp = client.get(law.source_url)
            resp.raise_for_status()
            out.write_text(resp.text, encoding="utf-8")
            print(f"saved {law.no} {law.short} ({len(resp.text) // 1024} KB)")
            time.sleep(1)  # be polite to a public government server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download cached files")
    fetch_all(ap.parse_args().force)
