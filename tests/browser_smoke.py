"""Run with python -m pytest -q tests/browser_smoke.py after installing Chromium."""
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def test_analyze_city_on_mobile(tmp_path):
    app = Path(__file__).resolve().parents[1] / 'src/urban_sprawl/dashboard.py'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    with subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', str(app),
                           '--server.headless=true', '--server.address=127.0.0.1',
                           f'--server.port={port}', '--browser.gatherUsageStats=false'], cwd=tmp_path) as server:
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    with urlopen(f'{url}/_stcore/health', timeout=1):
                        break
                except URLError:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise
                    time.sleep(.25)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(viewport={'width': 390, 'height': 844})
                page.route('**/*', lambda route: route.continue_() if route.request.url.startswith(url + '/') else route.abort())
                page.goto(url)
                expect(page.get_by_role('heading', name='Analyze urban expansion')).to_be_visible(timeout=20000)
                run = page.get_by_role('button', name='Run analysis')
                run.focus()
                run.press('Enter')
                expect(page.get_by_role('heading', name='Pune projected expansion map')).to_be_visible(timeout=20000)
                expect(page.get_by_text('Synthetic demo', exact=False).first).to_be_visible()
                expect(page.get_by_text('New urban pixels', exact=True)).to_be_visible()
                expect(page.get_by_test_id('stException')).to_have_count(0)
                browser.close()
        finally:
            server.terminate()
