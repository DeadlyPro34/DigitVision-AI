"""Capture the running local Streamlit pages with a separate headless Chrome.

Run with the project virtual environment while Streamlit is listening on 8765.
"""
import asyncio
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

from tornado.websocket import websocket_connect

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT = Path(__file__).resolve().parent / "screenshots"
PAGES = [
    ("Model_Analytics", "Model Analytics", "model-analytics"),
    ("Model_Comparison", "CNN vs ANN Model Comparison", "model-comparison"),
    ("Explainable_AI", "Intermediate CNN Feature Maps", "explainable-ai"),
]


async def capture_page(target, title, filename):
    ws = await websocket_connect(target["webSocketDebuggerUrl"], max_message_size=50 * 1024 * 1024)
    sequence = 0

    async def command(method, params=None):
        nonlocal sequence
        sequence += 1
        ident = sequence
        ws.write_message(json.dumps({"id": ident, "method": method, "params": params or {}}))
        while True:
            reply = json.loads(await ws.read_message())
            if reply.get("id") == ident:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]

    try:
        await command("Page.enable")
        await command("Emulation.setDeviceMetricsOverride", {
            "width": 1600, "height": 1100, "deviceScaleFactor": 1, "mobile": False,
        })
        await command("Page.navigate", {"url": "http://127.0.0.1:8765/" + target["page"]})
        for _ in range(120):
            result = await command("Runtime.evaluate", {
                "expression": "document.body && document.body.innerText.includes(" + json.dumps(title) + ")",
                "returnByValue": True,
            })
            if result.get("result", {}).get("value"):
                break
            await asyncio.sleep(0.5)
        else:
            raise TimeoutError("Page did not render: " + title)
        await asyncio.sleep(6)
        shot = await command("Page.captureScreenshot", {
            "format": "png", "captureBeyondViewport": False,
        })
        (OUTPUT / (filename + ".png")).write_bytes(base64.b64decode(shot["data"]))
    finally:
        ws.close()


async def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = subprocess.Popen([
            CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
            "--no-default-browser-check", "--window-size=1600,1100", "--remote-debugging-port=0", "--user-data-dir=" + profile,
            "about:blank",
        ], creationflags=subprocess.CREATE_NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            for _ in range(100):
                if port_file.exists():
                    break
                await asyncio.sleep(0.2)
            port = port_file.read_text().splitlines()[0]
            with urlopen("http://127.0.0.1:" + port + "/json/list") as response:
                target = next(t for t in json.load(response) if t["type"] == "page")
            for page, title, filename in PAGES:
                await capture_page({**target, "page": page}, title, filename)
                print("Saved", filename, flush=True)
        finally:
            browser.terminate()
            browser.wait(timeout=15)


if __name__ == "__main__":
    asyncio.run(main())
