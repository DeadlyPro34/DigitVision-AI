"""Capture submission screenshots from an isolated local Streamlit instance.

Start a copy of the app on port 8766 with an empty data directory first.
Uses a separate headless Chrome profile and records actual UI outputs.
"""
import asyncio
import base64
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image
from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "screenshots" / "submission"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://127.0.0.1:8766"


def fixture_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Browser:
    def __init__(self, socket):
        self.socket = socket
        self.seq = 0

    async def call(self, method, params=None):
        self.seq += 1
        ident = self.seq
        self.socket.write_message(json.dumps({"id": ident, "method": method, "params": params or {}}))
        while True:
            result = json.loads(await self.socket.read_message())
            if result.get("id") == ident:
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result["result"]

    async def js(self, expression):
        result = await self.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result.get("result", {}).get("value")

    async def wait(self, expression, timeout=90):
        for _ in range(int(timeout * 2)):
            if await self.js(expression):
                return
            await asyncio.sleep(0.5)
        raise TimeoutError(expression)

    async def contains(self, text):
        await self.wait("document.body && document.body.innerText.includes(" + json.dumps(text) + ")")

    async def click_text(self, text, selector="button,label,[role=tab]"):
        expression = """(() => {
            const el = Array.from(document.querySelectorAll(%s)).find(e =>
                e.textContent.trim() === %s && e.getClientRects().length);
            if (!el) return false;
            el.click(); return true;
        })()""" % (json.dumps(selector), json.dumps(text))
        await self.wait(expression)

    async def navigate(self, page, title):
        await self.call("Page.navigate", {"url": BASE + "/" + page})
        await self.contains(title)
        await asyncio.sleep(2)

    async def upload(self, path):
        await self.click_text("Upload Image", "[role=tab]")
        await asyncio.sleep(2)
        await self.wait("!!document.querySelector('input[type=file]')")
        await self.call("DOM.enable")
        root = (await self.call("DOM.getDocument"))["root"]["nodeId"]
        node = (await self.call("DOM.querySelector", {"nodeId": root, "selector": "input[type=file]"}))["nodeId"]
        await self.call("DOM.setFileInputFiles", {"nodeId": node, "files": [str(path)]})
        try:
            await self.wait("document.body && document.body.innerText.includes('Predict Uploaded Image')", timeout=25)
        except TimeoutError:
            print("Upload page text:", (await self.js("document.body.innerText"))[:4500], flush=True)
            await self.shot("upload-debug")
            raise
        await asyncio.sleep(1)

    async def shot(self, name):
        await asyncio.sleep(2)
        result = await self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        (OUT / (name + ".png")).write_bytes(base64.b64decode(result["data"]))
        print("Captured", name, flush=True)


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orientation = fixture_module("test_orientation")
    colors = fixture_module("test_hsv_color_extraction")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        temp = Path(temp)
        Image.fromarray(colors._make_decorative_orange_red_14()).save(temp / "decorative.png")
        orientation._mnist_pair_25().rotate(90, expand=True).save(temp / "rotated.png")
        single = orientation._mnist_sequence("3")
        single.save(temp / "single.png")
        orientation._mnist_sequence("123").save(temp / "multi.png")
        invalid = np.zeros((180, 240, 3), dtype=np.uint8)
        cv2.putText(invalid, "A", (55, 135), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8, cv2.LINE_AA)
        Image.fromarray(invalid).save(temp / "invalid.png")
        expr = np.zeros((160, 420, 3), dtype=np.uint8)
        cv2.putText(expr, "2", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        cv2.line(expr, (150, 70), (150, 106), (255, 255, 255), 5)
        cv2.line(expr, (132, 88), (168, 88), (255, 255, 255), 5)
        cv2.putText(expr, "3", (240, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        Image.fromarray(expr).save(temp / "expression.png")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            browser = subprocess.Popen([
                CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                "--window-size=1600,1100", "--remote-debugging-port=0",
                "--user-data-dir=" + profile, "about:blank",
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
                ws = await websocket_connect(target["webSocketDebuggerUrl"], max_message_size=50 * 1024 * 1024)
                b = Browser(ws)
                await b.call("Page.enable")
                await b.call("Emulation.setDeviceMetricsOverride", {
                    "width": 1600, "height": 1100, "deviceScaleFactor": 1, "mobile": False,
                })
                for page, title, name in ([] if "--recognition-only" in sys.argv else [
                    ("app", "DigitVision AI", "overview"),
                    ("Model_Analytics", "Model Analytics", "model-analytics"),
                    ("Model_Comparison", "CNN vs ANN Model Comparison", "model-comparison"),
                    ("Explainable_AI", "Intermediate CNN Feature Maps", "explainable-ai"),
                    ("Dataset_Explorer", "Dataset Explorer", "dataset-explorer"),
                ]):
                    await b.navigate(page, title)
                    await b.shot(name)
                for name, file, mode, expected in [
                    ("single-digit", "single.png", None, "Predicted digit"),
                    ("multi-digit", "multi.png", "Multi-Digit Number", "Recognized number"),
                    ("expression", "expression.png", "Mathematical Expression", "Calculated result"),
                    ("decorative-14", "decorative.png", "Multi-Digit Number", "Recognized number"),
                    ("rotated-number", "rotated.png", "Multi-Digit Number", "Recognized number"),
                    ("invalid-input", "invalid.png", None, "Unable to reliably recognize input"),
                ]:
                    await b.navigate("Digit_Recognition", "Recognition Studio")
                    if mode:
                        await b.click_text(mode, "label")
                        await asyncio.sleep(2)
                    await b.upload(temp / file)
                    if name == "decorative-14":
                        await b.click_text("Color-Based Extraction", "label")
                        await asyncio.sleep(2)
                    if name == "rotated-number":
                        await b.click_text("↷ 90°")
                        await asyncio.sleep(2)
                    await b.click_text("Predict Uploaded Image", "button")
                    await b.contains(expected)
                    await b.shot(name)
                await b.navigate("Prediction_History", "Prediction History")
                await b.shot("prediction-history")
                ws.close()
            finally:
                browser.terminate()
                browser.wait(timeout=15)


if __name__ == "__main__":
    asyncio.run(main())
