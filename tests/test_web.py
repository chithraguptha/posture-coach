"""Runs the web version (web/index.html) in a real Chromium with a stubbed pose model,
fed by the same 3D-projected poses as the desktop tests. Skipped if Playwright isn't installed."""
import json
import os
import time

import numpy as np
import pytest

from poses import SLIGHT_SLOUCH, W, H, front

pw = pytest.importorskip("playwright.sync_api")

PAGE = os.path.join(os.path.dirname(__file__), "..", "web", "index.html")
STUB = """const FilesetResolver={forVisionTasks:async()=>({})};
const PoseLandmarker={createFromOptions:async()=>({detectForVideo:()=>({landmarks:window.__lm?[window.__lm]:[]})})};"""


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    src = open(PAGE).read()
    imp = 'import {PoseLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";'
    assert imp in src
    src = src.replace(imp, STUB).replace("const judge=new Judge();", "const judge=new Judge();window.__hp=headPose;window.__corr=bgCorrelation;")
    src = src.replace('href="https://fonts.googleapis.com', 'href="data:,')
    path = tmp_path_factory.mktemp("web") / "index.html"
    path.write_text(src)
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
        pg = browser.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(path.as_uri())
        pg.errors = errors
        yield pg
        browser.close()


def px(L, i):
    return {"x": L[i]["x"] * W, "y": L[i]["y"] * H, "v": 1}


def test_head_angles_match_truth(page):
    base = page.evaluate("([n,l,r])=>window.__hp(n,l,r)", [px(front(), i) for i in (0, 7, 8)])
    for pitch, yaw, roll in [(15, 0, 0), (-10, 0, 0), (0, 25, 0), (0, -30, 0), (0, 0, 10), (12, -15, 6), (20, 20, -8)]:
        L = front(pitch=pitch, yaw=yaw, head_roll=roll)
        r = page.evaluate("([n,l,r])=>window.__hp(n,l,r)", [px(L, i) for i in (0, 7, 8)])
        assert r["pitch"] - base["pitch"] == pytest.approx(pitch, abs=4)
        assert r["yaw"] - base["yaw"] == pytest.approx(yaw, abs=4)
        assert r["roll"] - base["roll"] == pytest.approx(roll, abs=4)


def test_background_correlation(page):
    same, darker, shifted = page.evaluate("""()=>{const mk=(sh)=>{const g=new Float32Array(64*36),m=new Uint8Array(64*36).fill(1);
      for(let y=0;y<36;y++)for(let x=0;x<64;x++){const yy=y+sh;g[y*64+x]=128+60*Math.sin(x*.7)+50*Math.cos(yy*.9)+30*Math.sin((x+yy)*.33)}return {g,mask:m}};
      const a=mk(0);return [window.__corr(a,mk(0)),window.__corr(a,{g:mk(0).g.map(v=>v*.6+40),mask:a.mask}),window.__corr(a,mk(4))]}""")
    assert same > 0.99 and darker > 0.99 and shifted < 0.6


def test_monitoring_end_to_end(page):
    rng = np.random.default_rng(0)

    def jit(**kw):
        kw["dy_sh"] = kw.get("dy_sh", 0) + rng.normal(0, 2)
        kw["dy_head"] = kw.get("dy_head", 0) + rng.normal(0, 2)
        return front(**kw)

    def hold(fn, secs):
        seen = set()
        t = time.time()
        while time.time() - t < secs:
            page.evaluate("window.__lm=" + json.dumps(fn()))
            page.wait_for_timeout(100)
            seen.add(page.inner_text("#big"))
        return seen

    big = lambda: page.inner_text("#big")  # noqa: E731
    why = lambda: page.inner_text("#why")  # noqa: E731
    blocked = lambda: page.evaluate("document.body.classList.contains('blocked')")  # noqa: E731

    page.evaluate("window.__lm=" + json.dumps(front()))
    page.click("#start")
    page.wait_for_timeout(800)
    page.click("summary")
    page.uncheck("#drift")  # the fake webcam is an animation
    page.select_option("#delay", "3")
    page.select_option("#blkAfter", "0")
    page.select_option("#hold", "3")
    page.click("#calib")
    hold(jit, 9.5)
    noise = page.evaluate("JSON.parse(localStorage.getItem('pm_base4')).front.noise")
    assert {"slump", "pitch"} <= set(noise)

    hold(jit, 3)
    assert big() == "Good posture"
    hold(lambda: jit(yaw=40, pitch=10), 4)
    assert big() == "Good posture" and page.inner_text("#r_neck b") == "turned"
    hold(jit, 3)
    seen = hold(lambda: jit(**SLIGHT_SLOUCH), 0.5) | hold(jit, 3)
    assert not {"Watch it", "Fix posture"} & seen
    hold(lambda: jit(**SLIGHT_SLOUCH), 4.5)
    assert big() in ("Watch it", "Fix posture")
    hold(lambda: jit(**SLIGHT_SLOUCH), 4)
    assert blocked()
    hold(jit, 7)
    assert not blocked()
    hold(lambda: jit(pitch=22), 5)
    assert "look down" in why()
    assert page.errors == []
