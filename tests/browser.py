"""Browser-level checks using local files. No inference code in the page."""

import json, re
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from compiler.css import export
from training.train import dataset, forward, layers


def url(name):
    return (Path("demo") / name).resolve().as_uri()


def run(browser, name):
    context = browser.new_context(
        java_script_enabled=False, viewport=dict(width=1320, height=840)
    )
    page = context.new_page()
    urls = []
    page.on("request", lambda req: urls.append(req.url))
    page.goto(url("strict.html"))
    assert not page.locator("script,[onclick]").count()
    _, _, _, _, xs, ys = dataset(64)
    strict = max((r for r in rows if r["n"] == 64), key=lambda r: r["validation"])
    ls = export(layers(strict["name"]))
    seen = set()
    for idx in [0, 1, 5, 1, 0]:
        page.get_by_role("button", name="Clear grid").click()
        for i in np.flatnonzero(xs[idx]):
            page.locator(f"#p{i}").click()
        # Automation reads CSS even when document scripts are disabled.
        read = page.locator(".network").evaluate(
            """e=>{const c=getComputedStyle(e);return [...Array.from({length:64},(_,i)=>+(c.getPropertyValue('--x'+i)||0)),...Array.from({length:10},(_,i)=>+c.getPropertyValue('--s'+i)),+c.getPropertyValue('--winner')]}"""
        )
        np.testing.assert_equal(read[:64], xs[idx])
        _, z = forward(xs[idx], ls)
        np.testing.assert_allclose(read[64:-1], z, atol=0.00025)
        assert read[-1] == z.argmax()
        assert page.locator(".prediction").evaluate(
            "e=>getComputedStyle(e).counterReset"
        ) == "digit " + str(z.argmax())
        seen.add(read[-1])
    assert len(seen) > 1
    page.get_by_role("button", name="Clear grid").click()
    assert page.locator(":checked").count() == 0
    assert all(u.startswith("file:") for u in urls)
    page.screenshot(path=f"results/screenshots/strict-{name}.png")
    context.close()
    ctx = browser.new_context(
        viewport=dict(width=1320, height=840),
        **(
            {
                "record_video_dir": "results/video",
                "record_video_size": dict(width=1320, height=840),
            }
            if name == "chrome"
            else {}
        ),
    )
    page = ctx.new_page()
    page.goto(url("index.html"))
    model = max((r for r in rows if r["n"] > 64), key=lambda r: r["validation"])
    for k in [0, 1, 2, 0]:
        btn = page.locator(".example").nth(k)
        btn.click()
        x = (
            np.frombuffer(bytes.fromhex(btn.get_attribute("data-pixels")), np.uint8)
            / 255
        )
        hidden, z = forward(x, export(layers(model["name"])))
        keys = (
            [f"h0_{i}" for i in range(model["h"])]
            + [f"s{i}" for i in range(10)]
            + ["winner"]
        )
        vals = page.locator(".network").evaluate(
            "(e,ks)=>ks.map(k=>parseFloat(getComputedStyle(e).getPropertyValue('--'+k)))",
            keys,
        )
        np.testing.assert_allclose(
            vals, np.r_[hidden[0], z, z.argmax()], rtol=2e-5, atol=0.00025
        )
        if name == "chrome":
            page.wait_for_timeout(2200)
    page.screenshot(path=f"results/screenshots/showcase-{name}.png")
    page.locator("#clear").click()
    box = page.locator("#pad").bounding_box()
    page.mouse.move(box["x"] + 100, box["y"] + 40)
    page.mouse.down()
    page.mouse.move(box["x"] + 100, box["y"] + 180, steps=12)
    page.mouse.up()
    page.wait_for_timeout(300)
    assert page.locator(".network").evaluate(
        "e=>Array.from(e.style).some(k=>k.startsWith('--x') && +e.style.getPropertyValue(k)>0)"
    )
    video = page.video
    ctx.close()
    if video:
        video.path().replace("results/video/showcase.webm")


if __name__ == "__main__":
    rows = json.loads(Path("results/training.json").read_text())
    with sync_playwright() as p:
        for name, engine, kwargs in [
            ("chrome", p.chromium, {"channel": "chrome"}),
            ("firefox", p.firefox, {}),
            ("webkit", p.webkit, {}),
        ]:
            b = engine.launch(**kwargs)
            run(b, name)
            print(name, b.version, "passed", flush=True)
            b.close()
