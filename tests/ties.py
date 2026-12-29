"""Exercise the production compiler at exact ties and unequal close scores."""

import numpy as np
from playwright.sync_api import sync_playwright
from compiler.css import compile_css, compact

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page()
    css = compact(compile_css([(np.eye(10), np.zeros(10))]))
    page.set_content("<style>" + css + '</style><div class="network" id="node"></div>')
    for x in [
        np.zeros(10),
        np.array([-4, -3, 0, -2, 0, -1, -3, 0, -6, -8]),
        np.arange(-10, 0) * 0.0001,
    ]:
        winner = page.evaluate(
            """xs=>{xs.forEach((v,i)=>node.style.setProperty('--x'+i,v));return +getComputedStyle(node).getPropertyValue('--winner')}""",
            x.tolist(),
        )
        assert winner == x.argmax()
    print("Production argmax passed three ten-way fixtures")
