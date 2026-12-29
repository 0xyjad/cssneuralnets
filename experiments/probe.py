from playwright.sync_api import sync_playwright


def prop(k):
    return f'@property --{k} {{syntax:"<number>";inherits:true;initial-value:0}}'


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page()
    chain = "".join(
        f"--a{i}:calc(var(--a{i - 1}) + var(--a{i - 1}));" for i in range(1, 21)
    )
    for typed in [False, True]:
        page.set_content(
            "<style>"
            + "".join(prop(f"a{i}") for i in range(21) if typed)
            + "#n{--a0:1;"
            + chain
            + "}</style><div id=n></div>"
        )
        print(
            "typed",
            typed,
            "depth20 length/value",
            page.eval_on_selector(
                "#n",
                "(e)=>{let v=getComputedStyle(e).getPropertyValue('--a20');return [v.length,v.slice(0,20)]}",
            ),
        )
    page.set_content(
        "<style>"
        + "".join(map(prop, ["h", "s", "p"]))
        + "#n{--h:max(0,var(--x) * 2 - var(--y));--s:calc(var(--h) - 1);--p:max(0,sign(var(--s)))}</style><div id=n></div>"
    )
    for x, y in [(0, 1), (1, 1), (2, 1)]:
        values = page.eval_on_selector(
            "#n",
            """(e,[x,y])=>{e.style.cssText='--x:'+x+';--y:'+y;return ['h','s','p'].map(k=>+getComputedStyle(e).getPropertyValue('--'+k))}""",
            [x, y],
        )
        h = max(0, 2 * x - y)
        assert values == [h, h - 1, int(h > 1)]
        print(x, y, values)
    print(
        page.evaluate(
            """Object.fromEntries(['opacity:abs(-1)','opacity:clamp(0,1,2)','opacity:if(style(--a: 1): 1; else: 0)','selector(:has(:checked))'].map(q=>[q,CSS.supports(q)]))"""
        )
    )
