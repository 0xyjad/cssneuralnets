import tempfile, unittest
from pathlib import Path
import numpy as np, torch
from torch import nn
from playwright.sync_api import sync_playwright
from cascading import compile_css
from limits.example import model


class CompilerTests(unittest.TestCase):
    def test_rejects_unsupported(self):
        bad = [
            nn.Sequential(),
            nn.ReLU(),
            nn.Conv2d(1, 2, 3),
            nn.Sequential(nn.Linear(3, 2), nn.Linear(4, 5)),
            nn.Sequential(nn.Linear(1, 2), nn.Softmax(dim=-1)),
        ]
        nan = nn.Linear(1, 1)
        nan.bias.data.fill_(float("nan"))
        bad.append(nan)
        hooked = nn.Sequential(nn.Linear(2, 2))
        hooked.register_forward_hook(lambda m, x, y: -y)
        bad.append(hooked)
        for net in bad:
            with self.subTest(net=str(net)), self.assertRaises((TypeError, ValueError)):
                compile_css(net)

    def test_browser(self):
        torch.manual_seed(417)
        with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
            browser = p.chromium.launch(channel="chrome")
            ties = nn.Linear(2, 4)
            ties.weight.data.zero_()
            ties.bias.data.fill_(2)
            for net, n in [
                (model(), 196),
                (
                    nn.Sequential(
                        nn.Linear(4, 6, bias=False),
                        nn.Sequential(nn.Linear(6, 5), nn.ReLU()),
                        nn.Linear(5, 3),
                        nn.ReLU(),
                    ),
                    4,
                ),
                (ties, 2),
            ]:
                path = Path(tmp) / "net.css"
                css = compile_css(net, output=path)
                self.assertEqual(css, path.read_text())
                page = browser.new_page()
                page.set_content(
                    "<style>" + css + "</style><div class=network id=node></div>"
                )
                x = torch.randn(15, n)
                z = net(x).detach().numpy()
                values = page.evaluate(
                    """([xs,k])=>xs.map(x=>{x.forEach((v,i)=>node.style.setProperty('--x'+i,v));let c=getComputedStyle(node);return [...Array.from({length:k},(_,j)=>+c.getPropertyValue('--s'+j)),+c.getPropertyValue('--winner')]})""",
                    [x.tolist(), z.shape[1]],
                )
                np.testing.assert_allclose(
                    np.array(values)[:, :-1], z, atol=0.00025, rtol=0.00002
                )
                np.testing.assert_array_equal(np.array(values)[:, -1], z.argmax(1))
                page.close()


if __name__ == "__main__":
    unittest.main()
