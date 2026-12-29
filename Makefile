PY=.venv/bin/python
.PHONY: install train compile serve test bench experiments
install:
	uv venv --allow-existing --python 3.12
	uv pip install -r requirements.txt
	.venv/bin/playwright install firefox webkit
train:
	$(PY) -m training.train
compile:
	$(PY) -m demo.build
serve:
	$(PY) -m http.server --bind 127.0.0.1 --directory demo 8000
test:
	$(PY) experiments/probe.py
	$(PY) -m tests.ties
	$(PY) -m tests.browser
bench:
	$(PY) -m benchmarks.run
experiments:
	$(PY) -m experiments.layout
