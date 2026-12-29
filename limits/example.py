"""Export a trained baseline MNIST model through the public PyTorch API."""

import torch
from torch import nn
from cascading import compile_css
from training.train import layers


def model():
    net = nn.Sequential(nn.Linear(196, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
    with torch.no_grad():
        for layer, (w, b) in zip((net[0], net[2]), layers("196-64-10")):
            layer.weight.copy_(torch.from_numpy(w.T))
            layer.bias.copy_(torch.from_numpy(b))
    return net


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    compile_css(model(), output=parser.parse_args().output)
