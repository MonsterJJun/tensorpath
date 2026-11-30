"""Tiny eager forward demonstrating operator provenance with views and in-place writes."""
import argparse
import torch
from torch import nn
from tensorpath import capture_forward


class Branch(nn.Module):
    def forward(self, x):
        y = x.clone()
        view = y.reshape(2, 2)
        view.add_(1)
        weights = torch.softmax(y @ y.T, dim=-1)
        return torch.max(weights, dim=-1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = Branch()

    def forward(self, x):
        return self.branch(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="operator_traces")
    args = parser.parse_args()
    print(capture_forward(Model().eval(), args.root, "operator_forward",
                          args=(torch.ones(2, 2),), operator_trace=True))


if __name__ == "__main__":
    main()
