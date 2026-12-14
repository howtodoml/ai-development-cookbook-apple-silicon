"""Control test: does a Neural Engine preference ever place work there?

Builds two tiny models with the same arithmetic and plans each one
under every compute-unit preference:
  conv4d   - 1x1 convolutions on a [1, C, 1, S] float16 tensor, the layout
             the Neural Engine is usually given
  linear3d - the same layers as nn.Linear on a [1, S, C] tensor, the
             layout a Hugging Face transformer uses

Usage:
    python plan_control.py
"""

import os

os.environ.setdefault("USE_OS_COREAI", "1")

import asyncio

import torch

import coreai_torch
from coreai.runtime import ComputeUnitKind, SpecializationOptions
from coreai_torch.debugging.compute_plan import ComputePlan

C, S, DEPTH = 768, 128, 6


class Conv4d(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.Conv2d(C, C, 1) for _ in range(DEPTH))

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


class Linear3d(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(C, C) for _ in range(DEPTH))

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


def program_for(model, sample):
    conv = coreai_torch.TorchConverter()
    conv.add_pytorch_module(
        model.to(torch.float16).eval(),
        export_fn=lambda m: torch.export.export(m, args=(sample,)).run_decompositions(
            coreai_torch.get_decomp_table()),
        input_names=["x"],
        output_names=["y"],
    )
    return conv.to_coreai()


def preferences():
    yield "default", SpecializationOptions.default()
    for name, kind in (("cpu", ComputeUnitKind.cpu),
                       ("gpu", ComputeUnitKind.gpu),
                       ("neural_engine", ComputeUnitKind.neural_engine)):
        yield name, SpecializationOptions.from_preferred_compute_unit_kind(kind())


def main():
    if not SpecializationOptions.is_supported():
        raise SystemExit("Compute-unit preferences unavailable: "
                         "needs macOS 27 and USE_OS_COREAI=1.")
    torch.manual_seed(0)
    cases = {
        "conv4d": (Conv4d(), torch.randn(1, C, 1, S, dtype=torch.float16)),
        "linear3d": (Linear3d(), torch.randn(1, S, C, dtype=torch.float16)),
    }
    for case, (model, sample) in cases.items():
        program = program_for(model, sample)
        for name, opts in preferences():
            plan = asyncio.run(ComputePlan.from_program(program, opts))
            d = plan.to_dict(program)
            msgs = sorted({m for e in d["entries"] for m in e["validation"]})
            print(f"{case:<9} prefer {name:<14} {d['device_histogram']}")
            for m in msgs[:5]:
                print(f"    validation: {m[:300]}")


if __name__ == "__main__":
    main()
