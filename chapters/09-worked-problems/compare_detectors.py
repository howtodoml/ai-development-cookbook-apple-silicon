"""Run different object detectors through the same 150 frames/s test.

The camera loop, the frames and the match check come from detect_stream.py,
which has to sit in the same folder. This script adds the parts that differ
from one detector to the next: the input each one wants, and how its output
turns into boxes. It works out both from the exported file, which can be a
Core ML .mlpackage or a Core AI .aimodel.

It reads four kinds of output:
    YOLOX          raw predictions, one row for each cell
    YOLO26         decoded boxes that still contain duplicates
    YOLO26         with nms=False, boxes without duplicates
    RF-DETR        300 boxes, with a score for each class

YOLO26 is exported with its own tool, in its own environment. This script
only loads the files that come out of it.

Usage:
    python compare_detectors.py --photo dog.jpg --export-rfdetr <folder>
        [--to coreml|coreai]
    python compare_detectors.py --photo dog.jpg --export-yolox <folder>
        --yolox <clone>
    python compare_detectors.py --photo dog.jpg --reference yolo26n.json
        --torchscript yolo26n.torchscript --size 640x384
    python compare_detectors.py --photo dog.jpg --reference yolo26n.json
        --package yolo26n.mlpackage --units CPU_AND_GPU [--fps 150]
        [--seconds 30]

    --fps 0 runs flat out, with no clock, to find the top speed.
    --units takes Core ML's names. For a Core AI file, CPU_AND_GPU and
    CPU_AND_NE mean that the GPU or the Neural Engine is preferred.
    --export-yolox writes Core AI files. detect_stream.py writes the Core ML ones.
"""

import os

os.environ.setdefault("USE_OS_COREAI", "1")

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from detect_stream import (FRAME_H, FRAME_W, REFERENCE_FRAMES, UNITS, agreement,
                           find_boxes, flat_out, iou, load_torch, make_frames,
                           make_grid, prepare, stamp, stream, use_small_pools)

THRESHOLD = 0.4
OVERLAP = 0.45
RFDETR_SIZE = 384
# The models that take floats each want a different range. A pixel has only 256
# possible values in each channel, so they're worked out once and looked up.
PIXEL = np.repeat(np.arange(256)[:, None], 3, 1)
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
VALUES = {"yolox": PIXEL, "yolo26": PIXEL / 255, "rfdetr": (PIXEL / 255 - MEAN) / STD}


def as_floats(img, table):
    """Turn pixels into floats, with the three colours apart, as PyTorch has them."""
    return np.stack(cv2.split(cv2.LUT(img, table)))[None]


def float_input(kind, w, h, dtype):
    """Frame preparation for a model that takes floats instead of an image."""
    table = VALUES[kind.split(",")[0]].astype(dtype)[None]

    def ready(frame):
        if kind == "rfdetr":  # squashed to fit, with no padding
            img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            return as_floats(img, table), None
        img, r = prepare(frame, w, h)
        if kind == "yolox":  # blue, green, red
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return as_floats(img, table), r

    return ready


def boxes_yolo26(pred, r):
    """Decoded boxes as centre and size, then 80 scores, one column for each cell."""
    best = pred[4:].max(0)
    keep = np.flatnonzero(best > THRESHOLD)
    cls, score = pred[4:, keep].argmax(0), best[keep]
    centre, half = pred[:2, keep].T, pred[2:4, keep].T / 2
    boxes = np.concatenate([centre - half, centre + half], 1) / r
    out = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        idx = idx[np.argsort(-score[idx])]
        while len(idx):
            first, rest = idx[0], idx[1:]
            out.append([*boxes[first], score[first], c])
            idx = rest[iou(boxes[first], boxes[rest]) < OVERLAP]
    return np.array(out, np.float32).reshape(-1, 6)


def boxes_yolo26_unique(pred, r):
    """Rows of x1, y1, x2, y2, score and class. Duplicates are already gone."""
    out = pred[pred[:, 4] > THRESHOLD].astype(np.float32)
    out[:, :4] /= r
    return out


def boxes_rfdetr(boxes, logits):
    """Boxes as fractions of the frame. One box can score on several classes."""
    row, cls = np.nonzero(logits > np.log(THRESHOLD / (1 - THRESHOLD)))
    score = 1 / (1 + np.exp(-logits[row, cls]))
    centre, half = boxes[row, :2], boxes[row, 2:] / 2
    corners = np.concatenate([centre - half, centre + half], 1)
    corners *= [FRAME_W, FRAME_H, FRAME_W, FRAME_H]
    return np.column_stack([corners, score, cls]).astype(np.float32)


def decoder(shapes, w, h):
    """Pick the decoding from the shapes of the outputs."""
    if len(shapes) == 2 and {s[-1] for s in shapes} == {4, 91}:
        b = [s[-1] for s in shapes].index(4)
        return "rfdetr", lambda outs, r: boxes_rfdetr(outs[b][0], outs[1 - b][0])
    if len(shapes) == 1 and shapes[0][-1] == 85:
        grid = make_grid(w, h)
        return "yolox", lambda outs, r: find_boxes(outs[0][0], grid, r,
                                                  THRESHOLD, OVERLAP)
    if len(shapes) == 1 and shapes[0][-1] == 6:
        return ("yolo26, no duplicates",
                lambda outs, r: boxes_yolo26_unique(outs[0][0], r))
    if len(shapes) == 1 and shapes[0][1] == 84:
        return "yolo26", lambda outs, r: boxes_yolo26(outs[0][0], r)
    raise SystemExit(f"don't know how to read outputs with shapes {shapes}")


def save_reference(path, rows):
    path.write_text(json.dumps(rows))
    print(f"saved {path.name}: {sum(map(len, rows.values()))} reference objects "
          f"in {len(rows)} frames")


def reference_from_torchscript(args, frames):
    """What the PyTorch original finds, from a TorchScript copy of it."""
    import torch

    w, h = map(int, args.size.split("x"))
    net = torch.jit.load(str(args.torchscript), map_location="cpu").eval()
    rows = {}
    for i in REFERENCE_FRAMES:
        img, r = prepare(frames[i], w, h)
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            out = net(x)
        outs = [o.numpy() for o in (out if isinstance(out, (tuple, list)) else [out])]
        kind, decode = decoder([o.shape for o in outs], w, h)
        rows[i] = decode(outs, r).tolist()
    print(f"read {args.torchscript.name} as {kind}")
    save_reference(args.reference, rows)


def export_rfdetr(folder, frames, weights, to):
    """Save RF-DETR Nano, and what the PyTorch original finds."""
    import torch
    from rfdetr import RFDETRNano

    def load():
        options = {} if weights else {"pretrain_weights": None}
        return RFDETRNano(device="cpu", **options)

    folder.mkdir(parents=True, exist_ok=True)
    net = load().model.model.eval()
    ready = float_input("rfdetr", RFDETR_SIZE, RFDETR_SIZE, np.float32)
    rows = {}
    for i in REFERENCE_FRAMES:
        x = torch.from_numpy(ready(frames[i])[0])
        with torch.no_grad():
            out = net(x)
        rows[i] = boxes_rfdetr(out["pred_boxes"][0].numpy(),
                               out["pred_logits"][0].numpy()).tolist()
    save_reference(folder / "rfdetr_nano.json", rows)
    forms = {
        "coreml": {
            "fp32": {"coreml_precision": "float32"},
            "fp16": {"coreml_precision": "float16"},
            "fp16_ane": {"coreml_precision": "float16", "coreml_neural_engine": True},
        },
        "coreai": {
            "fp32": {"coreai_precision": "float32"},
            "fp16": {"coreai_precision": "float16"},
        },
    }
    for name, options in forms[to].items():
        path = load().export(output_dir=str(folder), format=to, verbose=False,
                             shape=(RFDETR_SIZE, RFDETR_SIZE),
                             output_name=f"rfdetr_nano_{name}", **options)
        print(f"saved {Path(path).name}")


def export_yolox(folder, clone, size):
    """Save YOLOX-S for Core AI, with its own pools and with small ones."""
    import coreai_torch
    import torch

    w, h = map(int, size.split("x"))
    folder.mkdir(parents=True, exist_ok=True)
    wanted = argparse.Namespace(yolox=clone, model="yolox_s", dir=folder)
    net = load_torch(wanted).half()
    sample = torch.zeros(1, 3, h, w, dtype=torch.float16)
    for name in ("yolox_s", "yolox_s_small_pools"):
        if name.endswith("small_pools"):
            use_small_pools(net)
        with torch.no_grad():
            program = torch.export.export(net, (sample,), strict=False)
        program = program.run_decompositions(coreai_torch.get_decomp_table())
        converter = coreai_torch.TorchConverter()
        converter.add_exported_program(program, input_names=["image"],
                                       output_names=["pred"])
        converter.to_coreai().save_asset(folder / f"{name}.aimodel")
        print(f"saved {name}.aimodel")


def load_coreml(path, units):
    """Return what run() needs: how to prepare, run and decode, and the plan."""
    import coremltools as ct

    model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
    spec = model.get_spec().description
    feature = spec.input[0]
    names = [o.name for o in spec.output]
    if feature.type.WhichOneof("Type") == "imageType":
        w, h = feature.type.imageType.width, feature.type.imageType.height

        def ready(frame):
            img, r = prepare(frame, w, h)
            return Image.fromarray(img), r
    else:
        h, w = feature.type.multiArrayType.shape[2:]
        ready = float_input("rfdetr", w, h, np.float32)

    def predict(x):
        out = model.predict({feature.name: x})
        return [out[n] for n in names]

    # Some files don't state their output shapes, so ask for one result.
    outs = predict(ready(np.zeros((FRAME_H, FRAME_W, 3), np.uint8))[0])
    kind, decode = decoder([o.shape for o in outs], w, h)
    return ((w, h), kind, ready, lambda x: x, predict, decode,
            lambda: plan_coreml(model, units))


def plan_coreml(model, units):
    """How many operations Core ML plans to run on each unit."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(),
                                        compute_units=getattr(ct.ComputeUnit, units))
    ops, elsewhere = Counter(), Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is not None:
            device = type(usage.preferred_compute_device).__name__
            device = device.removeprefix("ML").removesuffix("ComputeDevice")
            ops[device] += 1
            if device == "CPU":
                elsewhere[op.operator_name.split(".")[-1]] += 1
    return dict(ops), dict(elsewhere)


def load_coreai(path, units):
    """The same for a Core AI file. Its calls are async, so they share one loop."""
    from coreai.runtime import (AIModel, ComputeUnitKind, NDArray,
                                SpecializationOptions)

    if not SpecializationOptions.is_supported():
        raise SystemExit("Core AI needs macOS 27 for its compute-unit preferences")
    kind = {"CPU_ONLY": ComputeUnitKind.cpu, "CPU_AND_GPU": ComputeUnitKind.gpu,
            "CPU_AND_NE": ComputeUnitKind.neural_engine}.get(units)
    options = (SpecializationOptions.from_preferred_compute_unit_kind(kind())
               if kind else SpecializationOptions.default())
    loop = asyncio.new_event_loop()
    model = loop.run_until_complete(AIModel.load(path, options))
    fn = model.load_function("main")
    name, names = fn.desc.input_names[0], list(fn.desc.output_names)
    feature = fn.desc.input_descriptor(name)
    h, w = feature.shape[2:]
    dtype = np.float16 if "16" in str(feature.dtype) else np.float32
    kind, decode = decoder([fn.desc.output_descriptor(n).shape for n in names], w, h)

    async def call(x):
        out = await fn({name: x})
        return [out[n].numpy() for n in names]

    return ((w, h), kind, float_input(kind, w, h, dtype), NDArray,
            lambda x: loop.run_until_complete(call(x)),
            lambda outs, r: decode([o.astype(np.float32) for o in outs], r),
            lambda: plan_coreai(loop, path, options))


def plan_coreai(loop, path, options):
    """How many operations Core AI plans to run on each unit."""
    from coreai.authoring.asset import AIModelAsset
    from coreai_torch.debugging.compute_plan import ComputePlan

    program = AIModelAsset.load(path).program
    plan = loop.run_until_complete(ComputePlan.from_program(program, options))
    data = plan.to_dict(program)
    on_cpu = Counter(str(data["operation_names"].get(e["operation_id"], "unknown"))
                     for e in data["entries"] if "CPU" in map(str, e["devices"]))
    return data["device_histogram"], dict(on_cpu)


def run(args, frames):
    load = load_coreai if args.package.suffix == ".aimodel" else load_coreml
    (w, h), kind, ready, wrap, predict, decode, plan = load(args.package, args.units)

    def step(frame):
        t0 = time.perf_counter()
        x, r = ready(frame)
        t1 = time.perf_counter()
        x = wrap(x)
        t2 = time.perf_counter()
        outs = predict(x)
        t3 = time.perf_counter()
        boxes = decode(outs, r)
        return (t1 - t0, t2 - t1, t3 - t2, time.perf_counter() - t3), boxes

    reference = json.loads(args.reference.read_text())
    wanted = matched = found = 0
    extra = []  # scores of boxes that the original didn't report
    for i, rows in reference.items():
        boxes = step(frames[int(i)])[1]
        wanted, found = wanted + len(rows), found + len(boxes)
        matched += agreement(boxes, rows)
        original = np.array(rows, np.float32).reshape(-1, 6)
        extra += [round(float(b[4]), 3) for b in boxes if not agreement(original, [b])]
    for i in range(100):
        step(frames[i])

    result = {"model": args.package.name, "kind": kind, "size": f"{w}x{h}",
              "units": args.units, "matched": f"{matched} of {wanted}", "found": found,
              "extra_scores": extra}
    if args.plan:
        result["plan"], result["on_cpu"] = plan()
    label = f"{args.package.stem}_{args.units}_{args.fps:g}fps"
    print(f"window_start {stamp()} prefer={label}", flush=True)
    if args.fps:
        stages, delays, late, offered, dropped = stream(
            step, frames, args.fps, args.seconds, args.buffer)
    else:
        stages, rate = flat_out(step, frames, args.seconds)
    print(f"window_end {stamp()} prefer={label}", flush=True)
    if args.fps:
        d = np.array(delays) * 1000
        result |= {"fps": args.fps, "buffer": args.buffer, "offered": offered,
                   "dropped": dropped,
                   "dropped_pct": round(100 * dropped / offered, 2),
                   "delay_ms": {"median": round(float(np.median(d)), 2),
                                "p99": round(float(np.percentile(d, 99)), 2),
                                "max": round(float(d.max()), 2)},
                   "late_wake_ms": round(float(np.median(late)) * 1000, 2)
                   if late else None}
    else:
        result["top_fps"] = round(rate, 1)
    s = np.median(np.array(stages), axis=0) * 1000
    result["stage_ms"] = dict(zip(("prepare", "wrap", "model", "boxes"),
                                  (round(float(v), 3) for v in s)))
    print(json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--torchscript", type=Path)
    ap.add_argument("--size", default="640x384", help="width x height")
    ap.add_argument("--export-rfdetr", type=Path, metavar="FOLDER")
    ap.add_argument("--to", choices=["coreml", "coreai"], default="coreml")
    ap.add_argument("--export-yolox", type=Path, metavar="FOLDER")
    ap.add_argument("--yolox", type=Path, help="a clone of the YOLOX repository")
    ap.add_argument("--random-weights", action="store_true",
                    help="export RF-DETR without downloading its weights, as a test")
    ap.add_argument("--package", type=Path)
    ap.add_argument("--units", choices=UNITS)
    ap.add_argument("--plan", action="store_true",
                    help="also count the operations planned on each unit")
    ap.add_argument("--fps", type=float, default=150)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--buffer", type=int, default=3)
    args = ap.parse_args()
    for key in ("photo", "reference", "torchscript", "export_rfdetr", "package",
                "export_yolox", "yolox"):
        if value := getattr(args, key):
            setattr(args, key, value.expanduser())
    if not args.photo.is_file():
        ap.error(f"no photo at {args.photo}")

    if args.export_rfdetr:
        export_rfdetr(args.export_rfdetr, make_frames(args.photo),
                      weights=not args.random_weights, to=args.to)
    elif args.export_yolox and args.yolox:
        export_yolox(args.export_yolox, args.yolox, args.size)
    elif args.torchscript and args.reference:
        reference_from_torchscript(args, make_frames(args.photo))
    elif args.package and args.reference and args.units:
        run(args, make_frames(args.photo))
    else:
        ap.error("give --export-rfdetr, or --export-yolox with --yolox, "
                 "or --reference with --torchscript, "
                 "or --reference with --package and --units")


if __name__ == "__main__":
    main()
