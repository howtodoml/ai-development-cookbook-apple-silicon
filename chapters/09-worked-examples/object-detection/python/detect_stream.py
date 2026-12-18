"""Run an object detector against a camera that never waits.

Frames come due on a fixed clock, 150 a second by default, whether or not the
last one is finished. A few can wait in a buffer. When the buffer is full, the
oldest frame is dropped, as a real camera driver would do. The script reports
how many frames were dropped and how long each result took, counted from the
moment its frame was due.

The detector is YOLOX (Apache 2.0). --convert needs a clone of its repository.

Usage:
    python detect_stream.py --dir <folder> --yolox <clone> --convert
        --model yolox_tiny --size 416x416
    python detect_stream.py --dir <folder> --yolox <clone> --model yolox_tiny
        --size 416x416 --units CPU_AND_NE [--fps 150] [--seconds 30]

    --size is width x height, both multiples of 32.
    --small-pools builds the model's 9x9 and 13x13 pools from chained 5x5
    pools. The output is the same, and Core ML can then keep all of it on the
    Neural Engine. Give it when converting and when running.
    --fps 0 runs flat out, with no clock, to find the top speed.
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

UNITS = ["ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE"]
MODELS = {"yolox_tiny": (0.33, 0.375), "yolox_s": (0.33, 0.50)}  # depth, width
FRAME_W, FRAME_H = 1920, 1080
STRIDES = (8, 16, 32)
REFERENCE_FRAMES = range(0, 600, 50)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_frames(photo, n=600):
    """Full HD views that pan across one enlarged photo, there and back."""
    img = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
    scale = max(FRAME_W * 1.25 / img.shape[1], FRAME_H * 1.25 / img.shape[0])
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    max_x, max_y = big.shape[1] - FRAME_W, big.shape[0] - FRAME_H
    frames = []
    for i in range(n):
        t = 0.5 - 0.5 * np.cos(2 * np.pi * i / n)
        x, y = int(t * max_x), int(t * max_y)
        frames.append(big[y:y + FRAME_H, x:x + FRAME_W])
    return frames


def prepare(frame, w, h):
    """Shrink the frame to fit and pad the rest with grey, as YOLOX expects."""
    r = min(w / frame.shape[1], h / frame.shape[0])
    nw, nh = int(frame.shape[1] * r), int(frame.shape[0] * r)
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r


def make_grid(w, h):
    cells, steps = [], []
    for s in STRIDES:
        ys, xs = np.mgrid[:h // s, :w // s]
        cells.append(np.stack([xs, ys], -1).reshape(-1, 2))
        steps.append(np.full((xs.size, 1), s))
    return (np.concatenate(cells).astype(np.float32),
            np.concatenate(steps).astype(np.float32))


def find_boxes(pred, grid, r, threshold=0.4, overlap=0.45):
    """Turn raw predictions into [x1, y1, x2, y2, score, class] rows."""
    cells, steps = grid
    keep = np.flatnonzero(pred[:, 4] > threshold)  # cheap test first
    p = pred[keep].astype(np.float32)
    cls = p[:, 5:].argmax(1)
    score = p[:, 4] * p[np.arange(len(p)), 5 + cls]
    ok = score > threshold
    p, cls, score, keep = p[ok], cls[ok], score[ok], keep[ok]
    centre = (p[:, :2] + cells[keep]) * steps[keep]
    half = np.exp(p[:, 2:4]) * steps[keep] / 2
    boxes = np.concatenate([centre - half, centre + half], 1) / r
    out = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        idx = idx[np.argsort(-score[idx])]
        while len(idx):
            best, rest = idx[0], idx[1:]
            out.append([*boxes[best], score[best], c])
            idx = rest[iou(boxes[best], boxes[rest]) < overlap]
    return np.array(out, np.float32).reshape(-1, 6)


def iou(a, b):
    wh = np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])
    inter = np.clip(wh, 0, None).prod(1)
    return inter / ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - inter)


def name(args):
    pools = "_small_pools" if args.small_pools else ""
    return f"{args.model}_{args.w}x{args.h}{pools}"


def package(args):
    return args.dir / f"{name(args)}.mlpackage"


def load_torch(args):
    import torch
    sys.path.insert(0, str(args.yolox))
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    depth, width = MODELS[args.model]
    channels = [256, 512, 1024]
    net = YOLOX(YOLOPAFPN(depth, width, in_channels=channels),
                YOLOXHead(80, width, in_channels=channels))
    weights = args.dir / f"{args.model}.pth"
    if not weights.exists():
        url = ("https://github.com/Megvii-BaseDetection/YOLOX/releases/"
               f"download/0.1.1rc0/{args.model}.pth")
        torch.hub.download_url_to_file(url, str(weights))
    net.load_state_dict(torch.load(weights, map_location="cpu",
                                   weights_only=True)["model"])
    # Box decoding stays outside the model, in 32-bit. At 16 bits, positions
    # above 512 pixels are only good to half a pixel.
    net.head.decode_in_inference = False
    return net.eval()


def use_small_pools(net):
    """Two 5x5 pools in a row cover 9x9, and three cover 13x13."""
    import torch
    from yolox.models.network_blocks import SPPBottleneck

    def forward(self, x):
        x = self.conv1(x)
        a = self.m[0](x)
        b = self.m[0](a)
        c = self.m[0](b)
        return self.conv2(torch.cat([x, a, b, c], dim=1))

    for module in net.modules():
        if isinstance(module, SPPBottleneck):
            assert [pool.kernel_size for pool in module.m] == [5, 9, 13]
            module.forward = forward.__get__(module)


def convert(args):
    import coremltools as ct
    import torch

    net = load_torch(args)
    grid = make_grid(args.w, args.h)
    frames = make_frames(args.yolox / "assets" / "dog.jpg")
    reference = {}
    with torch.no_grad():
        for i in REFERENCE_FRAMES:
            img, r = prepare(frames[i], args.w, args.h)
            # YOLOX takes blue, green, red, in the range 0 to 255.
            x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float()
            reference[i] = find_boxes(net(x)[0].numpy(), grid, r).tolist()
        if args.small_pools:
            before = net(x)
            use_small_pools(net)
            print(f"small pools: largest change {(net(x) - before).abs().max():g}")
        traced = torch.jit.trace(net, x)
    ml = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.ImageType(name="image", shape=tuple(x.shape),
                             color_layout=ct.colorlayout.BGR)],
        outputs=[ct.TensorType(name="pred")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    ml.save(str(package(args)))
    package(args).with_suffix(".json").write_text(json.dumps(reference))
    size = sum(f.stat().st_size for f in package(args).rglob("*") if f.is_file())
    found = sum(len(v) for v in reference.values())
    print(f"saved {package(args).name}, {size:,} bytes, "
          f"{found} reference objects in {len(reference)} frames")
    show_plans(args)


def show_plans(args):
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    for name in UNITS:
        unit = getattr(ct.ComputeUnit, name)
        m = ct.models.MLModel(str(package(args)), compute_units=unit)
        plan = MLComputePlan.load_from_path(m.get_compiled_model_path(),
                                            compute_units=unit)
        ops = Counter()
        for op in plan.model_structure.program.functions["main"].block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is not None:
                ops[type(usage.preferred_compute_device).__name__] += 1
        print(f"plan {name:<12} {dict(ops)}")


def agreement(found, reference):
    """Count reference objects matched by class and by at least 0.9 overlap."""
    matched = 0
    for row in np.array(reference, np.float32).reshape(-1, 6):
        same = found[found[:, 5] == row[5]]
        matched += bool(len(same) and iou(row[:4], same[:, :4]).max() >= 0.9)
    return matched


def wait_until(t):
    """Sleep until t. Returns how late the wake-up was, or None if t had passed.

    It never spins. A busy loop would wake on time, but it would also keep a CPU
    core awake and spoil the power figures.
    """
    if t <= time.perf_counter():
        return None
    while (left := t - time.perf_counter()) > 0:
        time.sleep(left)
    return -left


def stream(step, frames, fps, seconds, buffer):
    """Feed frames on a clock and drop the oldest when the buffer is full."""
    stages, delays, late, dropped = [], [], [], 0
    total = int(fps * seconds)
    start = time.perf_counter() + 0.1
    i = 0
    while i < total:
        if (over := wait_until(start + i / fps)) is not None:
            late.append(over)
        newest = min(int((time.perf_counter() - start) * fps), total - 1)
        oldest_kept = newest - buffer + 1
        if i < oldest_kept:
            dropped += oldest_kept - i
            i = oldest_kept
        stages.append(step(frames[i % len(frames)])[0])
        delays.append(time.perf_counter() - (start + i / fps))
        i += 1
    return stages, delays, late, total, dropped


def flat_out(step, frames, seconds):
    stages, i, start = [], 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        stages.append(step(frames[i % len(frames)])[0])
        i += 1
    return stages, i / (time.perf_counter() - start)


def run(args):
    import coremltools as ct

    frames = make_frames(args.yolox / "assets" / "dog.jpg")
    grid = make_grid(args.w, args.h)
    model = ct.models.MLModel(str(package(args)),
                              compute_units=getattr(ct.ComputeUnit, args.units))

    def step(frame):
        t0 = time.perf_counter()
        img, r = prepare(frame, args.w, args.h)
        img = Image.fromarray(img)
        t1 = time.perf_counter()
        pred = model.predict({"image": img})["pred"][0]
        t2 = time.perf_counter()
        boxes = find_boxes(pred, grid, r)
        return (t1 - t0, t2 - t1, time.perf_counter() - t2), boxes

    reference = json.loads(package(args).with_suffix(".json").read_text())
    matched = sum(agreement(step(frames[int(i)])[1], ref)
                  for i, ref in reference.items())
    for i in range(100):
        step(frames[i])

    label = f"{name(args)}_{args.units}_{args.fps:g}fps"
    print(f"window_start {stamp()} prefer={label}", flush=True)
    result = {"model": args.model, "size": f"{args.w}x{args.h}", "units": args.units,
              "small_pools": args.small_pools,
              "matched": f"{matched} of {sum(map(len, reference.values()))}"}
    if args.fps:
        stages, delays, late, offered, dropped = stream(
            step, frames, args.fps, args.seconds, args.buffer)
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
        stages, rate = flat_out(step, frames, args.seconds)
        result["top_fps"] = round(rate, 1)
    print(f"window_end {stamp()} prefer={label}", flush=True)
    s = np.median(np.array(stages), axis=0) * 1000
    result["stage_ms"] = dict(zip(("resize", "model", "boxes"),
                                  (round(float(v), 3) for v in s)))
    print(json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--yolox", type=Path, required=True)
    ap.add_argument("--model", choices=MODELS, default="yolox_tiny")
    ap.add_argument("--size", default="416x416")
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--small-pools", action="store_true")
    ap.add_argument("--units", choices=UNITS)
    ap.add_argument("--fps", type=float, default=150)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--buffer", type=int, default=3)
    args = ap.parse_args()
    args.w, args.h = map(int, args.size.split("x"))
    if args.w % 32 or args.h % 32:
        ap.error("both sides of --size must be multiples of 32")
    args.dir = args.dir.expanduser()
    args.yolox = args.yolox.expanduser()
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.convert:
        convert(args)
    elif args.units:
        run(args)
    else:
        ap.error("give --convert or --units")


if __name__ == "__main__":
    main()
