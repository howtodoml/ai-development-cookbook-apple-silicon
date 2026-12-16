"""Train one LoRA adapter in PyTorch, MLX, or part of the way in each.

One settings file describes the run. One checkpoint format holds everything the
next step needs: the adapter weights, Adam's two moments, the step counts of the
run and of Adam, and the settings. Either framework can load it and carry on.

Usage:
  python portable_lora.py setup [--settings lora_settings.json]
        write the token batches and the starting adapter, named "start"
  python portable_lora.py check
        compare the two base models' logits before any training
  python portable_lora.py train torch --load start --until 150 --save torch150
  python portable_lora.py train mlx --load torch150 --until 300 --save mixed300
        train up to a step count and save a checkpoint
  python portable_lora.py compare torch300 mixed300
        how far apart two checkpoints are
  python portable_lora.py export mixed300 --to mlx
  python portable_lora.py export mixed300 --to peft
        write the adapter as mlx-lm or PEFT expects it
  python portable_lora.py loss mlx mixed300_mlx
        load an exported adapter with that library's own loader and score it

Everything is kept in --work (default ~/mlx-work/portable).

Two switches show what goes wrong. --drop-optimizer restarts Adam at the
checkpoint and leaves the order of the data alone. --mlx-default-adam leaves Adam's bias correction off, as MLX does.

On an M5, MLX may run 32-bit matrix maths at reduced precision. Put
MLX_ENABLE_TF32=0 in front of a command to compare at full 32-bit.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

PAD_TO = 32


# ---------- the parts that belong to neither framework ----------

def setup(work, settings_file):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    s = json.loads(Path(settings_file).read_text())
    tok = AutoTokenizer.from_pretrained(s["model"])
    rng = np.random.default_rng(s["seed"])
    data = load_dataset(s["data"])

    def encode(split):
        rows = []
        for text in data[split]["text"]:
            ids = tok.encode(text)
            if ids[-1] != tok.eos_token_id:
                ids.append(tok.eos_token_id)
            rows.append(ids[:s["max_length"]])
        return rows

    def batches(rows, order):
        size, out = s["batch_size"], []
        for i in range(0, len(order) - size + 1, size):
            group = [rows[j] for j in order[i:i + size]]
            width = math.ceil(max(map(len, group)) / PAD_TO) * PAD_TO + 1
            # -1 marks padding, which the loss leaves out.
            block = np.full((size, width), -1, np.int32)
            for row, ids in zip(block, group):
                row[:len(ids)] = ids
            out.append(block)
        return out

    # A local folder with valid.jsonl loads as "validation".
    train = encode("train")
    valid = encode("valid" if "valid" in data else "validation")
    if len(train) < s["batch_size"]:
        raise SystemExit("the training set is smaller than one batch")
    steps = []
    while len(steps) < s["steps"]:
        steps += batches(train, rng.permutation(len(train)))
    arrays = {f"train_{i:06d}": b for i, b in enumerate(steps[:s["steps"]])}
    arrays |= {f"valid_{i:06d}": b
               for i, b in enumerate(batches(valid, range(len(valid))))}

    # Shapes come from the base weights, so neither framework is needed here.
    folder = Path(s["model"]).expanduser()
    if not folder.is_dir():
        folder = Path(snapshot_download(
            s["model"], allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    config = json.loads((folder / "config.json").read_text())
    first = config["num_hidden_layers"] - s["last_layers"]
    shapes = base_shapes(folder)
    state = {}
    for layer in range(first, config["num_hidden_layers"]):
        for module in s["modules"]:
            name = f"model.layers.{layer}.{module}"
            n_out, n_in = shapes[name + ".weight"]
            bound = 1 / math.sqrt(n_in)  # the range both libraries use
            a = rng.uniform(-bound, bound, (n_in, s["rank"])).astype(np.float32)
            b = np.zeros((s["rank"], n_out), np.float32)
            for key, value in ((name + ".lora_a", a), (name + ".lora_b", b)):
                state[key] = value
                state[key + ".m"] = np.zeros_like(value)
                state[key + ".v"] = np.zeros_like(value)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "data.npz", **arrays)
    save(work, "start", state, {"step": 0, "settings": s, "first_layer": first,
                                "history": []})
    size = sum(v.size for k, v in state.items() if is_weight(k))
    print(f"{s['steps']} training batches, "
          f"{sum(k.startswith('valid') for k in arrays)} validation batches, "
          f"{size:,} adapter weights in {sum(map(is_weight, state))} tensors")


def base_shapes(folder):
    from safetensors import safe_open
    shapes = {}
    for file in folder.glob("*.safetensors"):
        with safe_open(file, "np") as f:
            for key in f.keys():
                shapes[key] = f.get_slice(key).get_shape()
    return shapes


def is_weight(key):
    return key.endswith((".lora_a", ".lora_b"))


def save(work, name, state, info):
    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in state.items()},
              folder / "state.safetensors")
    (folder / "state.json").write_text(json.dumps(info, indent=2))


def load(work, name):
    folder = work / name
    if not (folder / "state.json").exists():
        raise SystemExit(f"no checkpoint at {folder}")
    return (load_file(folder / "state.safetensors"),
            json.loads((folder / "state.json").read_text()))


def split_batch(block):
    """Inputs, targets and a mask of the targets that are real tokens."""
    inputs, targets = block[:, :-1], block[:, 1:]
    mask = targets >= 0
    return np.maximum(inputs, 0), np.maximum(targets, 0), mask


# ---------- PyTorch ----------

class Torch:
    def __init__(self, settings, first_layer, dtype, adapter=None, lora=True):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            settings["model"], dtype=getattr(torch, dtype), device_map=self.device)
        self.settings = settings
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        elif lora:
            from peft import get_peft_model
            self.model = get_peft_model(self.model, peft_config(settings, first_layer))

    def params(self):
        """Trainable parameters under the checkpoint's names."""
        names = {}
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                name = name.removeprefix("base_model.model.")
                name = name.replace(".lora_A.default.weight", ".lora_a")
                names[name.replace(".lora_B.default.weight", ".lora_b")] = p
        return names

    def to_tensor(self, array):
        return self.torch.tensor(array.T.copy(), device=self.device)

    def load_state(self, state, step, keep_optimizer, _):
        o = self.settings["adam"]
        params = self.params()
        assert set(params) == {k for k in state if is_weight(k)}
        with self.torch.no_grad():
            for name, p in params.items():
                p.copy_(self.to_tensor(state[name]))
        self.opt = self.torch.optim.Adam(params.values(), lr=o["learning_rate"],
                                         betas=tuple(o["betas"]), eps=o["eps"])
        if keep_optimizer and step:
            for name, p in params.items():
                self.opt.state[p] = {
                    "step": self.torch.tensor(float(step)),
                    "exp_avg": self.to_tensor(state[name + ".m"]),
                    "exp_avg_sq": self.to_tensor(state[name + ".v"])}

    def read_state(self):
        state = {}
        for name, p in self.params().items():
            s = self.opt.state[p]
            for key, value in ((name, p), (name + ".m", s["exp_avg"]),
                               (name + ".v", s["exp_avg_sq"])):
                state[key] = value.detach().cpu().numpy().T
        return state

    def logits(self, inputs):
        x = self.torch.tensor(inputs, device=self.device, dtype=self.torch.long)
        return self.model(input_ids=x, use_cache=False).logits.float()

    def loss_sum(self, block):
        inputs, targets, mask = split_batch(block)
        logits = self.logits(inputs)
        y = self.torch.tensor(targets, device=self.device, dtype=self.torch.long)
        m = self.torch.tensor(mask, device=self.device)
        each = self.torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="none")
        return (each * m.flatten()).sum()

    def step(self, block):
        self.opt.zero_grad()
        loss = self.loss_sum(block) / int(split_batch(block)[2].sum())
        loss.backward()
        self.opt.step()
        return loss.item()

    def evaluate(self, blocks):
        self.model.eval()
        with self.torch.no_grad():
            total = sum(self.loss_sum(b).item() for b in blocks)
        self.model.train()
        return total / sum(int(split_batch(b)[2].sum()) for b in blocks)

    def numpy_logits(self, inputs):
        with self.torch.no_grad():
            return self.logits(inputs).cpu().numpy()


def peft_config(s, first_layer):
    from peft import LoraConfig
    return LoraConfig(
        r=s["rank"], lora_alpha=s["scale"] * s["rank"], lora_dropout=0.0,
        target_modules=s["modules"], task_type="CAUSAL_LM",
        base_model_name_or_path=s["model"],
        layers_to_transform=list(range(first_layer, first_layer + s["last_layers"])))


# ---------- MLX ----------

class Mlx:
    def __init__(self, settings, first_layer, dtype, adapter=None, lora=True):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load as load_mlx
        from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

        self.mx, self.nn = mx, nn
        self.model, _ = load_mlx(settings["model"])
        self.model.set_dtype(getattr(mx, dtype))
        self.model.freeze()
        self.settings = settings
        if adapter:
            load_adapters(self.model, adapter)
        elif lora:
            linear_to_lora_layers(self.model, settings["last_layers"],
                                  mlx_lora_parameters(settings))

    def load_state(self, state, step, keep_optimizer, default_adam):
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_unflatten

        mx, o = self.mx, self.settings["adam"]
        names = {k for k, _ in tree_flatten(self.model.trainable_parameters())}
        assert names == {k for k in state if is_weight(k)}
        self.model.load_weights([(k, mx.array(state[k])) for k in names], strict=False)
        self.opt = optim.Adam(o["learning_rate"], betas=o["betas"], eps=o["eps"],
                              bias_correction=not default_adam)
        self.opt.init(self.model.trainable_parameters())
        if keep_optimizer and step:
            flat = [(k, mx.array(v)) for k, v in state.items() if not is_weight(k)]
            flat += [("step", mx.array(step, mx.uint64)),
                     ("learning_rate", mx.array(o["learning_rate"]))]
            self.opt.state = tree_unflatten(flat)
        self.grad = self.nn.value_and_grad(self.model, self.mean_loss)

    def read_state(self):
        from mlx.utils import tree_flatten
        flat = dict(tree_flatten(self.model.trainable_parameters()))
        flat |= {k: v for k, v in tree_flatten(self.opt.state)
                 if k.endswith((".m", ".v"))}
        return {k: np.array(v) for k, v in flat.items()}

    def loss_sum(self, block):
        inputs, targets, mask = split_batch(block)
        mx = self.mx
        logits = self.model(mx.array(inputs)).astype(mx.float32)
        return (self.nn.losses.cross_entropy(logits, mx.array(targets))
                * mx.array(mask)).sum()

    def mean_loss(self, block):
        return self.loss_sum(block) / int(split_batch(block)[2].sum())

    def step(self, block):
        loss, grads = self.grad(block)
        self.opt.update(self.model, grads)
        self.mx.eval(loss, self.model.trainable_parameters(), self.opt.state)
        return loss.item()

    def evaluate(self, blocks):
        total = sum(self.loss_sum(b).item() for b in blocks)
        return total / sum(int(split_batch(b)[2].sum()) for b in blocks)

    def numpy_logits(self, inputs):
        return np.array(self.model(self.mx.array(inputs)).astype(self.mx.float32))


def mlx_lora_parameters(s):
    return {"rank": s["rank"], "scale": s["scale"], "dropout": 0.0,
            "keys": s["modules"]}


ENGINES = {"torch": Torch, "mlx": Mlx}


# ---------- commands ----------

def read_blocks(work, kind, start=0, stop=None):
    with np.load(work / "data.npz") as data:
        keys = sorted(k for k in data.files if k.startswith(kind))[start:stop]
        return [data[k] for k in keys]


def check(work):
    _, info = load(work, "start")
    block = read_blocks(work, "valid", 0, 1)[0]
    inputs, _, _ = split_batch(block)
    real = block[:, :-1] >= 0
    out = {}
    for name, engine in ENGINES.items():
        out[name] = engine(info["settings"], info["first_layer"], "float32",
                           lora=False).numpy_logits(inputs)[real]
    gap = np.abs(out["torch"] - out["mlx"])
    same = (out["torch"].argmax(-1) == out["mlx"].argmax(-1)).mean()
    print(f"base models at 32-bit: largest logit gap {gap.max():.2g}, "
          f"same top token at {same:.1%} of {real.sum()} positions")


def train(args):
    state, info = load(args.work, args.load)
    s, begin = info["settings"], info["step"]
    if not begin < args.until <= s["steps"]:
        raise SystemExit(f"--until must be from {begin + 1} to {s['steps']}")
    if args.mlx_default_adam and args.engine != "mlx":
        raise SystemExit("--mlx-default-adam is for mlx")
    blocks = read_blocks(args.work, "train", begin, args.until)
    engine = ENGINES[args.engine](s, info["first_layer"], args.dtype)
    # Adam's own step count. It falls behind the run's once Adam has been restarted.
    adam_step = 0 if args.drop_optimizer else info.get("adam_step", begin)
    engine.load_state(state, adam_step, not args.drop_optimizer, args.mlx_default_adam)
    losses, t0 = [], time.perf_counter()
    for i, block in enumerate(blocks, begin + 1):
        losses.append(engine.step(block))
        if i % 50 == 0 or i == args.until:
            print(f"{args.engine} step {i} loss {np.mean(losses[-50:]):.4f}", flush=True)
    seconds = time.perf_counter() - t0
    valid = engine.evaluate(read_blocks(args.work, "valid"))
    info["step"] = args.until
    info["adam_step"] = adam_step + args.until - begin
    info["history"].append({
        "engine": args.engine, "dtype": args.dtype, "from": begin, "until": args.until,
        "dropped_optimizer": args.drop_optimizer,
        "mlx_default_adam": args.mlx_default_adam,
        "seconds": round(seconds, 1), "valid_loss": valid, "losses": losses})
    save(args.work, args.save, engine.read_state(), info)
    print(f"saved {args.save}: validation loss {valid:.5f}, {seconds:.0f} s")


def compare(work, first, second):
    (a, info_a), (b, info_b), (start, _) = (load(work, n) for n in (first, second, "start"))
    if info_a["step"] != info_b["step"]:
        raise SystemExit(f"different steps: {info_a['step']} and {info_b['step']}")

    def norm(pairs):
        return math.sqrt(sum(float(np.square(x.astype(np.float64) - y).sum())
                             for x, y in pairs))

    weights = [k for k in a if is_weight(k)]
    apart = norm((a[k], b[k]) for k in weights)
    moved = norm((a[k], start[k]) for k in weights)
    largest = max(float(np.abs(a[k] - b[k]).max()) for k in weights)
    va, vb = (i["history"][-1]["valid_loss"] for i in (info_a, info_b))
    print(f"{first} and {second}, step {info_a['step']}: "
          f"apart by {apart / moved:.3%} of what training changed, "
          f"largest single difference {largest:.2g}, "
          f"validation loss {va:.5f} and {vb:.5f}")


def export(work, name, to):
    state, info = load(work, name)
    s = info["settings"]
    out = work / f"{name}_{to}"
    out.mkdir(exist_ok=True)
    weights = {k: v for k, v in state.items() if is_weight(k)}
    if to == "mlx":
        save_file(weights, out / "adapters.safetensors")
        (out / "adapter_config.json").write_text(json.dumps({
            "model": s["model"], "fine_tune_type": "lora",
            "num_layers": s["last_layers"],
            "lora_parameters": mlx_lora_parameters(s)}, indent=2))
    else:
        named = {}
        for k, v in weights.items():
            k = k.replace(".lora_a", ".lora_A.weight").replace(".lora_b", ".lora_B.weight")
            named["base_model.model." + k] = np.ascontiguousarray(v.T)
        save_file(named, out / "adapter_model.safetensors", metadata={"format": "pt"})
        peft_config(s, info["first_layer"]).save_pretrained(out)
    print(f"wrote {out}")


def loss(work, engine, folder, dtype):
    _, info = load(work, "start")
    model = ENGINES[engine](info["settings"], info["first_layer"], dtype,
                            adapter=str(work / folder))
    print(f"{folder} in {engine}: validation loss "
          f"{model.evaluate(read_blocks(work, 'valid')):.5f}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work", type=Path, default=Path("~/mlx-work/portable"))
    common.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16",
                        help="precision of the frozen base (the adapter is always 32-bit)")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("setup", parents=[common])
    p.add_argument("--settings", default=Path(__file__).with_name("lora_settings.json"))
    sub.add_parser("check", parents=[common])
    p = sub.add_parser("train", parents=[common])
    p.add_argument("engine", choices=ENGINES)
    p.add_argument("--load", required=True)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--save", required=True)
    p.add_argument("--drop-optimizer", action="store_true")
    p.add_argument("--mlx-default-adam", action="store_true")
    p = sub.add_parser("compare", parents=[common])
    p.add_argument("first")
    p.add_argument("second")
    p = sub.add_parser("export", parents=[common])
    p.add_argument("name")
    p.add_argument("--to", choices=["mlx", "peft"], required=True)
    p = sub.add_parser("loss", parents=[common])
    p.add_argument("engine", choices=ENGINES)
    p.add_argument("folder")
    args = ap.parse_args()
    args.work = args.work.expanduser()
    if args.command == "setup":
        setup(args.work, args.settings)
    elif args.command == "check":
        check(args.work)
    elif args.command == "train":
        train(args)
    elif args.command == "compare":
        compare(args.work, args.first, args.second)
    elif args.command == "export":
        export(args.work, args.name, args.to)
    else:
        loss(args.work, args.engine, args.folder, args.dtype)


if __name__ == "__main__":
    main()
