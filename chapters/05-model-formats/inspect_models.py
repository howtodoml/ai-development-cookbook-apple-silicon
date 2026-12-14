"""Look inside model files without loading the weights: the code for Chapter 05.

Reads only headers. For every model in the Hugging Face cache, and for any
model folders given on the command line, it reports the safetensors tensors
by dtype, the settings in config.json, and the tensors behind one layer's
q_proj. It also reads the header of any GGUF files given on the command
line, or else of up to three GGUF files found under ~/.lmstudio and ~/.ollama.

Usage: python inspect_models.py [model folders or GGUF files ...]
"""
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
GB = 1e9


def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return n, header


def inspect_safetensors_dir(d):
    files = sorted(Path(d).glob("*.safetensors"))
    if not files:
        return
    by_dtype = defaultdict(int)
    count = Counter()
    tensors = {}
    header_bytes = 0
    for f in files:
        n, h = read_safetensors_header(f)
        header_bytes += n
        for name, t in h.items():
            size = t["data_offsets"][1] - t["data_offsets"][0]
            by_dtype[t["dtype"]] += size
            count[t["dtype"]] += 1
            tensors[name] = (t["dtype"], t["shape"], size)
    total = sum(by_dtype.values())
    print(f"\n== {d}")
    print(f"   format: safetensors, {len(files)} file(s), {len(tensors)} tensors, "
          f"{total / GB:.3f} GB of tensor data, JSON header {header_bytes} bytes")
    for dt in sorted(by_dtype, key=lambda k: -by_dtype[k]):
        print(f"   {dt:6} {count[dt]:5} tensors  {by_dtype[dt] / GB:8.3f} GB")
    cfg = Path(d) / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        tc = c.get("text_config") or {}

        def get(key):
            return c.get(key) if c.get(key) is not None else tc.get(key)

        q = c.get("quantization") or c.get("quantization_config")
        nested = " (from text_config)" if tc else ""
        print(f"   config: model_type={c.get('model_type')} text model_type={tc.get('model_type')} "
              f"layers={get('num_hidden_layers')} hidden={get('hidden_size')}{nested} "
              f"torch_dtype={get('torch_dtype') or get('dtype')} "
              f"quantization={json.dumps(q) if q else None}")
        lt = get("layer_types")
        if lt:
            print("   layer_types: " + ", ".join(f"{k} x{v}" for k, v in Counter(lt).items())
                  + f"; first 8: {lt[:8]}")
    layer_q = defaultdict(list)
    for k in tensors:
        m = re.search(r"\.layers\.(\d+)\.", k)
        if m and "q_proj" in k and not k.startswith("mtp."):
            layer_q[int(m.group(1))].append(k)
    if layer_q:
        first = min(layer_q)
        print(f"   first main layer with q_proj: {first}")
    sample = sorted(layer_q[min(layer_q)]) if layer_q else []
    for k in sample:
        dt, shape, size = tensors[k]
        print(f"   {k}: {dt} {shape} {size} bytes")


GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
              9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
              15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
              26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}


def _read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _string(f):
    return f.read(_read(f, "<Q")).decode("utf-8", "replace")


def _value(f, t):
    if t in SCALAR:
        return _read(f, SCALAR[t])
    if t == 8:
        return _string(f)
    if t == 9:
        et = _read(f, "<I")
        n = _read(f, "<Q")
        for _ in range(n):
            _value(f, et)
        return f"<array of {n}>"
    raise ValueError(f"unknown GGUF value type {t}")


def inspect_gguf(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return False
        version = _read(f, "<I")
        n_tensors = _read(f, "<Q")
        n_kv = _read(f, "<Q")
        kv = {}
        for _ in range(n_kv):
            k = _string(f)
            kv[k] = _value(f, _read(f, "<I"))
        types = Counter()
        for _ in range(n_tensors):
            _string(f)
            nd = _read(f, "<I")
            for _ in range(nd):
                _read(f, "<Q")
            types[GGML_TYPES.get(_read(f, "<I"), "?")] += 1
            _read(f, "<Q")
    print(f"\n== {path}")
    print(f"   format: GGUF v{version}, one file, {os.path.getsize(path) / GB:.3f} GB, "
          f"{n_tensors} tensors, {n_kv} metadata keys")
    for k in ("general.architecture", "general.name", "general.file_type",
              "general.quantization_version", "tokenizer.ggml.model"):
        if k in kv:
            print(f"   {k} = {kv[k]}")
    arch = kv.get("general.architecture")
    if arch and f"{arch}.context_length" in kv:
        print(f"   {arch}.context_length = {kv[arch + '.context_length']}")
    tok = [k for k in kv if k.startswith("tokenizer.")]
    print(f"   tokenizer keys stored in the file: {len(tok)}")
    print("   tensor types: " + ", ".join(f"{t} x{n}" for t, n in types.most_common()))
    return True


def find_gguf(limit=3):
    found = []
    roots = [HOME / ".lmstudio" / "models", HOME / ".ollama" / "models" / "blobs"]
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.stat().st_size > 50_000_000:
                with open(p, "rb") as f:
                    if f.read(4) == b"GGUF":
                        found.append(p)
            if len(found) >= limit:
                return found
    return found


def main():
    dirs = []
    hub = HOME / ".cache" / "huggingface" / "hub"
    if hub.exists():
        for m in sorted(hub.glob("models--*")):
            for snap in sorted((m / "snapshots").glob("*")):
                dirs.append(snap)
    extra = [Path(a).expanduser() for a in sys.argv[1:]]
    for d in dirs + [p for p in extra if p.is_dir()]:
        inspect_safetensors_dir(d)
    gguf = [p for p in extra if p.is_file()] or find_gguf()
    if not gguf:
        print("\nNo GGUF files found under ~/.lmstudio or ~/.ollama.")
    for p in gguf:
        inspect_gguf(p)


if __name__ == "__main__":
    main()
