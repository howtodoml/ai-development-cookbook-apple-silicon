"""MLX from scratch: the code for Chapter 03, Recipe 1.

Shows four ideas in one run:
  1. Lazy evaluation: building a graph is instant, mx.eval does the work.
  2. Function transforms: mx.grad and mx.vmap.
  3. A tiny MLP trained with mlx.nn and mlx.optimizers.
  4. mx.compile: the same training step, compiled, and how much faster it runs.

Run it with the MLX environment active:  python tiny_train.py
"""
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

print("mlx", mx.__version__, "| default device:", mx.default_device())

# 1. Lazy evaluation
a = mx.random.normal((4096, 4096))
b = mx.random.normal((4096, 4096))
mx.eval(a, b)
mx.eval(a @ b)  # warm-up: the first matmul also loads the Metal kernel
t = time.perf_counter()
c = a @ b
t_build = time.perf_counter() - t
t = time.perf_counter()
mx.eval(c)
t_eval = time.perf_counter() - t
print(f"\n[lazy] c = a @ b took {t_build * 1e3:.3f} ms (graph only); "
      f"mx.eval(c) took {t_eval * 1e3:.1f} ms (the real matmul, "
      f"{2 * 4096 ** 3 / t_eval / 1e12:.2f} TFLOPS fp32)")

# 2. Function transforms
f = lambda x: (x ** 3).sum()
x = mx.array([1.0, 2.0, 3.0])
print("\n[grad] d/dx sum(x^3) at [1,2,3] =", mx.grad(f)(x), " (expected 3x^2 = [3, 12, 27])")

dot = lambda u, v: (u * v).sum()
U = mx.arange(6, dtype=mx.float32).reshape(3, 2)
V = mx.ones((3, 2))
print("[vmap] row-wise dot products =", mx.vmap(dot)(U, V), " (expected [1, 5, 9])")

# 3 and 4. Train a small MLP on y = sin(x0) + x1 * x2
mx.random.seed(0)
N = 8192
X = mx.random.uniform(-2, 2, (N, 3))
Y = mx.sin(X[:, 0]) + X[:, 1] * X[:, 2]


class MLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.l1 = nn.Linear(3, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)

    def __call__(self, x):
        x = nn.relu(self.l1(x))
        x = nn.relu(self.l2(x))
        return self.l3(x).squeeze(-1)


def loss_fn(model, x, y):
    return nn.losses.mse_loss(model(x), y)


def train(compiled, steps=1000, batch=512, warmup=20):
    mx.random.seed(1)
    model = MLP()
    mx.eval(model.parameters())
    opt = optim.Adam(learning_rate=1e-3)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        return loss

    if compiled:
        state = [model.state, opt.state]
        step = mx.compile(step, inputs=state, outputs=state)

    label = "compiled" if compiled else "eager   "
    t = time.perf_counter()
    for i in range(warmup + steps):
        if i == warmup:
            t_warm = time.perf_counter() - t
            t = time.perf_counter()
        idx = mx.random.randint(0, N, (batch,))
        loss = step(X[idx], Y[idx])
        mx.eval(loss, model.parameters(), opt.state)
        if i % 250 == 0 or i == warmup + steps - 1:
            print(f"  [{label}] step {i:4d}  loss {loss.item():.4f}")
    secs = time.perf_counter() - t
    full = loss_fn(model, X, Y).item()
    print(f"  [{label}] first {warmup} steps (incl. any tracing/compiling) {t_warm:.2f} s")
    print(f"  [{label}] next {steps} steps in {secs:.2f} s = {steps / secs:.0f} steps/s, "
          f"loss on all {N} points {full:.4f}")
    return steps / secs


print("\n[train] MLP 3 -> 256 -> 256 -> 1, Adam, batch 512")
eager = train(compiled=False)
comp = train(compiled=True)
print(f"\n[compile] speed-up from mx.compile: {comp / eager:.2f}x")
