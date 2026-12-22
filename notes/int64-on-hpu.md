# int64 on HPU: a 64-bit container with a 32-bit ALU

**Finding (MEASURED): on Gaudi 2, an `int64` tensor stores 64 bits correctly but every elementwise
arithmetic op is evaluated on the low 32 bits with *signed 32-bit* semantics, and the 32-bit result is
sign-extended back into int64.** `uint64`/`uint32` are rejected outright, and `float64` is not an escape
because the float64→int64 conversion saturates at `INT32_MAX`.

Anyone writing hashing, PRNG, checksum, counter or wide-multiply code in torch integer ops on HPU will
get silently wrong values. There is no error and no warning — the numbers are simply different.

Environment for every measurement below: torch `2.13.0a0+git2469d18`, Habana plugin `1.24.2.481`,
`PT_HPU_LAZY_MODE=0`, eager execution (not inside `torch.compile`), `PT_HPU_EAGER_GUARD=census` so the
guard would not exit on the first eager op. All figures are from a single-card HL-225.

---

## 1. Storage is fine; arithmetic is not

A 64-bit value survives a round trip to the device unchanged, and the dtype stays `int64`:

```python
torch.tensor([1, 2**31, 2**32 - 1, 2**40], dtype=torch.int64).to("hpu").cpu().tolist()
# -> [1, 2147483648, 4294967295, 1099511627776]   (MEASURED, exact)
```

So this is not a dtype-downcast on transfer. The failure is in the ops.

## 2. Every op behaves as if computed at 32 bits, signed

Identical inputs on CPU and HPU, `x = 2147483648` (= `2**31`) unless stated:

| expression | CPU | HPU | what the HPU value is |
|---|---|---|---|
| `x & 0xFFFFFFFF` (x = `0xFFFFFFFF`) | 4294967295 | **-1** | the true result read as `int32` |
| `x >> 16` | 32768 | **-32768** | arithmetic shift of the *signed 32-bit* `x` |
| `x >> 32` | 0 | **-1** | `-2147483648 >> 32` = -1 (sign fill) |
| `x >> 8` | 8388608 | **-8388608** | arithmetic shift, sign-extended |
| `x << 16` | 140737488355328 | **0** | 32-bit wraparound |
| `x * x` | 4611686018427387904 | **0** | 32-bit wraparound |
| `x * 0xD2511F53` | 231242331185325 | **1291968685** | true product mod 2^32 |
| `x ^ 0xD2511F53` (x = `0xD2511F53`) | 3528531794 | **-766435502** | bit pattern correct, read signed |

The consistent rule that reproduces every row: **compute on the low 32 bits with signed 32-bit
semantics — arithmetic (sign-filling) right shift, wraparound multiply and left shift, bitwise ops on
the bit pattern — then sign-extend the 32-bit result into int64.**

Two consequences worth stating separately, because they are the ones that bite:

- **`>>` is arithmetic, not logical.** There is no unsigned shift, so a mask is required *after* every
  right shift that is meant to be logical: `(x >> 16) & 0xFFFF`, never `x >> 16` alone.
- **`int64` arithmetic cannot hold a 64-bit intermediate.** A 32×32→64 product is not available; the high
  half has to be built by hand.

## 3. `uint64` / `uint32` do not exist

```
RuntimeError: Expected habana_helpers::is_supported_type(dtype) to be true
```
(MEASURED, both `torch.zeros(..., dtype=torch.uint64, device="hpu")` and `uint32`.) So there is no
unsigned type to fall back on, and signed-32 semantics with explicit masking is the only route.

## 4. float64 is not a wide-integer carrier

`float64` tensors are supported, but the round trip through it saturates:

| value | `int64 -> float64 -> int64` on HPU |
|---|---|
| `2147483648` (2^31) | **2147483647** |
| `4294967295` (2^32-1) | **2147483647** |
| `2147483648 + 2147483648` | **2147483647** |

(MEASURED for the composed round trip and for the add-then-convert; **UNKNOWN** which of the two steps
saturates, and **UNKNOWN** whether float64 *arithmetic* itself is exact above 2^31 — I did not isolate
it. Do not build on float64 for wide integers until that is settled.)

---

## 5. What it broke, concretely

Our on-device Philox-4x32 RNG was written with int64 intermediates, because `mulhilo32` needs
`p0 = a_lo*b_lo < 2**32` and `mid = p1+p2 < 2**33`. Under the rule above those wrap at 32 bits, so the
high half came out wrong. The generator still *ran*, and still looked like a generator:

| | value | expected |
|---|---|---|
| uniform mean | **0.536621** | 0.5 (≈32 standard errors off at n=65536 — a real bias) |
| uniform variance | **0.079408** | 0.083333 |
| exponential mean | **0.885** | 1.0 |
| device vs CPU, elementwise | **65536 / 65536 differ** | identical |

(MEASURED.) This is the failure mode to expect: **not a crash, not NaN, a subtly biased stream.**

## 6. Rules for integer code on HPU

1. **Treat `int64` as a 32-bit ALU with a 64-bit box.** Use it for bit patterns and for indices, never
   for wide arithmetic.
2. **Mask after every right shift** you intend as logical: `(x >> k) & ((1 << (32 - k)) - 1)`.
3. **Build 32×32→64 products from 16-bit halves**, keeping every intermediate inside 32 signed bits, and
   derive the carry chain explicitly. Verify against a pure-Python reference *element for element* — a
   statistical check will not catch a wrong high half.
4. **Never use `uint*` dtypes.** They raise.
5. **Do not use `float64` to carry values above 2^31.** The conversion saturates.
6. **A counter kept in int64 wraps at 2^32.** Fine for token counts; not fine for a 64-bit stream counter.

## 7. What I did not establish (UNKNOWN — we looked and did not find)

- Whether the 32-bit behaviour is a **bridge/compiler** limitation or **hardware**. Nothing below
  Synapse was inspected.
- Whether it holds **inside a compiled region** (`torch.compile`). Every measurement here is eager; the
  lowering may differ, in either direction.
- **Op coverage**: I tested `&`, `>>`, `<<`, `*`, `^`, `+`. Not tested: `div`, `mod`, comparisons,
  `min`/`max`, `gather`/`scatter`/`index_select` with large indices, reductions, or int64 arguments to
  custom TPC kernels.
- Whether **`int32` arithmetic is native and correct** (assumed, not verified independently).
- Which stage of the float64 round trip saturates.

## 8. Reproduce in about ten seconds

```python
import torch
vals = [1, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xD2511F53]
cpu = torch.tensor(vals, dtype=torch.int64)
hpu = cpu.to("hpu")
for name, fn in [("& 0xFFFFFFFF", lambda t: t & 0xFFFFFFFF),
                 (">> 16",        lambda t: t >> 16),
                 ("<< 16",        lambda t: t << 16),
                 ("* itself",     lambda t: t * t),
                 ("^ 0xD2511F53", lambda t: t ^ 0xD2511F53)]:
    c, h = fn(cpu), fn(hpu).cpu()
    print(f"{name:<14} same={torch.equal(c, h)}")
    if not torch.equal(c, h):
        i = (c != h).nonzero().flatten()[0].item()
        print(f"    in={int(cpu[i])} cpu={int(c[i])} hpu={int(h[i])}")
```

Run it with `PT_HPU_EAGER_GUARD=census` (strict refuses past the first eager op) and, on a shared box,
under `flock /tmp/qwen27b-card.lock`.
