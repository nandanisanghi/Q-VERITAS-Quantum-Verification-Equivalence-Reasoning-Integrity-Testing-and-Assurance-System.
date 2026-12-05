"""Algorithm library + formal specification generator.

Each builder turns the *mathematical* requirement of a textbook algorithm into
(1) a reference implementation and (2) a formal specification whose properties are
derived analytically (exact amplitudes, success probabilities, classical maps).
"""
from __future__ import annotations

import math

from .circuit import Circuit
from .spec import Specification

REGISTRY: dict[str, dict] = {}


def algorithm(name, description, params):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "description": description, "params": params}
        return fn
    return deco


def build(name: str, **kwargs) -> tuple[Circuit, Specification]:
    if name not in REGISTRY:
        raise KeyError(f"unknown algorithm '{name}'; known: {sorted(REGISTRY)}")
    defaults = {k: v for k, v in REGISTRY[name]["params"].items()}
    defaults.update({k: v for k, v in kwargs.items() if v is not None})
    return REGISTRY[name]["fn"](**defaults)


def catalogue() -> list[dict]:
    return [{"name": k, "description": v["description"], "params": v["params"]} for k, v in REGISTRY.items()]


def _mcz(c: Circuit, qubits: list[int]):
    *ctrl, t = qubits
    if not ctrl:
        c.z(t)
    elif len(ctrl) == 1:
        c.cz(ctrl[0], t)
    else:
        c.h(t)
        c.add("mcx", *ctrl, t)
        c.h(t)


# ------------------------------------------------------------------------
@algorithm("bell", "Bell pair (|00> + |11>)/sqrt2", {})
def bell():
    c = Circuit(2, name="bell").h(0).cx(0, 1)
    s = Specification("bell", 2, [
        {"type": "state", "input": "00", "expected": {"00": "1/sqrt(2)", "11": "1/sqrt(2)"}},
        {"type": "distribution", "input": "00", "expected": {"00": 0.5, "11": 0.5}},
        {"type": "entanglement", "input": "00", "subsystem": [0], "expect": "entangled"},
        {"type": "probability", "input": "00", "outcome": "01", "op": "==", "value": 0},
    ], "Maximally entangled two-qubit state")
    return c, s


@algorithm("ghz", "n-qubit GHZ state", {"n": 4})
def ghz(n=4):
    c = Circuit(n, name=f"ghz{n}").h(0)
    for i in range(n - 1):
        c.cx(i, i + 1)
    z, o = "0" * n, "1" * n
    s = Specification(f"ghz{n}", n, [
        {"type": "state", "input": z, "expected": {z: "1/sqrt(2)", o: "1/sqrt(2)"}},
        {"type": "distribution", "input": z, "expected": {z: 0.5, o: 0.5}},
        {"type": "entanglement", "input": z, "subsystem": [0], "expect": "entangled"},
        {"type": "expectation", "input": z, "observable": "X" * n, "value": 1},
    ], "GHZ state (|0..0> + |1..1>)/sqrt2")
    return c, s


def qft_circuit(n: int, swaps: bool = True, inverse: bool = False) -> Circuit:
    c = Circuit(n, name=f"qft{n}")
    for j in reversed(range(n)):
        c.h(j)
        for k in reversed(range(j)):
            c.cp(math.pi / 2 ** (j - k), j, k)
    if swaps:
        for i in range(n // 2):
            c.swap(i, n - 1 - i)
    return c.inverse() if inverse else c


@algorithm("qft", "Quantum Fourier transform |x> -> sum_y e^{2 pi i xy/2^n}|y>/sqrt(2^n)", {"n": 3})
def qft(n=3):
    c = qft_circuit(n)
    N = 2 ** n
    inputs = range(N) if n <= 3 else [0, 1, 2, N - 1, N // 2 + 1]
    props = []
    for x in inputs:
        exp = {format(y, f"0{n}b"): f"exp(2*pi*I*{x * y % N}/{N})/sqrt({N})" for y in range(N)}
        props.append({"type": "state", "input": format(x, f"0{n}b"), "expected": exp, "up_to_global_phase": False})
    props.append({"type": "distribution", "input": "0" * n,
                  "expected": {format(y, f"0{n}b"): 1 / N for y in range(N)}, "tolerance": 1e-9})
    return c, Specification(f"qft{n}", n, props, "Exact QFT amplitudes for computational-basis inputs")


@algorithm("grover", "Grover search for one marked item", {"n": 3, "marked": 5})
def grover(n=3, marked=5):
    marked = int(marked) % 2 ** n
    N = 2 ** n
    k = max(1, int(math.floor(math.pi / 4 * math.sqrt(N))))
    c = Circuit(n, name=f"grover{n}_{marked}")
    qs = list(range(n))
    for q in qs:
        c.h(q)
    for _ in range(k):
        zeros = [q for q in qs if not (marked >> q) & 1]
        for q in zeros:
            c.x(q)
        _mcz(c, qs)
        for q in zeros:
            c.x(q)
        for q in qs:
            c.h(q)
            c.x(q)
        _mcz(c, qs)
        for q in qs:
            c.x(q)
            c.h(q)
    theta = math.asin(1 / math.sqrt(N))
    p = math.sin((2 * k + 1) * theta) ** 2
    lab = format(marked, f"0{n}b")
    s = Specification(c.name, n, [
        {"type": "probability", "input": "0" * n, "outcome": lab, "op": ">=", "value": round(p - 1e-9, 12)},
        {"type": "probability", "input": "0" * n, "outcome": lab, "op": "==", "value": p, "tolerance": 1e-9},
    ], f"After {k} iterations, P(marked) = sin^2((2k+1) asin(1/sqrt N)) = {p:.6f}")
    return c, s


@algorithm("grover_oracle", "Phase oracle marking one item", {"n": 3, "marked": 5})
def grover_oracle(n=3, marked=5):
    c = Circuit(n, name=f"oracle{n}_{marked}")
    zeros = [q for q in range(n) if not (int(marked) >> q) & 1]
    for q in zeros:
        c.x(q)
    _mcz(c, list(range(n)))
    for q in zeros:
        c.x(q)
    s = Specification(c.name, n, [{"type": "phase_oracle", "registers": {"x": list(range(n))},
                                    "predicate": f"x == {int(marked)}"}, {"type": "involution"}],
                      "Diagonal oracle |x> -> (-1)^{[x == m]} |x>")
    return c, s


def _dj_like(n, mask, constant_one=False, name="dj"):
    c = Circuit(n + 1, name=name)
    c.x(n)
    for q in range(n + 1):
        c.h(q)
    for i in range(n):
        if mask >> i & 1:
            c.cx(i, n)
    if constant_one:
        c.x(n)
    for q in range(n):
        c.h(q)
    return c


@algorithm("deutsch_jozsa", "Deutsch-Jozsa: decide constant vs balanced", {"n": 3, "balanced": True})
def deutsch_jozsa(n=3, balanced=True):
    balanced = balanced in (True, "true", "True", 1, "1")
    c = _dj_like(n, (2 ** n - 1) if balanced else 0, constant_one=not balanced, name=f"dj{n}")
    s = Specification(c.name, n + 1, [
        {"type": "probability", "input": "0" * (n + 1), "qubits": list(range(n)), "outcome": "0" * n,
         "op": "==", "value": 0.0 if balanced else 1.0},
    ], "P(all-zero on input register) = 0 for balanced, 1 for constant oracles")
    return c, s


@algorithm("bernstein_vazirani", "Bernstein-Vazirani: recover hidden string s", {"n": 4, "secret": 11})
def bernstein_vazirani(n=4, secret=11):
    secret = int(secret) % 2 ** n
    c = _dj_like(n, secret, name=f"bv{n}_{secret}")
    lab = format(secret, f"0{n}b")
    s = Specification(c.name, n + 1, [
        {"type": "distribution", "input": "0" * (n + 1), "qubits": list(range(n)), "expected": {lab: 1.0}},
        {"type": "probability", "input": "0" * (n + 1), "qubits": list(range(n)), "outcome": lab, "op": "==",
         "value": 1.0},
    ], f"Input register measures the secret {lab} with certainty")
    return c, s


@algorithm("adder", "Cuccaro ripple-carry adder b := a + b, z ^= carry", {"w": 3})
def adder(w=3):
    w = int(w)
    n = 2 * w + 2
    c0, a, b, z = 0, [1 + i for i in range(w)], [1 + w + i for i in range(w)], 2 * w + 1
    c = Circuit(n, name=f"cuccaro{w}")

    def maj(x, y, t):
        c.cx(t, y).cx(t, x).ccx(x, y, t)

    def uma(x, y, t):
        c.ccx(x, y, t).cx(t, x).cx(x, y)

    maj(c0, b[0], a[0])
    for i in range(1, w):
        maj(a[i - 1], b[i], a[i])
    c.cx(a[w - 1], z)
    for i in reversed(range(1, w)):
        uma(a[i - 1], b[i], a[i])
    uma(c0, b[0], a[0])
    s = Specification(c.name, n, [{
        "type": "classical_function", "registers": {"a": a, "b": b, "z": [z]}, "ancillas": [c0],
        "mapping": {"b": "a + b", "z": f"z ^ ((a + b) >> {w})"}}],
        "For all a, b in [0, 2^w): b <- (a+b) mod 2^w, z <- z XOR carry, a and ancilla restored")
    return c, s


@algorithm("increment", "Modular increment x := x + 1 mod 2^n", {"n": 4})
def increment(n=4):
    n = int(n)
    c = Circuit(n, name=f"inc{n}")
    for i in reversed(range(n)):
        c.add("mcx", *range(i), i)
    s = Specification(c.name, n, [{"type": "classical_function", "registers": {"x": list(range(n))},
                                   "mapping": {"x": "x + 1"}}], "x -> x + 1 mod 2^n")
    return c, s


@algorithm("qpe_t", "Phase estimation of the T gate (phase 1/8)", {"bits": 3})
def qpe_t(bits=3):
    m = int(bits)
    t = m
    c = Circuit(m + 1, name=f"qpe_t{m}")
    c.x(t)
    for k in range(m):
        c.h(k)
    for k in range(m):
        c.cp(math.pi / 4 * 2 ** k, k, t)
    inv = qft_circuit(m, inverse=True)
    for g in inv.gates:
        c.append(g)
    val = 2 ** m // 8 if m >= 3 else None
    props = []
    if val is not None:
        props.append({"type": "distribution", "input": "0" * (m + 1), "qubits": list(range(m)),
                      "expected": {format(val, f"0{m}b"): 1.0}})
    props.append({"type": "probability", "input": "0" * (m + 1), "qubits": [t], "outcome": "1", "op": "==", "value": 1})
    return c, Specification(c.name, m + 1, props, "Counting register reads round(2^m * 1/8) with certainty")


@algorithm("teleportation", "Teleportation with deferred measurement (q0 -> q2)", {})
def teleportation():
    c = Circuit(3, name="teleport").h(1).cx(1, 2).cx(0, 1).h(0).cx(1, 2).cz(0, 2)
    s = Specification("teleport", 3, [
        {"type": "expectation", "input": "00+", "observable": "XII", "value": 1},
        {"type": "expectation", "input": "00r", "observable": "YII", "value": 1},
        {"type": "expectation", "input": "001", "observable": "ZII", "value": -1},
        {"type": "expectation", "input": "000", "observable": "ZII", "value": 1},
    ], "Qubit 2 ends in the input state of qubit 0 for X/Y/Z eigenstates")
    return c, s
