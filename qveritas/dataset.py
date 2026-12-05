"""Benchmark dataset generation: correct circuits, semantic-preserving transformations and mutants.

Each record is a pair (a, b) with a ground-truth label computed independently of the
verifiers under test (dense unitary comparison for <= 10 qubits; by construction above).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import algorithms, rewrite, sim
from .circuit import GATE_ARITY, Circuit, Gate
from .transform import decompose, flip_cx

MUTATIONS = ["delete_gate", "insert_gate", "replace_gate", "flip_control", "perturb_angle", "retarget",
             "swap_adjacent", "drop_dagger"]
TRANSFORMS = ["rewrite", "decompose", "flip_cx", "insert_identity_pair", "commute_disjoint", "qiskit_O1", "qiskit_O3"]
CT_GATES = ["h", "s", "sdg", "t", "tdg", "x", "z", "cx", "cz"]
ROT_GATES = ["h", "rx", "ry", "rz", "cx", "cz", "t", "sx", "cp", "swap", "ccx"]


# ----------------------------------------------------------------- generators
def random_circuit(n: int, num_gates: int, rng, gate_pool=None, name="random") -> Circuit:
    pool = [g for g in (gate_pool or CT_GATES) if GATE_ARITY[g][0] <= n]
    c = Circuit(n, name=name)
    for _ in range(num_gates):
        nm = pool[rng.integers(len(pool))]
        k, npar = GATE_ARITY[nm]
        qs = [int(x) for x in rng.permutation(n)[:k]]
        ps = [float(rng.uniform(-math.pi, math.pi)) for _ in range(npar)]
        c.add(nm, *qs, params=ps)
    return c


def random_phase_polynomial_circuit(n: int, num_gates: int, rng, name="cnot_t") -> Circuit:
    return random_circuit(n, num_gates, rng, ["cx", "t", "tdg", "s", "z", "x", "cx", "cx"], name)


def random_reversible_circuit(n: int, num_gates: int, rng, name="reversible") -> Circuit:
    return random_circuit(n, num_gates, rng, ["x", "cx", "ccx", "swap", "cx"], name)


# ----------------------------------------------------------------- mutations
def mutate(c: Circuit, kind: str, rng) -> Circuit | None:
    gates = list(c.gates)
    if not gates:
        return None
    i = int(rng.integers(len(gates)))
    g = gates[i]
    n = c.num_qubits
    if kind == "delete_gate":
        del gates[i]
    elif kind == "insert_gate":
        nm = ["h", "t", "x", "s", "cx", "rz"][rng.integers(6)] if n > 1 else "t"
        k, npar = GATE_ARITY[nm]
        qs = tuple(int(x) for x in rng.permutation(n)[:k])
        gates.insert(i, Gate(nm, qs, tuple(float(rng.uniform(0.1, 3)) for _ in range(npar))))
    elif kind == "replace_gate":
        swap = {"t": "tdg", "tdg": "t", "s": "sdg", "sdg": "s", "h": "x", "x": "h", "z": "s", "cx": "cz",
                "cz": "cx", "rz": "rx", "rx": "ry", "ry": "rz", "p": "rz", "ccx": "cx", "swap": "cx",
                "cp": "crz", "sx": "h", "y": "x"}
        new = swap.get(g.name)
        if new is None:
            return None
        k, npar = GATE_ARITY[new]
        qs = g.qubits[:k] if len(g.qubits) >= k else None
        if qs is None:
            return None
        ps = (g.params + (0.5,) * npar)[:npar]
        gates[i] = Gate(new, qs, ps)
    elif kind == "flip_control":
        cands = [j for j, h in enumerate(gates) if h.name in ("cx", "cy", "ch", "crz", "cp", "ccx")]
        if not cands:
            return None
        j = cands[rng.integers(len(cands))]
        h = gates[j]
        gates[j] = Gate(h.name, h.qubits[::-1] if len(h.qubits) == 2 else (h.qubits[2], h.qubits[1], h.qubits[0]),
                        h.params)
    elif kind == "perturb_angle":
        cands = [j for j, h in enumerate(gates) if h.params]
        if not cands:
            return None
        j = cands[rng.integers(len(cands))]
        h = gates[j]
        gates[j] = Gate(h.name, h.qubits, (float(h.params[0]) + float(rng.choice([-1, 1]) * rng.uniform(1e-3, 0.3)),)
                        + tuple(h.params[1:]))
    elif kind == "retarget":
        if n < 2:
            return None
        others = [q for q in range(n) if q not in g.qubits]
        if not others:
            return None
        qs = list(g.qubits)
        qs[-1] = int(others[rng.integers(len(others))])
        gates[i] = Gate(g.name, tuple(qs), g.params)
    elif kind == "swap_adjacent":
        cands = [j for j in range(len(gates) - 1) if set(gates[j].qubits) & set(gates[j + 1].qubits)
                 and gates[j].key() != gates[j + 1].key()]
        if not cands:
            return None
        j = cands[rng.integers(len(cands))]
        gates[j], gates[j + 1] = gates[j + 1], gates[j]
    elif kind == "drop_dagger":
        cands = [j for j, h in enumerate(gates) if h.name in ("tdg", "sdg", "sxdg")]
        if not cands:
            return None
        j = cands[rng.integers(len(cands))]
        h = gates[j]
        gates[j] = Gate(h.name[:-2], h.qubits)
    else:
        raise ValueError(kind)
    return Circuit(n, gates, f"{c.name}_{kind}")


def transform(c: Circuit, kind: str, rng) -> Circuit | None:
    if kind == "rewrite":
        return rewrite.optimise(c)[0]
    if kind == "decompose":
        return decompose(c)
    if kind == "flip_cx":
        return flip_cx(c)
    if kind == "insert_identity_pair":
        gates = list(c.gates)
        for _ in range(3):
            i = int(rng.integers(len(gates) + 1))
            q = int(rng.integers(c.num_qubits))
            nm = ["h", "x", "t", "s"][rng.integers(4)]
            g = Gate(nm, (q,))
            gates[i:i] = [g, g.inverse()]
        return Circuit(c.num_qubits, gates, f"{c.name}_idpair")
    if kind == "commute_disjoint":
        gates = list(c.gates)
        for _ in range(max(1, len(gates) // 3)):
            if len(gates) < 2:
                break
            j = int(rng.integers(len(gates) - 1))
            if rewrite.commutes(gates[j], gates[j + 1]):
                gates[j], gates[j + 1] = gates[j + 1], gates[j]
        return Circuit(c.num_qubits, gates, f"{c.name}_commuted")
    if kind.startswith("qiskit_O"):
        from .transform import run_pass
        return run_pass(f"qiskit:{kind[-2:]}", c)[0]
    raise ValueError(kind)


def ground_truth(a: Circuit, b: Circuit, construction: str) -> bool:
    if a.num_qubits <= 10:
        return sim.equal_up_to_phase(sim.unitary(a), sim.unitary(b))[0]
    return construction == "transformation"


# ----------------------------------------------------------------- dataset
def base_circuits(rng, max_qubits: int = 8, qasm_dir: str | Path | None = None) -> list[Circuit]:
    bases: list[Circuit] = []
    for name, kwargs in [("bell", {}), ("ghz", {"n": 3}), ("ghz", {"n": 6}), ("qft", {"n": 3}), ("qft", {"n": 4}),
                         ("grover", {"n": 3, "marked": 5}), ("grover", {"n": 4, "marked": 9}),
                         ("deutsch_jozsa", {"n": 3}), ("bernstein_vazirani", {"n": 5, "secret": 19}),
                         ("adder", {"w": 2}), ("adder", {"w": 3}), ("increment", {"n": 4}), ("qpe_t", {"bits": 3}),
                         ("teleportation", {}), ("grover_oracle", {"n": 4, "marked": 6})]:
        c, _ = algorithms.build(name, **kwargs)
        if c.num_qubits <= max_qubits:
            bases.append(c)
    for k in range(10):
        n = int(rng.integers(2, max_qubits + 1))
        bases.append(random_circuit(n, int(rng.integers(10, 60)), rng, name=f"rand_ct_{k}"))
    for k in range(6):
        n = int(rng.integers(2, max_qubits + 1))
        bases.append(random_circuit(n, int(rng.integers(10, 40)), rng, ROT_GATES, name=f"rand_rot_{k}"))
    for k in range(5):
        n = int(rng.integers(3, max_qubits + 1))
        bases.append(random_phase_polynomial_circuit(n, int(rng.integers(15, 60)), rng, name=f"cnot_t_{k}"))
    for k in range(5):
        n = int(rng.integers(3, max_qubits + 1))
        bases.append(random_reversible_circuit(n, int(rng.integers(10, 40)), rng, name=f"rev_{k}"))
    if qasm_dir:
        from .qasm import load
        for p in sorted(Path(qasm_dir).glob("*.qasm")):
            try:
                c = load(p)
                if c.num_qubits <= max_qubits:
                    bases.append(c)
            except Exception:
                continue
    return bases


def generate(seed: int = 0, max_qubits: int = 8, mutants_per_base: int = 4, transforms_per_base: int = 3,
             qasm_dir: str | Path | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    records = []
    for base in base_circuits(rng, max_qubits, qasm_dir):
        tkinds = list(rng.permutation(TRANSFORMS))[:transforms_per_base]
        for kind in tkinds:
            try:
                b = transform(base, kind, rng)
            except Exception:
                b = None
            if b is not None:
                records.append(_record(base, b, "transformation", kind))
        mkinds = list(rng.permutation(MUTATIONS))
        made = 0
        for kind in mkinds:
            if made >= mutants_per_base:
                break
            b = mutate(base, kind, rng)
            if b is not None:
                records.append(_record(base, b, "mutation", kind))
                made += 1
    return records


def _record(a: Circuit, b: Circuit, construction: str, kind: str) -> dict:
    return {"id": f"{a.name}__{construction}__{kind}", "a": a, "b": b, "construction": construction, "kind": kind,
            "num_qubits": a.num_qubits, "gates": max(len(a), len(b)),
            "equivalent": bool(ground_truth(a, b, construction))}


def save(records: list[dict], out_dir: str | Path) -> Path:
    from .certificate import circuit_to_json
    from .qasm import dumps
    out = Path(out_dir)
    (out / "circuits").mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, r in enumerate(records):
        rid = f"{i:04d}_{r['id']}"
        entry = {k: r[k] for k in ("id", "construction", "kind", "num_qubits", "gates", "equivalent")}
        for side in ("a", "b"):
            c = r[side]
            try:
                (out / "circuits" / f"{rid}_{side}.qasm").write_text(dumps(c), encoding="utf-8")
                entry[f"{side}_qasm"] = f"circuits/{rid}_{side}.qasm"
            except ValueError:
                pass
            entry[f"{side}_json"] = circuit_to_json(c)
        manifest.append(entry)
    stats = {"records": len(records), "equivalent": sum(r["equivalent"] for r in records),
             "not_equivalent": sum(not r["equivalent"] for r in records)}
    (out / "manifest.json").write_text(json.dumps({"stats": stats, "records": manifest}, indent=1), encoding="utf-8")
    return out / "manifest.json"


def load_dataset(path: str | Path) -> list[dict]:
    from .certificate import circuit_from_json
    p = Path(path)
    if p.is_dir():
        p = p / "manifest.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for e in data["records"]:
        out.append(dict(e, a=circuit_from_json(e["a_json"]), b=circuit_from_json(e["b_json"])))
    return out
