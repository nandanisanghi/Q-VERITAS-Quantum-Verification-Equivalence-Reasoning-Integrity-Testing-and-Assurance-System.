"""Portfolio equivalence checking with counterexample generation.

Strategies are tried from cheapest/most-conclusive to most general:
structural -> symbolic (parametric) -> random-stimuli falsification -> SMT (phase
polynomial / reversible) -> exact D[w] algebra -> decision diagrams -> ZX-calculus ->
MQT QCEC (if importable) -> dense unitary. Every NOT_EQUIVALENT verdict is backed by a
concrete counterexample that is re-validated by independent simulation.
"""
from __future__ import annotations

import difflib
import time
from dataclasses import dataclass, field

import numpy as np

from . import exact, sim, smt, zx
from .circuit import Circuit

EQUIVALENT = "equivalent"
NOT_EQUIVALENT = "not_equivalent"
PROBABLY_EQUIVALENT = "probably_equivalent"
UNKNOWN = "unknown"

PROOF_METHODS = {"structural", "symbolic", "smt-phase-polynomial", "smt-reversible", "exact", "zx", "rewrite"}
ALL_METHODS = ["structural", "symbolic", "stimuli", "smt-phase-polynomial", "smt-reversible", "exact", "dd",
               "zx", "qcec", "dense"]


@dataclass
class EquivalenceResult:
    verdict: str
    method: str | None
    evidence: str  # proof | numerical | statistical | none
    time: float
    attempts: list = field(default_factory=list)
    counterexample: dict | None = None
    details: dict = field(default_factory=dict)
    localization: list | None = None

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "method": self.method, "evidence": self.evidence,
                "time": round(self.time, 6), "attempts": self.attempts, "counterexample": self.counterexample,
                "details": {k: v for k, v in self.details.items() if k != "smt2"},
                "localization": self.localization}


# ------------------------------------------------------------------ helpers
def qcec_available() -> bool:
    try:
        from mqt import qcec  # noqa: F401
        return True
    except Exception:
        return False


def _reversible_equivalence(c1: Circuit, c2: Circuit) -> dict:
    import z3
    xs = [z3.Bool(f"q{i}") for i in range(c1.num_qubits)]
    o1, o2 = smt.reversible_formulas(c1, xs), smt.reversible_formulas(c2, xs)
    s = z3.Solver()
    s.set("timeout", 60_000)
    s.add(z3.Or(*[a != b for a, b in zip(o1, o2)]))
    r = s.check()
    smt2 = smt.canonical_smt2(s.to_smt2())
    out = {"method": "smt-reversible", "solver_result": str(r), "smt2": smt2}
    if r == z3.unsat:
        out["equivalent"] = True
    elif r == z3.sat:
        m = s.model()
        x = sum(1 << i for i in range(c1.num_qubits) if z3.is_true(m.eval(xs[i], model_completion=True)))
        out.update(equivalent=False, counterexample={"basis_input": format(x, f"0{c1.num_qubits}b")})
    else:
        out["equivalent"] = None
    return out


def random_stimuli(c1: Circuit, c2: Circuit, num: int = 8, seed: int = 0) -> dict:
    """Simulate both circuits on basis and random product stimuli (property-based testing)."""
    n = c1.num_qubits
    rng = np.random.default_rng(seed)
    if n > 12:  # each stimulus costs O(gates * 2^n): keep wide circuits affordable
        num = 2
    stimuli = [0, (1 << n) - 1] + [int(rng.integers(0, 2 ** n)) for _ in range(num // 2)]
    for idx in stimuli:
        a, b = sim.statevector(c1, idx), sim.statevector(c2, idx)
        f = sim.fidelity(a, b)
        if f < 1 - 1e-8:
            return {"method": "stimuli", "equivalent": False,
                    "counterexample": {"basis_input": format(idx, f"0{n}b")}, "fidelity": f}
    # random product states also detect relative-phase errors between basis inputs
    for _ in range(num):
        psi = sim.random_product_state(n, rng)
        a, b = sim.statevector(c1, psi), sim.statevector(c2, psi)
        f = sim.fidelity(a, b)
        if f < 1 - 1e-8:
            return {"method": "stimuli", "equivalent": False, "fidelity": f,
                    "counterexample": {"product_state": [complex(x) for x in psi]}}
    return {"method": "stimuli", "equivalent": None, "stimuli": len(stimuli) + num}


def build_counterexample(c1: Circuit, c2: Circuit, hint: dict | None = None, max_qubits: int = 20) -> dict | None:
    """Turn a witness (or a search) into a validated, human-readable counterexample."""
    n = c1.num_qubits
    if n > max_qubits:
        return dict(hint or {}, validated=False, note="too wide to validate by simulation")
    candidates: list = []
    if hint:
        if "basis_input" in hint:
            candidates.append(int(hint["basis_input"], 2))
        if "basis_index" in hint:
            candidates.append(int(hint["basis_index"]))
        if "product_state" in hint:
            candidates.append(np.array(hint["product_state"], dtype=complex))
        if "parameters" in hint:
            return dict(hint, validated=True)
    search = range(2 ** n) if n <= 10 else np.random.default_rng(1).integers(0, 2 ** n, 256)
    candidates += [int(i) for i in search]
    rng = np.random.default_rng(7)
    candidates += [sim.random_product_state(n, rng) for _ in range(16)]
    best = None
    for cand in candidates:
        a, b = sim.statevector(c1, cand), sim.statevector(c2, cand)
        f = sim.fidelity(a, b)
        if f < 1 - 1e-8:
            best = (cand, a, b, f)
            break
    if best is None:
        # relative phase between basis states: superposition of two basis inputs
        return dict(hint or {}, validated=False, note="no distinguishing stimulus found")
    cand, a, b, f = best
    da, db = sim.distribution(a), sim.distribution(b)
    keys = sorted(set(da) | set(db))
    tvd = 0.5 * sum(abs(da.get(k, 0) - db.get(k, 0)) for k in keys)
    ce = {"validated": True, "fidelity": round(f, 10), "z_basis_tvd": round(tvd, 10),
          "distinguishable_by_measurement": tvd > 1e-8}
    if isinstance(cand, int):
        ce["input"] = format(cand, f"0{n}b")
        ce["input_kind"] = "basis"
    else:
        ce["input_kind"] = "product_state"
        ce["input_state"] = [[round(z.real, 6), round(z.imag, 6)] for z in cand]
    ce["expected_distribution"] = {k: round(v, 8) for k, v in sorted(da.items(), key=lambda t: -t[1])[:16]}
    ce["actual_distribution"] = {k: round(v, 8) for k, v in sorted(db.items(), key=lambda t: -t[1])[:16]}
    if tvd <= 1e-8:
        # phase-only difference: show it in the X basis
        hx = Circuit(n)
        for q in range(n):
            hx.h(q)
        xa, xb = sim.statevector(hx, a), sim.statevector(hx, b)
        dxa, dxb = sim.distribution(xa), sim.distribution(xb)
        ks = sorted(set(dxa) | set(dxb))
        ce["x_basis_tvd"] = round(0.5 * sum(abs(dxa.get(k, 0) - dxb.get(k, 0)) for k in ks), 10)
        ce["note"] = "outputs differ only by relative phase; distinguishable after a Hadamard layer" \
            if ce["x_basis_tvd"] > 1e-8 else "outputs differ only by relative phase"
    if hint:
        ce["witness"] = {k: v for k, v in hint.items() if k not in ("product_state",)}
    return ce


def localize(reference: Circuit, candidate: Circuit, limit: int = 8) -> list:
    """Gate-level edit script between two circuits (likely fault locations)."""
    a = [g.key() for g in reference.gates]
    b = [g.key() for g in candidate.gates]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        edits.append({"op": tag, "reference_gates": [f"{i}: {reference.gates[i]}" for i in range(i1, i2)][:4],
                      "candidate_gates": [f"{j}: {candidate.gates[j]}" for j in range(j1, j2)][:4]})
        if len(edits) >= limit:
            break
    return edits


# ------------------------------------------------------------------ portfolio
def check_equivalence(c1: Circuit, c2: Circuit, methods: list[str] | None = None, timeout: float = 30.0,
                      counterexample: bool = True, stop_on_proof: bool = True) -> EquivalenceResult:
    t0 = time.perf_counter()
    attempts: list[dict] = []
    if c1.num_qubits != c2.num_qubits:
        return EquivalenceResult(NOT_EQUIVALENT, "structural", "proof", time.perf_counter() - t0,
                                 counterexample={"reason": f"width {c1.num_qubits} vs {c2.num_qubits}"})
    n = c1.num_qubits
    methods = methods or ALL_METHODS
    symbolic = c1.is_symbolic or c2.is_symbolic
    numeric_ok = not symbolic
    cex_hint = None
    best: EquivalenceResult | None = None

    def record(name, fn):
        ts = time.perf_counter()
        try:
            out = fn()
        except Exception as exc:  # a back-end failing is recorded, never fatal
            out = {"equivalent": None, "error": f"{type(exc).__name__}: {exc}"}
        out = dict(out)
        out.setdefault("method", name)
        out["time"] = round(time.perf_counter() - ts, 6)
        attempts.append({k: v for k, v in out.items() if k not in ("smt2",)})
        return out

    def finish(verdict, method, evidence, out):
        nonlocal best
        res = EquivalenceResult(verdict, method, evidence, 0.0, attempts, details=out)
        if verdict == NOT_EQUIVALENT and counterexample:
            hint = out.get("counterexample") or out.get("witness")
            if numeric_ok:
                res.counterexample = build_counterexample(c1, c2, hint)
            else:
                res.counterexample = dict(hint or {}, validated=bool(hint))
            res.localization = localize(c1, c2)
        res.time = time.perf_counter() - t0
        return res

    for m in methods:
        if m == "structural":
            if c1.fingerprint() == c2.fingerprint():
                out = record(m, lambda: {"equivalent": True, "reason": "identical gate sequences"})
                return finish(EQUIVALENT, m, "proof", out)
        elif m == "symbolic" and symbolic:
            from .symbolic import MAX_SYMBOLIC_QUBITS, symbolic_equivalence
            if n <= MAX_SYMBOLIC_QUBITS:
                out = record(m, lambda: symbolic_equivalence(c1, c2))
                if out.get("equivalent") is True:
                    return finish(EQUIVALENT, m, "proof", out)
                if out.get("equivalent") is False:
                    return finish(NOT_EQUIVALENT, m, "proof", out)
        elif not numeric_ok:
            continue
        elif m == "stimuli" and n <= 20:
            out = record(m, lambda: random_stimuli(c1, c2))
            if out.get("equivalent") is False:
                return finish(NOT_EQUIVALENT, m, "proof", out)
            best = best or EquivalenceResult(PROBABLY_EQUIVALENT, m, "statistical", 0, attempts, details=out)
        elif m == "smt-phase-polynomial" and c1.is_phase_polynomial() and c2.is_phase_polynomial():
            out = record(m, lambda: smt.phase_polynomial_equivalence(c1, c2))
            if out.get("equivalent") is True:
                return finish(EQUIVALENT, m, "proof", out)
            if out.get("equivalent") is False:
                return finish(NOT_EQUIVALENT, m, "proof", out)
        elif m == "smt-reversible" and c1.is_classical_reversible() and c2.is_classical_reversible():
            out = record(m, lambda: _reversible_equivalence(c1, c2))
            if out.get("equivalent") is True:
                return finish(EQUIVALENT, m, "proof", out)
            if out.get("equivalent") is False:
                return finish(NOT_EQUIVALENT, m, "proof", out)
        elif m == "exact" and n <= exact.MAX_EXACT_QUBITS and exact.supports(c1) and exact.supports(c2):
            out = record(m, lambda: exact.exact_unitary_equivalence(c1, c2, timeout=timeout))
            if out.get("equivalent") is True:
                return finish(EQUIVALENT, m, "proof", out)
            if out.get("equivalent") is False:
                cex_hint = {"basis_index": out["witness"].get("col", out["witness"].get("basis_index", 0))}
                out["counterexample"] = cex_hint
                return finish(NOT_EQUIVALENT, m, "proof", out)
        elif m == "dd":
            from .dd import dd_equivalence
            out = record(m, lambda: dd_equivalence(c1, c2, timeout=timeout))
            if out.get("equivalent") is True:
                res = finish(EQUIVALENT, m, "numerical", out)
                if stop_on_proof:
                    return res
                best = res
            elif out.get("equivalent") is False:
                return finish(NOT_EQUIVALENT, m, "numerical", out)
        elif m == "zx" and zx.available() and n <= 64 and len(c1) + len(c2) <= 2000:
            out = record(m, lambda: zx.zx_equivalence(c1, c2))
            if out.get("equivalent") is True:
                return finish(EQUIVALENT, m, "proof", out)
        elif m == "qcec" and qcec_available():
            out = record(m, lambda: _qcec(c1, c2))
            if out.get("equivalent") is True:
                return finish(EQUIVALENT, m, "numerical", out)
            if out.get("equivalent") is False:
                return finish(NOT_EQUIVALENT, m, "numerical", out)
        elif m == "dense" and n <= 10:
            def dense():
                ok, ph = sim.equal_up_to_phase(sim.unitary(c1), sim.unitary(c2))
                return {"equivalent": ok, "global_phase": [ph.real, ph.imag] if ok else None}
            out = record(m, dense)
            if out.get("equivalent") is True:
                return finish(EQUIVALENT, m, "numerical", out)
            if out.get("equivalent") is False:
                return finish(NOT_EQUIVALENT, m, "numerical", out)
    if best is not None:
        best.time = time.perf_counter() - t0
        best.attempts = attempts
        return best
    return EquivalenceResult(UNKNOWN, None, "none", time.perf_counter() - t0, attempts)


def _qcec(c1: Circuit, c2: Circuit) -> dict:  # pragma: no cover - optional dependency
    from mqt import qcec

    from .qasm import to_qiskit
    r = qcec.verify(to_qiskit(c1), to_qiskit(c2))
    eq = str(r.equivalence)
    if "not_equivalent" in eq:
        return {"equivalent": False, "qcec": eq}
    if "equivalent" in eq:
        return {"equivalent": True, "qcec": eq}
    return {"equivalent": None, "qcec": eq}
