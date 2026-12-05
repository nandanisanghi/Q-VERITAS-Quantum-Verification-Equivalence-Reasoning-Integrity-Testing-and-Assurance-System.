"""Formal specifications: data model, well-formedness checking (level 1) and property checking.

A specification is JSON::

    {"name": "bell", "num_qubits": 2,
     "properties": [
        {"type": "state", "input": "00", "expected": {"00": "1/sqrt(2)", "11": "1/sqrt(2)"}},
        {"type": "distribution", "input": "00", "expected": {"00": 0.5, "11": 0.5}},
        {"type": "probability", "input": "00", "outcome": "0?", "op": ">=", "value": 0.5},
        {"type": "entanglement", "input": "00", "subsystem": [0], "expect": "entangled"},
        {"type": "classical_function", "registers": {"a": [0, 1]}, "mapping": {"a": "a + 1"}},
        {"type": "phase_oracle", "registers": {"x": [0, 1]}, "predicate": "x == 3"},
        {"type": "unitary", "reference": {"qasm": "..."} | {"algorithm": "qft", "args": {"n": 3}}},
        {"type": "involution"}
     ]}

Bitstrings put qubit 0 right-most. Amplitudes are SymPy-parsable strings (exact) or numbers.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from . import exact, sim, smt
from .circuit import Circuit

PROPERTY_TYPES = {"state", "distribution", "probability", "entanglement", "classical_function",
                  "phase_oracle", "unitary", "involution", "expectation"}

PASS, FAIL, ERROR, INCONCLUSIVE = "pass", "fail", "error", "inconclusive"


@dataclass
class Specification:
    name: str
    num_qubits: int
    properties: list[dict] = field(default_factory=list)
    description: str = ""

    @staticmethod
    def from_dict(d: dict) -> "Specification":
        return Specification(d.get("name", "spec"), int(d["num_qubits"]), list(d.get("properties", [])),
                             d.get("description", ""))

    def to_dict(self) -> dict:
        return {"name": self.name, "num_qubits": self.num_qubits, "description": self.description,
                "properties": self.properties}


@dataclass
class Finding:
    level: str
    property_index: int | None
    property_type: str | None
    status: str
    message: str
    method: str = ""
    evidence: str = ""
    data: dict = field(default_factory=dict)
    time: float = 0.0

    def to_dict(self) -> dict:
        return {"level": self.level, "property_index": self.property_index, "property_type": self.property_type,
                "status": self.status, "message": self.message, "method": self.method, "evidence": self.evidence,
                "data": self.data, "time": round(self.time, 6)}


# =========================================================================
# helpers
# =========================================================================
def parse_amplitude(v):
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return sp.nsimplify(v[0]) + sp.I * sp.nsimplify(v[1])
    if isinstance(v, (int, float)):
        return sp.nsimplify(v, [sp.sqrt(2), sp.sqrt(3)], tolerance=1e-12)
    expr = sp.sympify(str(v).replace("^", "**"),
                      locals={"i": sp.I, "I": sp.I, "pi": sp.pi, "sqrt": sp.sqrt, "exp": sp.exp, "w": sp.exp(sp.I * sp.pi / 4)})
    return expr


def exact_zero(expr) -> bool:
    """Decide expr == 0 for algebraic numbers: symbolic simplification, then (only to confirm a
    zero the simplifier could not close) a 60-digit evaluation."""
    e = sp.expand(sp.expand_complex(expr))
    if e == 0 or sp.radsimp(e) == 0 or sp.simplify(e) == 0:
        return True
    return abs(complex(sp.N(e, 60))) < 1e-40


def _outcome_matches(pattern: str, outcome: str) -> bool:
    return len(pattern) == len(outcome) and all(p in ("?", "x", o) for p, o in zip(pattern, outcome))


def _input_label(prop, n):
    inp = prop.get("input", "0" * n)
    if isinstance(inp, int):
        return format(inp, f"0{n}b")
    return str(inp)


def _is_basis_label(label: str) -> bool:
    return all(c in "01" for c in label)


def resolve_reference(ref: dict, n: int) -> Circuit:
    if "qasm" in ref:
        from .qasm import loads
        return loads(ref["qasm"], name="reference")
    if "circuit" in ref and isinstance(ref["circuit"], Circuit):
        return ref["circuit"]
    if "algorithm" in ref:
        from .algorithms import build
        c, _ = build(ref["algorithm"], **ref.get("args", {}))
        return c
    raise ValueError("reference must contain 'qasm' or 'algorithm'")


# =========================================================================
# Level 1 - specification verification
# =========================================================================
def verify_specification(spec: Specification) -> list[Finding]:
    """Check that the specification is well-formed, internally consistent and implementable."""
    out: list[Finding] = []
    n = spec.num_qubits

    def add(i, p, status, msg, method="static", **data):
        out.append(Finding("specification", i, p.get("type") if p else None, status, msg, method, "proof", data))

    if n < 1:
        add(None, None, FAIL, "num_qubits must be >= 1")
        return out
    by_input: dict[str, list] = {}
    for i, p in enumerate(spec.properties):
        t0 = time.perf_counter()
        typ = p.get("type")
        if typ not in PROPERTY_TYPES:
            add(i, p, FAIL, f"unknown property type '{typ}'")
            continue
        try:
            if typ in ("state", "distribution", "probability", "entanglement", "expectation"):
                label = _input_label(p, n)
                if len(label) != n or any(c not in "01+-rl" for c in label):
                    raise ValueError(f"input '{label}' is not a {n}-symbol label over 0,1,+,-,r,l")
                by_input.setdefault(label, []).append((i, p))
            if typ == "state":
                amps = {k: parse_amplitude(v) for k, v in p["expected"].items()}
                for k in amps:
                    if len(k) != n or any(c not in "01" for c in k):
                        raise ValueError(f"basis label '{k}' is not an {n}-bit string")
                norm = sp.nsimplify(sp.simplify(sum(sp.Abs(a) ** 2 for a in amps.values())))
                if sp.simplify(norm - 1) != 0:
                    add(i, p, FAIL, f"expected state is not normalised (norm^2 = {norm})", "sympy")
                    continue
                add(i, p, PASS, "expected state is a well-formed normalised vector", "sympy")
            elif typ == "distribution":
                qs = p.get("qubits", list(range(n)))
                _check_qubits(qs, n)
                exp_ = p["expected"]
                if any(len(k) != len(qs) for k in exp_):
                    raise ValueError("outcome labels must have one bit per measured qubit")
                vals = [float(sp.N(parse_amplitude(v))) if isinstance(v, str) else float(v) for v in exp_.values()]
                if any(v < -1e-12 for v in vals) or abs(sum(vals) - 1) > 1e-9:
                    add(i, p, FAIL, f"expected distribution is not a probability distribution (sum={sum(vals):.6g})")
                    continue
                add(i, p, PASS, "expected distribution is non-negative and sums to 1")
            elif typ == "probability":
                pat = p["outcome"]
                qs = p.get("qubits", list(range(n)))
                _check_qubits(qs, n)
                if len(pat) != len(qs) or any(c not in "01?x" for c in pat):
                    raise ValueError("outcome pattern must be over 0,1,? with one symbol per qubit")
                if p.get("op", ">=") not in (">=", "<=", "==", ">", "<"):
                    raise ValueError("op must be one of >=, <=, ==, >, <")
                if not 0 <= float(p["value"]) <= 1:
                    add(i, p, FAIL, "probability bound outside [0, 1]")
                    continue
                add(i, p, PASS, "probability constraint is well-formed")
            elif typ == "entanglement":
                _check_qubits(p["subsystem"], n)
                if p.get("expect") not in ("entangled", "separable"):
                    raise ValueError("expect must be 'entangled' or 'separable'")
                if len(p["subsystem"]) in (0, n):
                    add(i, p, FAIL, "subsystem must be a proper, non-empty subset of the qubits")
                    continue
                add(i, p, PASS, "entanglement property is well-formed")
            elif typ == "expectation":
                obs = p["observable"]
                if len(obs) != n or any(c not in "IXYZ" for c in obs.upper()):
                    raise ValueError("observable must be a Pauli string of length num_qubits")
                if abs(float(p["value"])) > 1 + 1e-12:
                    add(i, p, FAIL, "Pauli expectation value must lie in [-1, 1]")
                    continue
                add(i, p, PASS, "expectation property is well-formed")
            elif typ in ("classical_function", "phase_oracle"):
                regs = p["registers"]
                allq = [q for qs in regs.values() for q in qs] + list(p.get("ancillas", []))
                _check_qubits(allq, n)
                if len(set(allq)) != len(allq):
                    raise ValueError("registers/ancillas overlap")
                names = set(regs)
                if typ == "classical_function":
                    for r, e in p["mapping"].items():
                        if r not in regs:
                            raise ValueError(f"mapping targets unknown register '{r}'")
                        smt.parse_expr(e, names)
                    if p.get("precondition"):
                        smt.parse_expr(p["precondition"], names)
                    wit = smt.injectivity_witness(regs, p["mapping"], p.get("precondition"))
                    if wit is not None:
                        add(i, p, FAIL, "specified map is not injective, so no unitary (without garbage "
                                        "qubits) can implement it", "z3", witness=wit)
                        continue
                    add(i, p, PASS, "classical map parses and is injective (reversibly implementable)", "z3")
                else:
                    smt.parse_expr(p["predicate"], names)
                    add(i, p, PASS, "oracle predicate parses", "static")
            elif typ == "unitary":
                ref = resolve_reference(p["reference"], n)
                if ref.num_qubits != n:
                    add(i, p, FAIL, f"reference circuit has {ref.num_qubits} qubits, spec has {n}")
                    continue
                add(i, p, PASS, f"reference circuit resolved ({len(ref)} gates)")
            elif typ == "involution":
                add(i, p, PASS, "involution property is well-formed")
        except (KeyError, ValueError, TypeError, sp.SympifyError, smt.ExprError) as exc:
            add(i, p, FAIL, f"malformed property: {type(exc).__name__}: {exc}")
        finally:
            if out:
                out[-1].time = time.perf_counter() - t0
    malformed = {f.property_index for f in out if f.status != PASS and f.property_index is not None}
    by_input = {k: [(i, p) for i, p in v if i not in malformed] for k, v in by_input.items()}
    out += _consistency(spec, by_input)
    return out


def _check_qubits(qs, n):
    for q in qs:
        if not 0 <= int(q) < n:
            raise ValueError(f"qubit index {q} out of range")
    if len(set(qs)) != len(qs):
        raise ValueError("repeated qubit index")


def _consistency(spec: Specification, by_input) -> list[Finding]:
    """Cross-property consistency per input state, decided with Z3 linear real arithmetic."""
    import z3
    out = []
    n = spec.num_qubits
    if n > 12:
        return out
    for label, props in by_input.items():
        relevant = [(i, p) for i, p in props if p["type"] in ("state", "distribution", "probability")]
        if len(relevant) < 2:
            continue
        pv = [z3.Real(f"p{k}") for k in range(2 ** n)]
        s = z3.Solver()
        s.add(*[x >= 0 for x in pv], z3.Sum(pv) == 1)
        tags = []
        for i, p in relevant:
            try:
                tag = z3.Bool(f"prop{i}")
                tags.append((tag, i))
                if p["type"] == "state":
                    amps = {k: parse_amplitude(v) for k, v in p["expected"].items()}
                    for k in range(2 ** n):
                        lab = format(k, f"0{n}b")
                        val = sp.nsimplify(sp.simplify(sp.Abs(amps.get(lab, 0)) ** 2))
                        s.add(z3.Implies(tag, pv[k] == z3.RealVal(str(sp.Rational(val)) if val.is_rational
                                                                   else float(val))))
                else:
                    qs = p.get("qubits", list(range(n)))
                    if p["type"] == "distribution":
                        tol = float(p.get("tolerance", 1e-9))
                        for out_lab in itertools.product("01", repeat=len(qs)):
                            o = "".join(out_lab)
                            target = float(sp.N(parse_amplitude(p["expected"][o]))) if isinstance(
                                p["expected"].get(o), str) else float(p["expected"].get(o, 0))
                            terms = [pv[k] for k in range(2 ** n) if _marg(k, qs) == o]
                            s.add(z3.Implies(tag, z3.And(z3.Sum(terms) >= target - tol, z3.Sum(terms) <= target + tol)))
                    else:
                        terms = [pv[k] for k in range(2 ** n) if _outcome_matches(p["outcome"], _marg(k, qs))]
                        tot = z3.Sum(terms) if terms else z3.RealVal(0)
                        v = z3.RealVal(str(p["value"]))
                        op = p.get("op", ">=")
                        cons = {">=": tot >= v, "<=": tot <= v, "==": tot == v, ">": tot > v, "<": tot < v}[op]
                        s.add(z3.Implies(tag, cons))
            except Exception:  # malformed props were already reported
                continue
        if not _is_basis_label(label) and any(p["type"] == "state" for _, p in relevant):
            pass
        res = s.check(*[t for t, _ in tags])
        idxs = [i for _, i in tags]
        if res == z3.unsat:
            core = [str(c) for c in s.unsat_core()]
            conflicting = sorted(int(c[4:]) for c in core) or idxs
            out.append(Finding("specification", None, "consistency", FAIL,
                               f"properties {conflicting} for input |{label}> cannot hold simultaneously",
                               "z3-lra", "proof", {"input": label, "conflicting_properties": conflicting}))
        elif res == z3.sat:
            out.append(Finding("specification", None, "consistency", PASS,
                               f"properties {idxs} for input |{label}> are jointly satisfiable", "z3-lra", "proof",
                               {"input": label}))
    return out


def _marg(k: int, qs) -> str:
    return "".join(str((k >> q) & 1) for q in reversed(list(qs)))


# =========================================================================
# Levels 2/4 - property checking against a circuit
# =========================================================================
def check_property(circuit: Circuit, prop: dict, index: int, options: dict | None = None) -> Finding:
    options = options or {}
    typ = prop.get("type")
    level = {"state": "state", "entanglement": "state", "expectation": "state",
             "distribution": "measurement", "probability": "measurement",
             "classical_function": "state", "phase_oracle": "state",
             "unitary": "transformation", "involution": "transformation"}.get(typ, "state")
    t0 = time.perf_counter()
    try:
        f = _CHECKERS[typ](circuit, prop, options)
    except Exception as exc:
        f = Finding(level, index, typ, ERROR, f"{type(exc).__name__}: {exc}")
    f.level, f.property_index, f.property_type = level, index, typ
    f.time = time.perf_counter() - t0
    return f


def _state_check(c: Circuit, p: dict, opt: dict) -> Finding:
    n = c.num_qubits
    label = _input_label(p, n)
    amps = {k: parse_amplitude(v) for k, v in p["expected"].items()}
    up_to_phase = p.get("up_to_global_phase", True)
    tol = float(p.get("tolerance", 1e-9))
    # exact path: basis input + Clifford+T circuit
    phase_safe = up_to_phase or not ({"rz", "crz"} & c.gate_set())  # exact back-end drops rz global phases
    if _is_basis_label(label) and phase_safe and exact.supports(c) and n <= exact.MAX_EXACT_QUBITS \
            and c.global_phase == 0:
        vec = exact.exact_statevector(c, int(label, 2))
        got = {format(k, f"0{n}b"): v for k, v in enumerate(vec) if not v.is_zero()}
        keys = sorted(set(got) | {k for k, a in amps.items() if a != 0})
        exp_vec = [amps.get(k, sp.Integer(0)) for k in keys]
        got_vec = [got[k].to_sympy() if k in got else sp.Integer(0) for k in keys]
        ok = True
        bad = None
        if up_to_phase:
            j = next((t for t, e in enumerate(exp_vec) if e != 0), None)
            if j is None or got_vec[j] == 0:
                ok, bad = False, keys[j] if j is not None else None
            else:
                for t in range(len(keys)):
                    if not exact_zero(got_vec[t] * exp_vec[j] - exp_vec[t] * got_vec[j]):
                        ok, bad = False, keys[t]
                        break
        else:
            for t in range(len(keys)):
                if not exact_zero(got_vec[t] - exp_vec[t]):
                    ok, bad = False, keys[t]
                    break
        data = {"input": label, "actual_state": {k: str(sp.nsimplify(sp.simplify(v.to_sympy())))
                                                  for k, v in list(got.items())[:32]}}
        if ok:
            return Finding("state", None, None, PASS, f"output state on |{label}> equals the specification exactly"
                           + (" (up to global phase)" if up_to_phase else ""), "exact-D[w]", "proof", data)
        data["first_mismatch"] = bad
        return Finding("state", None, None, FAIL, f"output state on |{label}> differs at amplitude |{bad}>",
                       "exact-D[w]", "proof", data)
    # numeric path
    psi = sim.statevector(c, label)
    e = np.zeros(2 ** n, dtype=complex)
    for k, a in amps.items():
        e[int(k, 2)] = complex(sp.N(a))
    fid = sim.fidelity(psi, e)
    ok = fid >= 1 - tol
    if ok and not up_to_phase:
        ok = bool(np.allclose(psi, e, atol=math.sqrt(tol)))
    data = {"input": label, "fidelity": fid,
            "actual_state": {format(k, f"0{n}b"): [round(z.real, 8), round(z.imag, 8)]
                             for k, z in enumerate(psi) if abs(z) > 1e-9}}
    return Finding("state", None, None, PASS if ok else FAIL,
                   f"fidelity with specified state on |{label}> is {fid:.12f}", "statevector", "numerical", data)


def _distribution_check(c: Circuit, p: dict, opt: dict) -> Finding:
    n = c.num_qubits
    label = _input_label(p, n)
    qs = p.get("qubits", list(range(n)))
    exp_ = {k: (float(sp.N(parse_amplitude(v))) if isinstance(v, str) else float(v)) for k, v in p["expected"].items()}
    psi = sim.statevector(c, label)
    got = sim.distribution(psi, qs)
    keys = sorted(set(got) | set(exp_))
    tvd = 0.5 * sum(abs(got.get(k, 0) - exp_.get(k, 0)) for k in keys)
    tol = float(p.get("tolerance", 1e-9))
    data = {"input": label, "qubits": qs, "tvd": tvd, "expected": exp_,
            "actual": {k: round(v, 10) for k, v in sorted(got.items(), key=lambda t: -t[1])[:32]}}
    shots = int(p.get("shots", 0))
    if shots:
        rng = np.random.default_rng(int(opt.get("seed", 0)))
        counts = sim.sample(psi, shots, rng, qs)
        emp = {k: v / shots for k, v in counts.items()}
        ks = sorted(set(emp) | set(exp_))
        emp_tvd = 0.5 * sum(abs(emp.get(k, 0) - exp_.get(k, 0)) for k in ks)
        delta = float(p.get("confidence", 0.99))
        # Bretagnolle-Huber-Carol bound: TVD_hat - TVD <= sqrt((K ln2 + ln(1/a)) / (2N)) w.p. 1-a
        K = len(ks)
        eps = math.sqrt((K * math.log(2) + math.log(1 / (1 - delta))) / (2 * shots))
        data.update(shots=shots, counts=dict(sorted(counts.items(), key=lambda t: -t[1])[:32]),
                    empirical_tvd=emp_tvd, statistical_radius=eps)
        ok = emp_tvd <= tol + eps
        return Finding("measurement", None, None, PASS if ok else FAIL,
                       f"sampled TVD {emp_tvd:.4f} vs bound {tol + eps:.4f} at confidence {delta}",
                       "sampling", "statistical", data)
    ok = tvd <= tol
    return Finding("measurement", None, None, PASS if ok else FAIL,
                   f"exact output distribution TVD from specification = {tvd:.3e}", "statevector", "numerical", data)


def _probability_check(c: Circuit, p: dict, opt: dict) -> Finding:
    n = c.num_qubits
    label = _input_label(p, n)
    qs = p.get("qubits", list(range(n)))
    psi = sim.statevector(c, label)
    got = sim.distribution(psi, qs, cutoff=0)
    prob = sum(v for k, v in got.items() if _outcome_matches(p["outcome"], k))
    v = float(p["value"])
    op = p.get("op", ">=")
    tol = float(p.get("tolerance", 1e-9))
    ok = {">=": prob >= v - tol, "<=": prob <= v + tol, "==": abs(prob - v) <= tol, ">": prob > v, "<": prob < v}[op]
    return Finding("measurement", None, None, PASS if ok else FAIL,
                   f"P({p['outcome']}) = {prob:.10f}, required {op} {v}", "statevector", "numerical",
                   {"input": label, "probability": prob, "qubits": qs})


def _entanglement_check(c: Circuit, p: dict, opt: dict) -> Finding:
    label = _input_label(p, c.num_qubits)
    psi = sim.statevector(c, label)
    rho = sim.reduced_density_matrix(psi, p["subsystem"])
    purity = float(np.real(np.trace(rho @ rho)))
    ev = np.clip(np.linalg.eigvalsh(rho), 1e-16, 1)
    entropy = float(-(ev * np.log2(ev)).sum())
    entangled = purity < 1 - 1e-9
    ok = entangled == (p["expect"] == "entangled")
    return Finding("state", None, None, PASS if ok else FAIL,
                   f"subsystem {p['subsystem']} purity {purity:.6f}, entanglement entropy {entropy:.6f} bits "
                   f"({'entangled' if entangled else 'separable'})", "reduced-density-matrix", "numerical",
                   {"input": label, "purity": purity, "entropy": entropy})


def _expectation_check(c: Circuit, p: dict, opt: dict) -> Finding:
    n = c.num_qubits
    label = _input_label(p, n)
    psi = sim.statevector(c, label)
    obs = p["observable"].upper()
    meas = Circuit(n)
    for k, ch in enumerate(reversed(obs)):  # right-most char = qubit 0
        if ch in "XYZ":
            meas.add(ch.lower(), k)
    val = float(np.real(np.vdot(psi, sim.statevector(meas, psi))))
    tol = float(p.get("tolerance", 1e-9))
    ok = abs(val - float(p["value"])) <= tol
    return Finding("state", None, None, PASS if ok else FAIL, f"<{obs}> = {val:.10f}, expected {p['value']}",
                   "statevector", "numerical", {"input": label, "value": val})


def _classical_check(c: Circuit, p: dict, opt: dict) -> Finding:
    regs, mapping = p["registers"], p["mapping"]
    anc = list(p.get("ancillas", []))
    if c.is_classical_reversible():
        r = smt.verify_classical_function(c, regs, mapping, anc, p.get("precondition"))
        data = {k: v for k, v in r.items() if k != "smt2"}
        if r["holds"]:
            return Finding("state", None, None, PASS, "circuit implements the classical map for all inputs (Z3: unsat "
                           "negation)", "smt-reversible", "proof", data)
        if r["holds"] is False:
            return Finding("state", None, None, FAIL, f"classical map violated on input "
                           f"{r['counterexample']['register_inputs']}", "smt-reversible", "proof", data)
        return Finding("state", None, None, INCONCLUSIVE, "Z3 returned unknown", "smt-reversible", "none", data)
    # general circuits: enumerate inputs by simulation (outputs must be exact basis states)
    n = c.num_qubits
    names = set(regs)
    trees = {r: smt.parse_expr(e, names) for r, e in mapping.items()}
    pre = smt.parse_expr(p["precondition"], names) if p.get("precondition") else None
    reg_items = list(regs.items())
    total = 0
    if n > 16:
        return Finding("state", None, None, INCONCLUSIVE, "too many qubits for exhaustive simulation", "", "none")
    for vals in itertools.product(*[range(2 ** len(qs)) for _, qs in reg_items]):
        env = {r: v for (r, _), v in zip(reg_items, vals)}
        if pre is not None and not smt.eval_int(pre, env):
            continue
        idx = 0
        for (r, qs), v in zip(reg_items, vals):
            for i, q in enumerate(qs):
                if v >> i & 1:
                    idx |= 1 << q
        psi = sim.statevector(c, idx)
        k = int(np.argmax(np.abs(psi)))
        total += 1
        if abs(abs(psi[k]) - 1) > 1e-8:
            return Finding("state", None, None, FAIL, f"input {env} does not map to a basis state", "simulation",
                           "proof", {"counterexample": env})
        expected = idx
        for r, qs in reg_items:
            if r in trees:
                val = smt.eval_int(trees[r], env) % (2 ** len(qs))
                for i, q in enumerate(qs):
                    expected = (expected & ~(1 << q)) | (((val >> i) & 1) << q)
        if k != expected:
            return Finding("state", None, None, FAIL, f"classical map violated on input {env}", "simulation", "proof",
                           {"counterexample": {"register_inputs": env, "expected_basis": format(expected, f"0{n}b"),
                                               "actual_basis": format(k, f"0{n}b")}})
    return Finding("state", None, None, PASS, f"classical map holds on all {total} admissible inputs (exhaustive)",
                   "simulation", "numerical", {"inputs_checked": total})


def _oracle_check(c: Circuit, p: dict, opt: dict) -> Finding:
    regs = p["registers"]
    pred = smt.parse_expr(p["predicate"], set(regs))
    n = c.num_qubits
    if n > 14:
        return Finding("state", None, None, INCONCLUSIVE, "too many qubits for exhaustive oracle check", "", "none")
    u = sim.unitary(c)
    diag = np.diag(u)
    if not np.allclose(u, np.diag(diag), atol=1e-8):
        return Finding("state", None, None, FAIL, "oracle is not diagonal in the computational basis", "unitary",
                       "numerical")
    ref = diag[0]
    items = list(regs.items())
    for idx in range(2 ** n):
        env = {r: sum(((idx >> q) & 1) << i for i, q in enumerate(qs)) for r, qs in items}
        sign = -1 if smt.eval_int(pred, env) else 1
        sign0 = -1 if smt.eval_int(pred, {r: 0 for r in regs}) else 1
        if not np.isclose(diag[idx] / ref, sign * sign0, atol=1e-8):
            return Finding("state", None, None, FAIL, f"wrong phase on input {env}", "unitary", "numerical",
                           {"counterexample": env, "phase": [diag[idx].real, diag[idx].imag]})
    return Finding("state", None, None, PASS, "phase oracle marks exactly the predicate's solutions (up to global "
                   "phase)", "unitary", "numerical")


def _unitary_check(c: Circuit, p: dict, opt: dict) -> Finding:
    from .equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence
    ref = resolve_reference(p["reference"], c.num_qubits)
    r = check_equivalence(ref, c, timeout=float(opt.get("timeout", 30)))
    status = PASS if r.verdict == EQUIVALENT else FAIL if r.verdict == NOT_EQUIVALENT else INCONCLUSIVE
    return Finding("transformation", None, None, status, f"equivalence with reference: {r.verdict} via {r.method}",
                   r.method or "", r.evidence, r.to_dict())


def _involution_check(c: Circuit, p: dict, opt: dict) -> Finding:
    from .equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence
    r = check_equivalence(c, c.inverse())
    status = PASS if r.verdict == EQUIVALENT else FAIL if r.verdict == NOT_EQUIVALENT else INCONCLUSIVE
    return Finding("transformation", None, None, status, f"U == U^dagger: {r.verdict} via {r.method}",
                   r.method or "", r.evidence, r.to_dict())


_CHECKERS = {"state": _state_check, "distribution": _distribution_check, "probability": _probability_check,
             "entanglement": _entanglement_check, "expectation": _expectation_check,
             "classical_function": _classical_check, "phase_oracle": _oracle_check,
             "unitary": _unitary_check, "involution": _involution_check}
