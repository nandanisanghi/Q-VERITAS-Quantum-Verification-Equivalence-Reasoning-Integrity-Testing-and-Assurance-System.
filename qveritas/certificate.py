"""Proof certificates and an independent certificate checker.

Certificate kinds
-----------------
* ``structural``     identical gate sequences (checked by hashing).
* ``rewrite-chain``  a sequence of trusted rewrite steps; checked by :func:`rewrite.replay`.
* ``smt``            the SMT-LIB2 query whose UNSAT result proves the claim; the checker
                     re-derives the query from the circuits, compares hashes and re-solves.
* ``exact``          claim U1 = w^k U2 over D[w]; re-validated by exact recomputation.
* ``zx`` / ``symbolic``  replayable derivations (re-run by the checker).
* ``numerical``      DD / dense evidence (re-validated numerically; not a formal proof).
* ``refutation``     a counterexample input; re-validated by simulation (a complete,
                     independently checkable proof of non-equivalence).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json

import sympy as sp

from . import __version__
from .circuit import Circuit, Gate


def circuit_to_json(c: Circuit) -> dict:
    return {"num_qubits": c.num_qubits, "name": c.name,
            "gates": [[g.name, list(g.qubits), [p if isinstance(p, (int, float)) else
                                                (float(p) if not getattr(p, "free_symbols", None) else str(p))
                                                for p in g.params]] for g in c.gates]}


def circuit_from_json(d: dict) -> Circuit:
    gates = []
    for name, qs, ps in d["gates"]:
        gates.append(Gate(name, tuple(qs), tuple(sp.sympify(p) if isinstance(p, str) else float(p) for p in ps)))
    return Circuit(int(d["num_qubits"]), gates, d.get("name", "circuit"))


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_certificate(c1: Circuit, c2: Circuit, result, trace: list | None = None) -> dict:
    """Build a certificate from an EquivalenceResult (and optionally a rewrite trace)."""
    from .equivalence import EQUIVALENT, NOT_EQUIVALENT
    a, b = circuit_to_json(c1), circuit_to_json(c2)
    cert = {"format": "q-veritas-certificate/1", "tool": f"q-veritas {__version__}",
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "claim": result.verdict, "relation": "U_a == e^{i phi} U_b",
            "circuits": {"a": {"sha256": _digest(a), "circuit": a}, "b": {"sha256": _digest(b), "circuit": b}}}
    m = result.method
    if result.verdict == NOT_EQUIVALENT:
        ce = result.counterexample or {}
        ev = {"kind": "refutation"}
        if "input" in ce:
            ev["basis_input"] = ce["input"]
        elif "input_state" in ce:
            ev["input_state"] = ce["input_state"]
        elif "parameters" in ce:
            ev["parameters"] = ce["parameters"]
        else:
            ev["kind"] = "numerical"
            ev["method"] = m
        cert["evidence"] = ev
    elif result.verdict == EQUIVALENT:
        if trace is not None:
            cert["evidence"] = {"kind": "rewrite-chain", "steps": trace}
        elif m == "structural":
            cert["evidence"] = {"kind": "structural"}
        elif m in ("smt-phase-polynomial", "smt-reversible"):
            smt2 = result.details.get("smt2", "")
            cert["evidence"] = {"kind": "smt", "encoding": m, "smt2": smt2,
                                "smt2_sha256": hashlib.sha256(smt2.encode()).hexdigest(), "expected": "unsat"}
        elif m == "exact":
            cert["evidence"] = {"kind": "exact", "global_phase": result.details.get("global_phase"),
                                "omega_power": result.details.get("omega_power")}
        elif m in ("zx", "symbolic"):
            cert["evidence"] = {"kind": m}
        else:
            cert["evidence"] = {"kind": "numerical", "method": m}
    else:
        cert["evidence"] = {"kind": "none"}
    cert["evidence"]["formal"] = cert["evidence"]["kind"] in ("structural", "rewrite-chain", "smt", "exact", "zx",
                                                             "symbolic", "refutation")
    return cert


def check_certificate(cert: dict) -> dict:
    """Independently validate a certificate. Returns {'valid': bool, 'reason': str, ...}."""
    from . import exact, rewrite, sim, smt
    try:
        if cert.get("format") != "q-veritas-certificate/1":
            return {"valid": False, "reason": "unknown certificate format"}
        ca, cb = cert["circuits"]["a"], cert["circuits"]["b"]
        if _digest(ca["circuit"]) != ca["sha256"] or _digest(cb["circuit"]) != cb["sha256"]:
            return {"valid": False, "reason": "circuit hash mismatch (certificate tampered)"}
        a, b = circuit_from_json(ca["circuit"]), circuit_from_json(cb["circuit"])
        ev = cert["evidence"]
        kind = ev["kind"]
        claim = cert["claim"]
        if kind == "refutation":
            if claim != "not_equivalent":
                return {"valid": False, "reason": "refutation evidence for a non-refutation claim"}
            if "parameters" in ev:
                vals = {sp.Symbol(k): v for k, v in ev["parameters"].items()}
                a2 = a.bind({s: v for s in a.free_symbols() for k, v in ev["parameters"].items() if str(s) == k})
                b2 = b.bind({s: v for s in b.free_symbols() for k, v in ev["parameters"].items() if str(s) == k})
                del vals
                ok, _ = sim.equal_up_to_phase(sim.unitary(a2), sim.unitary(b2))
                return {"valid": not ok, "reason": "unitaries differ at the given parameters" if not ok else
                        "unitaries agree at the given parameters"}
            if "basis_input" in ev:
                inp = int(ev["basis_input"], 2)
            else:
                import numpy as np
                inp = np.array([complex(x, y) for x, y in ev["input_state"]])
            f = sim.fidelity(sim.statevector(a, inp), sim.statevector(b, inp))
            return {"valid": f < 1 - 1e-8, "fidelity": f,
                    "reason": "outputs differ on the witness input" if f < 1 - 1e-8 else "outputs agree on witness"}
        if kind == "numerical":
            from .equivalence import check_equivalence
            r = check_equivalence(a, b, methods=["dense", "dd"])
            return {"valid": r.verdict == claim, "formal": False,
                    "reason": f"numerical re-validation via {r.method}: {r.verdict}"}
        if claim != "equivalent":
            return {"valid": False, "reason": "no checkable evidence for this claim"}
        if kind == "structural":
            ok = a.fingerprint() == b.fingerprint()
            return {"valid": ok, "reason": "identical gate sequences" if ok else "gate sequences differ"}
        if kind == "rewrite-chain":
            r = rewrite.replay(a, ev["steps"], b)
            r.setdefault("reason", "every rewrite step re-checked against the trusted rule base")
            return r
        if kind == "smt":
            enc = ev["encoding"]
            if enc == "smt-phase-polynomial":
                fresh = smt.phase_polynomial_equivalence(a, b)
            else:
                from .equivalence import _reversible_equivalence
                fresh = _reversible_equivalence(a, b)
            if fresh.get("smt2", "") != ev["smt2"]:
                return {"valid": False, "reason": "SMT query does not match the circuits' encoding"}
            res = smt.check_smt2(ev["smt2"])
            return {"valid": res == "unsat", "solver": res,
                    "reason": "re-derived SMT query is UNSAT" if res == "unsat" else f"solver returned {res}"}
        if kind == "exact":
            r = exact.exact_unitary_equivalence(a, b)
            ok = r["equivalent"] and r.get("global_phase") == ev.get("global_phase")
            return {"valid": bool(ok), "reason": "exact D[w] recomputation reproduces U_a U_b^dag = lambda I"
                    if ok else "exact recomputation disagrees"}
        if kind == "zx":
            from .zx import zx_equivalence
            r = zx_equivalence(a, b)
            return {"valid": r.get("equivalent") is True, "reason": "ZX full_reduce re-derives the identity"}
        if kind == "symbolic":
            from .symbolic import symbolic_equivalence
            r = symbolic_equivalence(a, b)
            return {"valid": r.get("equivalent") is True, "reason": "symbolic proof replayed"}
        return {"valid": False, "reason": f"no checker for evidence kind '{kind}'"}
    except Exception as exc:
        return {"valid": False, "reason": f"checker error: {type(exc).__name__}: {exc}"}
