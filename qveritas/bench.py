"""Evaluation harness: accuracy, FP/FN rates, runtime, counterexample and certificate success,
maximum verified size and scalability with width/depth.

Convention: a *positive* is a reported bug (NOT_EQUIVALENT).
  false positive  = method reports NOT_EQUIVALENT on a truly equivalent pair
  false negative  = method reports (probably) EQUIVALENT on a truly inequivalent pair
Inconclusive answers (UNKNOWN / not applicable) are counted separately, never as correct.
"""
from __future__ import annotations

import statistics
import time

import numpy as np

from . import exact
from .certificate import check_certificate, make_certificate
from .circuit import Circuit
from .equivalence import EQUIVALENT, NOT_EQUIVALENT, PROBABLY_EQUIVALENT, check_equivalence

METHODS = ["stimuli", "smt-phase-polynomial", "smt-reversible", "exact", "dd", "zx", "dense", "portfolio"]


def _applicable(m: str, a: Circuit, b: Circuit) -> bool:
    n = a.num_qubits
    if m == "smt-phase-polynomial":
        return a.is_phase_polynomial() and b.is_phase_polynomial()
    if m == "smt-reversible":
        return a.is_classical_reversible() and b.is_classical_reversible()
    if m == "exact":
        return n <= exact.MAX_EXACT_QUBITS and exact.supports(a) and exact.supports(b)
    if m == "stimuli":
        return n <= 20
    if m == "dense":
        return n <= 10
    if m == "zx":
        return a.num_qubits <= 64 and len(a) + len(b) <= 2000
    return True


def run_method(m: str, a: Circuit, b: Circuit, timeout: float = 20.0, certify: bool = True) -> dict:
    if not _applicable(m, a, b):
        return {"verdict": "n/a"}
    methods = None if m == "portfolio" else [m]
    r = check_equivalence(a, b, methods=methods, timeout=timeout)
    out = {"verdict": r.verdict, "time": r.time, "method_used": r.method, "evidence": r.evidence}
    if r.verdict == NOT_EQUIVALENT:
        out["cex_validated"] = bool(r.counterexample and r.counterexample.get("validated"))
    if certify and r.verdict in (EQUIVALENT, NOT_EQUIVALENT):
        cert = make_certificate(a, b, r)
        chk = check_certificate(cert)
        out["cert_kind"] = cert["evidence"]["kind"]
        out["cert_formal"] = cert["evidence"]["formal"]
        out["cert_valid"] = bool(chk.get("valid"))
    return out


def evaluate(records: list[dict], methods: list[str] | None = None, timeout: float = 20.0, certify: bool = True,
             progress=None) -> dict:
    methods = methods or METHODS
    rows = []
    for k, rec in enumerate(records):
        row = {"id": rec["id"], "num_qubits": rec["num_qubits"], "gates": rec["gates"], "kind": rec["kind"],
               "construction": rec["construction"], "truth": rec["equivalent"], "results": {}}
        for m in methods:
            row["results"][m] = run_method(m, rec["a"], rec["b"], timeout, certify)
        rows.append(row)
        if progress:
            progress(k + 1, len(records))
    return {"methods": methods, "rows": rows, "metrics": metrics(rows, methods)}


def metrics(rows: list[dict], methods: list[str]) -> dict:
    out = {}
    for m in methods:
        tp = tn = fp = fn = inc = na = 0
        times, cex_ok, cex_tot, cert_ok, cert_tot, formal_tot = [], 0, 0, 0, 0, 0
        max_q = max_g = 0
        for r in rows:
            res = r["results"][m]
            v = res["verdict"]
            if v == "n/a":
                na += 1
                continue
            times.append(res["time"])
            truth = r["truth"]
            if v == NOT_EQUIVALENT:
                if truth:
                    fp += 1
                else:
                    tp += 1
                cex_tot += 1
                cex_ok += bool(res.get("cex_validated"))
            elif v in (EQUIVALENT, PROBABLY_EQUIVALENT):
                if truth:
                    tn += 1
                else:
                    fn += 1
            else:
                inc += 1
            if "cert_valid" in res:
                cert_tot += 1
                cert_ok += res["cert_valid"]
                formal_tot += bool(res.get("cert_formal"))
            correct = (v == NOT_EQUIVALENT and not truth) or (v in (EQUIVALENT, PROBABLY_EQUIVALENT) and truth)
            if correct and v != PROBABLY_EQUIVALENT:
                max_q = max(max_q, r["num_qubits"])
                max_g = max(max_g, r["gates"])
        applicable = len(rows) - na
        decided = tp + tn + fp + fn
        pos, neg = tp + fn, tn + fp
        out[m] = {
            "applicable": applicable, "decided": decided, "inconclusive": inc,
            "coverage": decided / applicable if applicable else 0.0,
            "accuracy": (tp + tn) / decided if decided else None,
            "accuracy_over_applicable": (tp + tn) / applicable if applicable else None,
            "false_positive_rate": fp / neg if neg else 0.0,
            "false_negative_rate": fn / pos if pos else 0.0,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "mean_time": statistics.fmean(times) if times else None,
            "median_time": statistics.median(times) if times else None,
            "p95_time": float(np.percentile(times, 95)) if times else None,
            "counterexample_success": cex_ok / cex_tot if cex_tot else None,
            "certificate_validation_rate": cert_ok / cert_tot if cert_tot else None,
            "formal_certificates": formal_tot,
            "max_verified_qubits": max_q, "max_verified_gates": max_g,
        }
    return out


# ----------------------------------------------------------------- scalability
def _layered_structured(n: int, layers: int, rng) -> Circuit:
    """Clifford+T circuit with nearest-neighbour structure (typical of compiled algorithms)."""
    c = Circuit(n, name=f"struct_n{n}_l{layers}")
    for q in range(n):
        c.h(q)
    for l in range(layers):
        for q in range(l % 2, n - 1, 2):
            c.cx(q, q + 1)
        for q in range(n):
            c.add(["t", "s", "tdg", "z"][int(rng.integers(4))], q)
    for q in range(n):
        c.h(q)
    return c


def scalability(widths=(4, 8, 12, 16, 24, 32, 48, 64), depths=(10, 50, 100, 200, 400), methods=None,
                timeout: float = 20.0, seed: int = 0) -> dict:
    from .rewrite import optimise
    from .transform import flip_cx
    methods = methods or ["stimuli", "exact", "dd", "zx", "dense", "smt-phase-polynomial"]
    rng = np.random.default_rng(seed)
    width_rows, depth_rows = [], []

    def measure(a, b, truth):
        row = {}
        for m in methods:
            if not _applicable(m, a, b) or (m == "stimuli" and a.num_qubits > 16):
                row[m] = None
                continue
            t0 = time.perf_counter()
            r = run_method(m, a, b, timeout, certify=False)
            dt = time.perf_counter() - t0
            ok = (r["verdict"] == NOT_EQUIVALENT) != truth and r["verdict"] in (EQUIVALENT, NOT_EQUIVALENT,
                                                                                 PROBABLY_EQUIVALENT)
            row[m] = {"time": dt, "verdict": r["verdict"], "correct": bool(ok)}
        return row

    for n in widths:
        a = _layered_structured(n, 6, rng)
        b = flip_cx(optimise(a)[0])
        width_rows.append({"num_qubits": n, "gates_a": len(a), "gates_b": len(b), "results": measure(a, b, True)})
    for d in depths:
        a = _layered_structured(8, d, rng)
        b = flip_cx(optimise(a)[0])
        depth_rows.append({"layers": d, "depth": a.depth(), "gates_a": len(a), "gates_b": len(b),
                           "results": measure(a, b, True)})
    return {"methods": methods, "width": width_rows, "depth": depth_rows}
