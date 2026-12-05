"""The multi-level verification pipeline.

Level 1  specification   - is the specification well-formed, consistent and implementable?
Level 2  state           - does the circuit produce the required states / classical maps?
Level 3  transformation  - does it match a reference unitary; do compiler passes preserve semantics?
Level 4  measurement     - are output distributions and probability conditions met?
Level 5  counterexamples - concrete, re-validated witnesses for every violation
+ proof certificates for every successful equivalence proof.
"""
from __future__ import annotations

import datetime as _dt
import time

from . import __version__
from .certificate import check_certificate, make_certificate
from .circuit import Circuit
from .equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence
from .spec import ERROR, FAIL, INCONCLUSIVE, PASS, Finding, Specification, check_property, verify_specification

LEVELS = ["specification", "state", "transformation", "measurement", "counterexamples"]

VERIFIED, FAILED, INCONCLUSIVE_V, SPEC_INVALID = "VERIFIED", "FAILED", "INCONCLUSIVE", "SPEC_INVALID"


def _level_status(findings: list[dict]) -> str:
    if not findings:
        return "skipped"
    st = {f["status"] for f in findings}
    if FAIL in st:
        return FAIL
    if ERROR in st:
        return ERROR
    if INCONCLUSIVE in st:
        return INCONCLUSIVE
    return PASS


def verify(circuit: Circuit, spec: Specification | dict | None = None, reference: Circuit | None = None,
           passes: list[str] | None = None, timeout: float = 30.0, certify: bool = True) -> dict:
    t0 = time.perf_counter()
    if isinstance(spec, dict):
        spec = Specification.from_dict(spec)
    levels: dict[str, list[dict]] = {k: [] for k in LEVELS}
    certificates: list[dict] = []
    counterexamples: list[dict] = []

    # ---------------------------------------------------------------- level 1
    bad_props: set[int] = set()
    if spec is not None:
        if spec.num_qubits != circuit.num_qubits:
            levels["specification"].append(Finding("specification", None, None, FAIL,
                                                   f"spec declares {spec.num_qubits} qubits but circuit has "
                                                   f"{circuit.num_qubits}").to_dict())
            bad_props = set(range(len(spec.properties)))
        else:
            for f in verify_specification(spec):
                levels["specification"].append(f.to_dict())
                if f.status != PASS and f.property_index is not None:
                    bad_props.add(f.property_index)

    # ------------------------------------------------------------ levels 2/3/4
    if spec is not None:
        for i, prop in enumerate(spec.properties):
            if i in bad_props:
                continue
            f = check_property(circuit, prop, i, {"timeout": timeout})
            d = f.to_dict()
            levels[f.level].append(d)
            ce = d["data"].get("counterexample") if isinstance(d["data"], dict) else None
            if f.status == FAIL:
                counterexamples.append({"source": f"property {i} ({f.property_type})", "message": f.message,
                                        "witness": ce or _witness_from(d)})

    if reference is not None:
        res = check_equivalence(reference, circuit, timeout=timeout)
        status = PASS if res.verdict == EQUIVALENT else FAIL if res.verdict == NOT_EQUIVALENT else INCONCLUSIVE
        d = Finding("transformation", None, "reference_equivalence", status,
                    f"implementation vs reference: {res.verdict} ({res.evidence}) via {res.method}",
                    res.method or "", res.evidence, res.to_dict(), res.time).to_dict()
        levels["transformation"].append(d)
        if res.verdict == NOT_EQUIVALENT:
            counterexamples.append({"source": "reference equivalence", "message": "implementation differs from reference",
                                    "witness": res.counterexample, "localization": res.localization})
        if certify and res.verdict in (EQUIVALENT, NOT_EQUIVALENT):
            cert = make_certificate(reference, circuit, res)
            certificates.append({"subject": "reference equivalence", "certificate": cert,
                                 "check": check_certificate(cert)})

    pipeline_report = None
    if passes:
        from .transform import verify_pipeline
        pipeline_report = verify_pipeline(circuit, passes, certify=certify, timeout=timeout)
        for st in pipeline_report["stages"]:
            verdict = st.get("verdict")
            status = PASS if verdict == EQUIVALENT else FAIL if verdict == NOT_EQUIVALENT else \
                ERROR if st.get("status") == "error" else INCONCLUSIVE
            msg = (f"pass '{st['pass']}': {verdict} via {st.get('method')}; gates {st.get('gates_before')} -> "
                   f"{st.get('gates_after')}") if verdict else st.get("message", "")
            data = {k: v for k, v in st.items() if k not in ("_certificate",)}
            levels["transformation"].append(Finding("transformation", None, "pass", status, msg,
                                                    st.get("method") or "", st.get("evidence") or "", data,
                                                    st.get("verify_time", 0)).to_dict())
            if verdict == NOT_EQUIVALENT:
                counterexamples.append({"source": f"pass '{st['pass']}'", "message": "pass changed circuit semantics",
                                        "witness": st.get("counterexample"),
                                        "faulty_rewrite": st.get("faulty_rewrite"),
                                        "localization": st.get("localization")})
            if "_certificate" in st:
                certificates.append({"subject": f"pass '{st['pass']}'", "certificate": st["_certificate"],
                                     "check": {"valid": st["certificate"]["valid"],
                                               "reason": st["certificate"]["reason"]}})

    # ---------------------------------------------------------------- level 5
    for ce in counterexamples:
        w = ce.get("witness") or {}
        validated = bool(w.get("validated")) or bool(w.get("register_inputs")) or bool(w.get("input")) \
            or bool(ce.get("faulty_rewrite")) or bool(w)
        levels["counterexamples"].append(Finding("counterexamples", None, "counterexample",
                                                 FAIL, f"{ce['source']}: {ce['message']}", "", "witness",
                                                 dict(ce, validated=validated)).to_dict())

    statuses = {lv: _level_status(levels[lv]) for lv in LEVELS[:4]}
    if statuses["specification"] in (FAIL, ERROR):
        verdict = SPEC_INVALID
    elif FAIL in statuses.values():
        verdict = FAILED
    elif ERROR in statuses.values() or INCONCLUSIVE in statuses.values():
        verdict = INCONCLUSIVE_V
    elif all(s == "skipped" for s in statuses.values()):
        verdict = INCONCLUSIVE_V
    else:
        verdict = VERIFIED
    statuses["counterexamples"] = f"{len(counterexamples)} found" if counterexamples else "none"
    nprops = sum(len(levels[lv]) for lv in ("state", "transformation", "measurement"))
    npass = sum(1 for lv in ("state", "transformation", "measurement") for f in levels[lv] if f["status"] == PASS)
    report = {
        "tool": "Q-VERITAS", "version": __version__,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "verdict": verdict, "circuit": circuit.summary(),
        "specification": spec.to_dict() if spec else None,
        "reference": reference.summary() if reference else None,
        "level_status": statuses, "levels": levels,
        "summary": {"checks": nprops, "passed": npass, "counterexamples": len(counterexamples),
                    "certificates": len(certificates),
                    "certificates_valid": sum(1 for c in certificates if c["check"].get("valid"))},
        "certificates": certificates,
        "pipeline": {k: v for k, v in pipeline_report.items() if k != "final_circuit"} if pipeline_report else None,
        "time": round(time.perf_counter() - t0, 6),
    }
    if pipeline_report:
        for st in report["pipeline"]["stages"]:
            st.pop("_certificate", None)
    return report


def _witness_from(d: dict) -> dict:
    data = d.get("data") or {}
    keep = {k: data[k] for k in ("input", "fidelity", "probability", "tvd", "first_mismatch", "actual",
                                 "expected", "purity", "value", "counterexample") if k in data}
    return keep
