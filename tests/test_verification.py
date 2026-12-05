import json
import math

import numpy as np
import pytest

from qveritas import algorithms
from qveritas.certificate import check_certificate, make_certificate
from qveritas.circuit import Circuit, Gate
from qveritas.equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence
from qveritas.pipeline import verify
from qveritas.rewrite import BUGS, audit_rules, optimise, replay
from qveritas.smt import phase_polynomial_equivalence, verify_classical_function
from qveritas.spec import Specification, verify_specification
from qveritas.symbolic import symbolic_equivalence
from qveritas.transform import verify_pipeline


@pytest.mark.parametrize("name", sorted(algorithms.REGISTRY))
def test_every_algorithm_meets_its_generated_spec(name):
    c, s = algorithms.build(name)
    rep = verify(c, s)
    assert rep["verdict"] == "VERIFIED", json.dumps(rep["levels"], default=str)[:2000]


@pytest.mark.parametrize("name,kwargs", [("ghz", {"n": 3}), ("bernstein_vazirani", {}), ("adder", {"w": 2}),
                                         ("grover", {}), ("qft", {"n": 3}), ("teleportation", {})])
def test_mutants_are_caught_with_counterexamples(name, kwargs):
    c, s = algorithms.build(name, **kwargs)
    rng = np.random.default_rng(0)
    from qveritas.dataset import mutate
    from qveritas.sim import equal_up_to_phase, unitary
    caught = 0
    for kind in ["delete_gate", "replace_gate", "retarget", "flip_control"]:
        m = mutate(c, kind, rng)
        if m is None or equal_up_to_phase(unitary(c), unitary(m))[0]:
            continue
        rep = verify(m, s, reference=c)
        assert rep["verdict"] == "FAILED"
        assert rep["summary"]["counterexamples"] >= 1
        caught += 1
    assert caught >= 1


def test_spec_level_detects_bad_specs():
    bad = Specification("bad", 2, [
        {"type": "state", "input": "00", "expected": {"00": "1/2", "11": "1/2"}},          # not normalised
        {"type": "distribution", "input": "00", "expected": {"00": 0.7, "11": 0.5}},        # sums to 1.2
        {"type": "classical_function", "registers": {"a": [0, 1]}, "mapping": {"a": "a * 2"}},  # not injective
        {"type": "probability", "input": "00", "outcome": "00", "op": ">=", "value": 0.9},
        {"type": "probability", "input": "00", "outcome": "00", "op": "<=", "value": 0.2},  # contradiction
        {"type": "classical_function", "registers": {"a": [0, 1]}, "mapping": {"a": "__import__('os')"}},
    ])
    fs = verify_specification(bad)
    failing = {(f.property_index, f.property_type) for f in fs if f.status == "fail"}
    assert (0, "state") in failing and (1, "distribution") in failing and (2, "classical_function") in failing
    assert (5, "classical_function") in failing
    assert any(f.property_type == "consistency" and f.status == "fail" for f in fs)


def test_smt_classical_counterexample():
    c, _ = algorithms.build("adder", w=3)
    regs = {"a": [1, 2, 3], "b": [4, 5, 6], "z": [7]}
    assert verify_classical_function(c, regs, {"b": "a + b", "z": "z ^ ((a + b) >> 3)"}, [0])["holds"]
    r = verify_classical_function(c, regs, {"b": "a + b + 1"}, [0])
    assert r["holds"] is False and "register_inputs" in r["counterexample"]


def test_phase_polynomial_smt():
    a = Circuit(3).cx(0, 1).t(1).cx(0, 1).cx(1, 2).s(2).cx(1, 2)
    b = Circuit(3).cx(1, 2).s(2).cx(1, 2).cx(0, 1).t(1).cx(0, 1)
    assert phase_polynomial_equivalence(a, b)["equivalent"]
    b2 = Circuit(3).cx(1, 2).sdg(2).cx(1, 2).cx(0, 1).t(1).cx(0, 1)
    assert phase_polynomial_equivalence(a, b2)["equivalent"] is False


def test_symbolic_parametric_equivalence():
    import sympy as sp
    t1, t2 = sp.symbols("a b", real=True)
    a = Circuit(2).rz(t1, 0).rz(t2, 0).cx(0, 1)
    b = Circuit(2).rz(t1 + t2, 0).cx(0, 1)
    assert symbolic_equivalence(a, b)["equivalent"] is True
    c = Circuit(2).rz(t1 - t2, 0).cx(0, 1)
    r = symbolic_equivalence(a, c)
    assert r["equivalent"] is False and "parameters" in r["counterexample"]


def test_rewrite_proofs_and_bug_detection():
    assert audit_rules()["sound"]
    from qveritas.dataset import random_circuit
    rng = np.random.default_rng(3)
    c = random_circuit(4, 120, rng, ["h", "t", "tdg", "s", "sdg", "cx", "rz", "x", "z", "cz"])
    o, tr = optimise(c)
    assert replay(c, tr, o)["valid"] and len(o) < len(c)
    assert check_equivalence(c, o).verdict == EQUIVALENT
    detected = 0
    for bug in BUGS:
        ob, trb = optimise(c, bug=bug)
        eq = check_equivalence(c, ob).verdict
        if eq == NOT_EQUIVALENT:
            detected += 1
            assert not replay(c, trb, ob)["valid"]  # an unsound step can never pass the proof checker
    assert detected >= 1


def test_pipeline_localises_faulty_pass():
    c, _ = algorithms.build("grover", n=3, marked=6)
    rep = verify_pipeline(c, ["rewrite", "qiskit:O2", "rewrite:bug=merge_rotation_sign", "decompose"])
    statuses = [s["verdict"] for s in rep["stages"]]
    assert statuses[0] == EQUIVALENT and statuses[1] == EQUIVALENT
    if statuses[2] == NOT_EQUIVALENT:
        assert rep["first_failing_pass"] == "rewrite:bug=merge_rotation_sign"


@pytest.mark.parametrize("pair", ["same", "mutant", "phasepoly", "reversible"])
def test_certificates_roundtrip_and_tamper_detection(pair):
    a = Circuit(3).h(0).cx(0, 1).t(1).cx(1, 2)
    if pair == "same":
        b = a.copy()
        b.gates[1:1] = [Gate("x", (2,)), Gate("x", (2,))]
    elif pair == "mutant":
        b = a.copy()
        b.gates[2] = Gate("tdg", (1,))
    elif pair == "phasepoly":
        a = Circuit(3).cx(0, 1).t(1).cx(0, 1)
        b = Circuit(3).cx(0, 1).t(1).cx(0, 1).cx(1, 2).cx(1, 2)
    else:
        a = Circuit(3).ccx(0, 1, 2).cx(0, 1)
        b = Circuit(3).cx(0, 1).ccx(0, 1, 2).cx(0, 1).cx(0, 1)
        b = Circuit(3, list(b.gates[:1]) + [Gate("mcx", (0, 1, 2))] * 0 + list(b.gates[1:]))
    r = check_equivalence(a, b)
    cert = json.loads(json.dumps(make_certificate(a, b, r)))
    assert check_certificate(cert)["valid"]
    tampered = json.loads(json.dumps(cert))
    tampered["circuits"]["b"]["circuit"]["gates"].append(["x", [0], []])
    assert not check_certificate(tampered)["valid"]


def test_end_to_end_report_rendering(tmp_path):
    from qveritas.report import verification_html, verification_markdown
    c, s = algorithms.build("bell")
    rep = verify(c, s, passes=["rewrite", "qiskit:O1"])
    html = verification_html(json.loads(json.dumps(rep, default=str)))
    assert "VERIFIED" in html and "<svg" in html
    assert "VERIFIED" in verification_markdown(rep)


def test_cli_smoke(tmp_path):
    from qveritas.cli import main
    assert main(["gen-spec", "bernstein_vazirani", "--out", str(tmp_path)]) == 0
    qasm = next(tmp_path.glob("*.qasm"))
    spec = next(tmp_path.glob("*.spec.json"))
    assert main(["verify", str(qasm), "--spec", str(spec), "--html", str(tmp_path / "r.html"),
                 "--cert-dir", str(tmp_path / "certs")]) == 0
    assert main(["spec-check", str(spec)]) == 0
    assert main(["equiv", str(qasm), str(qasm), "--cert", str(tmp_path / "c.json")]) == 0
    assert main(["cert-check", str(tmp_path / "c.json")]) == 0


def test_server_endpoints():
    from fastapi.testclient import TestClient

    from qveritas.server import app
    cl = TestClient(app)
    assert cl.get("/").status_code == 200
    g = cl.post("/api/generate", json={"algorithm": "ghz", "args": {"n": 3}}).json()
    r = cl.post("/api/verify", json={"qasm": g["qasm"], "spec": g["spec"], "passes": ["rewrite"]}).json()
    assert r["report"]["verdict"] == "VERIFIED"
    m = cl.post("/api/mutate", json={"qasm": g["qasm"], "kind": "delete_gate"}).json()
    e = cl.post("/api/equivalence", json={"qasm_a": g["qasm"], "qasm_b": m["qasm"]}).json()
    assert e["result"]["verdict"] == NOT_EQUIVALENT and e["certificate_check"]["valid"]
    assert cl.post("/api/certificate/check", json={"certificate": e["certificate"]}).json()["valid"]
    assert cl.post("/api/verify", json={"qasm": "garbage"}).status_code == 400


def test_math_sanity_grover_probability():
    c, s = algorithms.build("grover", n=4, marked=9)
    p = [x for x in s.properties if x["op"] == "=="][0]["value"]
    k = int(math.floor(math.pi / 4 * 4))
    assert abs(p - math.sin((2 * k + 1) * math.asin(1 / 4)) ** 2) < 1e-12


def test_smt_certificates_are_stable_across_runs():
    """Z3 numbers let-bindings by internal AST id; certificates must not depend on that."""
    from qveritas.dataset import random_phase_polynomial_circuit
    from qveritas.smt import phase_polynomial_equivalence
    rng = np.random.default_rng(11)
    for _ in range(5):
        a = random_phase_polynomial_circuit(5, 60, rng)
        b = optimise(a)[0]
        assert phase_polynomial_equivalence(a, b)["smt2"] == phase_polynomial_equivalence(a, b)["smt2"]
        r = check_equivalence(a, b, methods=["smt-phase-polynomial"])
        assert check_certificate(make_certificate(a, b, r))["valid"]
