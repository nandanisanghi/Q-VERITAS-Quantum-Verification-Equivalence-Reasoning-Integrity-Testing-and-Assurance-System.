"""Command-line interface: ``qveritas <command> ...`` (or ``python -m qveritas``)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_circuit(path: str | None, algorithm: str | None = None, args: list[str] | None = None):
    from .algorithms import build
    from .qasm import load
    if algorithm:
        return build(algorithm, **_kv(args))
    if not path:
        raise SystemExit("give a circuit file or --algorithm")
    return load(path), None


def _kv(items) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _write(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    print(f"  wrote {p}")


def _strip(obj):
    """Make a report JSON-serialisable."""
    return json.loads(json.dumps(obj, default=str))


def cmd_verify(a) -> int:
    from .pipeline import VERIFIED, verify
    from .qasm import load
    from .report import verification_html, verification_markdown
    from .spec import Specification
    circ, gen_spec = _load_circuit(a.circuit, a.algorithm, a.arg)
    spec = Specification.from_dict(json.loads(Path(a.spec).read_text(encoding="utf-8"))) if a.spec else gen_spec
    ref = load(a.reference) if a.reference else None
    passes = [p for p in (a.passes or "").split(",") if p]
    rep = verify(circ, spec, ref, passes, timeout=a.timeout)
    _print_report(rep)
    if a.json:
        _write(a.json, json.dumps(_strip(rep), indent=1))
    if a.html:
        _write(a.html, verification_html(rep))
    if a.markdown:
        _write(a.markdown, verification_markdown(rep))
    if a.cert_dir:
        for i, c in enumerate(rep["certificates"]):
            _write(Path(a.cert_dir) / f"certificate_{i}.json", json.dumps(c["certificate"], indent=1))
    return 0 if rep["verdict"] == VERIFIED else 1 if rep["verdict"] == "FAILED" else 2


def _print_report(rep):
    c = rep["circuit"]
    print(f"\nQ-VERITAS  {c['name']}  ({c['num_qubits']} qubits, {c['num_gates']} gates, depth {c['depth']})")
    for lv, st in rep["level_status"].items():
        print(f"  {lv:<16} {st}")
    for lv, fs in rep["levels"].items():
        for f in fs:
            if lv == "counterexamples" or f["status"] != "pass":
                print(f"   [{f['status']:>12}] {lv}: {f['message']}")
    s = rep["summary"]
    print(f"  => {rep['verdict']}   ({s['passed']}/{s['checks']} checks, {s['counterexamples']} counterexamples, "
          f"{s['certificates_valid']}/{s['certificates']} certificates valid, {rep['time']:.3f}s)\n")


def cmd_equiv(a) -> int:
    from .certificate import check_certificate, make_certificate
    from .equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence
    from .qasm import load
    c1, c2 = load(a.a), load(a.b)
    methods = a.methods.split(",") if a.methods else None
    r = check_equivalence(c1, c2, methods=methods, timeout=a.timeout)
    print(json.dumps(_strip(r.to_dict()), indent=1))
    if a.cert and r.verdict in (EQUIVALENT, NOT_EQUIVALENT):
        cert = make_certificate(c1, c2, r)
        _write(a.cert, json.dumps(cert, indent=1))
        print("  certificate check:", check_certificate(cert))
    return 0 if r.verdict == EQUIVALENT else 1 if r.verdict == NOT_EQUIVALENT else 2


def cmd_transform(a) -> int:
    from .qasm import dump, load
    from .transform import verify_pipeline
    c, _ = _load_circuit(a.circuit, a.algorithm, a.arg)
    rep = verify_pipeline(c, a.passes.split(","), timeout=a.timeout)
    for st in rep["stages"]:
        cert = st.get("certificate") or {}
        print(f"  {st['pass']:<40} {st.get('verdict', st.get('status')):<16} via {st.get('method')!s:<22} "
              f"gates {st.get('gates_before')}->{st.get('gates_after')}  cert={cert.get('kind')}:{cert.get('valid')}")
        if st.get("faulty_rewrite"):
            print(f"      faulty rewrite step: {st['faulty_rewrite']}")
        if st.get("counterexample"):
            ce = st["counterexample"]
            print(f"      counterexample input={ce.get('input')} fidelity={ce.get('fidelity')}")
    print(f"  first failing pass: {rep['first_failing_pass']}; end-to-end: {rep['end_to_end']['verdict']}; "
          f"gate reduction {100 * rep['gate_reduction']:.1f}%")
    if a.output:
        dump(rep["final_circuit"], a.output)
    return 1 if rep["first_failing_pass"] else 0


def cmd_spec_check(a) -> int:
    from .spec import Specification, verify_specification
    spec = Specification.from_dict(json.loads(Path(a.spec).read_text(encoding="utf-8")))
    bad = 0
    for f in verify_specification(spec):
        print(f"  [{f.status:>5}] {f.property_type or '-':<20} {f.message}" + (f"  {f.data}" if f.data else ""))
        bad += f.status != "pass"
    return 1 if bad else 0


def cmd_gen_spec(a) -> int:
    from .algorithms import build
    from .qasm import dump
    c, s = build(a.algorithm, **_kv(a.arg))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dump(c, out / f"{c.name}.qasm")
    _write(out / f"{c.name}.spec.json", json.dumps(s.to_dict(), indent=1))
    print(f"  wrote {out / (c.name + '.qasm')}")
    return 0


def cmd_cert_check(a) -> int:
    from .certificate import check_certificate
    r = check_certificate(json.loads(Path(a.certificate).read_text(encoding="utf-8")))
    print(json.dumps(r, indent=1))
    return 0 if r.get("valid") else 1


def cmd_dataset(a) -> int:
    from .dataset import generate, save
    recs = generate(seed=a.seed, max_qubits=a.max_qubits, mutants_per_base=a.mutants, transforms_per_base=a.transforms,
                    qasm_dir=a.qasm_dir)
    p = save(recs, a.out)
    print(f"  {len(recs)} pairs ({sum(r['equivalent'] for r in recs)} equivalent) -> {p}")
    return 0


def cmd_bench(a) -> int:
    from .bench import evaluate, scalability
    from .dataset import generate, load_dataset
    from .report import benchmark_html
    recs = load_dataset(a.dataset) if a.dataset else generate(seed=a.seed, max_qubits=a.max_qubits)
    if a.limit:
        recs = recs[:a.limit]
    methods = a.methods.split(",") if a.methods else None

    def prog(i, n):
        if i % 10 == 0 or i == n:
            print(f"  evaluated {i}/{n}", flush=True)
    res = evaluate(recs, methods, timeout=a.timeout, progress=prog)
    scal = scalability(timeout=a.timeout) if a.scalability else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "metrics.json", json.dumps({"metrics": res["metrics"], "scalability": scal}, indent=1, default=str))
    _write(out / "rows.json", json.dumps(res["rows"], indent=1, default=str))
    _write(out / "benchmark.html", benchmark_html(res, scal, {"pairs": len(recs)}))
    print(f"\n  {'method':<22}{'acc':>8}{'FPR':>8}{'FNR':>8}{'inconcl':>9}{'mean s':>9}{'cex':>7}{'cert':>7}")
    for m, v in res["metrics"].items():
        f = lambda x: "  –" if x is None else f"{100 * x:.1f}"  # noqa: E731
        print(f"  {m:<22}{f(v['accuracy']):>8}{f(v['false_positive_rate']):>8}{f(v['false_negative_rate']):>8}"
              f"{v['inconclusive']:>9}{(v['mean_time'] or 0):>9.4f}{f(v['counterexample_success']):>7}"
              f"{f(v['certificate_validation_rate']):>7}")
    return 0


def cmd_algorithms(a) -> int:
    from .algorithms import catalogue
    for item in catalogue():
        print(f"  {item['name']:<20} {item['description']}   params={item['params']}")
    return 0


def cmd_serve(a) -> int:
    import uvicorn
    print(f"  Q-VERITAS UI on http://{a.host}:{a.port}")
    uvicorn.run("qveritas.server:app", host=a.host, port=a.port, log_level="warning")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="qveritas", description="Q-VERITAS: multi-level formal verification of quantum algorithms")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="run the full multi-level pipeline")
    v.add_argument("circuit", nargs="?")
    v.add_argument("--algorithm", help="use a built-in algorithm (with its generated spec)")
    v.add_argument("--arg", action="append", help="algorithm parameter k=v")
    v.add_argument("--spec", help="specification JSON")
    v.add_argument("--reference", help="reference circuit (OpenQASM)")
    v.add_argument("--passes", help="comma-separated pass pipeline to validate, e.g. rewrite,qiskit:O3")
    v.add_argument("--json"), v.add_argument("--html"), v.add_argument("--markdown"), v.add_argument("--cert-dir")
    v.add_argument("--timeout", type=float, default=30.0)
    v.set_defaults(fn=cmd_verify)

    e = sub.add_parser("equiv", help="check equivalence of two circuits")
    e.add_argument("a"), e.add_argument("b")
    e.add_argument("--methods", help="comma-separated subset of: structural,symbolic,stimuli,smt-phase-polynomial,"
                                    "smt-reversible,exact,dd,zx,qcec,dense")
    e.add_argument("--cert"), e.add_argument("--timeout", type=float, default=30.0)
    e.set_defaults(fn=cmd_equiv)

    t = sub.add_parser("transform", help="translation-validate a pass pipeline")
    t.add_argument("circuit", nargs="?"), t.add_argument("--algorithm"), t.add_argument("--arg", action="append")
    t.add_argument("--passes", required=True), t.add_argument("--output"), t.add_argument("--timeout", type=float, default=30.0)
    t.set_defaults(fn=cmd_transform)

    s = sub.add_parser("spec-check", help="level-1 verification of a specification")
    s.add_argument("spec")
    s.set_defaults(fn=cmd_spec_check)

    g = sub.add_parser("gen-spec", help="generate circuit + formal spec for a built-in algorithm")
    g.add_argument("algorithm"), g.add_argument("--arg", action="append"), g.add_argument("--out", default=".")
    g.set_defaults(fn=cmd_gen_spec)

    c = sub.add_parser("cert-check", help="independently validate a proof certificate")
    c.add_argument("certificate")
    c.set_defaults(fn=cmd_cert_check)

    d = sub.add_parser("dataset", help="generate the labelled benchmark dataset")
    d.add_argument("out"), d.add_argument("--seed", type=int, default=0), d.add_argument("--max-qubits", type=int, default=8)
    d.add_argument("--mutants", type=int, default=4), d.add_argument("--transforms", type=int, default=3)
    d.add_argument("--qasm-dir", help="also ingest .qasm files (e.g. MQT Bench / QASMBench exports)")
    d.set_defaults(fn=cmd_dataset)

    b = sub.add_parser("bench", help="evaluate all verifiers")
    b.add_argument("--dataset"), b.add_argument("--out", default="results"), b.add_argument("--methods")
    b.add_argument("--seed", type=int, default=0), b.add_argument("--max-qubits", type=int, default=8)
    b.add_argument("--limit", type=int), b.add_argument("--timeout", type=float, default=20.0)
    b.add_argument("--scalability", action="store_true")
    b.set_defaults(fn=cmd_bench)

    al = sub.add_parser("algorithms", help="list built-in algorithms")
    al.set_defaults(fn=cmd_algorithms)

    sv = sub.add_parser("serve", help="start the web UI")
    sv.add_argument("--host", default="127.0.0.1"), sv.add_argument("--port", type=int, default=8765)
    sv.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
