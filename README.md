# Q-VERITAS

**An automated multi-level formal verification framework for quantum algorithm correctness and
semantic-preserving circuit transformation.**

Q-VERITAS checks more than "are these two circuits equal?". It checks whether an *implementation*
satisfies the *algorithmic specification*. It verifies that the specification itself makes sense,
validates every compiler pass, and backs each verdict with a re-checkable proof certificate or a
concrete counterexample.

```
Quantum algorithm specification ──► Formal specification generator (algorithms.py)
            │                                   │
            ▼                                   ▼
   Level 1  Specification verification  (well-formedness, Z3 consistency, implementability)
            │
   Quantum semantic representation (IR, controlled-op form, D[ω] exact form, DD, ZX, SMT)
            │
   ┌────────┴─────────────────────────────┐
   Symbolic verifier                      Numerical verifier
   exact D[ω] algebra, SMT (Z3),          state-vector simulation, decision diagrams,
   SymPy parametric proofs, ZX-calculus,  random-stimuli property testing,
   certified rewriting                    exact distributions + statistical sampling
   └────────┬─────────────────────────────┘
   Level 2  State verification      Level 3  Transformation verification
   Level 4  Measurement verification
   Level 5  Counterexample generation (re-validated by simulation, fault localisation)
            │
            ▼
   Verification report (HTML / JSON / Markdown) + counterexamples + proof certificates
```

## Install

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

Optional: `pip install mqt.qcec` adds MQT QCEC as another equivalence back-end. It is detected
automatically, and the product works without it.

## Quick start

```powershell
.venv\Scripts\python -m qveritas verify --algorithm grover --arg n=3 --arg marked=5 --passes rewrite,qiskit:O3 --html report.html
```
```powershell
.venv\Scripts\python -m qveritas verify examples\bell_buggy.qasm --spec examples\bell.spec.json --reference examples\bell.qasm
```
```powershell
.venv\Scripts\python -m qveritas spec-check examples\bad_spec.json
```
```powershell
.venv\Scripts\python -m qveritas transform --algorithm adder --arg w=3 --passes rewrite,decompose,rewrite:bug=commute_z_through_cx_target
```
```powershell
.venv\Scripts\python -m qveritas equiv a.qasm b.qasm --cert cert.json
```
```powershell
.venv\Scripts\python -m qveritas cert-check cert.json
```
```powershell
.venv\Scripts\python -m qveritas serve
```

`serve` starts the web UI at http://127.0.0.1:8765. It has three tabs: verify (with algorithm
templates, bug injection and pass selection), equivalence checking, and certificate validation.

Exit codes: `0` verified or equivalent, `1` failed (counterexample found), `2` inconclusive or
invalid specification, `3` usage error.

### Python API

```python
from qveritas import Circuit, verify, check_equivalence
from qveritas.algorithms import build

circ, spec = build("bernstein_vazirani", n=4, secret=11)   # circuit + analytically derived spec
report = verify(circ, spec, passes=["rewrite", "qiskit:O3"])
print(report["verdict"], report["level_status"])

r = check_equivalence(Circuit(2).h(0).cx(0, 1), Circuit(2).h(0).cx(1, 0))
print(r.verdict, r.counterexample)       # not_equivalent + validated witness input
```

## The five levels

| Level | What is checked | How |
|---|---|---|
| 1 Specification | Amplitudes normalised, distributions sum to 1, indices valid, classical maps injective (so a unitary can implement them), properties on the same input jointly satisfiable | SymPy, safe `ast` expression DSL, Z3 bit-vectors (injectivity witness), Z3 linear real arithmetic with unsat cores (conflicting properties) |
| 2 State | Exact output states, entanglement, Pauli expectations, classical functions, phase oracles | Exact D[ω] arithmetic (Clifford+T: no floating point), Z3 over all 2ⁿ inputs for reversible circuits, state-vector simulation otherwise |
| 3 Transformation | Implementation ≡ reference unitary; every compiler pass preserves semantics (translation validation, pass by pass) | Portfolio below; certified rewrite traces pin a bug to the exact pass and rewrite step |
| 4 Measurement | Output distributions (TVD), probability constraints with `?` wildcards, sampled runs with a finite-shot confidence bound | Exact marginals; Bretagnolle–Huber–Carol bound for sampled checks |
| 5 Counterexamples | Every violation comes with a witness input. The witness is re-simulated, labelled measurement-visible or phase-only (with an X-basis test for phase-only), and paired with a gate-level diff | Independent simulation |

### Specification language (JSON)

`state`, `distribution`, `probability`, `entanglement`, `expectation`, `classical_function`,
`phase_oracle`, `unitary` (against a QASM or built-in reference) and `involution`. Bitstrings put
qubit 0 right-most, as in Qiskit. Input labels may use `0 1 + - r l` per qubit. Classical
mappings use a restricted arithmetic language (`a + b`, `x ^ (y >> 3)`, `%`, comparisons, `if`).
It is parsed with `ast` and evaluated both on integers and on Z3 bit-vectors; it never calls
`eval`. See `examples/*.spec.json`.

### Equivalence portfolio

| Method | Kind | Scope |
|---|---|---|
| `structural` | proof | identical gate sequences |
| `symbolic` | proof | parameterised circuits (≤ 4 qubits); random instances give counterexamples |
| `stimuli` | refutation / statistical | basis and random product-state inputs (≤ 20 qubits) |
| `smt-phase-polynomial` | proof | {CNOT, X, SWAP, T, S, Z, CZ, CCZ, Rz(kπ/4)}: affine map plus phase polynomial mod 8 in Z3 |
| `smt-reversible` | proof | {X, CX, CCX, MCX, SWAP, CSWAP}: Boolean equivalence over all inputs |
| `exact` | proof | Clifford+T ≤ 10 qubits: U₁U₂† = λI computed in Z[ω, ½] |
| `dd` | numerical | QMDD decision diagrams with the alternating G₁ · G₂† scheme; scales to wide structured circuits |
| `zx` | proof or unknown | PyZX `full_reduce` of G₁† G₂ down to the identity |
| `qcec` | numerical | MQT QCEC, when importable |
| `dense` | numerical | dense unitaries (≤ 10 qubits) |

All checks are **up to global phase**. Relative phases (for example `cp` vs `crz`) are detected.

### Proof certificates

`certificate.py` emits JSON certificates that hold the SHA-256-hashed circuits and their evidence.
`cert-check` validates them independently:

* **rewrite-chain**: replays every cancel/merge/remove step against the trusted rule base,
  including the requirement that every gate the rewrite moves across provably commutes. The rule
  base itself is audited against dense unitaries (`rewrite.audit_rules()`).
* **smt**: re-derives the SMT-LIB2 query from the circuits, compares it with the stored query
  byte for byte, and re-solves it (`unsat` expected).
* **exact**: recomputes U₁U₂† over D[ω] and checks the claimed global phase.
* **refutation**: re-simulates the witness input.
* **zx / symbolic**: replayed. **numerical**: re-validated, and marked `formal: false`.

Tampering with either circuit invalidates the certificate.

### Compiler-pass validation

Passes: `rewrite` (certified optimiser), `rewrite:bug=<name>` (deliberately unsound rules that
reproduce classic optimiser bugs), `decompose`, `flip_cx`, `qiskit:O0..O3`, and
`qiskit-pass:<Name>`. A buggy rewrite step can never pass the proof checker. The failing step is
reported, together with a counterexample input.

## Dataset and evaluation

```powershell
.venv\Scripts\python -m qveritas dataset dataset --max-qubits 8 --qasm-dir path\to\MQTBench_or_QASMBench_exports
```
```powershell
.venv\Scripts\python -m qveritas bench --dataset dataset --out results --scalability
```

The dataset holds algorithm circuits (Bell, GHZ, QFT, Grover, Deutsch–Jozsa, Bernstein–Vazirani,
the Cuccaro adder, increment, QPE, teleportation and oracles) and random Clifford+T, rotation,
CNOT+T and reversible circuits. Each is paired with semantic-preserving transformations (certified
rewriting, decomposition, CNOT flipping, identity-pair insertion, commutation, Qiskit O1/O3) and
mutants (gate deletion, insertion and replacement, flipped controls, angle perturbation,
retargeting, swapped neighbours, dropped daggers). Ground truth comes from dense unitaries,
independently of the verifiers under test. Equivalent mutants are labelled as equivalent and are
used to measure false positives. Each record is stored as OpenQASM plus JSON with a
`manifest.json`.

`bench` reports, for each method: accuracy, false-positive rate (a bug reported on an equivalent
pair), false-negative rate (a missed bug), inconclusive count, mean and p95 runtime,
counterexample success, certificate-validation rate and maximum verified size. It also runs width
and depth scalability sweeps. Results go to `results/benchmark.html`, `results/metrics.json` and
`results/rows.json`.

### Measured results (`results/`, seed 0, 287 pairs: 134 equivalent, 153 not, up to 8 qubits)

| Method | Applicable | Accuracy | FPR | FNR | Inconclusive | Mean time | Cex success | Cert valid |
|---|---|---|---|---|---|---|---|---|
| stimuli | 287 | 100% | 0% | 0% | 0 | 0.061 s | 100% | 100% |
| smt-phase-polynomial | 40 | 100% | 0% | 0% | 0 | 0.269 s | 100% | 100% |
| smt-reversible | 34 | 100% | 0% | 0% | 0 | 0.017 s | 100% | 100% |
| exact | 227 | 100% | 0% | 0% | 0 | 0.246 s | 100% | 100% |
| dd | 287 | 100% | 0% | 0% | 0 | 0.160 s | 100% | 100% |
| zx | 287 | 100% of 117 decided | 0% | 0% | 170 | 0.132 s | – | 100% |
| dense | 287 | 100% | 0% | 0% | 0 | 0.148 s | 100% | 100% |
| **portfolio** | 287 | **100%** | 0% | 0% | 0 | 0.107 s | 100% | 100% |

How to read this table. `dense` produces the ground truth, so its 100% is a consistency check
rather than an independent result. `stimuli` counts `probably_equivalent` as "no bug reported";
it is a falsifier, not a prover. ZX never gives a wrong answer, but it stays inconclusive on 59%
of pairs.

The scalability sweep uses structured Clifford+T circuits, compared against an optimised,
CNOT-flipped version with a 20 s budget:

* By width: ZX proves equivalence at 64 qubits and 701 gates in 2.8 s. Decision diagrams reach
  48 qubits in 12.6 s and hit the time budget (`unknown`) at 64 qubits.
* By depth (8 qubits): decision diagrams verify 4,616 gates in 13 s. The exact D[ω] prover
  stops at about 600 gates within the budget.

MQT Bench and QASMBench are not bundled (no network access is assumed). Pass their exported
`.qasm` folders with `--qasm-dir`.

## Limits

* Dense, exact and symbolic methods are exponential in the number of qubits (caps: 10, 10 and 4).
  Decision diagrams scale with circuit *structure*, not width. ZX is sound but incomplete
  (it may answer `unknown`).
* `dd` and `dense` use floating point with a 1e-8 to 1e-10 tolerance. They are reported as
  `numerical` evidence, not as formal proofs.
* Only final measurements are supported. Use deferred measurement for mid-circuit measurement
  (see `teleportation`).
* `stimuli` alone can only return `probably_equivalent` on equivalent pairs.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

112 tests. They cover gate semantics against Qiskit, D[ω] ring laws, exact/DD/SMT/ZX/symbolic
equivalence, spec-level fault detection, mutant detection with counterexamples, rewrite-proof
soundness, certificate tamper detection, the CLI and the HTTP API.
