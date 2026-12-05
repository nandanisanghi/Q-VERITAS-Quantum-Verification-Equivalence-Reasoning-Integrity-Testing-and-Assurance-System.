"""FastAPI service + web UI for Q-VERITAS."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from . import __version__

app = FastAPI(title="Q-VERITAS", version=__version__)
STATIC = Path(__file__).parent / "static"
MAX_QASM = 400_000


def _safe(obj):
    return json.loads(json.dumps(obj, default=str))


def _circuit(qasm: str, name: str):
    from .qasm import loads
    if len(qasm) > MAX_QASM:
        raise HTTPException(413, "circuit too large")
    try:
        return loads(qasm, name=name)
    except Exception as exc:
        raise HTTPException(400, f"could not parse {name} OpenQASM: {exc}") from None


class GenerateReq(BaseModel):
    algorithm: str
    args: dict = Field(default_factory=dict)


class VerifyReq(BaseModel):
    qasm: str
    spec: dict | None = None
    reference_qasm: str | None = None
    passes: list[str] = Field(default_factory=list)
    timeout: float = 30.0


class EquivReq(BaseModel):
    qasm_a: str
    qasm_b: str
    methods: list[str] | None = None
    timeout: float = 30.0


class CertReq(BaseModel):
    certificate: dict


class SpecReq(BaseModel):
    spec: dict


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    from .equivalence import ALL_METHODS, qcec_available
    from .transform import AVAILABLE_PASSES
    from .zx import available
    return {"version": __version__, "methods": ALL_METHODS, "passes": AVAILABLE_PASSES,
            "backends": {"zx": available(), "qcec": qcec_available(), "z3": True, "sympy": True}}


@app.get("/api/algorithms")
def algorithms():
    from .algorithms import catalogue
    return catalogue()


@app.post("/api/generate")
def generate(req: GenerateReq):
    from .algorithms import build
    from .qasm import dumps
    try:
        c, s = build(req.algorithm, **req.args)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from None
    return {"qasm": dumps(c), "spec": s.to_dict(), "summary": c.summary()}


@app.post("/api/verify")
def verify(req: VerifyReq):
    from .pipeline import verify as run
    from .report import verification_html
    from .spec import Specification
    c = _circuit(req.qasm, "implementation")
    ref = _circuit(req.reference_qasm, "reference") if (req.reference_qasm or "").strip() else None
    spec = Specification.from_dict(req.spec) if req.spec else None
    try:
        rep = run(c, spec, ref, req.passes, timeout=min(req.timeout, 120))
    except Exception as exc:
        raise HTTPException(400, f"{type(exc).__name__}: {exc}") from None
    rep = _safe(rep)
    return {"report": rep, "html": verification_html(rep)}


@app.post("/api/equivalence")
def equivalence(req: EquivReq):
    from .certificate import check_certificate, make_certificate
    from .equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence
    a, b = _circuit(req.qasm_a, "a"), _circuit(req.qasm_b, "b")
    r = check_equivalence(a, b, methods=req.methods or None, timeout=min(req.timeout, 120))
    out = {"result": _safe(r.to_dict()), "a": a.summary(), "b": b.summary()}
    if r.verdict in (EQUIVALENT, NOT_EQUIVALENT):
        cert = make_certificate(a, b, r)
        out["certificate"] = cert
        out["certificate_check"] = check_certificate(cert)
    return out


class MutateReq(BaseModel):
    qasm: str
    kind: str | None = None
    seed: int = 0


@app.post("/api/mutate")
def mutate(req: MutateReq):
    """Inject a random semantic bug (for demos and teaching)."""
    import numpy as np

    from .dataset import MUTATIONS
    from .dataset import mutate as mut
    from .qasm import dumps
    c = _circuit(req.qasm, "circuit")
    rng = np.random.default_rng(req.seed)
    kinds = [req.kind] if req.kind else list(rng.permutation(MUTATIONS))
    for k in kinds:
        m = mut(c, k, rng)
        if m is not None:
            try:
                return {"qasm": dumps(m), "kind": k}
            except ValueError:
                continue
    raise HTTPException(400, "no applicable mutation for this circuit")


@app.post("/api/certificate/check")
def cert_check(req: CertReq):
    from .certificate import check_certificate
    return check_certificate(req.certificate)


@app.post("/api/spec/check")
def spec_check(req: SpecReq):
    from .spec import Specification, verify_specification
    try:
        spec = Specification.from_dict(req.spec)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from None
    return [f.to_dict() for f in verify_specification(spec)]
