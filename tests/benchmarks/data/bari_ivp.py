"""Reference solutions of known stiff ODE/DAE problems, keyed by problem, with
the SPECIFIED INPUTS (parameters, initial condition, end time) and the published
reference solution at t_end.

Primary source
--------------
[TestSet] F. Mazzia, C. Magherini et al., "Test Set for IVP Solvers",
          Release 2.4, Univ. of Bari, 2008.  https://archimede.uniba.it/~testset/testsetivpsolvers/
          (also Hairer & Wanner, "Solving ODEs II", Springer 1996, for reference solns.)

`reference` holds the published solution vector at `t_end` VERBATIM from the
source, together with the exact URL. When `reference["y"]` is None the value has
not yet been transcribed from the authoritative source, and the exact-match gate
skips (the conservation / asymptotic gates still run). NEVER fill these from
memory — a wrong reference value would defeat the suite.
"""
import numpy as np

# ---- Robertson (ROBER): classic stiff 3-species autocatalytic system ----
# y1' = -k1 y1 + k3 y2 y3
# y2' =  k1 y1 - k2 y2^2 - k3 y2 y3
# y3' =  k2 y2^2
# Invariant: y1 + y2 + y3 = 1 for all t (mass conservation -> the algebraic DAE form).
ROBERTSON = {
    # circx convention: k2=1e4 multiplies y2*y3, k3=3e7 multiplies y2^2
    # (this is the standard Robertson problem; labels differ across texts).
    "inputs": {"k1": 0.04, "k2": 1.0e4, "k3": 3.0e7, "y0": [1.0, 0.0, 0.0]},
    "invariant": "y1 + y2 + y3 == 1 (to machine precision, all t)",
    "asymptotic": "as t->inf: y1->0, y2->0, y3->1",
    # Reference solution at t=1e11, Table II.10.3 of the Bari Test Set report,
    # computed by RADAU at rtol=atol=1.1e-18. Transcribed VERBATIM from the source.
    "reference": {"t_end": 1.0e11,
                  "y": [2.083340149701255e-8, 8.333360770334713e-14, 0.9999999791665050],
                  "source": "Mazzia & Magherini, Test Set for IVP Solvers rel.2.4, "
                            "Table II.10.3, https://archimede.uniba.it/~testset/report/rober.pdf"},
}

# ---- POLLU: 20-species air-pollution photochemistry, 25 reactions ----
# y0 = (0, 0.2, 0, 0.04, 0, 0, 0.1, 0.3, 0.01, 0, ..., 0.007, 0, 0, 0)^T
# (1-indexed: y2=0.2, y4=0.04, y7=0.1, y8=0.3, y9=0.01, y17=0.007), t in [0, 60].
# Reference solution at t_end=60, Table II.2.4 of the Bari Test Set report,
# computed by RADAU5 on a Cray C90 with work(1)=uround=1.01e-19, rtol=atol=h0=1.1e-18.
# Transcribed VERBATIM (all digits) from the source PDF.
POLLU = {
    "inputs": {"n_species": 20, "n_reactions": 25,
               "y0_note": "y0 given in the Test Set (mostly zeros; y2,y4,y7,y8,y9,y17 nonzero)"},
    "reference": {"t_end": 60.0,
                  "y": [0.5646255480022769e-1, 0.1342484130422339,    0.4139734331099427e-8,
                        0.5523140207484359e-2, 0.2018977262302196e-6, 0.1464541863493966e-6,
                        0.7784249118997964e-1, 0.3245075353396018,    0.7494013383880406e-2,
                        0.1622293157301561e-7, 0.1135863833257075e-7, 0.2230505975721359e-2,
                        0.2087162882798630e-3, 0.1396921016840158e-4, 0.8964884856898295e-2,
                        0.4352846369330103e-17,0.6899219696263405e-2, 0.1007803037365946e-3,
                        0.1772146513969984e-5, 0.5682943292316392e-4],
                  "source": "Mazzia & Magherini, Test Set for IVP Solvers rel.2.4, "
                            "Table II.2.4, https://archimede.uniba.it/~testset/report/pollu.pdf"},
}

# ---- Van der Pol (VDPOL) relaxation oscillator ----
# circx uses the vdpol_mu formulation (II.8.2): y1'=y2, y2'=mu(1-y1^2)y2 - y1,
# mu=1000, y0=[2,0], t in [0, 2*mu]=[0, 2000]. Reference at t_end=2000, Table II.8.1
# of the Bari Test Set report, computed by RADAU with work(1)=uround=1.01e-19,
# rtol=atol=h0=1.1e-18. Transcribed VERBATIM from the source PDF.
VANDERPOL = {
    "inputs": {"mu": 1000.0, "y0": [2.0, 0.0], "t_end": 2000.0},
    "fact": "relaxation oscillation; branch transitions near t~810 and t~1620 for mu=1000",
    "reference": {"t_end": 2000.0,
                  "y": [0.1706167732170469e1, -0.8928097010248125e-3],
                  "source": "Mazzia & Magherini, Test Set for IVP Solvers rel.2.4, "
                            "Table II.8.1 (vdpol_mu, mu=1e3, t=2*mu), "
                            "https://archimede.uniba.it/~testset/report/vdpol.pdf"},
}


def has_reference(problem):
    return problem.get("reference", {}).get("y") is not None
