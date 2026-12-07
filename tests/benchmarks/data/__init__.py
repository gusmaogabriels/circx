"""Literature-referenced datasets for the circx V&V suite.

Each module carries the citation for its reference values in its docstring:

  analytical.py   -- closed-form reactor/kinetics solutions (Fogler, Aris, ...)
  collocation.py  -- exact orthogonal-collocation nodes/weights (Villadsen)
  bari_ivp.py     -- published reference solutions from the "Test Set for IVP
                     Solvers" (Bari) for Robertson, POLLU, Van der Pol, HIRES
                     -- populated with VERIFIED values from the source, not memory

Optional thermochemistry comparisons use locally supplied reference files.
See examples/thermochemistry/README.md for the input format and sources.
"""
