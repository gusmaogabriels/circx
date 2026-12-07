# Synthetic reactor references

Each case specifies a reactor model, parameter values and operating conditions.
Use the stored results to check a solver at those same conditions. The TCAT
identifiability campaign also uses these three references. Verify the files with
`shasum -a 256 -c SHA256SUMS` from this directory.

| Case | Quantity recorded | Conditions needed to compare |
|---|---|---|
| [CO oxidation E1](e1_500k/results/e1-v3-candidate.json) | Gas mole fractions, molar flows, coverages and the original standardized noise draws | 500 K steady PFR at the specified catalyst loadings. The stored observations include the clipping rule. |
| [CO isotope switch E8](e8_500k/signal-comparison.json) | Surface isotope fraction on the acquisition grid, ideal washout and calibrated spectral comparisons | Simulated 500 K CSTR isotope switch. The Harrick inverse example uses a separate kinetic model. |
| [RWGS](rwgs_750k/rwgs_750k_mp80.json) | Independent 80-digit forward reference for gas and surface quantities | 750 K with the two fixed inlet site capacities recorded in the JSON, approximately 0.364 and 0.636. The regenerated five-temperature comparison specifies 0.5 for each pool. |

The [548 K CSTR fixture](cstr_co2_548.json) gives the complete input and 23
reference quantities for a fixed-pressure methanol synthesis model with enthalpy-only
rate constants. The independent generator is `benchmarks/release/cstr_548_reference.py`.

## Identifiability paper replay

The campaign at `TransientCatalysis/tcat-campaign-identifiability@25e2873` uses
the frozen outputs in `frozen/circx` and `frozen/circx-e8`. From the root of
this circx checkout, verify its copies with
`shasum -a 256 -c examples/validation/paper-reference-sha256.txt`.

After building the distribution, run
`python scripts/check_distribution.py dist --campaign /path/to/tcat-campaign-identifiability`
to compare the source archive against the campaign's Git objects at
`25e2873b8ce29132d9e0b2eaefe11c0e86d5c85a`. The default CI check also pins each
reviewed checksum list so deleting a file and its entry fails validation.

Campaign notebook 08 reads a 401-loading TCAT kinetics reference at
`frozen/tcat_500K_truth.json`. Its SHA-256 is
`36a069d419d1295020ca8175af1a8d204cfe48a2133c218735f9246053f30f48`.
The campaign distributes the dense table. The 10-loading circx E1 fixture
records its hash in `tcat_reference_sha256`. The external check verifies both.
The [campaign verification notebook](https://github.com/TransientCatalysis/tcat-campaign-identifiability/blob/25e2873b8ce29132d9e0b2eaefe11c0e86d5c85a/examples/08_verification.ipynb)
compares the independent tables.

The 750 K RWGS fixture includes three original numerical records. Each
`provenance.*.artifact` path is relative to the [fixture directory](rwgs_750k/).
The distribution check verifies each file against its digest in the frozen fixture.

The campaign retained the [original Harrick test](harrick_500k/historical/test_harrick.py).
The [500 K Harrick benchmark](../../benchmarks/harrick_isotope_switch/README.md)
includes the forward regression, independent propagation and checksum commands.
