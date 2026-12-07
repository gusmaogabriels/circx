# Cu(111) Shomate coefficients

Calculate the heat capacity of adsorbed O₂ at 500 K using one of the 20
Cu(111) Shomate fits bundled with circx. Each record gives the coefficients
and the temperature range of the fit. The [data notice](../../DATA-SOURCES.md)
gives the dataset checksum and sources.

```python
from importlib.resources import files

import jax
from circx.thermo import load_shomate_db, shomate_Cp

jax.config.update("jax_enable_x64", True)
path = files("circx").joinpath("data", "shomate", "gusmao_cu111_surface.json")
surface = load_shomate_db(path)
heat_capacity = shomate_Cp(500.0, surface["O2*_Cu_111"])
print(f"{heat_capacity:.3f} J/(mol K)")  # 6.263 J/(mol K)
```

## Optional reconstruction of the larger coefficient table

Install circx and Poppler (for `pdftotext`). Download the original
`cs200055d_si_001.pdf` from the ACS deposit. Its SHA-256 is
`d1a31e3caa0a096bf09faeb3325f6c6ffd996264f6be4febff9fae48df84dc92`.
The deposit lists CC BY-NC 4.0 for the supplement. Cite Grabow and Mavrikakis
and identify the label and entropy changes when sharing the reconstructed data
under those terms. [Download the supplement](https://doi.org/10.1021/cs200055d.s001) · [License](https://creativecommons.org/licenses/by-nc/4.0/) · [Scientific sources and corrections](../../DATA-SOURCES.md)

Run from a source checkout or unpacked source distribution. Put your inputs in
the local `qualification/` directory. The program reads the PDF locally and
verifies the result before writing a new JSON file.

```sh
python examples/thermochemistry/assemble_cu111.py qualification/cs200055d_si_001.pdf --output qualification/cu111.json
```

The result contains all 81 Cu(111) surface entries and the eight gas records
from the supplement. To reproduce all 97 historical entries, supply a local
JSON object keyed by the eight additional species, with their complete original
records. These are `CH3CHO_g`, `CH4_g`, `O2_g`, `C2H4_g`, `C2H6_g`,
`C2H2_g`, `CH3CH2OH_g` and `C2H4O_g`. A complete existing JSON table can
also be passed directly to `load_shomate_db(path)`.

```sh
python examples/thermochemistry/assemble_cu111.py qualification/cs200055d_si_001.pdf --extra-gases qualification/extra_gases.json --output qualification/cu111_full.json
```

Both reconstructions verify every species, field and value against a SHA-256
digest of the historical rows serialized with sorted keys and compact JSON
separators. Whitespace and species ordering in the output may differ from
earlier files.

## Check against literature inputs

With the test dependencies installed, provide either reconstructed Cu(111)
file and a local `webbook_co2.json` from the 298–1200 K CO₂ gas entry.
The JSON object has a `coeffs` array containing eight numbers in A through H
order and a `S298_published` number in J/(mol K). Twelve tests compare heat
capacity, enthalpy and entropy with the WebBook, and eight check gas entropy and
water-gas-shift equilibrium. [CO₂ gas thermochemistry](https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1)

```sh
CIRCX_CU111_TABLE=qualification/cu111.json CIRCX_WEBBOOK_CO2=qualification/webbook_co2.json \
  python -m pytest -q tests/benchmarks/reference_thermochemistry.py
```
