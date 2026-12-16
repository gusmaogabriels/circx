# Scientific data sources

The circx software license is in `LICENSE`. The following references identify
the origins of the numerical data used for comparison.

- The initial-value benchmarks use published endpoint values from F. Mazzia
  and C. Magherini, *Test Set for Initial Value Problem Solvers*, release 2.4
  (2008). The problem, time and table are recorded with each numerical fixture
  in `tests/benchmarks/data/bari_ivp.py`. [Report](https://archimede.uniba.it/~testset/report/testset.pdf)
- The pulsed CO oxidation benchmark adopts the five-step surface mechanism
  described by Weber et al. Its dimensionless reactor, kinetic constants and
  feed pulse define a synthetic numerical experiment. The three identifiability
  reference files under `examples/validation` also contain synthetic results.
  [Weber et al.](https://doi.org/10.21203/rs.3.rs-9171848/v1)

## Synthetic TCAT axial example

The [axial example](examples/tcat/README.md) uses the unchanged
[five-step CO oxidation specification](https://github.com/TransientCatalysis/tcat-data-standard/blob/9e47721d8fa3768ee878f10e1968e3ef19cc083f/examples/model-spec-co-ox-axial-tst.json)
by A. J. Medford and the TransientCatalysis collaboration under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The example generates its own tracer and observations.

## Cu(111) thermochemistry

The Cu(111) Shomate dataset contains eight coefficients for each of 20 surface
species over 300 to 1200 K. The file in the wheel and source distribution has
SHA-256 `3b8d338d37f1c479cea222f64a78b74912c5e3e5c7a45140f0b00c27bcce6f08`.
[Dataset](src/circx/data/shomate/gusmao_cu111_surface.json)

The vibrational-frequency inputs credit Hansen et al. for 12 fits and
Schumann et al. for seven. References for the adsorbed O₂ mode include Sueyoshi
et al. and Zhao et al. [Hansen et al.](https://doi.org/10.1016/j.jcat.2019.03.034) · [Schumann et al.](https://doi.org/10.1021/acscatal.8b00201) · [Sueyoshi et al.](https://doi.org/10.1016/0039-6028%2896%2900738-8) · [Zhao et al.](https://doi.org/10.1021/jp0457803)

Grabow and Mavrikakis supplied 22 adsorbate, 39 transition-state and eight
gas-phase records in Tables 2–4 of their supplement. ACS Figshare lists the
supplement under CC BY-NC 4.0, which permits attributed noncommercial
redistribution and adaptation of covered material. The local reconstruction
maps the published names to model labels and adjusts the H₂, CO and CO₂ gas
entropy anchors to the CODATA values at 298.15 K and 1 bar. The accompanying
MIT software license covers the program. The upstream terms apply to the
supplement. [Supplement](https://doi.org/10.1021/cs200055d.s001) · [Deposit and license](https://api.figshare.com/v2/articles/2671345) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [CODATA Key Values](https://codata.info/resources/databases/key1.html)

The historical 97-record model also contains eight additional gas records.
Its methane and oxygen coefficient blocks match the NIST Chemistry WebBook.
An independent CO₂ WebBook block supplies a literature check. NIST requests
prior permission for reproduction of its Standard Reference Data. These inputs
can be supplied locally. [Methane](https://webbook.nist.gov/cgi/cbook.cgi?ID=C74828&Mask=1) · [Oxygen](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1) · [Carbon dioxide](https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1) · [NIST reproduction terms](https://www.nist.gov/srd/public-law)

The 548 K CSTR benchmark uses a separate enthalpy-only kinetic model from
Grabow and Mavrikakis. Its input records the adopted prefactors, unit conversions
and reference calculation. [Benchmark input](examples/validation/cstr_co2_548.json) · [Paper](https://doi.org/10.1021/cs200055d)

For loading the bundled fits, reconstructing the 89 or 97 records and running
the 20 literature checks, see the [Cu(111) example](examples/thermochemistry/README.md).
