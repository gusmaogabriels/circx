# Harrick CO isotope switch at 500 K

This forward benchmark models a passive switch from ¹²CO to ¹³CO in a steady,
well-mixed flow cell. circx supplies the directional rates and the carbon
transfer matrix. The gas balances account for the site inventory, gas inventory
and outlet flow. A SciPy Radau integration and an independent analytical
solution predict the gas and surface label fractions at 241 times and the
signals averaged over each instrument’s exposure window.

From the root of a checkout or unpacked source distribution, run

```sh
python -m pip install '.[test]' -c requirements/validation.txt
python -m pytest -q tests/identifiability/test_harrick.py
cd benchmarks/harrick_isotope_switch
python -c 'from model import TRUE; from reference import reference; print(reference(TRUE)[2])'
shasum -a 256 -c SHA256SUMS
```

The [forward regression](../../tests/identifiability/test_harrick.py) compares
the predicted histories and instrument readings with frozen values. The
[checksum manifest](SHA256SUMS) identifies the forward model and reference
files, including the frozen outputs used for comparison with TCAT.

The companion campaign contains the fitting, repeated-noise analysis and
paper figures. [Isotope-switch study at the validated revision](https://github.com/TransientCatalysis/tcat-campaign-identifiability/blob/25e2873b8ce29132d9e0b2eaefe11c0e86d5c85a/examples/07_isotope_switch.ipynb)
