"""Assemble the historical Cu(111) inputs from a local copy of the cited supplement."""
import argparse
from hashlib import sha256
from importlib.resources import files
import json
import math
from pathlib import Path
import subprocess


PDF_SHA256 = "d1a31e3caa0a096bf09faeb3325f6c6ffd996264f6be4febff9fae48df84dc92"
RESEARCH_SHA256 = "9c802fe7b5fd0261d71e25b4c01b09b4a3bb4b8e39cf4c7f2cc3c193a3eb27c0"
COMPLETE_SHA256 = "59fb339f080653b27453f80c5c746cc49ff78da4e370d6e01b3274274997aed5"
# Table 4 labels. R22 and R23 are spontaneous and have no transition-state row.
TRANSITION_STATES = {
    "R9": "O-CO", "R10": "CO-OH", "R11": "COO-H", "R12": "COOH-OH",
    "R13": "H-COOH", "R14": "H-OH", "R15": "O-H", "R16": "OH-OH",
    "R17": "H-COO", "R18": "H-HCOO", "R19": "HCOO-H", "R20": "H-HCOOH",
    "R21": "H-H2CO2", "R24": "H-CH2O", "R25": "CH3O-H", "R26": "H-CO",
    "R27": "CO-H", "R28": "HCO-O", "R29": "HCO-H", "R30": "H-HCO",
    "R31": "CH2O-H", "R32": "H-HCOH", "R33": "H-CH2OH", "R34": "HCO-OH",
    "R35": "HCOH-O", "R36": "CH3O-O", "R37": "CO2-O", "R38": "H-CO3",
    "R39": "O-HCO", "R40": "OH-HCO", "R41": "HCOO-HCO", "R42": "OOCH-HCO",
    "R43": "OCH-HCOOH", "R44": "OCH-CH2O", "R45": "CH3O-HCO", "R46": "HCOO-CH3O",
    "R47": "CH2O-OCH3", "R48": "H-HCOOCH3", "R49": "CH2O-OCH2",
}
EXTRA_GASES = {"CH3CHO_g", "CH4_g", "O2_g", "C2H4_g", "C2H6_g", "C2H2_g", "CH3CH2OH_g", "C2H4O_g"}
# Cox, Wagman and Medvedev (1989), CODATA Key Values, J/(mol K) at 298.15 K and 1 bar.
STANDARD_ENTROPY = {"CO_g": 197.660, "CO2_g": 213.785, "H2_g": 130.680}


def verify_rows(rows, expected):
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if sha256(encoded).hexdigest() != expected:
        raise ValueError("Reconstructed rows differ from the historical coefficient table")


def assemble(pdf_path, extra_gases=None):
    pdf = pdf_path.read_bytes()
    if sha256(pdf).hexdigest() != PDF_SHA256:
        raise ValueError("Expected the original Grabow and Mavrikakis supplement cs200055d_si_001.pdf")
    text = subprocess.run(
        ["pdftotext", "-layout", "-f", "4", "-l", "5", "-", "-"],
        input=pdf, stdout=subprocess.PIPE, check=True,
    ).stdout.decode()
    surface = files("circx").joinpath("data", "shomate", "gusmao_cu111_surface.json")
    rows = json.loads(surface.read_text(encoding="utf-8"))
    fields = ("H0 [kJ/mol]", "S0 [J/mol/K]", *"ABCDEFGH")
    table = None
    for line in text.splitlines():
        parts = line.split()
        if parts[:1] == ["Table"] and parts[2:3] == ["Shomate"]:
            table = parts[1]
            continue
        if len(parts) < 11 or table not in {"2", "3", "4"}:
            continue
        try:
            values = [float(value) for value in parts[-10:]]
        except ValueError:
            continue
        label = parts[0]
        if table == "2":
            species = label + "_g"
        elif table == "3":
            species = ("H2COOCH3*" if label == "CH2OOCH3*" else label) + "_Cu_111"
        else:
            species = TRANSITION_STATES[label] + "*_Cu_111"
        if species in rows:
            raise ValueError(f"Duplicate species in supplement: {species}")
        rows[species] = {**dict(zip(fields, values, strict=True)), "T_min": 300.0, "T_max": 1200.0}

    # Re-anchor three standard gas entropies using the same six-decimal G convention.
    t = 298.15 / 1000
    for species, entropy in STANDARD_ENTROPY.items():
        row = rows[species]
        a, b, c, d, e = (row[key] for key in "ABCDE")
        polynomial = a * math.log(t) + b * t + c * t**2 / 2 + d * t**3 / 3 - e / (2 * t**2)
        row["G"] = round(entropy - polynomial, 6)
        row["S0 [J/mol/K]"] = entropy
    verify_rows(rows, RESEARCH_SHA256)
    if extra_gases is not None:
        extra = json.loads(extra_gases.read_text(encoding="utf-8"))
        if set(extra) != EXTRA_GASES:
            raise ValueError(f"Expected exactly these additional gas records: {sorted(EXTRA_GASES)}")
        rows.update(extra)
        verify_rows(rows, COMPLETE_SHA256)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path, help="original seven-page PDF, DOI 10.1021/cs200055d.s001")
    parser.add_argument("--extra-gases", type=Path, help="local JSON containing the eight additional gas records")
    parser.add_argument("--output", type=Path, required=True, help="new coefficient JSON file")
    args = parser.parse_args()
    try:
        rows = assemble(args.supplement, args.extra_gases)
        payload = json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Verified and wrote {len(rows)} historical coefficient rows to {args.output}")


if __name__ == "__main__":
    main()
