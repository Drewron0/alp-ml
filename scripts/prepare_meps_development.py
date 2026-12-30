"""Build the HealthCost Guard charge cohort from official MEPS SAS transport ZIPs."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MONTHS = "JA FE MA AP MY JU JL AU SE OC NO DE".split()
# HC number, expected panels, annual mean of the 12 monthly BLS CUUR0000SAM values.
SOURCES = {
    2011: (147, {15, 16}, 400.2575),
    2013: (163, {17, 18}, 425.1345),
    2015: (181, {19, 20}, 446.7520833333333),
}


def cohort(archive: Path, year: int):
    file_number, panels, price_index = SOURCES[year]
    yy = str(year)[-2:]
    policy = [f"HPR{month}{yy}" for month in MONTHS]
    family = [f"FAMSZE{suffix}" for suffix in ("31", "42", "53", yy)]
    region = [f"REGION{suffix}" for suffix in ("31", "42", "53", yy)]
    age, charge, weight = f"AGE{yy}X", f"TOTTCH{yy}", f"PERWT{yy}F"
    columns = policy + family + region + [
        age, charge, weight, "DUPERSID", "PANEL", "SEX", "BMINDX53", "ADSMOK42"
    ]
    with ZipFile(archive) as source, source.open(f"h{file_number}.ssp") as stream:
        rows = pd.concat((chunk[columns] for chunk in pd.read_sas(
            stream, format="xport", encoding="ascii", chunksize=500
        )), ignore_index=True)
    if set(rows.PANEL.unique()) != panels:
        raise ValueError(f"Unexpected survey panels in {archive}")
    eligible = (
        rows[policy].eq(1).all(axis=1) & rows[family].eq(1).all(axis=1)
        & rows[region].eq(1).all(axis=1) & rows[age].between(18, 64)
        & rows.BMINDX53.between(16, 53) & rows.ADSMOK42.isin([1, 2])
        & rows.SEX.isin([1, 2]) & (rows[weight] > 0) & (rows[charge] >= 0)
    )
    selected = rows.loc[eligible].sort_values(["PANEL", "DUPERSID"])
    keys = selected.PANEL.astype(int).astype(str) + "/" + selected.DUPERSID.str.strip()
    if keys.duplicated().any():
        raise ValueError(f"Repeated participant in {year}")
    if year == 2015:
        return keys, None

    # Published TOTTCH is in whole dollars. Some XPORT readers decode a stored
    # zero as a tiny positive float. Recover the published amount before scaling.
    nominal = selected[charge].round()
    if not np.allclose(selected[charge], nominal, rtol=0, atol=1e-8):
        raise ValueError("Unexpected non-integer nominal charges")
    data = pd.DataFrame({
        "age": selected[age].astype(int), "sex": selected.SEX.map({1: "male", 2: "female"}),
        "bmi": selected.BMINDX53.round(2), "children": 0,
        "smoker": selected.ADSMOK42.map({1: "yes", 2: "no"}), "region": "northeast",
        "charges": (nominal * SOURCES[2015][2] / price_index).round(2),
    })
    return keys, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for year in SOURCES:
        parser.add_argument(f"--zip{year}", required=True, type=Path)
    args = parser.parse_args()
    seen = set()
    development = {}
    for year in SOURCES:
        keys, data = cohort(getattr(args, f"zip{year}"), year)
        if seen.intersection(keys):
            raise ValueError(f"Participant overlap with {year}")
        seen.update(keys)
        if year == 2015:
            if len(keys) != 168:
                raise ValueError("External cohort differs from the 168-case diagnostic")
            digest = hashlib.sha256("\n".join(sorted(keys)).encode("ascii")).hexdigest()
            print(f"2015 reserved: {len(keys)} people, membership SHA-256 {digest}")
        else:
            development[year] = data
    out = ROOT / "data" / "meps_development"
    out.mkdir(exist_ok=True, parents=True)
    for year, data in development.items():
        data.to_csv(out / f"{year}.csv", index=False, lineterminator="\n")
        print(year, len(data), "people;", int(data.charges.eq(0).sum()), "zero-charge person-years")


if __name__ == "__main__":
    main()
