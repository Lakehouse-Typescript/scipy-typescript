"""Refresh the numerical constants and CODATA lookup tables from the reference installation."""
import json
import numbers
import pathlib
import scipy
import scipy.constants as constants

path = pathlib.Path(__file__).resolve().parents[1] / "src" / "codata.ts"
with path.open("w", encoding="utf-8") as out:
    print(f"// Numerical data from scipy.constants {scipy.__version__}. Regenerate with reference/constants.py.", file=out)
    for name in sorted(constants.__all__):
        v = getattr(constants, name)
        if isinstance(v, numbers.Real):
            print(f"export const {name}:number = {float(v)!r}", file=out)
    print("export const physical_constants: Readonly<Record<string, readonly [number, string, number]>> =", file=out)
    print(json.dumps(constants.physical_constants, allow_nan=False, sort_keys=True), file=out)
    print("export const current: readonly string[] =", json.dumps(constants.find()), file=out)
