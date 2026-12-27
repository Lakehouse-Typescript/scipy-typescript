import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { compare } from "./compare.mjs";
import { sparse, io } from "scipy-typescript";

const python =
  process.env.PYTHON ??
  (existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3");
const count = Number(process.env.CASES ?? 100);
if (!Number.isSafeInteger(count) || count < 1)
  throw Error("CASES must be a positive integer");
const options = {
  encoding: "utf8",
  env: { ...process.env, OPENBLAS_NUM_THREADS: "1", OMP_NUM_THREADS: "1" },
  maxBuffer: 256 * 1024 * 1024,
};
const payload = JSON.parse(
  execFileSync(python, ["reference/generate.py", String(count)], options),
);
console.log(compare(payload));
const dense = [
  [0, Math.PI, -3.5],
  [1e-24, 42, 0],
];
const files = [
  io.mmwrite(dense),
  io.mmwrite(sparse.csr_matrix(dense)),
  io.mmwrite(sparse.diags([[-1], [2], [-1]], [-1, 0, 1], [5, 5])),
];
const expected = [
  dense,
  dense,
  [
    [2, -1, 0, 0, 0],
    [-1, 2, -1, 0, 0],
    [0, -1, 2, -1, 0],
    [0, 0, -1, 2, -1],
    [0, 0, 0, -1, 2],
  ],
];
const verify = `import io, json, sys
import numpy as np
from scipy.io import mmread
files, expected = json.load(sys.stdin)
for text, target in zip(files, expected, strict=True):
    result = mmread(io.BytesIO(text.encode()), spmatrix=False)
    if hasattr(result, "toarray"):
        result = result.toarray()
    np.testing.assert_array_equal(result, target)
`;
execFileSync(python, ["-c", verify], {
  ...options,
  input: JSON.stringify([files, expected]),
});
console.log("SciPy read all three Matrix Market outputs exactly");
