import assert from "node:assert/strict";
import { linalg, spatial, sparse } from "scipy-typescript";
const range = (n) => Array.from({ length: n }, (_, i) => i);
const transpose = (x) => x[0].map((_, j) => x.map((r) => r[j]));
const orthogonality = (x) =>
  linalg.norm(
    linalg
      .matmul(x, transpose(x))
      .map((row, i) => row.map((x, j) => x - +(i === j))),
  );
let maximumError = 0,
  maximumOrthogonalityError = 0,
  cases = 0;
for (let m = 2; m <= 21; m++)
  for (let n = 2; n <= 21; n++)
    for (const period of [1, 2, 3, 4]) {
      const a = range(m).map((i) =>
        range(n).map((j) => Math.sin(((i % period) + 1) * j)),
      );
      const [u, s, v] = linalg.svd(a, { full_matrices: false });
      const r = linalg.matmul(
        u.map((row) => row.map((x, i) => x * s[i])),
        v,
      );
      const err = linalg.norm(
        a.map((row, i) => row.map((x, j) => x - r[i][j])),
      );
      const ortho = Math.max(orthogonality(transpose(u)), orthogonality(v));
      maximumError = Math.max(maximumError, err);
      maximumOrthogonalityError = Math.max(maximumOrthogonalityError, ortho);
      assert.ok(
        err < 1e-10 && ortho < 1e-10,
        JSON.stringify({ m, n, period, err, ortho }),
      );
      cases++;
    }
console.log({ cases, maximumError, maximumOrthogonalityError });
for (const m of [1, 2, 3, 5, 10]) {
  const a = range(501).map((i) =>
    range(m).map((j) => Math.sin((i + 1) * (j + 3))),
  );
  const kd = new spatial.KDTree(a);
  for (let t = 0; t < 50; t++) {
    const x = range(m).map((j) => Math.cos((t + 1) * (j + 1)));
    const [d, indices] = kd.query(x, 5);
    const expected = spatial.distance
      .cdist([x], a)[0]
      .map((d, i) => [d, i])
      .sort(([x], [y]) => x - y)
      .slice(0, 5);
    assert.deepEqual(
      d.map((v, j) => [v, indices[j]]),
      expected,
    );
  }
}
console.log("250 nearest-neighbor queries matched exhaustive search");
const n = 10000;
const a = sparse.diags([[-1], [2], [-1]], [-1, 0, 1], [n, n]),
  b = a.matvec(new Array(n).fill(1));
const x = sparse.linalg.spsolve(a, b);
const residual = Math.max(...a.matvec(x).map((v, i) => Math.abs(v - b[i])));
assert.ok(residual < 1e-12);
console.log({ n, nonzeros: a.nnz, residual });
