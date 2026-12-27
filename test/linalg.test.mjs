import test from "node:test";
import assert from "node:assert/strict";
import { linalg as l } from "scipy-typescript";
import { solve } from "scipy-typescript/linalg";
import { close, eye, range, transpose } from "./helpers.mjs";

test("LU pivots, vector and multiple right-hand sides preserve inputs", () => {
  const a = [
      [0, 2, 1],
      [0, 0, 3],
      [4, 1, 1],
    ],
    b = Float64Array.of(5, 9, 8);
  const original = structuredClone(a);
  const [p, lower, upper] = l.lu(a);
  close(l.matmul(p, l.matmul(lower, upper)), a);
  close(solve(a, b), [1, 1, 3]);
  close(l.lu_solve(l.lu_factor(a), b), [1, 1, 3]);
  close(solve(a, a), eye(3));
  close(l.matmul(a, l.inv(a)), eye(3));
  close(l.det(a), 24);
  assert.deepEqual(a, original);
  assert.deepEqual(Array.from(b), [5, 9, 8]);
  assert.equal(
    l.det([
      [1, 1],
      [1, 1],
    ]),
    0,
  );
});
test("Cholesky uses the requested triangle and solves both orientations", () => {
  const a = [
    [4, 2],
    [2, 3],
  ];
  for (const lower of [true, false]) {
    const c = l.cholesky(a, { lower });
    close(l.cho_solve([c, lower], [8, 8]), [1, 2]);
    close(lower ? l.matmul(c, transpose(c)) : l.matmul(transpose(c), c), a);
  }
  close(
    l.solve_triangular(
      [
        [1, 5],
        [0, 1],
      ],
      [11, 2],
      { unit_diagonal: true },
    ),
    [1, 2],
  );
});
test("full and economic QR reconstruct tall, square, wide and rank-deficient matrices", () => {
  for (const a of [
    [
      [1, 2],
      [2, 4],
      [0, 1],
    ],
    [
      [1, 2, 3],
      [2, 4, 6],
    ],
    [
      [0, 0],
      [0, 0],
    ],
    [[1]],
    l.hilbert(7),
  ])
    for (const mode of ["full", "economic"]) {
      const [q, r] = l.qr(a, { mode });
      close(l.matmul(transpose(q), q), eye(q[0].length));
      close(l.matmul(q, r), a);
    }
});
test("Jacobi SVD returns orthonormal bases for repeated rows and zero columns", () => {
  for (const [m, n, rank] of [
    [6, 6, 3],
    [14, 12, 4],
    [16, 11, 3],
    [17, 6, 2],
    [2, 8, 1],
    [2, 1, 1],
    [1, 4, 1],
  ]) {
    const a = range(m).map((i) =>
      range(n).map((j) => Math.sin(((i % rank) + 1) * j)),
    );
    for (const full_matrices of [true, false]) {
      const [u, s, vh] = l.svd(a, { full_matrices });
      close(l.matmul(transpose(u), u), eye(u[0].length));
      close(l.matmul(vh, transpose(vh)), eye(vh.length));
      assert.ok(s.every((x, i) => x >= 0 && (!i || x <= s[i - 1])));
      const us = u.map((r) => s.map((v, k) => v * r[k]));
      close(l.matmul(us, vh.slice(0, s.length)), a);
    }
  }
  for (const scale of [1e-280, 1, 1e280]) {
    const s = l.svdvals([
      [3 * scale, 0],
      [0, scale],
    ]);
    close(
      s.map((v) => v / scale),
      [3, 1],
    );
  }
});
test("least squares gives minimum norm and the Moore–Penrose identities hold", () => {
  const a = [
      [1, 2, 3],
      [2, 4, 6],
    ],
    b = l.pinv(a);
  close(l.matmul(l.matmul(a, b), a), a);
  close(l.matmul(l.matmul(b, a), b), b);
  const [x, res, rank] = l.lstsq(a, [1, 2]);
  assert.equal(rank, 1);
  assert.deepEqual(res, []);
  close(x, [1 / 14, 2 / 14, 3 / 14]);
  close(l.lstsq([[1], [1], [1]], [1, 2, 3]).slice(0, 3), [[2], [2], 1]);
  const space = l.null_space(a);
  close(l.matmul(a, space), [
    [0, 0],
    [0, 0],
  ]);
  close(l.matmul(transpose(space), space), eye(2));
  const basis = l.orth(a);
  close(l.matmul(transpose(basis), basis), [[1]]);
  close(
    l.pinv(
      [
        [1, 0],
        [0, 1e-8],
      ],
      { rtol: 1e-6 },
    ),
    [
      [1, 0],
      [0, 0],
    ],
  );
});
test("eigh returns ordered eigenvalues and column eigenvectors", () => {
  for (const a of [
    [
      [1, 2],
      [2, 1],
    ],
    eye(4),
    [
      [0, -2, 1],
      [-2, 0, 2],
      [1, 2, 0],
    ],
    l.hilbert(8),
  ]) {
    const [s, v] = l.eigh(a);
    assert.ok(s.every((x, i) => !i || x >= s[i - 1]));
    close(
      l.matmul(a, v),
      v.map((r) => r.map((x, j) => x * s[j])),
    );
    close(l.matmul(transpose(v), v), eye(a.length));
  }
  close(
    l.eigvalsh(
      [
        [1, 2],
        [5, 1],
      ],
      { lower: false },
    ),
    [-1, 3],
  );
});
test("structured matrices and vector, operator and Frobenius norms", () => {
  close(l.toeplitz([1, 2], [0, 4, 5]), [
    [1, 4, 5],
    [2, 1, 4],
  ]);
  close(l.block_diag([[1, 2]], [[3], [4]]), [
    [1, 2, 0],
    [0, 0, 3],
    [0, 0, 4],
  ]);
  const a = [
    [3, 0],
    [0, 4],
  ];
  close(
    [l.norm(a), l.norm(a, -1), l.norm(a, Infinity), l.norm(a, -2)],
    [5, 3, 4, 3],
  );
  close(l.norm([3e250, 4e250]) / 1e250, 5);
  close(
    [
      l.norm([0, 1, 2], 0),
      l.norm([-3, 1], 1),
      l.norm([2, -4], -Infinity),
      l.norm([2, -4], Infinity),
    ],
    [2, 4, 2, 4],
  );
});
test("dimension, factor and domain errors are explicit", () => {
  assert.throws(
    () =>
      solve(
        [
          [1, 1],
          [1, 1],
        ],
        [1, 2],
      ),
    l.LinAlgError,
  );
  assert.throws(
    () =>
      l.cholesky([
        [1, 2],
        [2, 1],
      ]),
    l.LinAlgError,
  );
  for (const fn of [
    () => l.det([[1, 2]]),
    () => l.inv([]),
    () => l.solve([[1]], []),
    () => l.qr([[1], [2, 3]]),
    () => l.svd([[NaN]]),
    () => l.lu_solve([[[1]], [1]], [0]),
    () => l.norm([[1]], 3),
    () => l.norm([1], "fro"),
    () => l.matmul([[1]], [[1], [2]]),
    () => l.pinv([[1]], { atol: -1 }),
  ])
    assert.throws(fn, RangeError);
});
test("determinant handles compensating large and small pivot products", () => {
  const diag = (a) => a.map((v, i) => a.map((_, j) => (i === j ? v : 0)));
  close(l.det(diag([1e300, 1e300, 1e-300])) / 1e300, 1);
  close(l.det(diag([1e-300, 1e-300, 1e300])) / 1e-300, 1);
  assert.equal(l.det(diag([Number.MIN_VALUE, 1])), Number.MIN_VALUE);
});
test("matrix exponential covers diagonal, triangular, nilpotent and oscillatory systems", () => {
  close(
    l.expm([
      [0, 0],
      [0, 1],
    ]),
    [
      [1, 0],
      [0, Math.E],
    ],
  );
  close(
    l.expm([
      [-1, 2],
      [0, -1],
    ]),
    [
      [1 / Math.E, 2 / Math.E],
      [0, 1 / Math.E],
    ],
  );
  close(
    l.expm([
      [0, 1, 0],
      [0, 0, 1],
      [0, 0, 0],
    ]),
    [
      [1, 1, 0.5],
      [0, 1, 1],
      [0, 0, 1],
    ],
  );
  for (const theta of [0.01, 1, Math.PI, 25, 300]) {
    const c = Math.cos(theta),
      s = Math.sin(theta);
    close(
      l.expm([
        [0, -theta],
        [theta, 0],
      ]),
      [
        [c, -s],
        [s, c],
      ],
    );
  }
  assert.throws(() => l.expm([[1, 2, 3]]));
});
