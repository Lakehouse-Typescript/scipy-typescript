import test from "node:test";
import assert from "node:assert/strict";
import {
  cluster,
  constants as c,
  io,
  linalg,
  ndimage as im,
  sparse as s,
  spatial as sp,
} from "scipy-typescript";
import { range, close, eye } from "./helpers.mjs";

test("CSR adds duplicates, orders columns and stores only nonzeros", () => {
  const a = s.coo_matrix(
    [1, 2, 3, -1, 4],
    [0, 0, 1, 0, 0],
    [1, 0, 0, 1, 2],
    [2, 3],
  );
  assert.equal(a.nnz, 3);
  assert.deepEqual(a.indptr, [0, 2, 3]);
  assert.deepEqual(a.indices, [0, 2, 0]);
  assert.equal(a.get(0, 1), 0);
  assert.equal(a.get(1, 0), 3);
  close(a.toarray(), [
    [2, 0, 4],
    [3, 0, 0],
  ]);
  close(a.diagonal(-1), [3]);
  close(a.diagonal(1), [0, 0]);
  close(a.dot([1, 2, 3]), [14, 3]);
  close(a.dot(a.T).toarray(), [
    [20, 6],
    [6, 9],
  ]);
  close(a.add(a.multiply(-1)).data, []);
  close(s.linalg.norm(a), Math.sqrt(29));
  close(s.kron(s.identity(2), s.csr_array([[1, 2]])).toarray(), [
    [1, 2, 0, 0],
    [0, 0, 1, 2],
  ]);
  close(s.diags([2, 3, 4]).toarray(), [
    [2, 0, 0],
    [0, 3, 0],
    [0, 0, 4],
  ]);
  assert.throws(() => s.diags([[1], [1]], [0, 0]));
  assert.throws(() => new s.CSRMatrix([1, 2], [[1, 1, 0]]));
  assert.throws(() => a.matvec([0, 0]));
  assert.throws(() => a.get(-1, 0));
});
test("sparse pivoting solves nonsymmetric systems and detects singular matrices", () => {
  const a = s.csr_matrix([
    [0, 2, 1],
    [1, 0, 1],
    [2, 2, 2],
  ]);
  close(s.linalg.spsolve(a, [9, 5, 16]), linalg.solve(a.toarray(), [9, 5, 16]));
  const n = 5000,
    op = s.diags([[-1], [2], [-1]], [-1, 0, 1], [n, n]),
    x = range(n).map(Math.sin),
    b = op.matvec(x);
  assert.equal(op.nnz, 3 * n - 2);
  close(op.matvec(s.linalg.spsolve(op, b)), b);
  assert.throws(
    () =>
      s.linalg.spsolve(
        s.csr_matrix([
          [1, 1],
          [1, 1],
        ]),
        [1, 2],
      ),
    linalg.LinAlgError,
  );
});
test("banded solves preserve pivot ties, missing entries and the right-hand side", () => {
  const solve = (a, b) => s.linalg.spsolve(s.csr_matrix(a), b);
  const diagonal = [
    [2, 0],
    [0, 3],
  ];
  assert.deepEqual(solve(diagonal, [-0, -3]), [-0, -1]);
  assert.deepEqual(solve(diagonal, [-2, -0]), [-1, -0]);
  // Eliminating the first column fills the diagonal after the other tied pivot.
  const tied = [
    [2, -2, 0],
    [1, 0, 1],
    [0, 1, 2],
  ];
  assert.deepEqual(solve(tied, [0, 1, 1]), [1, 1, -0]);
  const b = Float64Array.of(4, 7, 8);
  for (const a of [
    [
      [4, 1, 0],
      [2, 0.5, 1],
      [0, 2, 1],
    ],
    [
      [4, 1, 0],
      [2, 4, 1],
      [1, 0, 3],
    ],
  ]) {
    close(solve(a, b), linalg.solve(a, b));
    assert.deepEqual(b, Float64Array.of(4, 7, 8));
  }
});
test("conjugate gradients support matrix-free products, preconditioning and failure info", () => {
  const operator = { shape: [3, 3], matvec: ([x, y, z]) => [x, 2 * y, 3 * z] };
  const pre = s.diags([1, 0.5, 1 / 3]);
  let calls = 0;
  const [x, info] = s.linalg.cg(operator, [1, 1, 1], {
    M: pre,
    callback: (x) => {
      x.fill(0);
      calls++;
    },
  });
  close(x, [1, 0.5, 1 / 3]);
  assert.equal(info, 0);
  assert.equal(calls, 1);
  assert.equal(s.linalg.cg(operator, [1, 1, 1], { maxiter: 1 })[1], 1);
  assert.equal(s.linalg.cg(operator, [0, 0, 0])[1], 0);
  assert.equal(s.linalg.cg(s.identity(2).multiply(-1), [1, 2])[1], -1);
});
test("sparse graph traversal respects direction, limits, weights and isolated nodes", () => {
  const graph = s.csr_matrix([
    [0, 5, 1, 0],
    [0, 0, 0, 0],
    [0, 2, 0, 0],
    [0, 0, 0, 0],
  ]);
  const g = s.csgraph;
  close(g.dijkstra(graph, { indices: 0 }), [0, 3, 1, Infinity]);
  close(g.dijkstra(graph, { indices: 1, directed: false }), [
    3,
    0,
    2,
    Infinity,
  ]);
  close(g.dijkstra(graph, { indices: [0], unweighted: true }), [
    [0, 1, 1, Infinity],
  ]);
  close(g.dijkstra(graph, { limit: 1 })[0], [0, Infinity, 1, Infinity]);
  close(g.connected_components(graph), [2, [0, 0, 0, 1]]);
  close(
    g.laplacian(graph, { use_out_degree: true }).matvec([1, 1, 1, 1]),
    [0, 0, 0, 0],
  );
  close(
    g
      .laplacian(
        s.csr_matrix([
          [0, 4],
          [4, 0],
        ]),
        { normed: true },
      )
      .toarray(),
    [
      [1, -1],
      [-1, 1],
    ],
  );
  assert.throws(() => g.dijkstra(graph.multiply(-1)));
});
test("Matrix Market text round-trips dense, sparse and structured entries", () => {
  const a = [
    [1, 2.5, 0],
    [5, -3, 1],
  ];
  close(io.mmread(io.mmwrite(a)), a);
  const csr = io.mmread(io.mmwrite(s.csr_matrix(a)));
  assert.ok(s.issparse(csr));
  close(csr.toarray(), a);
  assert.deepEqual(io.mminfo(io.mmwrite(a)), [
    2,
    3,
    6,
    "array",
    "real",
    "general",
  ]);
  close(
    io.mmread(
      "%%MatrixMarket matrix array real symmetric\n% comment\n2 2\n1D0\n2\n3",
    ),
    [
      [1, 2],
      [2, 3],
    ],
  );
  close(
    io
      .mmread("%%MatrixMarket matrix coordinate pattern symmetric\n2 2 1\n2 1")
      .toarray(),
    [
      [0, 1],
      [1, 0],
    ],
  );
  close(
    io.mmread("%%MatrixMarket matrix array integer skew-symmetric\n2 2\n3"),
    [
      [0, -3],
      [3, 0],
    ],
  );
  for (const text of [
    "bad",
    "%%MatrixMarket matrix array real general\n2 3\n1 2",
    "%%MatrixMarket matrix coordinate real general\n2 2 1\n0 1 3",
    "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 2.5",
  ])
    assert.throws(() => io.mmread(text));
});
test("metric identities and condensed distance indexing", () => {
  const d = sp.distance,
    x = [
      [0, 0],
      [3, 0],
      [0, 4],
    ];
  const square = [
    [0, 3, 4],
    [3, 0, 5],
    [4, 5, 0],
  ];
  close(d.squareform(d.pdist(x)), square);
  close(d.squareform(square), [3, 4, 5]);
  close(d.squareform([]), [[0]]);
  close(d.cdist(x, x), square);
  close(sp.distance_matrix(x, x, 1)[1], [3, 0, 7]);
  close(
    d.pdist(x, (a, b) => Math.abs(a[0] - b[0])),
    [3, 0, 3],
  );
  close(
    [
      d.sqeuclidean(x[1], x[2]),
      d.chebyshev(x[1], x[2]),
      d.minkowski(x[1], x[2], Infinity),
      d.braycurtis(x[1], x[2]),
    ],
    [25, 4, 4, 1],
  );
  close(d.jensenshannon([1, 0], [0, 1], 2), 1);
  close(d.hamming([0, 1], [1, 1]), 0.5);
  close(d.jaccard([0, 1], [1, 1]), 0.5);
  close(d.directed_hausdorff(x, [[0, 0]]), [4, 2, 0]);
  assert.throws(() => d.squareform([1, 2]));
  assert.throws(() =>
    d.squareform([
      [1, 2],
      [0, 1],
    ]),
  );
  assert.throws(() => d.cdist(x, [[0, 0]], "unknown"));
});
test("angular distances reuse scaled rows and preserve caller data", () => {
  const d = sp.distance;
  const rows = [
    [1.5e308, 1.5e308],
    [1, 1],
    [-1, -1],
    [1e-315, -1e-315],
  ];
  const original = structuredClone(rows);
  close(d.cosine(rows[0], rows[1]), 0);
  close(d.pdist(rows, "cosine"), [0, 2, 1, 2, 1, 1]);
  close(d.cdist(rows, [[1, 1]], "cosine"), [[0], [0], [2], [1]]);
  assert.deepEqual(rows, original);
  const large = new Float64Array([1.1e308, 1.5e308]);
  close(d.correlation(large, [1, 2]), 0);
  close(d.pdist([large, [2, 1], [1, 2]], "correlation"), [2, 0, 2]);
  assert.ok(Number.isNaN(d.correlation([2, 2], [1, 2])));
  assert.ok(Number.isNaN(d.cosine([0, 0], [1, 2])));
});
test("KDTree agrees with exhaustive queries and has deterministic ties", () => {
  const data = range(51).map((i) => [
      Math.sin(i),
      Math.cos(i * 1.2),
      Math.sin(i / 3),
    ]),
    kd = new sp.KDTree(data);
  for (const p of [1, 2, Infinity])
    for (const q of [[1, 0, 0], [0, 0, 0], data[3]]) {
      const expected = sp.distance
        .cdist([q], data, "minkowski", { p })[0]
        .map((v, i) => [v, i])
        .sort(([a], [b]) => a - b)
        .slice(0, 5);
      close(kd.query(q, 5, { p }), [
        expected.map((r) => r[0]),
        expected.map((r) => r[1]),
      ]);
    }
  const tree = new sp.cKDTree([[-1], [1], [1]]);
  close(tree.query([0]), [1, 0]);
  close(tree.query([0], 2, { distance_upper_bound: 0.5 }), [
    [Infinity, Infinity],
    [3, 3],
  ]);
  close(tree.query_ball_point([1], 0), [1, 2]);
  close(tree.query_pairs(0), [[1, 2]]);
  assert.throws(() => kd.query([1], 0));
});
test("planar hull rejects collinear points and ignores interior points", () => {
  const h = new sp.ConvexHull([
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
    [0.5, 0.5],
    [0, 0],
  ]);
  assert.equal(h.vertices.length, 4);
  close(h.area, 4);
  close(h.volume, 1);
  assert.throws(
    () =>
      new sp.ConvexHull([
        [1, 1],
        [2, 2],
        [3, 3],
      ]),
  );
});
test("linkage trees, flat cuts and vector quantization", () => {
  const data = [[0], [1], [6], [8]],
    h = cluster.hierarchy,
    v = cluster.vq,
    z = h.single(data);
  close(z, [
    [0, 1, 1, 2],
    [2, 3, 2, 2],
    [4, 5, 5, 4],
  ]);
  close(h.single(sp.distance.pdist(data)), z);
  close(h.leaves_list(z), [0, 1, 2, 3]);
  close(h.cophenet(z), [1, 5, 5, 5, 5, 2]);
  close(h.fcluster(z, 2), [1, 1, 2, 2]);
  close(h.fcluster(z, 2, "maxclust"), [1, 1, 2, 2]);
  close(h.fcluster(z, 4, "maxclust"), [1, 2, 3, 4]);
  for (const fn of [h.ward, h.complete, h.average])
    assert.equal(fn(data).length, 3);
  assert.throws(() => h.leaves_list([[0, 0, 1, 2]]));
  assert.throws(() => h.linkage(data, "ward", "cityblock"));
  close(v.vq(data, data), [
    [0, 1, 2, 3],
    [0, 0, 0, 0],
  ]);
  close(v.kmeans2(data, [[1], [6]]), [
    [[0.5], [7]],
    [0, 0, 1, 1],
  ]);
  assert.deepEqual(
    v.kmeans2(data, 2, { seed: 23 }),
    v.kmeans2(data, 2, { seed: 23 }),
  );
  assert.throws(() => v.kmeans2(data, [[0], [0]], { missing: "raise" }));
});
test("image boundaries, morphology and 4- versus 8-connected labels", () => {
  const x = eye(3),
    cross = [
      [0, 1, 0],
      [1, 1, 1],
      [0, 1, 0],
    ];
  close(im.generate_binary_structure(2, 1), cross);
  close(im.label(x), [
    [
      [1, 0, 0],
      [0, 2, 0],
      [0, 0, 3],
    ],
    3,
  ]);
  close(im.label(x, im.generate_binary_structure(2, 2)), [x, 1]);
  close(im.center_of_mass(cross), [1, 1]);
  close(im.binary_erosion(cross), [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ]);
  close(im.binary_opening(cross), cross);
  close(im.binary_closing(x), [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ]);
  close(im.gaussian_filter1d([3, 3, 3], 1), [3, 3, 3]);
  close(im.gaussian_filter(x, 0), x);
  close(im.uniform_filter1d([1, 2, 3], 3, { mode: "wrap" }), [2, 2, 2]);
  close(
    im.uniform_filter(
      [
        [1, 2],
        [3, 4],
      ],
      2,
    ),
    [
      [1, 1.5],
      [2, 2.5],
    ],
  );
  close(im.maximum_filter(x), [
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
  ]);
  close(
    im.minimum_filter(x),
    x.map((r) => r.map(() => 0)),
  );
  close(im.prewitt([[1, 2, 3]], 1), [[3, 6, 3]]);
  close(
    im.laplace([
      [1, 2, 3],
      [4, 5, 6],
    ]),
    [
      [4, 3, 2],
      [-2, -3, -4],
    ],
  );
  close(
    im.convolve(
      [
        [1, 2],
        [3, 4],
      ],
      [
        [1, 2],
        [3, 4],
      ],
    ),
    [
      [20, 26],
      [34, 40],
    ],
  );
  assert.throws(() => im.uniform_filter(x, 2, { mode: "bad" }));
  assert.throws(() => im.label(x, [[0, 1, 1]]));
});
test("physical constants, units, precision and temperature conversion", () => {
  assert.equal(c.c, 299792458);
  assert.ok(c.find("ELECTRON MASS").includes("electron mass"));
  assert.equal(c.value("electron mass"), c.m_e);
  assert.equal(c.unit("electron mass"), "kg");
  assert.ok(c.precision("electron mass") > 0);
  close(c.nu2lambda(c.lambda2nu(2)), 2);
  for (const [scale, v] of [
    ["Celsius", 0],
    ["K", 273.15],
    ["R", 491.67],
    ["F", 32],
  ]) {
    close(c.convert_temperature(v, scale, "c"), 0);
    close(c.convert_temperature(0, "C", scale), v);
  }
  assert.throws(() => c.value("unknown"));
  assert.throws(() => c.convert_temperature(0, "c", "z"));
});

test("Euclidean distances preserve tiny and large scales in pairwise scans", () => {
  const d = sp.distance;
  for (const scale of [1e-250, 1, 1e250]) {
    const rows = [
      [0, 0],
      [3 * scale, 4 * scale],
      [0, 0],
    ];
    for (const metric of ["euclidean", "minkowski"]) {
      const values = d.pdist(rows, metric);
      close(
        values.map((v) => v / scale),
        [5, 0, 5],
      );
      close(
        d.cdist([rows[1]], rows, metric)[0].map((v) => v / scale),
        [5, 0, 5],
      );
    }
    close(
      new sp.KDTree(rows).query([0, 0], 3)[0].map((v) => v / scale),
      [0, 0, 5],
    );
  }
  assert.equal(d.euclidean([1e308, 1e308], [-1e308, -1e308]), Infinity);
});
