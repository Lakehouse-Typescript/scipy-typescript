import assert from "node:assert/strict";
import test from "node:test";
import { asMatrix, spatial } from "scipy-typescript";

const { cdist, pdist, cdist_topk } = spatial.distance;

test("tiny angular differences do not outrank exact matches", () => {
  for (const [metric, query, near, expected] of [
    ["cosine", [1, 0], [1, 1e-8], 5e-17],
    ["cosine", [1, 0], [1, 1e-120], 5e-241],
    ["correlation", [1, 0, -1], [1, 1e-8, -1], 1e-16 / 6],
    ["correlation", [1, 0, 0, -1], [1, 1e-120, -1e-120, -1], 5e-241],
  ]) {
    const points = [near, query, query];
    const distance = spatial.distance[metric](query, near);
    // The leading term is t²/2, or t²/6 for the three-element centered row.
    assert.ok(Math.abs(distance / expected - 1) < 1e-7);
    assert.deepEqual(cdist([query], points, metric), [[distance, 0, 0]]);
    assert.deepEqual(pdist(points, metric), [distance, distance, 0]);
    assert.deepEqual(cdist_topk([query], points, 1, metric), {
      indices: [[1]],
      distances: [[0]],
    });
  }
});

test("integer distances keep ties and inclusive and exclusive KDTree bounds", () => {
  const origin = [0, 0];
  for (const [p, point, radius] of [
    [1, [11, 4], 15],
    [1, [9, 6], 15],
    [2, [120, 35], 125],
    [2, [99, 20], 101],
  ]) {
    const points = [point, [radius, 0]];
    const tree = new spatial.KDTree(points);
    assert.deepEqual(tree.query(origin, 2, { p }), [
      [radius, radius],
      [0, 1],
    ]);
    assert.deepEqual(tree.query_ball_point(origin, radius, { p }), [0, 1]);
    assert.deepEqual(
      tree.query(origin, 1, { p, distance_upper_bound: radius }),
      [Infinity, tree.n],
    );
    assert.deepEqual(cdist_topk([origin], points, 1, "minkowski", { p }), {
      indices: [[0]],
      distances: [[radius]],
    });
  }
});

test("distance matrices use logical rows from mixed views and keep source data intact", () => {
  const data = Float64Array.of(NaN, 0, 3, 6, NaN, 0, 4, 8, NaN);
  const before = data.slice();
  const points = { data, shape: [3, 2], strides: [-1, 4], offset: 3 };
  const query = {
    shape: [1, 2],
    data: Float32Array.of(0, 0),
    get: (_, j) => 3 + j,
  };
  assert.deepEqual(asMatrix(points), [
    [6, 8],
    [3, 4],
    [0, 0],
  ]);
  assert.deepEqual(cdist(query, points), [[5, 0, 5]]);
  assert.deepEqual(pdist(points), [5, 10, 5]);
  assert.deepEqual(pdist(query), []);
  assert.deepEqual(cdist_topk(query, points, 2), {
    indices: [[1, 0]],
    distances: [[0, 5]],
  });
  assert.deepEqual(
    asMatrix({
      data: Float32Array.of(4, 3),
      shape: [2, 2],
      strides: [0, -1],
      offset: 1,
    }),
    [
      [3, 4],
      [3, 4],
    ],
  );
  cdist_topk(query, points, 2, "correlation");
  cdist(points, query, "cosine");
  assert.deepEqual(data, before);
});

test("bounded search reads every candidate coordinate once across multiple queries", () => {
  let reads = 0;
  const points = {
    shape: [1000, 2],
    get(i, j) {
      assert.equal(reads++, 2 * i + j);
      return j ? 0 : i;
    },
  };
  const queries = { shape: [2, 2], data: Float32Array.of(998, 0, 1, 0) };
  assert.deepEqual(cdist_topk(queries, points, 3), {
    indices: [
      [998, 997, 999],
      [1, 0, 2],
    ],
    distances: [
      [0, 1, 1],
      [0, 1, 1],
    ],
  });
  assert.equal(reads, 2000);
});

test("bounded neighbors agree with a stable full sort including undefined distances", () => {
  const queries = [
    [0, 1, 2],
    [0, 0, 0],
    [2, 2, 2],
  ];
  const points = [
    [0, 0, 0],
    [2, 2, 2],
    [1, 0, 3],
    [1, 2, 3],
    [3, 2, 1],
    [0, 1, 2],
    [1, 0, 3],
  ];
  for (const metric of [
    "euclidean",
    "cosine",
    "correlation",
    "minkowski",
    "braycurtis",
    (a, b) => a[1] - b[2],
  ]) {
    const matrix = cdist(queries, points, metric, { p: 3 });
    for (const k of [1, 2, 3, 5, points.length, points.length + 1]) {
      const indices = matrix.map((row) =>
        Object.keys(row)
          .map(Number)
          .sort((i, j) =>
            Number.isNaN(row[i])
              ? Number(!Number.isNaN(row[j]))
              : Number.isNaN(row[j])
                ? -1
                : row[i] - row[j],
          )
          .slice(0, k),
      );
      const distances = indices.map((row, q) => row.map((i) => matrix[q][i]));
      assert.deepEqual(cdist_topk(queries, points, k, metric, { p: 3 }), {
        indices,
        distances,
      });
    }
  }
  const max = Number.MAX_VALUE;
  assert.deepEqual(cdist_topk([[max]], [[-max], [-max], [max]], 2), {
    indices: [[2, 0]],
    distances: [[0, Infinity]],
  });
});

test("descriptor bounds, finite values, dimensions and k are validated", () => {
  const packed = { data: Float32Array.of(1, 2, 3, 4), shape: [2, 2] };
  for (const changes of [
    { shape: [4] },
    { shape: [1, 2, 2] },
    { shape: [2.5, 1] },
    { offset: 1 },
    { offset: -1 },
    { offset: 0.5 },
    { strides: [-2, 1] },
    { strides: [1] },
    { strides: [1, 0.5] },
    { strides: [Number.MAX_SAFE_INTEGER, 1] },
    { data: [1, 2, 3, 4] },
    { data: Float32Array.of(1, 2, 3, NaN) },
  ])
    assert.throws(
      () => cdist_topk([[1, 2]], { ...packed, ...changes }, 1),
      RangeError,
    );
  for (const k of [0, -1, 1.5, Infinity, NaN])
    assert.throws(() => cdist_topk(packed, packed, k), /k must/);
  assert.throws(() => cdist_topk(packed, [[1]], 1), /lengths/);
  assert.throws(() => cdist_topk(packed, [[1, 2], [3]], 1), /rectangular/);
  assert.throws(() => pdist(null), RangeError);
});
