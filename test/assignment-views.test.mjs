import test from "node:test";
import assert from "node:assert/strict";
import { optimize, asMatrix } from "scipy-typescript";
const solve = optimize.linear_sum_assignment;

test("assignment reads reversed and padded buffers and leaves the backing store untouched", () => {
  const data = Float64Array.of(NaN, 9, 2, 7, NaN, 1, 8, 9, NaN);
  const before = data.slice();
  const input = { data, shape: [2, 3], strides: [4, -1], offset: 3 };
  const reverse = { data, shape: [3, 2], strides: [-1, 4], offset: 3 };
  assert.deepEqual(solve(input), [
    [0, 1],
    [1, 2],
  ]);
  assert.deepEqual(solve(reverse), [
    [1, 2],
    [0, 1],
  ]);
  assert.deepEqual(solve(input, { maximize: true }), [
    [0, 1],
    [2, 0],
  ]);
  assert.deepEqual(data, before);
  assert.deepEqual(
    solve({ data: Int16Array.of(2, 1, 3), shape: [2, 3], strides: [0, 1] }).map(
      (x) => x.toSorted(),
    ),
    [
      [0, 1],
      [0, 1],
    ],
  );
});

test("assignment visits each logical cell once and honors a coordinate reader", () => {
  let reads = 0;
  const matrix = {
    shape: [2, 3],
    get data() {
      assert.fail("reader takes precedence");
    },
    get(i, j) {
      reads++;
      return i === j ? 0 : 100;
    },
  };
  assert.deepEqual(solve(matrix), [
    [0, 1],
    [0, 1],
  ]);
  assert.equal(reads, 6);
  let buffers = 0;
  const source = {
    shape: [2, 1],
    get data() {
      buffers++;
      return Float32Array.of(2, 1);
    },
  };
  assert.deepEqual(solve(source), [[1], [0]]);
  assert.equal(buffers, 1);
});

test("empty rectangular cost matrices return two empty indices", () => {
  for (const input of [
    [[], []],
    {
      shape: [0, 9],
      get() {
        assert.fail();
      },
    },
    { shape: [7, 0], data: new Float64Array(0) },
  ])
    assert.deepEqual(solve(input), [[], []]);
  assert.throws(() => solve([[], [1]]), /rectangular/);
  assert.throws(
    () => solve({ shape: [2], data: Float64Array.of(1, 2) }),
    /two-dimensional/,
  );
  assert.throws(
    () => solve({ shape: [2, 3], data: Float32Array.of(1, 2) }),
    /storage/,
  );
  assert.throws(
    () =>
      solve({
        shape: [3, 1],
        strides: [-1, 1],
        data: Float32Array.of(1, 2, 3),
      }),
    /storage/,
  );
});

test("forbidden costs, invalid inputs and infeasible assignments stay distinct", () => {
  for (const maximize of [true, false]) {
    const blocked = maximize ? -Infinity : Infinity;
    const m = [
      [blocked, 4],
      [2, 0],
    ];
    assert.deepEqual(solve(m, { maximize }), [
      [0, 1],
      [1, 0],
    ]);
    assert.deepEqual(
      solve({ shape: [2, 2], data: Float64Array.from(m.flat()) }, { maximize }),
      [
        [0, 1],
        [1, 0],
      ],
    );
    assert.deepEqual(
      solve(
        [
          [0, 0],
          [0, blocked],
        ],
        { maximize },
      ),
      [
        [0, 1],
        [1, 0],
      ],
    );
    assert.throws(
      () =>
        solve(
          [
            [blocked, 1],
            [blocked, 0],
          ],
          { maximize },
        ),
      /infeasible/,
    );
    for (const bad of [-blocked, NaN, undefined, 1n, "2"])
      assert.throws(() => solve([[bad, 1]], { maximize }), /invalid numeric/);
    assert.throws(() => asMatrix(m), /finite/);
  }
});

test("forbidden edges agree with exhaustive rectangular matching", () => {
  for (let mask = 0; mask < 64; ++mask) {
    for (const maximize of [false, true]) {
      const m = [
        [2, -1, 4],
        [1, -1, 0],
      ].map((row, i) =>
        row.map((x, j) =>
          mask & (1 << (3 * i + j)) ? (maximize ? -Infinity : Infinity) : x,
        ),
      );
      const possible = [];
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++)
          if (i !== j && Number.isFinite(m[0][i] + m[1][j]))
            possible.push(m[0][i] + m[1][j]);
      for (const a of [m, m[0].map((_, j) => m.map((row) => row[j]))]) {
        if (!possible.length) {
          assert.throws(() => solve(a, { maximize }), /infeasible/);
          continue;
        }
        const [r, c] = solve(a, { maximize });
        assert.equal(r.length, 2);
        assert.equal(new Set(c).size, 2);
        assert.ok(r[0] < r[1]);
        assert.equal(
          r.reduce((sum, i, t) => sum + a[i][c[t]], 0),
          maximize ? Math.max(...possible) : Math.min(...possible),
        );
      }
    }
  }
});
