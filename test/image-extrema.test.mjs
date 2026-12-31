import assert from "node:assert/strict";
import test from "node:test";
import { ndimage as im } from "scipy-typescript";

test("rectangular extrema keep even windows centered in every boundary mode", () => {
  const image = [
    Float64Array.of(4, 7, 0, -1),
    Float64Array.of(-3, 9, 2, 6),
    Float64Array.of(1, -5, 3, 8),
  ];
  const original = structuredClone(image);
  for (const mode of ["reflect", "nearest", "mirror", "wrap", "constant"]) {
    for (const [h, w] of [
      [2, 3],
      [3, 4],
      [4, 1],
      [1, 6],
    ]) {
      const options = { mode, cval: -7 };
      // Sample each offset separately using a one-hot correlation kernel.
      const samples = [];
      for (let k = 0; k < h * w; k++) {
        const kernel = Array.from({ length: h }, (_, i) =>
          Array.from({ length: w }, (_, j) => +(i * w + j === k)),
        );
        samples.push(im.correlate(image, kernel, options));
      }
      const expected = (pick) =>
        image.map((row, i) =>
          Array.from(row, (_, j) => pick(...samples.map((s) => s[i][j]))),
        );
      assert.deepEqual(
        im.minimum_filter(image, [h, w], options),
        expected(Math.min),
      );
      assert.deepEqual(
        im.maximum_filter(image, [h, w], options),
        expected(Math.max),
      );
    }
  }
  assert.deepEqual(image, original);
});

test("oversized extrema windows include all pixels and any constant padding", () => {
  const image = [
    [4, 5],
    [2, 1],
  ];
  const fill = (v) => [
    [v, v],
    [v, v],
  ];
  for (const size of [65536, Number.MAX_SAFE_INTEGER]) {
    assert.deepEqual(im.minimum_filter(image, size), fill(1));
    assert.deepEqual(im.maximum_filter(image, size, { mode: "wrap" }), fill(5));
    assert.deepEqual(
      im.maximum_filter(image, size, { mode: "constant", cval: 7 }),
      fill(7),
    );
    assert.deepEqual(im.minimum_filter(image, [size, 1]), [
      [2, 1],
      [2, 1],
    ]);
  }
});

test("extrema preserve signed zeros and validate even identity filters", () => {
  assert.deepEqual(im.minimum_filter([[0, -0]], 3), [[-0, -0]]);
  assert.deepEqual(im.maximum_filter([[-0], [0]], 3), [[0], [0]]);
  for (const filter of [im.minimum_filter, im.maximum_filter]) {
    assert.deepEqual(filter([[1]], 1, { mode: "constant", cval: -9 }), [[1]]);
    assert.throws(() => filter([[1]], 1, { mode: "bad" }), RangeError);
    assert.throws(() => filter([[1]], 1, { cval: NaN }), RangeError);
    for (const size of [0, -1, 1.5, Infinity, [3, 0], [2 ** 53, 1]]) {
      assert.throws(() => filter([[1]], size), RangeError);
    }
  }
});
