import {
  check,
  count,
  finite,
  grid,
  matrix,
  range,
  sum,
  vector,
  type Matrix,
  type Vector,
} from "./core.js";
export type BoundaryMode =
  "reflect" | "constant" | "nearest" | "mirror" | "wrap";
export interface FilterOptions {
  mode?: BoundaryMode;
  cval?: number;
}
type Pair = number | readonly [number, number];
function pair(x: Pair): readonly [number, number] {
  return typeof x === "number" ? [x, x] : x;
}
function boundary(length: number, mode: BoundaryMode) {
  check(
    ["nearest", "constant", "mirror", "reflect", "wrap"].includes(mode),
    "Unknown boundary mode",
  );
  const period =
    mode === "wrap"
      ? length
      : mode === "mirror"
        ? 2 * (length - 1)
        : 2 * length;
  return (i: number) => {
    if (i >= 0 && i < length) return i;
    if (mode === "constant") return -1;
    if (mode === "nearest" || length === 1) return i < 0 ? 0 : length - 1;
    const j = ((i % period) + period) % period;
    return j < length ? j : period - j - +(mode === "reflect");
  };
}
function read(a: number[][], { mode = "reflect", cval = 0 }: FilterOptions) {
  const row = boundary(a.length, mode),
    col = boundary(a[0].length, mode);
  finite(cval);
  return (i: number, j: number) => a[row(i)]?.[col(j)] ?? cval;
}
function filter(
  x: Matrix,
  weights: Matrix,
  options: FilterOptions,
  flip: boolean,
) {
  const a = matrix(x),
    w = matrix(weights),
    get = read(a, options),
    dir = flip ? -1 : 1;
  const mid0 = w.length >> 1,
    mid1 = w[0].length >> 1;
  return grid(a.length, a[0].length, (i, j) => {
    let result = 0;
    for (let u = 0; u < w.length; u++)
      for (let v = 0; v < w[0].length; v++)
        result += w[u][v] * get(i + dir * (u - mid0), j + dir * (v - mid1));
    return result;
  });
}
export function convolve(
  x: Matrix,
  weights: Matrix,
  options: FilterOptions = {},
) {
  return filter(x, weights, options, true);
}
export function correlate(
  x: Matrix,
  weights: Matrix,
  options: FilterOptions = {},
) {
  return filter(x, weights, options, false);
}
function axisFilter(
  x: number[][],
  w: number[],
  axis: number,
  options: FilterOptions,
) {
  check([-2, -1, 0, 1].includes(axis), "Invalid image axis");
  return correlate(x, axis % 2 === 0 ? w.map((v) => [v]) : [w], options);
}
function gaussianKernel(sigma: number, truncate: number, radius?: number) {
  check(
    finite(sigma) >= 0 && finite(truncate) >= 0,
    "Sigma and truncation must be nonnegative",
  );
  if (sigma === 0) return [1];
  const r = count(radius ?? Math.floor(truncate * sigma + 0.5), "radius", 0);
  const a = range(2 * r + 1).map((i) =>
      Math.exp(-0.5 * ((i - r) / sigma) ** 2),
    ),
    total = sum(a);
  return a.map((x) => x / total);
}
type GaussianOptions = FilterOptions & { truncate?: number; radius?: number };
export function gaussian_filter1d(
  x: Vector,
  sigma: number,
  { truncate = 4, radius, ...options }: GaussianOptions = {},
) {
  return axisFilter(
    [vector(x)],
    gaussianKernel(sigma, truncate, radius),
    1,
    options,
  )[0];
}
export function gaussian_filter(
  x: Matrix,
  sigma: Pair,
  { truncate = 4, radius, ...options }: GaussianOptions = {},
) {
  const [s0, s1] = pair(sigma);
  return axisFilter(
    axisFilter(matrix(x), gaussianKernel(s0, truncate, radius), 0, options),
    gaussianKernel(s1, truncate, radius),
    1,
    options,
  );
}
function box(size: number) {
  return range(count(size, "size")).map(() => 1 / size);
}
export function uniform_filter1d(
  x: Vector,
  size: number,
  options: FilterOptions = {},
) {
  return axisFilter([vector(x)], box(size), 1, options)[0];
}
export function uniform_filter(
  x: Matrix,
  size: Pair = 3,
  options: FilterOptions = {},
) {
  const [u, v] = pair(size);
  return axisFilter(
    axisFilter(matrix(x), box(u), 0, options),
    box(v),
    1,
    options,
  );
}
type Extremum = (a: number, b: number) => number;

function extremaAxis(
  a: number[][],
  axis: 0 | 1,
  size: number,
  pick: Extremum,
  { mode = "reflect", cval = 0 }: FilterOptions,
) {
  const n = axis === 0 ? a.length : a[0].length;
  const lines = axis === 0 ? a[0].length : a.length;
  const index = boundary(n, mode);
  finite(cval);
  if (size === 1) {
    return;
  }
  // With n samples on either side every window already sees the whole
  // line and any constant padding. Extra repetitions cannot change extrema.
  const width = Math.min(size, 2 * n + 1);
  const left = Math.floor(width / 2);
  const prefix = new Float64Array(n + width - 1);
  const suffix = new Float64Array(prefix.length);
  for (let line = 0; line < lines; line++) {
    // Split the padded line into blocks of one window width. Each window
    // combines a suffix of its first block with a prefix of its last block.
    for (let i = 0; i < prefix.length; i++) {
      const j = index(i - left);
      let value = cval;
      if (j >= 0) {
        value = axis === 0 ? a[j][line] : a[line][j];
      }
      suffix[i] = value;
      prefix[i] = i % width === 0 ? value : pick(prefix[i - 1], value);
    }
    for (let i = suffix.length - 2; i >= 0; i--) {
      if ((i + 1) % width !== 0) {
        suffix[i] = pick(suffix[i], suffix[i + 1]);
      }
    }
    for (let i = 0; i < n; i++) {
      const value = pick(suffix[i], prefix[i + width - 1]);
      if (axis === 0) {
        a[i][line] = value;
      } else {
        a[line][i] = value;
      }
    }
  }
}
function extremaFilter(
  x: Matrix,
  size: Pair,
  pick: Extremum,
  options: FilterOptions,
) {
  const [h, w] = pair(size);
  const a = matrix(x);
  count(h, "height");
  count(w, "width");
  extremaAxis(a, 0, h, pick, options);
  extremaAxis(a, 1, w, pick, options);
  return a;
}
export function minimum_filter(
  x: Matrix,
  size: Pair = 3,
  options: FilterOptions = {},
) {
  return extremaFilter(x, size, Math.min, options);
}
export function maximum_filter(
  x: Matrix,
  size: Pair = 3,
  options: FilterOptions = {},
) {
  return extremaFilter(x, size, Math.max, options);
}
export function median_filter(
  x: Matrix,
  size: Pair = 3,
  options: FilterOptions = {},
) {
  const [h, w] = pair(size),
    a = matrix(x),
    get = read(a, options);
  count(h, "height");
  count(w, "width");
  const window = range(h * w);
  return grid(a.length, a[0].length, (i, j) => {
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        window[r * w + c] = get(i + r - (h >> 1), j + c - (w >> 1));
      }
    }
    return window.sort((a, b) => a - b)[window.length >> 1];
  });
}
export function sobel(x: Matrix, axis = -1, options: FilterOptions = {}) {
  return axisFilter(
    axisFilter(matrix(x), [-1, 0, 1], axis, options),
    [1, 2, 1],
    axis % 2 === 0 ? 1 : 0,
    options,
  );
}
export function prewitt(x: Matrix, axis = -1, options: FilterOptions = {}) {
  return axisFilter(
    axisFilter(matrix(x), [-1, 0, 1], axis, options),
    [1, 1, 1],
    axis % 2 === 0 ? 1 : 0,
    options,
  );
}
export function laplace(x: Matrix, options: FilterOptions = {}) {
  return correlate(
    x,
    [
      [0, 1, 0],
      [1, -4, 1],
      [0, 1, 0],
    ],
    options,
  );
}
export function generate_binary_structure(rank: 2, connectivity: number) {
  check(rank === 2, "Expected a 2-D structure");
  return grid(
    3,
    3,
    (i, j) => +(Math.abs(i - 1) + Math.abs(j - 1) <= Math.max(1, connectivity)),
  );
}
function footprint(structure: Matrix) {
  const s = matrix(structure),
    offsets: [number, number][] = [];
  check(
    s.length % 2 === 1 && s[0].length % 2 === 1,
    "Expected odd structure dimensions",
  );
  s.forEach((r, i) =>
    r.forEach((v, j) => {
      if (v) offsets.push([i - (s.length >> 1), j - (r.length >> 1)]);
    }),
  );
  check(offsets.length, "Empty structure");
  return offsets;
}
export interface MorphologyOptions {
  structure?: Matrix;
  iterations?: number;
  border_value?: 0 | 1;
}
function morph(
  x: Matrix,
  {
    structure = generate_binary_structure(2, 1),
    iterations = 1,
    border_value = 0,
  }: MorphologyOptions,
  dilate: boolean,
) {
  const offsets = footprint(structure),
    dir = dilate ? -1 : 1;
  let a = matrix(x);
  count(iterations, "iterations");
  for (let k = 0; k < iterations; k++) {
    const get = read(a, { mode: "constant", cval: border_value });
    a = grid(a.length, a[0].length, (i, j) => {
      for (const [u, v] of offsets)
        if (Boolean(get(i + dir * u, j + dir * v)) === dilate) return +dilate;
      return +!dilate;
    });
  }
  return a;
}
export function binary_dilation(x: Matrix, options: MorphologyOptions = {}) {
  return morph(x, options, true);
}
export function binary_erosion(x: Matrix, options: MorphologyOptions = {}) {
  return morph(x, options, false);
}
export function binary_opening(x: Matrix, options: MorphologyOptions = {}) {
  return binary_dilation(binary_erosion(x, options), options);
}
export function binary_closing(x: Matrix, options: MorphologyOptions = {}) {
  return binary_erosion(binary_dilation(x, options), options);
}
export function label(
  x: Matrix,
  structure: Matrix = generate_binary_structure(2, 1),
): [labels: number[][], count: number] {
  const a = matrix(x),
    offsets = footprint(structure),
    out = grid(a.length, a[0].length);
  check(
    offsets.every(([r, c]) => offsets.some(([u, v]) => u === -r && v === -c)),
    "Structure must be centrosymmetric",
  );
  let id = 0;
  for (let i = 0; i < a.length; i++)
    for (let j = 0; j < a[i].length; j++) {
      if (!a[i][j] || out[i][j]) continue;
      out[i][j] = ++id;
      const stack = [[i, j]];
      while (stack.length) {
        const [r, c] = stack.pop()!;
        for (const [u, v] of offsets) {
          const y = r + u,
            x = c + v;
          if (a[y]?.[x] && !out[y][x]) {
            out[y][x] = id;
            stack.push([y, x]);
          }
        }
      }
    }
  return [out, id];
}
export function center_of_mass(x: Matrix): [number, number] {
  const a = matrix(x);
  let total = 0,
    y = 0,
    z = 0;
  a.forEach((row, i) =>
    row.forEach((v, j) => {
      total += v;
      y += i * v;
      z += j * v;
    }),
  );
  return [y / total, z / total];
}
