import {
  check,
  count,
  finite,
  range,
  vector,
  zeros,
  type Vector,
} from "./core.js";
export interface Complex {
  re: number;
  im: number;
}
export type ComplexVector = ArrayLike<number | Complex>;
export type Normalization = "backward" | "ortho" | "forward";
export interface FFTOptions {
  n?: number;
  norm?: Normalization;
}
type Options = FFTOptions | number;
function config(opts: Options, defaultLength: number) {
  const { n = defaultLength, norm = "backward" } =
    typeof opts === "number" ? { n: opts } : opts;
  count(n, "n");
  check(
    ["backward", "ortho", "forward"].includes(norm),
    "Invalid transform normalization",
  );
  return { n, norm };
}
function unpack(x: ComplexVector, n: number, bins = n) {
  const r = zeros(n),
    s = zeros(n);
  for (let i = 0; i < Math.min(bins, x.length); i++) {
    const v = x[i];
    if (typeof v === "number") r[i] = finite(v);
    else {
      r[i] = finite(v?.re);
      s[i] = finite(v?.im);
    }
  }
  return [r, s];
}
function radix2(re: number[], im: number[], inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >>> 1;
    while (j & bit) {
      j ^= bit;
      bit >>>= 1;
    }
    j |= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len *= 2) {
    const half = len / 2,
      angle = ((inverse ? 2 : -2) * Math.PI) / len;
    for (let j = 0; j < half; j++) {
      const c = Math.cos(angle * j),
        s = Math.sin(angle * j);
      for (let i = j; i < n; i += len) {
        const k = i + half,
          r = c * re[k] - s * im[k],
          v = s * re[k] + c * im[k];
        re[k] = re[i] - r;
        im[k] = im[i] - v;
        re[i] += r;
        im[i] += v;
      }
    }
  }
}
/** Bluestein's identity turns every length into a power-of-two convolution. */
function bluestein(re: number[], im: number[]) {
  const n = re.length,
    m = 2 ** Math.ceil(Math.log2(2 * n - 1));
  const ar = zeros(m),
    ai = zeros(m),
    br = zeros(m),
    bi = zeros(m),
    cos = zeros(n),
    sin = zeros(n);
  for (let k = 0; k < n; k++) {
    const theta = (Math.PI * ((k * k) % (2 * n))) / n;
    const c = (cos[k] = Math.cos(theta)),
      s = (sin[k] = Math.sin(theta));
    ar[k] = re[k] * c + im[k] * s;
    ai[k] = im[k] * c - re[k] * s;
    br[k] = c;
    bi[k] = s;
    if (k) {
      br[m - k] = c;
      bi[m - k] = s;
    }
  }
  radix2(ar, ai);
  radix2(br, bi);
  for (let i = 0; i < m; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    ai[i] = ar[i] * bi[i] + ai[i] * br[i];
    ar[i] = r;
  }
  radix2(ar, ai, true);
  for (let i = 0; i < n; i++) {
    re[i] = (ar[i] * cos[i] + ai[i] * sin[i]) / m;
    im[i] = (ai[i] * cos[i] - ar[i] * sin[i]) / m;
  }
}
function transform(
  re: number[],
  im: number[],
  norm: Normalization,
  inverse: boolean,
) {
  const n = re.length;
  const scale =
    norm === "ortho"
      ? 1 / Math.sqrt(n)
      : (norm === "backward") === inverse
        ? 1 / n
        : 1;
  if (inverse) for (let i = 0; i < n; i++) im[i] = -im[i];
  if ((n & (n - 1)) === 0) radix2(re, im);
  else bluestein(re, im);
  return scale;
}
function spectrum(
  re: number[],
  im: number[],
  norm: Normalization,
  inverse: boolean,
  bins = re.length,
) {
  const scale = transform(re, im, norm, inverse),
    imaginaryScale = inverse ? -scale : scale,
    out = Array<{ re: number; im: number }>(bins);
  for (let i = 0; i < bins; i++)
    out[i] = { re: re[i] * scale, im: im[i] * imaginaryScale };
  return out;
}
export function fft(x: ComplexVector, options: Options = {}) {
  const { n, norm } = config(options, x.length),
    [re, im] = unpack(x, n);
  return spectrum(re, im, norm, false);
}
export function ifft(x: ComplexVector, options: Options = {}) {
  const { n, norm } = config(options, x.length),
    [re, im] = unpack(x, n);
  return spectrum(re, im, norm, true);
}
export function rfft(x: Vector, options: Options = {}) {
  const re = vector(x),
    length = re.length,
    { n, norm } = config(options, length);
  re.length = n;
  if (n > length) re.fill(0, length);
  return spectrum(re, zeros(n), norm, false, Math.floor(n / 2) + 1);
}
export function irfft(x: ComplexVector, options: Options = {}) {
  const { n, norm } = config(options, 2 * (x.length - 1)),
    m = Math.floor(n / 2) + 1,
    [r, s] = unpack(x, n, m);
  s[0] = 0;
  if (n % 2 === 0) s[m - 1] = 0;
  for (let i = m; i < n; i++) {
    r[i] = r[n - i];
    s[i] = -s[n - i];
  }
  const scale = transform(r, s, norm, true);
  for (let i = 0; i < n; i++) r[i] *= scale;
  return r;
}
function columns<T>(rows: readonly ArrayLike<T>[]) {
  check(
    rows.length > 0 &&
      rows[0].length > 0 &&
      rows.every((r) => r.length === rows[0].length),
    "Expected rectangular input",
  );
  return Array.from({ length: rows[0].length }, (_, j) =>
    rows.map((r) => r[j]),
  );
}
type FFT2Options = { s?: readonly [number, number]; norm?: Normalization };
function transform2(
  x: readonly ComplexVector[],
  { s, norm }: FFT2Options,
  fn: typeof fft,
) {
  const byColumn = columns<number | Complex>(x).map((col) =>
    fn(col, { n: s?.[0], norm }),
  );
  return columns(byColumn).map((row) => fn(row, { n: s?.[1], norm }));
}
export function fft2(x: readonly ComplexVector[], options: FFT2Options = {}) {
  return transform2(x, options, fft);
}
export function ifft2(x: readonly ComplexVector[], options: FFT2Options = {}) {
  return transform2(x, options, ifft);
}
export function rfft2(x: readonly Vector[], options: FFT2Options = {}) {
  return fft2(x, options).map((row) =>
    row.slice(0, Math.floor(row.length / 2) + 1),
  );
}
export function irfft2(
  x: readonly ComplexVector[],
  { s, norm }: FFT2Options = {},
) {
  const byColumn = columns<number | Complex>(x).map((col) =>
    ifft(col, { n: s?.[0], norm }),
  );
  return columns(byColumn).map((row) => irfft(row, { n: s?.[1], norm }));
}
export function fftfreq(n: number, d = 1) {
  count(n, "n");
  check(finite(d) !== 0, "Sample spacing must be nonzero");
  return range(n).map((i) => (i < Math.ceil(n / 2) ? i : i - n) / (n * d));
}
export function rfftfreq(n: number, d = 1) {
  count(n, "n");
  check(finite(d) !== 0, "Sample spacing must be nonzero");
  return range(Math.floor(n / 2) + 1).map((i) => i / (n * d));
}
function shift<T>(x: ArrayLike<T>, offset: number) {
  return Array.from(x, (_, i) => x[(i + offset) % x.length]);
}
export function fftshift<T>(x: ArrayLike<T>) {
  return shift(x, Math.ceil(x.length / 2));
}
export function ifftshift<T>(x: ArrayLike<T>) {
  return shift(x, Math.floor(x.length / 2));
}
export function next_fast_len(target: number, real = false) {
  count(target, "target", 0);
  // Return a smooth length using the same prime factors as SciPy's transforms.
  if (target < 2) return target;
  const primes = real ? [2, 3, 5] : [2, 3, 5, 7, 11];
  let best = 2 ** Math.ceil(Math.log2(target));
  function search(i: number, k: number) {
    if (k >= target) {
      best = Math.min(best, k);
      return;
    }
    if (i === primes.length) return;
    for (let x = k; x < best; x *= primes[i]) search(i + 1, x);
  }
  search(0, 1);
  return best;
}
/** Type-II discrete cosine transform via an even extension. */
export function dct(x: Vector, options: Options = {}) {
  const { n, norm } = config(options, x.length),
    [v] = unpack(x, n);
  const spectrum = fft(v.concat(v.slice().reverse()));
  return v.map((_, i) => {
    const angle = (Math.PI * i) / (2 * n),
      z = spectrum[i];
    const scale =
      norm === "backward"
        ? 1
        : norm === "forward"
          ? 1 / (2 * n)
          : 1 / Math.sqrt((i === 0 ? 4 : 2) * n);
    return (z.re * Math.cos(angle) + z.im * Math.sin(angle)) * scale;
  });
}
export function idct(x: Vector, options: Options = {}) {
  const { n, norm } = config(options, x.length),
    [v] = unpack(x, n);
  const spectrum = v.map((w, i) => {
    const angle = (Math.PI * i) / (2 * n);
    const scale =
      norm === "backward"
        ? 1
        : norm === "forward"
          ? 2 * n
          : Math.sqrt((i === 0 ? 4 : 2) * n);
    return { re: scale * w * Math.cos(angle), im: scale * w * Math.sin(angle) };
  });
  spectrum.push({ re: 0, im: 0 });
  return irfft(spectrum, 2 * n).slice(0, n);
}
export function dst(x: Vector, options: Options = {}) {
  const { n, norm } = config(options, x.length),
    [v] = unpack(x, n);
  return dct(
    v.map((w, i) => (i % 2 ? -w : w)),
    { norm },
  ).reverse();
}
export function idst(x: Vector, options: Options = {}) {
  const { n, norm } = config(options, x.length),
    [v] = unpack(x, n);
  return idct(v.reverse(), { norm }).map((w, i) => (i % 2 ? -w : w));
}
