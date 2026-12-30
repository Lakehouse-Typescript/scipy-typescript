import {
  check,
  count,
  dot,
  positive,
  range,
  same,
  sum,
  vector,
  zeros,
  type Vector,
} from "./core.js";
import { rfft, irfft, rfftfreq, type Complex } from "./fft.js";
import { pinv, solve } from "./linalg.js";
import { get_window, type WindowName } from "./signal/windows.js";
export * as windows from "./signal/windows.js";
export { get_window, type WindowName };
export * from "./signal/peaks.js";
export type ConvolutionMode = "full" | "valid" | "same";
function crop(x: number[], n: number, m: number, mode: ConvolutionMode) {
  if (mode === "full") return x;
  check(mode === "valid" || mode === "same", "Unknown convolution mode");
  const size = mode === "valid" ? Math.abs(n - m) + 1 : n,
    start = Math.floor((x.length - size) / 2);
  return x.slice(start, start + size);
}
export function fftconvolve(
  x: Vector,
  y: Vector,
  mode: ConvolutionMode = "full",
) {
  const n = x.length + y.length - 1,
    size = 2 ** Math.ceil(Math.log2(n)),
    a = rfft(x, size),
    b = rfft(y, size);
  const c = a.map(({ re, im }, i) => ({
    re: re * b[i].re - im * b[i].im,
    im: re * b[i].im + im * b[i].re,
  }));
  return crop(irfft(c, size).slice(0, n), x.length, y.length, mode);
}
export function convolve(
  x: Vector,
  y: Vector,
  mode: ConvolutionMode = "full",
  method: "direct" | "fft" | "auto" = "auto",
) {
  if (
    method === "fft" ||
    (method === "auto" &&
      x.length * y.length > 1e6 &&
      Math.min(x.length, y.length) > 64)
  )
    return fftconvolve(x, y, mode);
  check(method === "direct" || method === "auto", "Invalid convolution method");
  const a = vector(x),
    b = vector(y),
    out = zeros(a.length + b.length - 1);
  for (let i = 0; i < a.length; i++)
    for (let j = 0; j < b.length; j++) out[i + j] += a[i] * b[j];
  return crop(out, a.length, b.length, mode);
}
export function correlate(
  x: Vector,
  y: Vector,
  mode: ConvolutionMode = "full",
  method: "direct" | "fft" | "auto" = "auto",
) {
  return convolve(x, vector(y).reverse(), mode, method);
}
export function correlation_lags(
  n: number,
  m: number,
  mode: ConvolutionMode = "full",
) {
  count(n, "n");
  count(m, "m");
  const lags = range(n + m - 1).map((i) => i - m + 1);
  if (mode === "same") {
    const start = Math.floor(lags.length / 2) - Math.floor(n / 2);
    return lags.slice(start, start + n);
  }
  return crop(lags, n, m, mode);
}
export function detrend(x: Vector, type: "constant" | "linear" = "linear") {
  const a = vector(x),
    center = (a.length - 1) / 2,
    mean = sum(a) / a.length;
  check(
    type === "constant" || type === "linear",
    "Expected constant or linear detrending",
  );
  const slope =
    type === "linear" && a.length > 1
      ? (sum(a.map((v, i) => (v - mean) * (i - center))) * 12) /
        (a.length * (a.length ** 2 - 1))
      : 0;
  return a.map((v, i) => v - mean - slope * (i - center));
}
export function medfilt(x: Vector, kernel_size = 3) {
  const a = vector(x),
    radius = Math.floor(count(kernel_size, "kernel_size") / 2);
  check(kernel_size % 2 === 1, "Expected odd kernel size");
  return a.map(
    (_, i) =>
      range(kernel_size)
        .map((k) => a[i + k - radius] ?? 0)
        .sort((x, y) => x - y)[radius],
  );
}
export function savgol_coeffs(
  window_length: number,
  polyorder: number,
  {
    deriv = 0,
    delta = 1,
    pos = (window_length - 1) / 2,
    use = "conv",
  }: {
    deriv?: number;
    delta?: number;
    pos?: number;
    use?: "conv" | "dot";
  } = {},
) {
  count(window_length, "window_length");
  count(polyorder, "polyorder", 0);
  count(deriv, "deriv", 0);
  positive(delta, "delta");
  check(
    polyorder < window_length && pos >= 0 && pos < window_length,
    "Invalid Savitzky–Golay window or polynomial order",
  );
  if (deriv > polyorder) return zeros(window_length);
  const scale = Math.max(1, window_length - 1),
    basis = range(window_length).map((i) =>
      range(polyorder + 1).map((j) => ((i - pos) / scale) ** j),
    );
  let multiplier = 1;
  for (let i = 1; i <= deriv; i++) multiplier *= i / (scale * delta);
  const coeffs = pinv(basis)[deriv].map((v) => v * multiplier);
  return use === "conv" ? coeffs.reverse() : coeffs;
}
export function savgol_filter(
  x: Vector,
  window_length: number,
  polyorder: number,
  { deriv = 0, delta = 1 } = {},
) {
  const a = vector(x);
  check(
    window_length <= a.length && window_length % 2 === 1,
    "Use an odd window that fits the signal",
  );
  const mid = (window_length - 1) / 2,
    weights = (pos: number) =>
      savgol_coeffs(window_length, polyorder, {
        deriv,
        delta,
        pos,
        use: "dot",
      });
  const central = weights(mid);
  return a.map((_, i) => {
    const start = Math.max(0, Math.min(i - mid, a.length - window_length));
    const w = i - start === mid ? central : weights(i - start);
    let value = 0;
    for (let j = 0; j < w.length; j++) value += w[j] * a[start + j];
    return value;
  });
}

function normalize(b: Vector, a: Vector) {
  const num = vector(b),
    den = vector(a),
    n = Math.max(num.length, den.length);
  check(den[0] !== 0, "Leading denominator coefficient must be nonzero");
  const coefficients = (v: number[]) =>
    range(n).map((i) => (v[i] ?? 0) / den[0]);
  return { b: coefficients(num), a: coefficients(den), n: n - 1 };
}
export function lfilter(b: Vector, a: Vector, x: Vector): number[];
export function lfilter(
  b: Vector,
  a: Vector,
  x: Vector,
  zi: Vector,
): [y: number[], zf: number[]];
export function lfilter(
  b: Vector,
  a: Vector,
  x: Vector,
  zi?: Vector,
): number[] | [number[], number[]] {
  const c = normalize(b, a),
    z = zi ? vector(zi, "zi", 0) : zeros(c.n);
  same(z.length, c.n, "Incorrect filter state size");
  const y = vector(x).map((v) => {
    const out = v * c.b[0] + (z[0] ?? 0);
    for (let i = 0; i < c.n; i++)
      z[i] = (z[i + 1] ?? 0) + c.b[i + 1] * v - c.a[i + 1] * out;
    return out;
  });
  return zi ? [y, z] : y;
}
export function lfilter_zi(b: Vector, a: Vector) {
  const c = normalize(b, a);
  if (c.n === 0) return [];
  const m = range(c.n).map((i) =>
    range(c.n).map(
      (j) => +(i === j) - +(j === i + 1) + (j === 0 ? c.a[i + 1] : 0),
    ),
  );
  return solve(
    m,
    range(c.n).map((i) => c.b[i + 1] - c.a[i + 1] * c.b[0]),
  );
}
export function filtfilt(
  b: Vector,
  a: Vector,
  x: Vector,
  { padlen = 3 * Math.max(a.length, b.length) } = {},
) {
  const v = vector(x),
    n = v.length;
  check(count(padlen, "padlen", 0) < n, "Signal must exceed padlen");
  const extended = [
    ...range(padlen).map((i) => 2 * v[0] - v[padlen - i]),
    ...v,
    ...range(padlen).map((i) => 2 * v[n - 1] - v[n - 2 - i]),
  ];
  const zi = lfilter_zi(b, a);
  const pass = (signal: number[]) =>
    lfilter(
      b,
      a,
      signal,
      zi.map((z) => z * signal[0]),
    )[0].reverse();
  return pass(pass(extended)).slice(padlen, padlen + n);
}
/** Digital Butterworth low-pass and high-pass coefficients via a bilinear transform. */
export function butter(
  order: number,
  wn: number,
  {
    btype = "low",
    fs = 2,
  }: { btype?: "low" | "high" | "lowpass" | "highpass"; fs?: number } = {},
): [b: number[], a: number[]] {
  count(order, "order");
  positive(fs, "fs");
  check(wn > 0 && wn < fs / 2, "Cutoff must lie between zero and Nyquist");
  check(
    ["low", "high", "lowpass", "highpass"].includes(btype),
    "Unknown filter type",
  );
  const high = btype.startsWith("high"),
    k = Math.tan((Math.PI * wn) / fs);
  let a = [1],
    b = [1];
  for (let j = 0; j < Math.floor(order / 2); j++) {
    const s = 2 * k * Math.sin((Math.PI * (2 * j + 1)) / (2 * order)),
      d = 1 + s + k * k;
    const factor = (high ? 1 : k * k) / d;
    b = convolve(b, [factor, high ? -2 * factor : 2 * factor, factor]);
    a = convolve(a, [1, (2 * (k * k - 1)) / d, (1 - s + k * k) / d]);
  }
  if (order % 2) {
    const factor = (high ? 1 : k) / (1 + k);
    b = convolve(b, [factor, high ? -factor : factor]);
    a = convolve(a, [1, (k - 1) / (k + 1)]);
  }
  return [b, a];
}
export function firwin(
  numtaps: number,
  cutoff: number,
  {
    window = "hamming",
    pass_zero = true,
    fs = 2,
    scale = true,
  }: {
    window?: WindowName;
    pass_zero?: boolean;
    fs?: number;
    scale?: boolean;
  } = {},
) {
  count(numtaps, "numtaps");
  positive(fs, "fs");
  const f = (2 * cutoff) / fs;
  check(
    f > 0 && f < 1 && (pass_zero || numtaps % 2 === 1),
    "Invalid cutoff or high-pass filter length",
  );
  const w = get_window(window, numtaps, false),
    mid = (numtaps - 1) / 2;
  const h = w.map((v, i) => {
    const x = i - mid,
      low = x === 0 ? f : Math.sin(Math.PI * x * f) / (Math.PI * x);
    return v * (pass_zero ? low : +(x === 0) - low);
  });
  const gain = scale
    ? sum(h.map((v, i) => v * (pass_zero ? 1 : Math.cos(Math.PI * (i - mid)))))
    : 1;
  return h.map((v) => v / gain);
}
export function freqz(
  b: Vector,
  a: Vector = [1],
  {
    worN = 512,
    fs = 2 * Math.PI,
    whole = false,
  }: { worN?: number | Vector; fs?: number; whole?: boolean } = {},
): [w: number[], h: Complex[]] {
  const num = vector(b),
    den = vector(a);
  positive(fs, "fs");
  const w =
    typeof worN === "number"
      ? range(count(worN, "worN")).map(
          (i) => (i * fs) / (worN * (whole ? 1 : 2)),
        )
      : vector(worN);
  const h = w.map((f) => {
    const theta = (2 * Math.PI * f) / fs;
    const evalPoly = (v: number[]) => [
      sum(v.map((x, j) => x * Math.cos(j * theta))),
      -sum(v.map((x, j) => x * Math.sin(j * theta))),
    ];
    const [p, q] = evalPoly(num),
      [r, s] = evalPoly(den),
      d = r * r + s * s;
    return { re: (p * r + q * s) / d, im: (q * r - p * s) / d };
  });
  return [w, h];
}

export interface SpectrumOptions {
  fs?: number;
  window?: WindowName | Vector;
  nfft?: number;
  detrend?: "constant" | "linear" | false;
  scaling?: "density" | "spectrum";
}
export interface WelchOptions extends SpectrumOptions {
  nperseg?: number;
  noverlap?: number;
}
export function welch(
  x: Vector,
  options: WelchOptions = {},
): [frequencies: number[], power: number[]] {
  const a = vector(x),
    {
      fs = 1,
      window = "hann",
      detrend: trend = "constant",
      scaling = "density",
    } = options;
  const size = Math.min(
    a.length,
    count(
      options.nperseg ?? (typeof window === "string" ? 256 : window.length),
      "nperseg",
    ),
  );
  const { nfft = size, noverlap = Math.floor(size / 2) } = options;
  positive(fs, "fs");
  count(nfft, "nfft", size);
  count(noverlap, "noverlap", 0);
  check(noverlap < size, "Overlap must be shorter than a segment");
  check(
    scaling === "density" || scaling === "spectrum",
    "Unknown power scaling",
  );
  const w =
    typeof window === "string" ? get_window(window, size) : vector(window);
  same(size, w.length);
  const divisor = scaling === "density" ? fs * dot(w, w) : sum(w) ** 2;
  check(divisor > 0, "Window must have positive normalization");
  const freq = rfftfreq(nfft, 1 / fs),
    power = zeros(freq.length);
  let segments = 0;
  for (let start = 0; start + size <= a.length; start += size - noverlap) {
    const segment = a.slice(start, start + size),
      y = trend === false ? segment : detrend(segment, trend);
    rfft(
      y.map((v, i) => v * w[i]),
      nfft,
    ).forEach(({ re, im }, i) => (power[i] += re * re + im * im));
    segments++;
  }
  return [
    freq,
    power.map(
      (v, i) =>
        (v * (i === 0 || 2 * i === nfft ? 1 : 2)) / (segments * divisor),
    ),
  ];
}
export function periodogram(
  x: Vector,
  options: SpectrumOptions = {},
): [number[], number[]] {
  const a = vector(x).slice(0, options.nfft ?? x.length);
  return welch(a, {
    window: "boxcar",
    ...options,
    nperseg: a.length,
    noverlap: 0,
  });
}
