import {
  check,
  clamp,
  finite,
  matrix,
  maxabs,
  norm2,
  range,
  same,
  sum,
  vector,
  zeros,
  type Matrix,
  type Vector,
} from "./core.js";
import { betainc, entr, ndtr, rel_entr } from "./special.js";
import { t, f, chi2 } from "./distributions.js";
export * from "./distributions.js";

export type NanPolicy = "omit" | "raise" | "propagate";
export type Alternative = "less" | "greater" | "two-sided";
type SampleOptions = { nan_policy?: NanPolicy };
type TestOptions = SampleOptions & { alternative?: Alternative };
function sample(x: Vector, policy: NanPolicy = "propagate") {
  const a = Array.from(x);
  check(["omit", "raise", "propagate"].includes(policy), "Invalid nan_policy");
  if (policy === "raise") check(!a.some(Number.isNaN), "Sample contains NaN");
  return policy === "omit" ? a.filter((v) => !Number.isNaN(v)) : a;
}
function paired(x: Vector, y: Vector, policy: NanPolicy = "propagate") {
  same(x.length, y.length);
  if (policy !== "omit") return [sample(x, policy), sample(y, policy)];
  const a: number[] = [], b: number[] = [];
  for (let i = 0; i < x.length; i++) {
    const u = x[i], v = y[i];
    if (Number.isNaN(u) || Number.isNaN(v)) continue;
    a.push(u);
    b.push(v);
  }
  return [a, b];
}
function avg(x: Vector) {
  const total = sum(x);
  if (Number.isFinite(total)) return total / x.length;
  const scale = maxabs(x);
  return (sum(Array.from(x, (v) => v / scale)) / x.length) * scale;
}
function sampleMean(a: number[]) {
  return a.length && a.every((v) => v === a[0]) ? a[0] : avg(a);
}
export function describe(
  x: Vector,
  {
    ddof = 1,
    bias = true,
    nan_policy,
  }: SampleOptions & { ddof?: number; bias?: boolean } = {},
) {
  const a = sample(x, nan_policy);
  check(a.length > 0, "Expected observations");
  const minmax: [number, number] = [
    a.reduce((v, x) => Math.min(v, x)),
    a.reduce((v, x) => Math.max(v, x)),
  ];
  const mean = sampleMean(a);
  const { d, s, n, scale } = centeredSample(a);
  const variance = n > ddof ? ((s / Math.sqrt(n - ddof)) * scale) ** 2 : NaN;
  const z = d.map((v) => (v / s) * Math.sqrt(n));
  let skewness = avg(z.map((v) => v ** 3)),
    kurtosis = avg(z.map((v) => v ** 4)) - 3;
  if (!bias) {
    if (n > 2) skewness *= Math.sqrt(n * (n - 1)) / (n - 2);
    if (n > 3)
      kurtosis = ((n - 1) * ((n + 1) * kurtosis + 6)) / ((n - 2) * (n - 3));
  }
  return { nobs: n, minmax, mean, variance, skewness, kurtosis };
}
export function skew(x: Vector, options?: SampleOptions & { bias?: boolean }) {
  return describe(x, options).skewness;
}
export function kurtosis(
  x: Vector,
  {
    fisher = true,
    ...options
  }: SampleOptions & { bias?: boolean; fisher?: boolean } = {},
) {
  return describe(x, options).kurtosis + (fisher ? 0 : 3);
}
// A shared power of two keeps group differences in the same units without
// rounding adjacent floating-point observations together.
function sampleScale(size: number) {
  return size > 0 && Number.isFinite(size)
    ? 2 ** Math.min(1023, Math.floor(Math.log2(size)))
    : 1;
}
// Reuse the private sample buffer for deviations. Keep the offset separate
// from the origin so even a midpoint between adjacent floats survives.
function shiftedSample(a: number[], scale = sampleScale(maxabs(a))) {
  const n = a.length;
  const origin = a.some((v) => (v < 0) !== (a[0] < 0)) ? 0 : a[0] / scale;
  for (let i = 0; i < n; i++) a[i] = a[i] / scale - origin;
  return { n, scale, origin, offset: sum(a) / n };
}
function centeredSample(a: number[], scale?: number) {
  const shifted = shiftedSample(a, scale);
  const { n, offset } = shifted;
  for (let i = 0; i < n; i++) a[i] -= offset;
  return { ...shifted, d: a, s: norm2(a) };
}
function centeredGroups(samples: number[][]) {
  const scale = sampleScale(
    samples.reduce((size, values) => Math.max(size, maxabs(values)), 0),
  );
  const groups = samples.map((values) => centeredSample(values, scale));
  const first = groups[0];
  return groups.map(({ origin, offset, n, s }) => ({
    mean: sum([origin, -first.origin, offset, -first.offset]),
    n,
    s,
  }));
}
export function sem(
  x: Vector,
  { ddof = 1, nan_policy }: SampleOptions & { ddof?: number } = {},
) {
  const { s, n, scale } = centeredSample(sample(x, nan_policy));
  return n > ddof ? (s / Math.sqrt((n - ddof) * n)) * scale : NaN;
}
export function zscore(
  x: Vector,
  { ddof = 0, nan_policy }: SampleOptions & { ddof?: number } = {},
) {
  const { origin, offset, s, n, scale } = centeredSample(sample(x, nan_policy));
  const std = n > ddof ? s / Math.sqrt(n - ddof) : NaN;
  return Array.from(x, (v) => (v / scale - origin - offset) / std);
}
export function gmean(x: Vector, options: SampleOptions = {}) {
  const a = sample(x, options.nan_policy);
  if (a.includes(0) && a.every((v) => v >= 0)) return 0;
  return Math.exp(avg(a.map(Math.log)));
}
export function hmean(x: Vector, options: SampleOptions = {}) {
  const a = sample(x, options.nan_policy);
  if (a.some((v) => v < 0 || Number.isNaN(v))) return NaN;
  return a.includes(0) ? 0 : 1 / avg(a.map((v) => 1 / v));
}
function sorted(a: number[]) {
  return a.sort((x, y) => x - y);
}
function percentile(a: number[], q: number) {
  check(q >= 0 && q <= 1, "Quantile outside [0, 1]");
  if (a.some(Number.isNaN)) return NaN;
  const p = q * (a.length - 1),
    i = Math.floor(p),
    t = p - i;
  return a[i] * (1 - t) + a[Math.ceil(p)] * t;
}
export function iqr(
  x: Vector,
  {
    rng = [25, 75],
    nan_policy,
  }: SampleOptions & { rng?: readonly [number, number] } = {},
) {
  const a = sorted(sample(x, nan_policy));
  return Math.abs(percentile(a, rng[0] / 100) - percentile(a, rng[1] / 100));
}
export function median_abs_deviation(
  x: Vector,
  { scale = 1, nan_policy }: SampleOptions & { scale?: number | "normal" } = {},
) {
  const a = sorted(sample(x, nan_policy)),
    med = percentile(a, 0.5);
  return (
    percentile(sorted(a.map((v) => Math.abs(v - med))), 0.5) /
    (scale === "normal" ? 0.6744897501960817 : scale)
  );
}
export function trim_mean(x: Vector, proportiontocut: number) {
  check(
    proportiontocut >= 0 && proportiontocut <= 0.5,
    "Expected trimming proportion in [0, 0.5]",
  );
  const n = Math.floor(proportiontocut * x.length);
  if (2 * n === x.length) return NaN;
  let kept = x;
  if (n > 0) {
    const values = Float64Array.from(x);
    // Propagate missing observations even when sorting would trim them.
    if (values.includes(NaN)) return NaN;
    values.sort();
    kept = values.subarray(n, values.length - n);
  }
  const total = sum(kept);
  if (Number.isFinite(total)) return total / kept.length;
  // Distinguish retained infinities from overflow of finite observations.
  let positive = false, negative = false;
  for (let i = 0; i < kept.length; i++) {
    const v = kept[i];
    if (Number.isNaN(v)) return NaN;
    if (v === Infinity) positive = true;
    if (v === -Infinity) negative = true;
  }
  if (positive && negative) return NaN;
  if (positive) return Infinity;
  if (negative) return -Infinity;
  return avg(kept);
}
export function rankdata(
  x: Vector,
  {
    method = "average",
    nan_policy,
  }: SampleOptions & {
    method?: "average" | "min" | "max" | "dense" | "ordinal";
  } = {},
) {
  check(
    ["average", "min", "max", "dense", "ordinal"].includes(method),
    "Invalid ranking method",
  );
  const a = Array.from(x),
    out = zeros(x.length).fill(NaN);
  if (sample(a, nan_policy).some(Number.isNaN)) return out;
  const order = range(a.length)
    .filter((i) => !Number.isNaN(a[i]))
    .sort((i, j) => a[i] - a[j]);
  let dense = 0;
  for (let i = 0; i < order.length;) {
    let j = i + 1;
    while (j < order.length && a[order[i]] === a[order[j]]) j++;
    dense++;
    for (let k = i; k < j; k++)
      out[order[k]] =
        method === "ordinal"
          ? k + 1
          : method === "dense"
            ? dense
            : method === "min"
              ? i + 1
              : method === "max"
                ? j
                : (i + 1 + j) / 2;
    i = j;
  }
  return out;
}
export function mode(x: Vector, options: SampleOptions = {}) {
  const a = sample(x, options.nan_policy),
    freq = new Map<number, number>();
  for (const v of a) freq.set(v, (freq.get(v) ?? 0) + 1);
  let mode = NaN,
    count = 0;
  for (const [v, n] of freq)
    // Numeric ties choose the smallest value, with NaN ordered last.
    if (n > count || (n === count && (Number.isNaN(mode) || v < mode))) {
      count = n;
      mode = v;
    }
  return { mode, count };
}
export function entropy(pk: Vector, qk?: Vector, { base = Math.E } = {}) {
  check(base > 0 && base !== 1, "Invalid logarithm base");
  const p = vector(pk),
    s = sum(p);
  let terms: number[];
  if (qk) {
    const q = vector(qk),
      r = sum(q);
    same(p.length, q.length);
    terms = p.map((v, i) => rel_entr(v / s, q[i] / r));
  } else terms = p.map((v) => entr(v / s));
  return (
    (terms.some((v) => !Number.isFinite(v))
      ? terms.reduce((x, y) => x + y, 0)
      : sum(terms)) / Math.log(base)
  );
}
function probability(
  stat: number,
  df: number,
  alternative: Alternative = "two-sided",
) {
  check(
    ["less", "greater", "two-sided"].includes(alternative),
    "Unknown alternative",
  );
  if (alternative === "greater") return t.sf(stat, df);
  if (alternative === "less") return t.cdf(stat, df);
  return Math.min(1, 2 * t.sf(Math.abs(stat), df));
}
function tResult(statistic: number, df: number, alternative?: Alternative) {
  return { statistic, pvalue: probability(statistic, df, alternative), df };
}
export function ttest_1samp(
  x: Vector,
  popmean: number,
  { alternative, nan_policy }: TestOptions = {},
) {
  const values = sample(x, nan_policy);
  const scale = sampleScale(Math.max(maxabs(values), Math.abs(popmean)));
  const { n, s, origin, offset } = centeredSample(values, scale);
  const difference = sum([origin, -popmean / scale, offset]);
  return tResult(difference / (s / Math.sqrt(n * (n - 1))), n - 1, alternative);
}
export function ttest_rel(x: Vector, y: Vector, options: TestOptions = {}) {
  same(x.length, y.length);
  const differences = Array.from(x, (v, i) => v - y[i]);
  // Opposite finite endpoints can have an unrepresentable difference.
  if (
    differences.some(
      (d, i) =>
        !Number.isFinite(d) && Number.isFinite(x[i]) && Number.isFinite(y[i]),
    )
  ) {
    for (let i = 0; i < x.length; i++) differences[i] = x[i] / 2 - y[i] / 2;
  }
  return ttest_1samp(differences, 0, options);
}
export function ttest_ind(
  x: Vector,
  y: Vector,
  {
    equal_var = true,
    alternative,
    nan_policy,
  }: TestOptions & { equal_var?: boolean } = {},
) {
  const [a, b] = centeredGroups([sample(x, nan_policy), sample(y, nan_policy)]);
  let df = a.n + b.n - 2,
    se: number;
  if (equal_var)
    se = Math.hypot(a.s, b.s) * Math.sqrt((1 / a.n + 1 / b.n) / df);
  else {
    const sx = a.s / Math.sqrt(a.n * (a.n - 1)),
      sy = b.s / Math.sqrt(b.n * (b.n - 1));
    se = Math.hypot(sx, sy);
    // Welch's formula is homogeneous. Normalize before the fourth powers.
    df = 1 / ((sx / se) ** 4 / (a.n - 1) + (sy / se) ** 4 / (b.n - 1));
    if (Number.isNaN(df)) df = 1;
  }
  return tResult((a.mean - b.mean) / se, df, alternative);
}
function correlation(x: number[], y: number[]) {
  const a = centeredSample(x), b = centeredSample(y);
  let r = 0;
  for (let i = 0; i < a.n; i++) r += (a.d[i] / a.s) * (b.d[i] / b.s);
  return clamp(r, -1, 1);
}
export function pearsonr(
  x: Vector,
  y: Vector,
  { alternative = "two-sided", nan_policy }: TestOptions = {},
) {
  const [a, b] = paired(x, y, nan_policy),
    n = a.length;
  check(n >= 2, "At least two paired observations required");
  check(
    ["less", "greater", "two-sided"].includes(alternative),
    "Unknown alternative",
  );
  let statistic = correlation(a, b);
  if (n === 2) statistic = Math.round(statistic);
  const shape = (n - 2) / 2;
  const z =
    alternative === "less"
      ? -statistic
      : alternative === "greater"
        ? statistic
        : Math.abs(statistic);
  const pvalue = Number.isNaN(z)
    ? NaN
    : n === 2
      ? alternative === "two-sided"
        ? 1
        : 0.5
      : Math.min(
          1,
          (alternative === "two-sided" ? 2 : 1) *
            betainc(shape, shape, (1 - z) / 2),
        );
  return { statistic, pvalue };
}
export function spearmanr(
  x: Vector,
  y: Vector,
  { alternative, nan_policy }: TestOptions = {},
) {
  const [a, b] = paired(x, y, nan_policy);
  const r = correlation(rankdata(a), rankdata(b)),
    df = a.length - 2;
  return {
    statistic: r,
    pvalue: probability(
      r * Math.sqrt(df / ((1 - r) * (1 + r))),
      df,
      alternative,
    ),
  };
}
export function linregress(
  x: Vector,
  y: Vector,
  { alternative, nan_policy }: TestOptions = {},
) {
  const [u, v] = paired(x, y, nan_policy),
    a = shiftedSample(u),
    b = shiftedSample(v);
  let xx = 0, yy = 0, xy = 0;
  for (let i = 0; i < a.n; i++) {
    const dx = u[i] - a.offset, dy = v[i] - b.offset;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  check(a.n >= 2 && xx !== 0, "Regression requires two distinct x values");
  const rvalue = clamp(xy / Math.sqrt(xx * yy), -1, 1);
  const slope = xy / xx, df = a.n - 2;
  // Subtract the trend before centering to retain small residuals even when
  // the correlation rounds to 1.
  for (let i = 0; i < a.n; i++) v[i] -= slope * u[i];
  const residualMean = sum(v) / a.n;
  const intercept = sum([b.origin, -slope * a.origin, residualMean]);
  for (let i = 0; i < a.n; i++) v[i] -= residualMean;
  const stderr =
    df === 0 ? 0 : yy === 0 ? NaN : norm2(v) / Math.sqrt(df * xx);
  function slopeUnits(value: number) {
    const ratio = b.scale / a.scale;
    if (ratio === Infinity) return (value * b.scale) / a.scale;
    if (ratio < 2 ** -1022) return (value / a.scale) * b.scale;
    return value * ratio;
  }
  const pvalue =
    df === 0
      ? +(yy === 0)
      : probability(
          stderr === 0
            ? rvalue * Math.sqrt(df / (2e-20))
            : slope / stderr,
          df,
          alternative,
        );
  return {
    slope: slopeUnits(slope),
    intercept: intercept * b.scale,
    rvalue,
    pvalue,
    stderr: slopeUnits(stderr),
    intercept_stderr:
      stderr * Math.hypot(a.origin + a.offset, Math.sqrt(xx / a.n)) * b.scale,
  };
}
export function f_oneway(...samples: Vector[]) {
  check(samples.length >= 2, "Expected at least two groups");
  const groups = centeredGroups(samples.map((x) => vector(x)));
  const n = sum(groups.map((g) => g.n)),
    mean = sum(groups.map((g) => g.n * g.mean)) / n,
    k = groups.length;
  const between = sum(groups.map((g) => g.n * (g.mean - mean) ** 2)),
    within = sum(groups.map((g) => g.s ** 2));
  const statistic = between / (k - 1) / (within / (n - k));
  return { statistic, pvalue: f.sf(statistic, k - 1, n - k) };
}
export function chisquare(f_obs: Vector, f_exp?: Vector, { ddof = 0 } = {}) {
  const obs = vector(f_obs),
    expected = f_exp ? vector(f_exp) : zeros(obs.length).fill(avg(obs));
  same(obs.length, expected.length);
  check(
    obs.every((x) => x >= 0) && expected.every((x) => x > 0),
    "Expected positive frequencies and nonnegative observations",
  );
  check(
    Math.abs(sum(obs) - sum(expected)) <= 1.5e-8 * sum(expected),
    "Frequency totals must agree",
  );
  const statistic = sum(
    obs.map((v, i) => (v - expected[i]) ** 2 / expected[i]),
  );
  return { statistic, pvalue: chi2.sf(statistic, obs.length - 1 - ddof) };
}
export function chi2_contingency(observed: Matrix, { correction = true } = {}) {
  const a = matrix(observed),
    rows = a.map(sum),
    total = sum(rows),
    cols = a[0].map((_, j) => sum(a.map((r) => r[j])));
  check(
    total > 0 && a.every((r) => r.every((v) => v >= 0)),
    "Expected nonnegative counts and a positive total",
  );
  const dof = (a.length - 1) * (cols.length - 1),
    expected = rows.map((r) => cols.map((c) => (r * c) / total));
  const statistic = sum(
    a.map((r, i) =>
      sum(
        r.map((v, j) => {
          const e = expected[i][j];
          check(e > 0, "Empty row or column");
          return (
            Math.max(
              0,
              Math.abs(v - e) - (correction && dof === 1 ? 0.5 : 0),
            ) **
              2 /
            e
          );
        }),
      ),
    ),
  );
  return {
    statistic,
    pvalue: dof ? chi2.sf(statistic, dof) : 1,
    dof,
    expected_freq: expected,
  };
}
export function gaussian_kde(
  dataset: Vector,
  { bw_method = "scott" }: { bw_method?: number | "scott" | "silverman" } = {},
) {
  const data = vector(dataset, "dataset", 2);
  const factor =
    typeof bw_method === "number"
      ? bw_method
      : (data.length * (bw_method === "silverman" ? 0.75 : 1)) ** -0.2;
  const { s, scale } = centeredSample(data.slice());
  const h = finite(factor) * (s / Math.sqrt(data.length - 1)) * scale;
  check(h > 0, "Kernel bandwidth must be positive");
  const pdf = (x: number) =>
    sum(data.map((v) => Math.exp(-0.5 * ((x - v) / h) ** 2))) /
    (data.length * h * Math.sqrt(2 * Math.PI));
  return { factor, pdf, evaluate: (points: Vector) => Array.from(points, pdf) };
}

// Coefficients of the Gaussian binomial count rank allocations at each U.
function exactRankTail(m: number, n: number, k: number): number {
  if (k < 0) return 0;
  if (k >= m * n) return 1;
  if (k > (m * n) / 2) return 1 - exactRankTail(m, n, m * n - 1 - k);
  const counts = Array<bigint>(k + 1).fill(0n);
  counts[0] = 1n;
  let total = 1n;
  for (let i = 1; i <= m; i++) {
    for (let j = i; j <= k; j++) counts[j] += counts[j - i];
    for (let j = k; j >= n + i; j--) counts[j] -= counts[j - n - i];
    total = (total * BigInt(n + i)) / BigInt(i);
  }
  const tail = counts.reduce((a, b) => a + b, 0n);
  const shift = Math.max(0, total.toString(2).length - 1000);
  return Number(tail >> BigInt(shift)) / Number(total >> BigInt(shift));
}
export interface MannWhitneyOptions extends TestOptions {
  method?: "auto" | "exact" | "asymptotic";
  use_continuity?: boolean;
}
export function mannwhitneyu(
  x: Vector,
  y: Vector,
  {
    alternative = "two-sided",
    method = "auto",
    use_continuity = true,
    nan_policy,
  }: MannWhitneyOptions = {},
) {
  const a = sample(x, nan_policy),
    b = sample(y, nan_policy),
    m = a.length,
    n = b.length;
  check(
    ["auto", "exact", "asymptotic"].includes(method),
    "Unknown Mann–Whitney method",
  );
  check(
    ["two-sided", "less", "greater"].includes(alternative),
    "Invalid alternative",
  );
  if (!m || !n || a.some(Number.isNaN) || b.some(Number.isNaN))
    return { statistic: NaN, pvalue: NaN };
  const all = a.concat(b),
    ranks = rankdata(all);
  const statistic = sum(ranks.slice(0, m)) - (m * (m + 1)) / 2;
  const freq = new Map<number, number>();
  for (const v of all) freq.set(v, (freq.get(v) ?? 0) + 1);
  const ties = sum(Array.from(freq.values(), (v) => v ** 3 - v));
  const u =
    alternative === "less"
      ? m * n - statistic
      : alternative === "greater"
        ? statistic
        : Math.max(statistic, m * n - statistic);
  const exact =
    method === "exact" || (method === "auto" && !ties && Math.min(m, n) <= 8);
  let tail: number;
  if (exact)
    tail = exactRankTail(Math.min(m, n), Math.max(m, n), m * n - Math.floor(u));
  else {
    const size = m + n,
      sd = Math.sqrt(((m * n) / 12) * (size + 1 - ties / (size * (size - 1))));
    tail =
      sd === 0
        ? NaN
        : ndtr(((m * n) / 2 - u + (use_continuity ? 0.5 : 0)) / sd);
  }
  return {
    statistic,
    pvalue: Math.min(1, tail * (alternative === "two-sided" ? 2 : 1)),
  };
}
