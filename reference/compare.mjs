import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import {
  linalg,
  sparse,
  special,
  stats,
  integrate,
  differentiate,
  optimize,
  interpolate,
  fft,
  signal,
  spatial,
  cluster,
  ndimage,
  io,
  constants,
} from "scipy-typescript";

function evaluate(
  seed,
  {
    x,
    y,
    z,
    t,
    a,
    b,
    p,
    data,
    image,
    kernel,
    u,
    shape,
    rate,
    time,
    query,
    mode,
    market,
  },
) {
  const out = {};
  const csr = sparse.csr_matrix(p),
    d = sparse.csr_matrix(data);
  out["linalg.expm"] = linalg.expm(a);
  out["linalg.solve"] = linalg.solve(a, b);
  out["linalg.det"] = linalg.det(a);
  out["linalg.inv"] = linalg.inv(a);
  out["linalg.cholesky"] = linalg.cholesky(p);
  out["linalg.eigvalsh"] = linalg.eigvalsh(p);
  out["linalg.svdvals"] = linalg.svdvals(data);
  out["linalg.pinv"] = linalg.pinv(data);
  out["linalg.lstsq"] = linalg.lstsq(data, y)[0];
  out["linalg.qr"] = linalg
    .qr(data, { mode: "economic" })[1]
    .map((r) => r.map(Math.abs));
  out["linalg.norm"] = linalg.norm(data, 2);
  out["sparse.solve"] = sparse.linalg.spsolve(csr, b);
  const [solution, info] = sparse.linalg.cg(csr, b, { rtol: 1e-11 });
  if (info !== 0) throw Error("cg failed");
  out["sparse.cg"] = solution;
  out["sparse.gram"] = d.T.dot(d).toarray();
  out["special.gamma"] = special.gamma(shape);
  out["special.gammaln"] = special.gammaln(shape);
  out["special.digamma"] = special.digamma(-shape);
  out["special.betainc"] = special.betainc(shape, 15, u);
  out["special.betaincc"] = special.betaincc(shape, 15, u);
  out["special.betaln"] = special.betaln(shape, shape + 3);
  out["special.gammainc"] = special.gammainc(shape, 30 * u);
  out["special.gammaincc"] = special.gammaincc(shape, 30 * u);
  out["special.log_ndtr"] = special.log_ndtr(-shape);
  out["special.ndtri_exp"] = special.ndtri_exp(-shape * shape);
  out["special.erfcx"] = special.erfcx(shape);
  out["special.softmax"] = special.softmax(y.map((v) => 30 * v));
  for (const [name, params] of Object.entries({
    norm: [],
    t: [shape],
    chi2: [shape],
    gamma: [shape],
    beta: [shape, rate],
    f: [shape, 12],
  })) {
    const dist = stats[name];
    out["stats." + name] = [
      dist.ppf(u, ...params),
      dist.pdf(rate, ...params),
      dist.sf(rate, ...params),
      dist.cdf(rate, ...params),
    ];
  }
  out["stats.binom"] = [
    stats.binom.pmf(5, x.length, u),
    stats.binom.cdf(5, x.length, u),
    stats.binom.ppf(u, x.length, 0.65),
  ];
  out["stats.poisson"] = [
    stats.poisson.pmf(5, shape),
    stats.poisson.cdf(5, shape),
    stats.poisson.ppf(u, shape),
  ];
  out["stats.describe"] = stats.describe(y, { bias: false });
  out["stats.entropy"] = stats.entropy(y.map(Math.abs), z.map(Math.abs));
  out["stats.linregress"] = stats.linregress(x, y);
  const pair = ({ statistic, pvalue }) => [statistic, pvalue];
  out["stats.pearsonr"] = pair(stats.pearsonr(y, z));
  out["stats.spearmanr"] = pair(stats.spearmanr(y.map(Math.round), z));
  out["stats.ttest_ind"] = pair(stats.ttest_ind(y, z, { equal_var: false }));
  out["stats.ttest_rel"] = pair(stats.ttest_rel(y, z));
  out["stats.f_oneway"] = pair(stats.f_oneway(x, y, z));
  out["stats.mannwhitneyu"] = pair(
    stats.mannwhitneyu(y.slice(0, 4), z.slice(0, 5)),
  );
  out["stats.mannwhitneyu.ties"] = pair(
    stats.mannwhitneyu(y.map(Math.round), z.map(Math.round), {
      alternative: "greater",
    }),
  );
  out["stats.kde"] = stats.gaussian_kde(y).evaluate(z);
  out["integrate.trapezoid"] = integrate.trapezoid(y, x);
  out["integrate.simpson"] = integrate.simpson(y, x);
  out["integrate.cumulative_simpson"] = integrate.cumulative_simpson(y, {
    x,
    initial: 0,
  });
  out["integrate.quad"] = integrate.quad((q) => Math.cos(rate * q * q), 0, 4, {
    epsabs: 1e-12,
    epsrel: 1e-12,
  })[0];
  const result = integrate.solve_ivp(
    (_, s) => [s[1], -rate * s[0] - 0.15 * s[1]],
    [0, 3],
    [1, 0],
    { t_eval: time, rtol: 1e-11, atol: 1e-13 },
  );
  if (!result.success) throw Error(result.message);
  out["integrate.solve_ivp"] = result.y;
  out["differentiate.derivative"] = differentiate.derivative(Math.sin, rate).df;
  out["optimize.assignment"] = optimize.linear_sum_assignment(data, {
    maximize: seed % 2 === 1,
  });
  out["optimize.brentq"] = optimize.brentq((q) => q ** 3 + rate * q - 3, 0, 3);
  out["optimize.minimize_scalar"] = optimize.minimize_scalar(
    (q) => (q - rate) ** 2 + q ** 4,
    { bounds: [0, 4], tol: 1e-10 },
  ).x;
  const ls = optimize.least_squares(
    (q) => linalg.matvec(data, q).map((v, i) => v - y[i]),
    b.map(() => 0),
    { jac: () => data, ftol: 1e-14, gtol: 1e-12, xtol: 1e-12 },
  );
  if (!ls.success) throw Error(ls.message);
  out["optimize.lstsq"] = ls.x;
  for (const name of [
    "CubicSpline",
    "PchipInterpolator",
    "Akima1DInterpolator",
  ]) {
    const curve = new interpolate[name](x, y);
    out["interpolate." + name] = [
      curve.evaluate(t),
      curve.evaluate(t, 1),
      curve.integrate(x[0], x.at(-1)),
    ];
  }
  out["interpolate.natural"] = new interpolate.CubicSpline(x, y, {
    bc_type: "natural",
  }).evaluate(t);
  out["interpolate.interp1d"] = interpolate.interp1d(x, y)(t);
  out["fft.fft"] = fft.fft(
    y.map((re, i) => ({ re, im: z[i] })),
    { norm: "ortho" },
  );
  out["fft.rfft"] = fft.rfft(y);
  out["fft.fft2"] = fft.fft2(image);
  out["fft.dct"] = fft.dct(y, { norm: "ortho" });
  out["fft.dst"] = fft.dst(y);
  out["signal.fftconvolve"] = signal.fftconvolve(y, z.slice(0, 5), "same");
  out["signal.correlate"] = signal.correlate(y, z.slice(0, 4), "valid");
  out["signal.savgol_filter"] = signal.savgol_filter(y, 5, 3, {
    deriv: 1,
    delta: 0.7,
  });
  out["signal.find_peaks"] = signal.find_peaks(y, {
    height: [null, null],
    prominence: 0,
    width: 0,
  });
  out["signal.welch"] = signal.welch(y, {
    fs: 20,
    nperseg: 7,
    nfft: 11,
    noverlap: 3,
  });
  out["signal.periodogram"] = signal.periodogram(y, { fs: 5 });
  const ba = signal.butter(3, u);
  out["signal.butter"] = ba;
  out["signal.lfilter"] = signal.lfilter(...ba, y);
  out["signal.filtfilt"] = signal.filtfilt(...ba, y, { padlen: 5 });
  out["signal.firwin"] = signal.firwin(9, u);
  for (const name of [
    "euclidean",
    "cosine",
    "cityblock",
    "correlation",
    "canberra",
  ])
    out["spatial." + name] = spatial.distance.pdist(data, name);
  out["spatial.KDTree"] = new spatial.KDTree(data).query(query, 3);
  out["spatial.hull"] = new spatial.ConvexHull(
    data.map((r) => r.slice(0, 2)),
  ).volume;
  for (const name of [
    "ward",
    "single",
    "complete",
    "average",
    "weighted",
    "median",
    "centroid",
  ])
    out["cluster." + name] = cluster.hierarchy.linkage(data, name);
  const [codes, distances] = cluster.vq.vq(data, data.slice(0, 3));
  out["cluster.vq_squared"] = [codes, distances.map((d) => d * d)];
  out["cluster.vq_distances"] = distances;
  out["cluster.whiten"] = cluster.vq.whiten(data);
  out["ndimage.gaussian_filter"] = ndimage.gaussian_filter(image, [rate, 1], {
    mode,
  });
  out["ndimage.median_filter"] = ndimage.median_filter(image, [2, 3], { mode });
  out["ndimage.convolve"] = ndimage.convolve(image, kernel, { mode });
  out["ndimage.sobel"] = ndimage.sobel(image, -1, { mode });
  const mask = image.map((r) => r.map((v) => +(v > 0)));
  out["ndimage.label"] = ndimage.label(mask);
  out["ndimage.binary_dilation"] = ndimage.binary_dilation(mask);
  out["io.mmread"] = io.mmread(market).toarray();
  out["constants.energy"] = (constants.h * constants.c) / (rate * 1e-9);
  return out;
}

const tolerances = {
  "optimize.minimize_scalar": 5e-8,
  "optimize.lstsq": 1e-7,
  "differentiate.derivative": 1e-8,
};
const relativeOnly =
  /^(special\.|constants\.|stats\.(norm|t|chi2|gamma|beta|f|binom|poisson)$)/;
export function compare(payload) {
  let checks = 0,
    values = 0,
    worst = 0,
    worstCase = "";
  const failures = [];
  if (!payload.cases.length) throw Error("Expected reference datasets");
  for (const { seed, inputs, expected } of payload.cases) {
    const actual = evaluate(seed, inputs);
    if (Object.keys(actual).length !== Object.keys(expected).length)
      throw Error("Check count mismatch");
    for (const [name, want] of Object.entries(expected)) {
      checks++;
      const tolerance = tolerances[name] ?? 1e-9;
      function visit(got, ref, path) {
        if (typeof ref === "number") {
          values++;
          const error =
            Math.abs(got - ref) /
            (relativeOnly.test(name) ? Math.abs(ref) || 1 : 1 + Math.abs(ref));
          if (!Number.isFinite(got) || !(error <= tolerance))
            throw Error(
              path +
                " expected " +
                ref +
                " received " +
                got +
                " (error " +
                error +
                ")",
            );
          if (error > worst) {
            worst = error;
            worstCase = path;
          }
          return;
        }
        if (
          !got ||
          Array.isArray(ref) !== Array.isArray(got) ||
          Object.keys(ref).length !== Object.keys(got).length
        )
          throw Error(path + " shape mismatch");
        for (const key of Object.keys(ref))
          visit(got[key], ref[key], path + "." + key);
      }
      try {
        visit(actual[name], want, seed + "." + name);
      } catch (e) {
        failures.push(e.message);
      }
    }
  }
  if (failures.length)
    throw Error(
      failures.length +
        " of " +
        checks +
        " checks failed\n" +
        failures.slice(0, 20).join("\n"),
    );
  return {
    scipy: payload.scipy,
    seeds: payload.cases.length,
    checks,
    values,
    worst,
    worstCase,
  };
}
export function fixture(path = new URL("./cases.json", import.meta.url)) {
  return JSON.parse(readFileSync(path, "utf8"));
}
if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url)
  console.log(compare(fixture(process.argv[2])));
