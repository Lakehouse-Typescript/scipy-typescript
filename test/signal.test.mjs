import test from "node:test";
import assert from "node:assert/strict";
import { errors, fft as f, signal as s } from "scipy-typescript";
import { close, range } from "./helpers.mjs";
test("radix-2 and Bluestein agree with the defining discrete Fourier sum", () => {
  for (const n of [1, 2, 3, 4, 5, 8, 15, 31, 47]) {
    const a = range(n).map((i) => ({ re: Math.sin(i), im: Math.cos(2 * i) }));
    const expected = range(n).map((k) =>
      a.reduce(
        ({ re, im }, v, j) => {
          const t = (2 * Math.PI * j * k) / n;
          return {
            re: re + v.re * Math.cos(t) + v.im * Math.sin(t),
            im: im + v.im * Math.cos(t) - v.re * Math.sin(t),
          };
        },
        { re: 0, im: 0 },
      ),
    );
    close(f.fft(a), expected);
    for (const norm of ["ortho", "forward", "backward"])
      close(f.ifft(f.fft(a, { norm }), { norm }), a);
  }
});
test("real, cosine and sine transforms round-trip prime, odd and padded lengths", () => {
  for (const n of [1, 2, 5, 16, 97, 1009]) {
    const x = Float64Array.from(range(n), Math.sin);
    for (const norm of ["ortho", "forward", "backward"]) {
      close(f.irfft(f.rfft(x, { norm }), { n, norm }), Array.from(x));
      close(f.idct(f.dct(x, { norm }), { norm }), Array.from(x));
      close(f.idst(f.dst(x, { norm }), { norm }), Array.from(x));
    }
  }
  close(f.irfft(f.rfft([1, 2], 4)), [1, 2, 0, 0]);
  close(
    f.ifft(f.fft([1, 2, 3], 2)).map((x) => x.re),
    [1, 2],
  );
  const x = [
    [1, 2, 3],
    [4, 5, 6],
  ];
  close(f.irfft2(f.rfft2(x), { s: [2, 3] }), x);
  close(
    f.ifft2(f.fft2(x)).map((r) => r.map((t) => t.re)),
    x,
  );
  assert.throws(() => f.fft([]));
  assert.throws(() => f.fft2([[1], [1, 2]]));
  assert.throws(() => f.rfft([1, 2], { norm: "none" }));
});
test("real transforms preserve inputs and use only the requested bins", () => {
  const x = Float64Array.of(0.5, -2, 1, 3);
  for (const n of [1, 2, 3, 4, 5, 8])
    for (const norm of ["ortho", "forward", "backward"]) {
      const opts = { n, norm };
      const half = f.fft(x, opts).slice(0, Math.floor(n / 2) + 1);
      assert.deepEqual(f.rfft(x, opts), half);
      const padded = half.concat({ re: NaN, im: NaN });
      const copy = structuredClone(padded);
      close(
        f.irfft(padded, opts),
        range(n).map((i) => x[i] ?? 0),
      );
      assert.deepEqual(padded, copy);
    }
  assert.deepEqual(x, Float64Array.of(0.5, -2, 1, 3));
  assert.throws(() => f.rfft([1, NaN], 1), /finite/);
  assert.throws(() => f.rfft([], 2), /at least/);
});
test("frequencies, fast lengths, shifts and sample spacing", () => {
  close(f.fftfreq(4, 0.5), [0, 0.5, -1, -0.5]);
  close(f.rfftfreq(5, 0.1), [0, 2, 4]);
  close(f.fftshift([0, 1, 2, 3, 4]), [3, 4, 0, 1, 2]);
  close(f.ifftshift(f.fftshift([1, 2, 3, 4, 5])), [1, 2, 3, 4, 5]);
  close(
    [f.next_fast_len(93059), f.next_fast_len(93059, true), f.next_fast_len(0)],
    [93170, 93312, 0],
  );
  assert.throws(() => f.fftfreq(3, 0));
});
test("direct and FFT convolution respect mode, length ordering and correlation lags", () => {
  for (const mode of ["full", "valid", "same"])
    for (const [n, m] of [
      [1, 1],
      [1, 5],
      [4, 3],
      [5, 2],
      [131, 71],
    ]) {
      const a = range(n).map(Math.sin),
        b = range(m).map(Math.cos);
      close(s.fftconvolve(a, b, mode), s.convolve(a, b, mode, "direct"));
      close(
        s.correlate(a, b, mode, "fft"),
        s.convolve(a, b.slice().reverse(), mode),
      );
    }
  close(s.correlation_lags(5, 2, "same"), [0, 1, 2, 3, 4]);
  close(s.correlation_lags(2, 4, "valid"), [-2, -1, 0]);
  close(s.medfilt([4, 1, 2, 8, 0]), [1, 2, 2, 2, 0]);
  close(s.detrend([1, 4, 7, 10]), [0, 0, 0, 0]);
  assert.throws(() => s.medfilt([1, 2, 3], 2));
  assert.throws(() => s.convolve([1], [2], "bad"));
});
test("peak filtering, prominence and interpolated widths handle plateaus and ties", () => {
  const x = [0, 2, 2, 0, 1, 0, 4, 3, 0];
  const [p, props] = s.find_peaks(x, {
    plateau_size: 0,
    prominence: 0,
    width: 0,
    threshold: [null, null],
  });
  close(p, [1, 4, 6]);
  close(props, {
    prominences: [2, 1, 4],
    widths: [2, 1, 11 / 6],
    plateau_sizes: [2, 1, 1],
  });
  close(s.peak_prominences(x, p), [
    [2, 1, 4],
    [0, 3, 5],
    [3, 5, 8],
  ]);
  close(s.peak_widths(x, p)[0], props.widths);
  close(s.find_peaks(x, { height: 2, distance: 6 })[0], [6]);
  close(s.find_peaks(x, { width: [1.9, null] })[0], [1]);
  close(s.find_peaks(x, { wlen: 3, prominence: 1.2 })[0], []);
  close(s.find_peaks([0, 1, 0, 1, 0], { distance: 3 })[0], [3]);
  assert.throws(() => s.find_peaks(x, { distance: 0 }));
  assert.throws(() => s.peak_prominences(x, [10]));
});
test("window families and polynomial smoothing preserve normalization and endpoints", () => {
  for (const name of [
    "hann",
    "hamming",
    "blackman",
    "bartlett",
    "tukey",
    "boxcar",
  ]) {
    const w = s.get_window(name, 11, false);
    close(w, w.slice().reverse());
    close(w[5], 1);
  }
  close(s.windows.gaussian(3, 1), [Math.exp(-0.5), 1, Math.exp(-0.5)]);
  close(s.windows.hann(1), [1]);
  close(s.windows.tukey(3, 0), [1, 1, 1]);
  close(s.windows.tukey(4, 1), s.windows.hann(4));
  const x = range(15).map((i) => i ** 3 - 2 * i);
  close(s.savgol_filter(x, 7, 3), x, 1e-10);
  close(
    s.savgol_filter(x, 7, 3, { deriv: 2 }),
    x.map((_, i) => 6 * i),
    1e-10,
  );
  close(s.savgol_coeffs(5, 2, { deriv: 3 }), [0, 0, 0, 0, 0]);
  assert.throws(() => s.savgol_filter(x, 4, 1));
});
test("filter state can cross chunk boundaries and zero-phase filtering preserves constants", () => {
  const x = range(80).map(Math.sin),
    [b, a] = s.butter(3, 0.25),
    init = [0, 0, 0];
  const [left, state] = s.lfilter(b, a, x.slice(0, 23), init),
    [right] = s.lfilter(b, a, x.slice(23), state);
  close(left.concat(right), s.lfilter(b, a, x));
  close(init, [0, 0, 0]);
  close(
    s.filtfilt(
      b,
      a,
      x.map(() => 1),
    ),
    x.map(() => 1),
  );
  const [hb, ha] = s.butter(4, 25, { btype: "high", fs: 200 });
  const [, h] = s.freqz(hb, ha, { worN: [0, 25, 100], fs: 200 });
  close(
    h.map((z) => Math.hypot(z.re, z.im)),
    [0, Math.SQRT1_2, 1],
  );
  close(s.lfilter([2], [1], [1, 3, 5]), [2, 6, 10]);
  close(s.lfilter_zi([2], [1]), []);
  const high = s.firwin(9, 0.25, { pass_zero: false });
  close(s.freqz(high, [1], { worN: [Math.PI] })[1][0].re, 1);
  assert.throws(() => s.filtfilt(b, a, [1, 2]));
  assert.throws(() => s.lfilter([1], [0], [1]));
  assert.throws(() => s.butter(2, 1));
  assert.throws(() => s.firwin(4, 0.3, { pass_zero: false }));
});
test("filter initial states hold a unit step with unequal coefficient lengths", () => {
  for (const [b, a, gain] of [
    [[1, 2, 1], [2, -1], 4],
    [[2], [4, -2, 1], 2 / 3],
    [[-2, 2], [-4, 1], 0],
    [[1, -3, 5], [2], 1.5],
  ]) {
    const zi = s.lfilter_zi(Float64Array.from(b), Float64Array.from(a));
    const [y, zf] = s.lfilter(b, a, [1, 1, 1], zi);
    close(y, [gain, gain, gain]);
    close(zf, zi);
  }
  const tiny = 2 ** -53;
  close(s.lfilter_zi([tiny], [1, tiny, -1]), [1 - tiny, 1]);
  close(s.lfilter_zi([1e16, 1e16, 1], [1, 1, 0]), [0.5, 1]);
  close(s.lfilter_zi([1], [1, 1e16, 1e16]), [-1, -0.5]);
  close(s.lfilter_zi([1e308, 1e308], [1, 1]), [0]);
  close(s.lfilter_zi([1e308, 1e308, 1e308], [1, 1]), [5e307, 1e308]);
  assert.throws(() => s.lfilter_zi([1], [1, -2, 1]), errors.LinAlgError);
  assert.throws(() => s.lfilter_zi([1], [0, 1]), /nonzero/);
});
test("a long moving average starts with the exact remaining weight at each tap", () => {
  const n = 16384;
  const b = new Float64Array(n).fill(1 / n);
  const zi = s.lfilter_zi(b, [1]);
  assert.equal(zi.length, n - 1);
  for (let i = 0; i < zi.length; i++) {
    assert.equal(zi[i], (n - 1 - i) / n);
  }
  const [y, zf] = s.lfilter(b, [1], [1, 1], zi);
  assert.deepEqual(y, [1, 1]);
  assert.deepEqual(zf, zi);
});
test("frequency response is invariant to common coefficient scaling", () => {
  const worN = [0, Math.PI / 2, Math.PI];
  const expected = [
    { re: 1, im: 0 },
    { re: 0.1, im: -0.3 },
    { re: 0, im: 0 },
  ];
  for (const k of [1, 1e200, 1e-200, Number.MAX_VALUE, 4 * Number.MIN_VALUE]) {
    const b = Float64Array.of(k / 4, k / 4);
    const a = Float64Array.of(k, -k / 2);
    close(s.freqz(b, a, { worN }), [worN, expected]);
    assert.deepEqual(b, Float64Array.of(k / 4, k / 4));
    assert.deepEqual(a, Float64Array.of(k, -k / 2));
  }
  // A small but nonzero denominator can also occur without a shared scale.
  close(s.freqz([1], [0, 1e-200], { worN: [Math.PI / 2] })[1][0].im, 1e200);
  close(s.freqz([1e200, 1e-200, -1e200], [1e-200], { worN: 1 })[1][0].re, 1);
  const pole = s.freqz([1], [1, -1], { worN: [0] })[1][0];
  assert.ok(Number.isNaN(pole.re) && Number.isNaN(pole.im));
});
test("freqz evaluates a unit delay across a full cycle at large sample rates", () => {
  const fs = Number.MAX_VALUE;
  const [w, h] = s.freqz([0, 1], [1], { fs, whole: true, worN: 4 });
  close(w, [0, fs / 4, fs / 2, 0.75 * fs]);
  close(h, [
    { re: 1, im: 0 },
    { re: 0, im: -1 },
    { re: -1, im: 0 },
    { re: 0, im: 1 },
  ]);
});
test("integrated one-sided power equals time-domain mean square including Nyquist", () => {
  for (const n of [63, 64]) {
    const x = range(n).map(
      (i) => Math.sin((2 * Math.PI * 4 * i) / n) + 0.5 * (-1) ** i,
    );
    const [freq, power] = s.periodogram(x, { fs: n, detrend: false });
    close(
      power.reduce((a, b) => a + b, 0) * (freq[1] - freq[0]),
      x.reduce((s, v) => s + v * v, 0) / n,
    );
    assert.equal(freq[power.indexOf(Math.max(...power))], 4);
  }
  const x = range(128).map((i) => Math.sin((Math.PI * i) / 4));
  const [freq, power] = s.welch(x, {
    fs: 64,
    nperseg: 32,
    scaling: "spectrum",
  });
  close(freq[power.indexOf(Math.max(...power))], 8);
  close(Math.max(...power), 0.5);
  assert.throws(() => s.welch(x, { nperseg: 64, noverlap: 64 }));
  assert.throws(() => s.welch(x, { window: [0, 0] }));
});
