import { performance } from "node:perf_hooks";
import {
  cluster,
  fft,
  linalg,
  ndimage,
  signal,
  sparse,
  spatial,
} from "scipy-typescript";

function time(name, fn) {
  fn();
  const runs = Array.from({ length: 7 }, () => {
    const t = performance.now();
    fn();
    return performance.now() - t;
  }).sort((a, b) => a - b);
  console.log(name + "  " + runs[3].toFixed(3) + " ms (median of 7)");
}
const samples = Float64Array.from({ length: 16384 }, (_, i) =>
  Math.sin(0.01 * i),
);
const data = Array.from({ length: 1024 }, (_, i) => [
  Math.sin(i),
  Math.cos(i),
  i / 1024,
]);
const dense = Array.from({ length: 64 }, (_, i) =>
  Array.from({ length: 24 }, (_, j) => Math.sin(i * (j + 1))),
);
const tree = new spatial.KDTree(data);
const op = sparse.diags([[-1], [3], [-1]], [-1, 0, 1], [5000, 5000]);
const taps = signal.firwin(1025, 0.25);
time("rfft 16384", () => fft.rfft(samples));
time("rfft 10007", () => fft.rfft(samples.subarray(0, 10007)));
time("Welch 16384", () => signal.welch(samples));
const tones = Float64Array.from(
  { length: 16384 },
  (_, i) => Math.sin(i * 0.171) + Math.sin(i * 0.3),
);
for (const size of [3, 255, 1023]) {
  time(`medfilt 16384, window ${size}`, () => signal.medfilt(tones, size));
}
time("lfilter_zi 1025 taps", () => signal.lfilter_zi(taps, [1]));
time("freqz 1025 taps x 512 frequencies", () => signal.freqz(taps));
time("SVD 64 x 24", () => linalg.svdvals(dense));
time("CSR solve 5000", () =>
  sparse.linalg.spsolve(op, samples.subarray(0, 5000)),
);
time("KDTree 1024 queries", () => data.forEach((x) => tree.query(x, 5)));
time("Single linkage 1024 points", () => cluster.hierarchy.single(data));
time("Ward linkage 1024 points", () => cluster.hierarchy.ward(data));
const points = Array.from({ length: 16384 }, (_, i) => [
  Math.sin(i),
  Math.cos(i * 1.2),
  i / 16384,
]);
const largeTree = new spatial.KDTree(points);
const repeated = new spatial.KDTree(points.map(() => [1, 1]));
time("KDTree 8192 of 16384", () => largeTree.query([0, 0, 0.5], 8192));
time("KDTree 8192 of 16384 tied", () => repeated.query([1, 1], 8192));
time("KDTree radius search p=1", () =>
  largeTree.query_ball_point([0, 0, 0.5], 1, { p: 1 }),
);
const image = Array.from({ length: 128 }, (_, i) =>
  Float64Array.from({ length: 128 }, (_, j) => Math.sin(i * 128 + j)),
);
for (const size of [3, 31]) {
  for (const filter of [ndimage.minimum_filter, ndimage.maximum_filter]) {
    time(`${filter.name} 128x128, ${size}x${size} window`, () =>
      filter(image, size),
    );
  }
}
