import {
  check,
  checkedOutput,
  clamp,
  count,
  finite,
  norm2,
  positive,
  range,
  same,
  vector,
  type Vector,
} from "./core.js";
import { brentq } from "./roots.js";

export type OdeFunction = (t: number, y: number[]) => Vector;
export type OdeEvent = ((t: number, y: number[]) => number) & {
  terminal?: boolean;
  direction?: number;
};
export interface OdeOptions {
  rtol?: number;
  atol?: number | Vector;
  max_step?: number;
  first_step?: number;
  max_steps?: number;
  t_eval?: Vector;
  events?: OdeEvent | readonly OdeEvent[];
  dense_output?: boolean;
  method?: "RK45";
}
// Dormand–Prince 5(4) pair and Shampine's quartic continuous extension.
const c = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1];
const a = [
  [],
  [1 / 5],
  [3 / 40, 9 / 40],
  [44 / 45, -56 / 15, 32 / 9],
  [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
  [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
  [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
];
const e = [
  -71 / 57600,
  0,
  71 / 16695,
  -71 / 1920,
  17253 / 339200,
  -22 / 525,
  1 / 40,
];
const p = [
  [
    1,
    -8048581381 / 2820520608,
    8663915743 / 2820520608,
    -12715105075 / 11282082432,
  ],
  [0, 0, 0, 0],
  [
    0,
    131558114200 / 32700410799,
    -68118460800 / 10900136933,
    87487479700 / 32700410799,
  ],
  [
    0,
    -1754552775 / 470086768,
    14199869525 / 1410260304,
    -10690763975 / 1880347072,
  ],
  [
    0,
    127303824393 / 49829197408,
    -318862633887 / 49829197408,
    701980252875 / 199316789632,
  ],
  [0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844],
  [0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423],
];
function interpolate(t: number, h: number, y: number[], k: number[][]) {
  const q = y.map((_, i) =>
    range(4).map((j) => k.reduce((s, r, m) => s + r[i] * p[m][j], 0)),
  );
  return (time: number) => {
    const u = (time - t) / h;
    return y.map(
      (v, i) =>
        v + h * u * (q[i][0] + u * (q[i][1] + u * (q[i][2] + u * q[i][3]))),
    );
  };
}
export function solve_ivp(
  fun: OdeFunction,
  t_span: readonly [number, number],
  y0: Vector,
  options: OdeOptions = {},
) {
  const {
    rtol = 1e-3,
    atol = 1e-6,
    max_step = Infinity,
    first_step,
    max_steps = 100000,
    t_eval,
    events = [],
    dense_output = false,
    method = "RK45",
  } = options;
  check(method === "RK45", "Expected RK45");
  const start = finite(t_span[0]),
    end = finite(t_span[1]),
    dir = end < start ? -1 : 1;
  const init = vector(y0, "y0"),
    n = init.length;
  const abs =
    typeof atol === "number" ? init.map(() => atol) : vector(atol, "atol");
  same(abs.length, n);
  abs.forEach((v) => positive(v, "atol"));
  positive(rtol, "rtol");
  check(max_step > 0, "max_step must be positive");
  count(max_steps, "max_steps");
  const requested =
    t_eval === undefined ? undefined : vector(t_eval, "t_eval", 0);
  requested?.forEach((t, i) =>
    check(
      dir * (t - start) >= 0 &&
        dir * (t - end) <= 0 &&
        (i === 0 || dir * (t - requested[i - 1]) > 0),
      "t_eval must follow t_span in strict order",
    ),
  );
  const ev = typeof events === "function" ? [events] : events;
  const t_events = ev.map(() => [] as number[]),
    y_events = ev.map(() => [] as number[][]);
  const times: number[] = [],
    states = init.map(() => [] as number[]);
  const steps: { end: number; at: (t: number) => number[] }[] = [];
  let nfev = 0,
    t = start,
    y = init.slice(),
    status = 0,
    index = 0;
  const rhs = (time: number, state: number[]) => {
    nfev++;
    return checkedOutput(fun(time, state.slice()), n);
  };
  const save = (time: number, state: number[]) => {
    times.push(time);
    state.forEach((v, i) => states[i].push(v));
  };
  if (!requested || requested[0] === t) {
    save(t, y);
    index++;
  }
  let values = ev.map((event) => finite(event(t, y.slice()), "event")),
    dy = rhs(t, y);
  const span = Math.abs(end - start);
  let size: number;
  if (first_step !== undefined) {
    size = positive(first_step, "first_step");
    check(size <= span, "first_step exceeds interval");
  } else if (span === 0) size = 0;
  else {
    const scale = y.map((v, i) => abs[i] + rtol * Math.abs(v));
    const rms = (v: number[]) =>
      norm2(v.map((x, i) => x / scale[i])) / Math.sqrt(n);
    const d0 = rms(y),
      d1 = rms(dy);
    const h0 = Math.min(span, d0 < 1e-5 || d1 < 1e-5 ? 1e-6 : (0.01 * d0) / d1);
    const slope = rhs(
      t + dir * h0,
      y.map((v, i) => v + dir * h0 * dy[i]),
    );
    const d2 = rms(slope.map((v, i) => v - dy[i])) / h0;
    const h1 =
      Math.max(d1, d2) <= 1e-15
        ? Math.max(1e-6, h0 * 1e-3)
        : (0.01 / Math.max(d1, d2)) ** 0.2;
    size = Math.min(100 * h0, h1);
  }
  let rejected = false,
    attempts = 0;
  const clock = new Float64Array(1);
  const bits = new BigUint64Array(clock.buffer);
  function minimumStep(time: number) {
    // RK45 needs room for its intermediate times. The adjacent float can be
    // closer in one direction at a power of two, including for negative times.
    if (time === 0) return 10 * Number.MIN_VALUE;
    clock[0] = time;
    bits[0] += Math.sign(time) === dir ? 1n : -1n;
    return 10 * Math.abs(clock[0] - time);
  }
  while (dir * (end - t) > 0) {
    if (++attempts > max_steps) {
      status = -1;
      break;
    }
    const minimum = minimumStep(t);
    if (rejected && size < minimum) {
      status = -1;
      break;
    }
    if (attempts > 1 || first_step === undefined)
      size = Math.max(size, minimum);
    size = Math.min(max_step, size);
    const next = size >= Math.abs(end - t) ? end : t + dir * size,
      h = next - t;
    if (h === 0) {
      status = -1;
      break;
    }
    const k = [dy];
    let candidate = y;
    for (let j = 1; j < 7; j++) {
      candidate = y.map(
        (v, i) => v + h * a[j].reduce((s, w, l) => s + w * k[l][i], 0),
      );
      k.push(rhs(j >= 5 ? next : t + c[j] * h, candidate));
    }
    const error =
      norm2(
        y.map(
          (v, i) =>
            (h * e.reduce((s, w, l) => s + w * k[l][i], 0)) /
            (abs[i] + rtol * Math.max(Math.abs(v), Math.abs(candidate[i]))),
        ),
      ) / Math.sqrt(n);
    size = Math.abs(h) * clamp(0.9 * error ** -0.2, 0.2, rejected ? 1 : 10);
    if (error > 1) {
      rejected = true;
      continue;
    }
    rejected = false;
    const at = interpolate(t, h, y, k);
    let stop = next;
    const nextValues = ev.map((event) =>
      finite(event(next, candidate.slice()), "event"),
    );
    const hits: { j: number; time: number }[] = [];
    ev.forEach((event, j) => {
      const u = values[j],
        v = nextValues[j],
        direction = event.direction ?? 0;
      if (
        (u <= 0 && v >= 0 && direction >= 0) ||
        (u >= 0 && v <= 0 && direction <= 0)
      ) {
        const time = brentq((x) => event(x, at(x)), t, next, {
          xtol: 4 * Number.EPSILON,
        });
        if (t_events[j].at(-1) !== time) hits.push({ j, time });
      }
    });
    hits.sort((a, b) => dir * (a.time - b.time));
    for (const { j, time } of hits) {
      t_events[j].push(time);
      y_events[j].push(at(time));
      if (ev[j].terminal) {
        status = 1;
        stop = time;
        break;
      }
    }
    if (dense_output) steps.push({ end: stop, at });
    y = stop === next ? candidate : at(stop);
    if (requested) {
      while (index < requested.length && dir * (requested[index] - stop) <= 0) {
        const x = requested[index++];
        save(x, x === stop ? y : at(x));
      }
    } else if (t !== stop) save(stop, y);
    t = stop;
    dy = k[6];
    values = nextValues;
    if (status === 1) break;
  }
  const sol = dense_output
    ? (time: number) => {
        check(
          dir * (time - start) >= 0 && dir * (time - t) <= 0,
          "Query outside integrated interval",
        );
        if (time === start) return init.slice();
        let lo = 0,
          hi = steps.length - 1;
        while (lo < hi) {
          const m = Math.floor((lo + hi) / 2);
          if (dir * (steps[m].end - time) < 0) lo = m + 1;
          else hi = m;
        }
        return steps[lo].at(time);
      }
    : null;
  return {
    t: times,
    y: states,
    sol,
    t_events,
    y_events,
    nfev,
    status,
    success: status >= 0,
    message:
      status === 0
        ? "Reached end of interval"
        : status === 1
          ? "Termination event"
          : "Step limit or floating point resolution reached",
  };
}
