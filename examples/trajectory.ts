import { integrate, type Vector } from "scipy-typescript";

const initial: Vector = new Float64Array([0, 12]);
const landing: integrate.OdeEvent = (_, [height]) => height;
landing.direction = -1;
landing.terminal = true;
const flight = integrate.solve_ivp(
  (_, [, velocity]) => [velocity, -9.81],
  [0, 5],
  initial,
  { events: landing, dense_output: true, rtol: 1e-9, atol: 1e-11 },
);
if (flight.status !== 1 || !flight.sol) throw Error(flight.message);
const landedAt = flight.t_events[0][0];
const [maxHeight] = flight.sol(landedAt / 2);
console.log({ landedAt, maxHeight });
