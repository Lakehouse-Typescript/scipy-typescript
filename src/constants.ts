import { check } from "./core.js";
import { current, physical_constants, c } from "./codata.js";
export * from "./codata.js";
function lookup(key: string) {
  check(Object.hasOwn(physical_constants, key), "Unknown constant: " + key);
  return physical_constants[key];
}
export function find(sub = "") {
  return current.filter((k) => k.toLowerCase().includes(sub.toLowerCase()));
}
export function value(key: string) {
  return lookup(key)[0];
}
export function unit(key: string) {
  return lookup(key)[1];
}
export function precision(key: string) {
  const [v, , uncertainty] = lookup(key);
  return uncertainty / v;
}
export function lambda2nu(wavelength: number) {
  return c / wavelength;
}
export function nu2lambda(frequency: number) {
  return c / frequency;
}
export type TemperatureScale =
  | "Celsius"
  | "Kelvin"
  | "Fahrenheit"
  | "Rankine"
  | "C"
  | "K"
  | "F"
  | "R"
  | "celsius"
  | "kelvin"
  | "fahrenheit"
  | "rankine"
  | "c"
  | "k"
  | "f"
  | "r";
function scale(s: TemperatureScale) {
  const name = s.toLowerCase();
  check(
    ["c", "k", "f", "r", "celsius", "kelvin", "fahrenheit", "rankine"].includes(
      name,
    ),
    "Unknown temperature scale",
  );
  return name[0];
}
export function convert_temperature(
  v: number,
  old_scale: TemperatureScale,
  new_scale: TemperatureScale,
) {
  const from = scale(old_scale),
    to = scale(new_scale);
  if (from === to) return v;
  const k =
    from === "k"
      ? v
      : from === "c"
        ? v + 273.15
        : from === "r"
          ? v / 1.8
          : (v - 32) / 1.8 + 273.15;
  return to === "k"
    ? k
    : to === "c"
      ? k - 273.15
      : to === "r"
        ? 1.8 * k
        : (k - 273.15) * 1.8 + 32;
}
