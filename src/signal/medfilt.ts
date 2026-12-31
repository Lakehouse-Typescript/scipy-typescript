import { check, count, range, vector, zeros, type Vector } from "../core.js";

// Keep equal samples in input order, including opposite signs of zero.
function median3(a: number, b: number, c: number) {
  if (a > b) {
    [a, b] = [b, a];
  }
  if (c >= b) {
    return b;
  }
  return c < a ? a : c;
}

/** Zero-padded sliding median with O(log kernel_size) updates. */
export function medfilt(x: Vector, kernel_size = 3) {
  const a = vector(x),
    radius = Math.floor(count(kernel_size, "kernel_size") / 2);
  check(kernel_size % 2 === 1, "Expected odd kernel size");
  if (radius === 0) {
    return a;
  }
  if (radius === 1) {
    return a.map((v, i) => median3(a[i - 1] ?? 0, v, a[i + 1] ?? 0));
  }
  const out = zeros(a.length);
  if (radius >= a.length) {
    // Every window contains the whole signal and a majority of padding.
    // Stable sorting puts the input zeros after the negatives and left
    // padding. Copy them in order so their signs survive.
    let start = 0;
    for (const v of a) {
      if (v < 0) {
        start++;
      }
    }
    for (const v of a) {
      if (v === 0) {
        out[start++] = v;
      }
    }
    return out;
  }

  function value(i: number) {
    const j = i - radius;
    return j < 0 || j >= a.length ? 0 : a[j];
  }
  function compare(i: number, j: number) {
    return value(i) - value(j) || i - j;
  }
  // A max-heap to the left and a min-heap to the right share the median.
  // On either side the parent of offset d is at trunc(d / 2).
  const heap = range(kernel_size).sort(compare);
  // Padded sample indices one window apart reuse the same lookup slot.
  const positions = new Uint32Array(kernel_size);
  for (let i = 0; i < kernel_size; i++) {
    positions[heap[i]] = i;
  }

  function slide(expired: number) {
    const incoming = expired + kernel_size;
    const slot = expired % kernel_size;
    let hole = positions[slot];
    // Larger replacements move right, smaller ones left. Move toward
    // the median in one heap, then away from it in the other if needed.
    const step = compare(incoming, expired) > 0 ? 1 : -1;
    while (true) {
      const offset = hole - radius;
      let next: number;
      if (offset * step < 0) {
        next = radius + Math.trunc(offset / 2);
      } else if (offset === 0) {
        next = radius + step;
      } else {
        next = radius + 2 * offset;
        if (next < 0 || next >= kernel_size) {
          break;
        }
        const sibling = next + step;
        if (
          sibling >= 0 &&
          sibling < kernel_size &&
          step * compare(heap[sibling], heap[next]) < 0
        ) {
          next = sibling;
        }
      }
      if (step * compare(incoming, heap[next]) <= 0) {
        break;
      }
      heap[hole] = heap[next];
      positions[heap[hole] % kernel_size] = hole;
      hole = next;
    }
    heap[hole] = incoming;
    positions[slot] = hole;
  }

  out[0] = value(heap[radius]);
  for (let i = 1; i < a.length; i++) {
    slide(i - 1);
    out[i] = value(heap[radius]);
  }
  return out;
}
