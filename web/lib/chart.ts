// Axes and places of a line chart.

/** Round values from `low` to at least `high`, about five of them, and always with 0 or below it. */
export function ticksOf(low: number, high: number): number[] {
  const range = Math.max(high - low, 1e-9);
  const size = 10 ** Math.floor(Math.log10(range / 4));
  const step = [1, 2, 2.5, 5, 10].map((n) => n * size).find((n) => range / n <= 5)!;
  const first = Math.ceil(low / step - 1e-9);
  const last = Math.ceil(high / step - 1e-9);
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}

/** Index of the number that is nearest to `wanted`. The numbers are sorted. */
export function nearestAt(numbers: number[], wanted: number): number {
  let best = 0;
  numbers.forEach((n, i) => {
    if (Math.abs(n - wanted) < Math.abs(numbers[best] - wanted)) best = i;
  });
  return best;
}
