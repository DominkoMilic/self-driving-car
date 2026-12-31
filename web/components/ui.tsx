import type { ComponentProps, ReactNode } from "react";

const CONTROL = "min-h-11 rounded border border-line bg-panel px-3.5 font-medium text-ink";

export function Band({ children }: { children: ReactNode }) {
  return <div className="mx-auto max-w-[1232px] px-4 py-5">{children}</div>;
}

type ButtonProps = ComponentProps<"button"> & { strong?: boolean };

export function Button({ strong = false, className = "", ...props }: ButtonProps) {
  const look = strong ? "border-ink! bg-ink! text-page!" : "enabled:hover:border-ink";
  return (
    <button type="button" className={`${CONTROL} ${look} disabled:opacity-40 ${className}`} {...props} />
  );
}

export function Select({ label, className = "", ...props }: ComponentProps<"select"> & { label: string }) {
  return (
    <label className="flex min-h-11 items-center gap-2">
      {label}
      <select className={`${CONTROL} ${className}`} {...props} />
    </label>
  );
}

export function Checkbox({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="flex min-h-11 items-center gap-2">
      <input
        type="checkbox"
        className="size-5 accent-ink"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {label}
    </label>
  );
}

/** A row of buttons of which one is chosen. */
export function Choice<T extends string>({
  label,
  options,
  value,
  onChange,
  onBand = false,
}: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  /** Used on the yellow band, which looks the same in both themes. */
  onBand?: boolean;
}) {
  const look = (chosen: boolean) => {
    if (onBand) return chosen ? "border-on-band bg-on-band text-white" : "border-on-band";
    return chosen ? "border-ink bg-ink text-page" : "border-line bg-panel hover:border-ink";
  };
  return (
    <div role="group" aria-label={label} className="flex flex-wrap">
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={option.value === value}
          onClick={() => onChange(option.value)}
          className={`-ml-px min-h-11 border px-3 font-medium first:ml-0 first:rounded-l last:rounded-r sm:px-3.5 ${look(option.value === value)}`}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

export function Title({ children }: { children: ReactNode }) {
  return <h2 className="font-title text-2xl leading-tight font-semibold">{children}</h2>;
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="my-1.5 max-w-[75ch] text-sm text-soft">{children}</p>;
}

export function Facts({ facts }: { facts: [string, string | number][] }) {
  return (
    <dl className="grid grid-cols-3 gap-3">
      {facts.map(([name, value]) => (
        <div key={name}>
          <dt className="text-sm text-soft">{name}</dt>
          <dd className="font-title text-[27px] leading-tight font-semibold">{value}</dd>
        </div>
      ))}
    </dl>
  );
}
