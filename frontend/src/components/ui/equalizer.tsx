import type { CSSProperties } from "react"

export function EqualizerBars({ active = true, className = "" }: { active?: boolean; className?: string }) {
  return <span className={`equalizer-bars ${active ? "is-active" : ""} ${className}`} aria-hidden="true">
    {[0, 1, 2, 3, 4].map((bar) => <i key={bar} style={{ animationDelay: `${bar * 85}ms` } as CSSProperties} />)}
  </span>
}
