import * as SliderPrimitive from "@radix-ui/react-slider"
import { cn } from "@/lib/utils"

export interface SliderProps {
  min: number
  max: number
  step: number
  value: number
  onValueChange: (value: number) => void
  ariaLabel: string
  className?: string
  disabled?: boolean
}

export function Slider({ min, max, step, value, onValueChange, ariaLabel, className, disabled }: SliderProps) {
  return (
    <SliderPrimitive.Root
      className={cn("relative flex h-5 w-full touch-none select-none items-center disabled:opacity-45", className)}
      min={min}
      max={max}
      step={step}
      value={[value]}
      disabled={disabled}
      onValueChange={(next) => onValueChange(next[0] ?? min)}
      aria-label={ariaLabel}
    >
      <SliderPrimitive.Track className="relative h-1.5 grow overflow-hidden rounded-full bg-control">
        <SliderPrimitive.Range className="absolute h-full bg-accent" />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb className="block h-4 w-4 rounded-full border-2 border-white bg-accent shadow-[0_0_0_4px_rgba(59,130,246,.16)] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-300" />
    </SliderPrimitive.Root>
  )
}