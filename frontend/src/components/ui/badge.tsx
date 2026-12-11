import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "@/lib/utils"

const badgeVariants = cva("inline-flex items-center rounded-full border px-2.5 py-1 text-[10px] font-semibold leading-none tracking-wide", {
  variants: {
    variant: {
      default: "border-accent/35 bg-accent/15 text-blue-200",
      secondary: "border-border bg-control text-secondary",
      success: "border-success/30 bg-success/10 text-emerald-300",
      amber: "border-amber-500/30 bg-amber-500/10 text-amber-300",
      outline: "border-border text-secondary",
    },
  },
  defaultVariants: { variant: "default" },
})

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}
export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />
}