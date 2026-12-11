import * as React from "react"
import { cn } from "@/lib/utils"

export const Card = React.forwardRef<HTMLDivElement, React.HTMLAttributes<HTMLDivElement>>(
  ({ className, ...props }, ref) => <div ref={ref} className={cn("rounded-2xl border border-border bg-panel text-ink shadow-panel", className)} {...props} />,
)
Card.displayName = "Card"

export const CardHeader = ({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) =>
  <div className={cn("flex flex-col gap-1.5 p-5 sm:p-6", className)} {...props} />

export const CardTitle = ({ className, ...props }: React.HTMLAttributes<HTMLHeadingElement>) =>
  <h3 className={cn("font-semibold leading-none tracking-tight", className)} {...props} />

export const CardDescription = ({ className, ...props }: React.HTMLAttributes<HTMLParagraphElement>) =>
  <p className={cn("text-sm leading-6 text-secondary", className)} {...props} />

export const CardContent = ({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) =>
  <div className={cn("p-5 pt-0 sm:p-6 sm:pt-0", className)} {...props} />