import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { Slot } from "@radix-ui/react-slot"
import { cn } from "@/lib/utils"

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-sm font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400 focus-visible:ring-offset-2 focus-visible:ring-offset-background disabled:pointer-events-none disabled:opacity-45 active:translate-y-px",
  {
    variants: {
      variant: {
        default: "bg-accent text-white shadow-[0_8px_24px_rgba(59,130,246,.18)] hover:bg-accent-hover",
        secondary: "border border-border bg-control text-ink hover:border-slate-500 hover:bg-control/80",
        ghost: "text-secondary hover:bg-control hover:text-ink",
        outline: "border border-border bg-transparent text-ink hover:border-slate-500 hover:bg-control/50",
        danger: "bg-danger/15 text-red-200 hover:bg-danger/25",
      },
      size: {
        default: "h-10 px-4 py-2",
        sm: "h-8 rounded-md px-3 text-xs",
        lg: "h-12 rounded-xl px-5 text-sm",
        icon: "h-9 w-9 rounded-lg p-0",
      },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
)

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> { asChild?: boolean }

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ asChild = false, className, variant, size, type = "button", ...props }, ref) => {
    const Component = asChild ? Slot : "button"
    return <Component ref={ref} type={type} className={cn(buttonVariants({ variant, size }), className)} {...props} />
  },
)
Button.displayName = "Button"