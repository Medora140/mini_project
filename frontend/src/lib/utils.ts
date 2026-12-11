import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatTime(value: number): string {
  const seconds = Math.max(0, Math.floor(value || 0))
  const minutes = Math.floor(seconds / 60)
  return `${minutes}:${String(seconds % 60).padStart(2, "0")}`
}

export function formatNumber(value: unknown, digits = 1): string {
  const number = Number(value)
  return Number.isFinite(number) ? number.toFixed(digits) : "—"
}