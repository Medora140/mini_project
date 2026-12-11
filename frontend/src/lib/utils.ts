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

const camelotByMode: Record<"major" | "minor", Record<string, string>> = {
  major: { C: "8B", Db: "3B", D: "10B", Eb: "5B", E: "12B", F: "7B", Gb: "2B", G: "9B", Ab: "4B", A: "11B", Bb: "6B", B: "1B" },
  minor: { C: "5A", Db: "12A", D: "7A", Eb: "2A", E: "9A", F: "4A", Gb: "11A", G: "6A", Ab: "1A", A: "8A", Bb: "3A", B: "10A" },
}
const enharmonicNote: Record<string, string> = { "C#": "Db", "D#": "Eb", "E#": "F", "F#": "Gb", "G#": "Ab", "A#": "Bb", "B#": "C", Cb: "B", Fb: "E" }

export function toCamelotKey(value: string | null | undefined): string {
  const key = (value ?? "").trim()
  if (!key) return "—"
  const existing = key.match(/^(1[0-2]|[1-9])\s*([ab])$/i)
  if (existing) return `${existing[1]}${existing[2].toUpperCase()}`
  const match = key.match(/^([A-G])([#b]?)(?:\s*(major|minor|maj|min|m))?$/i)
  if (!match?.[3]) return key
  const [, letter, accidental, mode] = match
  const note = `${letter.toUpperCase()}${accidental}`
  const normalized = enharmonicNote[note] ?? note
  const isMinor = /^m/i.test(mode) && mode.toLowerCase() !== "major" && mode.toLowerCase() !== "maj"
  return camelotByMode[isMinor ? "minor" : "major"][normalized] ?? key
}
