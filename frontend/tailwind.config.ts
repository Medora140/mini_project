import type { Config } from "tailwindcss"

export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        background: "#0B0E14",
        panel: "#121721",
        control: "#1A212F",
        border: "#263042",
        accent: "#3B82F6",
        "accent-hover": "#2563EB",
        "accent-muted": "#1E3A5F",
        ink: "#F1F5F9",
        secondary: "#94A3B8",
        muted: "#64748B",
        speech: "#D97706",
        success: "#10B981",
        danger: "#EF4444",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
      },
      boxShadow: {
        panel: "0 22px 60px rgba(0,0,0,.24)",
        glow: "0 0 50px rgba(59,130,246,.14)",
      },
      backgroundImage: {
        "studio-grid": "linear-gradient(rgba(148,163,184,.045) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,.045) 1px, transparent 1px)",
      },
    },
  },
  plugins: [],
} satisfies Config