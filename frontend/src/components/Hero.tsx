import { useEffect, useState } from "react"
import { ArrowDownRight, AudioWaveform, ArrowUpRight, Clapperboard, Sparkles } from "lucide-react"
import AsteroidBeltPlanet from "@/components/ui/asteroid-belt-planet"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { EqualizerBars } from "@/components/ui/equalizer"
import { heroMediaImages } from "@/lib/assets"

function useIsNarrowScreen() {
  const [isNarrow, setIsNarrow] = useState(() =>
    typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches,
  )

  useEffect(() => {
    const query = window.matchMedia("(max-width: 767px)")
    const sync = () => setIsNarrow(query.matches)
    sync()
    query.addEventListener("change", sync)
    return () => query.removeEventListener("change", sync)
  }, [])

  return isNarrow
}

export function Hero() {
  const isNarrow = useIsNarrowScreen()

  return (
    <header className="relative isolate min-h-[690px] overflow-hidden border-b border-border/80 lg:min-h-[760px]">
      <div className="studio-grid pointer-events-none absolute inset-0 -z-10 bg-studio-grid opacity-45" />
      <AsteroidBeltPlanet
        className="pointer-events-none absolute inset-0 z-0 h-full w-full opacity-[0.35] brightness-75 md:pointer-events-auto md:opacity-100 md:brightness-100"
        height="100%"
        mediaCards={heroMediaImages}
        interactive
        shatter={false}
        renderScale={0.78}
        aria-label="Interactive asteroid belt orbiting a pale planet"
        params={{
          ink: "#f2f0ea",
          background: "#000000",
          center: isNarrow ? [0.5, 0.45] : [0.68, 0.48],
          size: 0.94,
          craters: 1,
          relief: 1,
          maria: 0.6,
          spin: 1,
          lightAngle: 140,
          lightFront: 0.22,
          beltInner: 1.22,
          beltOuter: 2.45,
          thickness: 0.13,
          rocks: 0,
          rockSize: 1,
          dust: 1,
          haze: 1,
          beltShadow: 0.85,
          speed: 1,
          tilt: 22,
          roll: 30,
          stipple: "dither",
          stippleSize: 1,
          levels: 4,
          stars: 1,
          grain: 1,
          exposure: 1,
          seed: 7,
        }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-[1] bg-gradient-to-r from-[#0b0d12]/65 via-[#0b0d12]/35 to-transparent md:hidden"
      />

      <div className="relative z-10 mx-auto flex min-h-[690px] max-w-[1440px] flex-col px-4 pb-14 pt-5 sm:px-6 sm:pb-16 sm:pt-7 lg:min-h-[760px] lg:px-9">
        <nav className="pointer-events-auto relative z-20 flex items-center justify-between">
          <a href="#top" className="flex items-center gap-3 no-underline" aria-label="Video BGM Engine home">
            <span className="grid h-10 w-10 place-items-center rounded-xl border border-white/10 bg-white/[.06] text-blue-300 shadow-glow backdrop-blur">
              <AudioWaveform size={19} strokeWidth={1.8} />
            </span>
            <span>
              <span className="block text-[11px] font-bold uppercase tracking-[.16em] text-ink">Video BGM Engine</span>
              <span className="mt-1 block text-[10px] tracking-[.04em] text-secondary">Local-first scoring studio</span>
            </span>
          </a>
          <div className="flex items-center gap-3">
            <a className="hidden text-xs font-medium text-secondary transition hover:text-ink sm:inline" href="#workflow">How it works</a>
            <Button asChild size="sm" className="pointer-events-auto">
              <a href="#studio">Open the studio <ArrowUpRight size={14} /></a>
            </Button>
          </div>
        </nav>

        <div className="relative z-10 grid flex-1 items-center lg:grid-cols-[minmax(0,1.1fr)_minmax(0,.9fr)]">
          <div className="pointer-events-none max-w-[650px] pt-10 lg:pt-0">
            <Badge variant="outline" className="mb-6 border-blue-300/20 bg-[#0B0E14]/50 text-blue-100 backdrop-blur">
              <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-success" /> AI VIDEO-TO-MUSIC SCORING <EqualizerBars className="ml-2 text-blue-300" />
            </Badge>
            <h1 data-shatter className="hero-title max-w-[12ch] text-[clamp(3.2rem,8.6vw,7.5rem)] font-semibold leading-[.93] tracking-[-.075em] text-ink">
              Give every cut a pulse.
            </h1>
            <p className="mt-6 max-w-[490px] text-base leading-7 text-slate-300/90 sm:text-lg sm:leading-8">
              Scene-aware music, shaped around the motion, mood and voice in your video. From the first frame to a finished master.
            </p>
            <div className="pointer-events-auto mt-8 flex flex-wrap items-center gap-3">
              <Button asChild size="lg">
                <a href="#studio">Score a video <ArrowDownRight size={17} /></a>
              </Button>
              <a href="#workflow" className="inline-flex h-12 items-center gap-2 rounded-xl border border-white/10 bg-white/[.04] px-4 text-sm font-medium text-ink backdrop-blur transition hover:bg-white/[.08]">
                <Clapperboard size={16} className="text-secondary" /> See the workflow
              </a>
            </div>
            <div className="mt-9 flex flex-wrap gap-2">
              <Badge variant="outline" className="border-white/10 bg-[#0B0E14]/35 text-slate-300"><Sparkles size={11} className="mr-1.5 text-blue-300" /> Scene-aware</Badge>
              <Badge variant="outline" className="border-white/10 bg-[#0B0E14]/35 text-slate-300">Beat-locked</Badge>
              <Badge variant="outline" className="border-white/10 bg-[#0B0E14]/35 text-slate-300">Speech-aware master</Badge>
            </div>
          </div>
          <div className="hidden lg:block" aria-hidden="true" />
        </div>

        <div className="relative z-10 flex items-end justify-between border-t border-white/10 pt-4 text-[10px] uppercase tracking-[.17em] text-slate-400">
          <span>Audio follows the edit</span>
          <span className="hidden sm:inline">Explore the studio <ArrowDownRight size={13} className="ml-1 inline" /></span>
        </div>
      </div>
    </header>
  )
}
