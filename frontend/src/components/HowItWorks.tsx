import { ArrowUpRight, ScanEye, AudioLines, SlidersHorizontal, Download } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { EqualizerBars } from "@/components/ui/equalizer"

const steps = [
  {
    number: "01",
    title: "Upload your cut",
    copy: "Drop in an MP4, MOV, MKV or AVI. Your source stays in the local project cache.",
    image: "/images/02-scene-review.png",
    alt: "An editor reviewing a video cut on a widescreen monitor",
    icon: ScanEye,
  },
  {
    number: "02",
    title: "Read the story",
    copy: "AI maps scene cues, motion, pacing and voice activity into a chapter-aware profile.",
    image: "/images/07-film-review.png",
    alt: "A film scene being reviewed with a video and sound timeline",
    icon: AudioLines,
  },
  {
    number: "03",
    title: "Choose the score",
    copy: "Compare a single global track or assign a distinct recommendation to each chapter.",
    image: "/images/03-chapter-timeline.png",
    alt: "A multicolored video and music chapter timeline",
    icon: SlidersHorizontal,
  },
  {
    number: "04",
    title: "Master the export",
    copy: "Shape the mix, keep or replace source audio, then preview and download the FFmpeg master.",
    image: "/images/11-multitrack-studio.png",
    alt: "A producer checking a full video and audio mix across two displays",
    icon: Download,
  },
]

export function HowItWorks() {
  return (
    <section id="workflow" className="page-shell section-space scroll-mt-12">
      <div className="mb-9 flex flex-col justify-between gap-5 sm:mb-11 sm:flex-row sm:items-end">
        <div className="max-w-2xl">
          <Badge variant="secondary" className="mb-4">FOUR STEPS · ONE FINISHED SCORE</Badge>
          <p className="eyebrow flex items-center gap-2">How it works <EqualizerBars className="text-blue-300" /></p>
          <h2 className="mt-3 text-3xl font-semibold tracking-[-.045em] text-ink sm:text-4xl">From picture to pulse.</h2>
        </div>
        <p className="max-w-md text-sm leading-6 text-secondary">A clear path from your raw video to a soundtrack that understands where the story changes.</p>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {steps.map(({ number, title, copy, image, alt, icon: Icon }) => (
          <article key={number} className="group overflow-hidden rounded-2xl border border-border bg-panel transition hover:border-slate-600">
            <div className="relative aspect-[16/10] overflow-hidden bg-control">
              <img src={image} alt={alt} loading="lazy" className="gallery-image h-full w-full object-cover opacity-85" />
              <div className="absolute inset-0 bg-gradient-to-t from-[#0B0E14] via-transparent to-black/10" />
              <span className="absolute left-4 top-4 grid h-8 w-8 place-items-center rounded-lg border border-white/15 bg-black/35 text-xs font-bold text-white backdrop-blur">{number}</span>
              <span className="absolute bottom-4 right-4 grid h-9 w-9 place-items-center rounded-xl border border-white/15 bg-black/30 text-blue-200 backdrop-blur"><Icon size={17} /></span>
            </div>
            <div className="p-5">
              <h3 className="text-base font-semibold tracking-tight text-ink">{title}</h3>
              <p className="mt-2 text-xs leading-5 text-secondary">{copy}</p>
            </div>
          </article>
        ))}
      </div>
      <a href="#studio" className="mt-6 inline-flex items-center gap-2 text-xs font-semibold text-blue-300 transition hover:text-blue-200">
        Start with your video <ArrowUpRight size={14} />
      </a>
    </section>
  )
}
