import { ArrowUpRight } from "lucide-react"
import { showcaseImages } from "@/lib/assets"

export function ImageShowcase() {
  return (
    <section className="section-space border-t border-border/70">
      <div className="page-shell">
        <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <p className="eyebrow">Inside the frame</p>
            <h2 className="mt-3 text-3xl font-semibold tracking-[-.045em] text-ink sm:text-4xl">Made for the edit.</h2>
          </div>
          <p className="max-w-md text-sm leading-6 text-secondary">The full local visual set, carried into this studio for scene review, sound design and the final cut.</p>
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          {showcaseImages.map((image, index) => (
            <figure key={image.src} className={`gallery-card group relative overflow-hidden rounded-xl border border-border bg-panel ${index % 7 === 0 ? "sm:col-span-2" : ""}`}>
              <div className="aspect-[16/10] overflow-hidden">
                <img src={image.src} alt={image.alt} loading="lazy" className="gallery-image h-full w-full object-cover" />
              </div>
              <figcaption className="absolute inset-x-0 bottom-0 flex items-end justify-between gap-3 bg-gradient-to-t from-black/90 via-black/55 to-transparent px-3 pb-3 pt-10">
                <span className="text-xs font-medium text-white">{image.title}</span>
                <span className="font-mono text-[9px] text-white/55">{String(index + 1).padStart(2, "0")}</span>
              </figcaption>
            </figure>
          ))}
        </div>
        <div className="mt-5 flex justify-end">
          <a href="#top" className="inline-flex items-center gap-2 text-xs font-semibold text-secondary transition hover:text-ink">Back to the opening frame <ArrowUpRight size={13} /></a>
        </div>
      </div>
    </section>
  )
}