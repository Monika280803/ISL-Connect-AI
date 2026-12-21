import { PlayCircle } from 'lucide-react'
import { backendUrl } from '../services/api'

export const CARD_COLORS = [
  'bg-brand-sky border-sky-300 text-sky-950',
  'bg-brand-yellow border-amber-300 text-amber-950',
  'bg-brand-pink border-pink-300 text-pink-950',
  'bg-brand-lavender border-violet-300 text-violet-950',
  'bg-emerald-50 border-emerald-300 text-emerald-950',
]

interface Props { name: string; index: number; image?: string | null; onOpen: () => void }

export default function GestureCard({ name, index, image, onOpen }: Props) {
  return (
    <button onClick={onOpen} aria-label={`Learn the sign ${name}`}
      className={`card flex items-center gap-3 border-2 p-2 text-left transition-transform hover:-translate-y-0.5 ${CARD_COLORS[index % CARD_COLORS.length]}`}>
      {image ? (
        <img src={backendUrl(image)} alt="" className="h-12 w-20 shrink-0 rounded-lg object-cover object-left" />
      ) : (
        <span className="grid h-12 w-12 shrink-0 place-items-center rounded-lg bg-white/70"><PlayCircle className="h-6 w-6" aria-hidden /></span>
      )}
      <span>
        <span className="block text-lg font-bold leading-tight">{name}</span>
        <span className="flex items-center gap-1 text-sm font-medium"><PlayCircle className="h-4 w-4" aria-hidden />Watch how</span>
      </span>
    </button>
  )
}
