import { BookOpen, Hand, HelpCircle, Languages, LineChart } from 'lucide-react'

export type Page = 'translate' | 'learn' | 'help' | 'project'

const NAV: { id: Page; label: string; icon: typeof Hand }[] = [
  { id: 'translate', label: 'Translate', icon: Languages },
  { id: 'learn', label: 'Learn Signs', icon: BookOpen },
  { id: 'help', label: 'Help', icon: HelpCircle },
]

export default function Header({ page, onNavigate }: { page: Page; onNavigate: (p: Page) => void }) {
  return (
    <header className="bg-gradient-to-r from-brand-indigo via-brand-purple to-fuchsia-600 text-white shadow-md">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2.5">
        <a href="#translate" onClick={() => onNavigate('translate')} className="flex items-center gap-3 rounded-lg">
          <span className="grid h-10 w-10 place-items-center rounded-xl bg-white/20 ring-1 ring-white/40">
            <Hand className="h-6 w-6" aria-hidden />
          </span>
          <span className="leading-tight">
            <span className="block text-xl font-bold tracking-tight">ISL Connect AI</span>
            <span className="block text-sm text-white/90">Everyone deserves to be understood.</span>
          </span>
        </a>
        <nav aria-label="Main" className="ml-auto flex flex-wrap items-center gap-1.5">
          {NAV.map(({ id, label, icon: Icon }) => (
            <a key={id} href={`#${id}`} onClick={() => onNavigate(id)}
              aria-current={page === id ? 'page' : undefined}
              className={`flex items-center gap-2 rounded-xl px-3.5 py-2 text-base font-semibold transition-colors ${
                page === id ? 'bg-white text-brand-indigo shadow' : 'text-white hover:bg-white/15'}`}>
              <Icon className="h-5 w-5" aria-hidden />{label}
            </a>
          ))}
          <a href="#project" onClick={() => onNavigate('project')}
            aria-current={page === 'project' ? 'page' : undefined}
            className={`ml-1 flex items-center gap-1.5 rounded-xl border border-white/40 px-3 py-1.5 text-sm font-medium ${
              page === 'project' ? 'bg-white text-brand-indigo' : 'text-white/95 hover:bg-white/15'}`}>
            <LineChart className="h-4 w-4" aria-hidden />Project Details
          </a>
        </nav>
      </div>
    </header>
  )
}
