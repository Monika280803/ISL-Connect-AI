import { useCallback, useEffect, useState } from 'react'
import Header, { type Page } from './components/Header'
import Help from './pages/Help'
import LearnSigns from './pages/LearnSigns'
import ProjectDetails from './pages/ProjectDetails'
import Translate from './pages/Translate'
import { api } from './services/api'
import type { GestureInfo } from './types'

function parseHash(): { page: Page; focus?: string } {
  const [p, focus] = window.location.hash.replace(/^#/, '').split('/')
  const page = (['translate', 'learn', 'help', 'project'] as Page[]).includes(p as Page) ? (p as Page) : 'translate'
  return { page, focus: focus ? decodeURIComponent(focus) : undefined }
}

export default function App() {
  const [{ page, focus }, setRoute] = useState(parseHash)
  const [gestures, setGestures] = useState<GestureInfo[]>([])

  useEffect(() => {
    const onHash = () => setRoute(parseHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    let alive = true
    const load = () => api.gestures().then((g) => alive && setGestures(g)).catch(() => alive && setTimeout(load, 5000))
    load()
    return () => { alive = false }
  }, [])

  const go = useCallback((p: Page, f?: string) => {
    window.location.hash = f ? `${p}/${encodeURIComponent(f)}` : p
    setRoute({ page: p, focus: f })
    window.scrollTo({ top: 0 })
  }, [])

  return (
    <div className="min-h-full">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:p-2">Skip to content</a>
      <Header page={page} onNavigate={(p) => go(p)} />
      <main id="main">
        {/* Translate unmounts when you leave it, which stops the camera */}
        {page === 'translate' && <Translate gestures={gestures} onLearn={(id) => go('learn', id)} />}
        {page === 'learn' && <LearnSigns gestures={gestures} focusId={focus} onPractice={() => go('translate')} />}
        {page === 'help' && <Help />}
        {page === 'project' && <ProjectDetails />}
      </main>
    </div>
  )
}
