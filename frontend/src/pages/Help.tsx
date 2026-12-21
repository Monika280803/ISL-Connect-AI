import { Camera, Eye, Hand, HelpCircle, Volume2 } from 'lucide-react'

const STEPS = [
  { icon: Camera, title: 'Start your camera', text: 'Open Translate and press Start Camera. Choose Allow if the browser asks.', cls: 'bg-brand-sky' },
  { icon: Eye, title: 'Keep your hands visible', text: 'Sit back so your head, shoulders and both hands fit in the picture. Use good light.', cls: 'bg-brand-yellow' },
  { icon: Hand, title: 'Perform a supported sign', text: 'Sign Hello, Happy, Loud, Good Morning or Thank You at a natural speed, then lower your hands.', cls: 'bg-brand-pink' },
  { icon: Volume2, title: 'Read or listen', text: 'The word appears under Your Words. Press Speak Aloud, or turn on Auto Speak.', cls: 'bg-brand-lavender' },
]

const FIXES: [string, string][] = [
  ['The camera does not open', 'Click the camera icon in the address bar and choose Allow. Use Chrome or Edge and open http://localhost:5173 (not an IP address). Then press Try again.'],
  ['"Camera is being used by another app"', 'Close Zoom, Teams, the Windows Camera app or other browser tabs using the camera, then press Restart.'],
  ['The picture stays dark or blank', 'Check the laptop camera privacy shutter / function key. In Windows Settings → Privacy → Camera, allow desktop apps and browsers. As a last resort choose "Computer camera via app" in Camera settings.'],
  ['Poor lighting', 'Face a window or a lamp. Avoid a bright light behind you.'],
  ['My hands are outside the frame', 'Move back until both hands are visible with your arms raised. The status says "Looking for your hands" when none are seen.'],
  ['My sign is not recognized', 'Watch the Learn Signs video and copy the movement. Start and end with hands down, sign at a normal speed. Only five signs are supported, and the model was trained on a small dataset, so it will sometimes miss or confuse signs.'],
  ['"Recognition service disconnected"', 'The cloud service may be waking after inactivity. Wait for automatic reconnect; the free-tier backend can take about a minute to start. If it stays disconnected, open Developer Diagnostics and press Reconnect. In local development, start the backend with scripts\\start.ps1.'],
  ['No sound', 'Check Mute is off and the computer volume is up. Press "Test speech" in Speech settings. Browsers only allow speech after you click on the page once. Some voices need internet; choose a voice marked "on this computer" or the offline computer speech engine.'],
]

export default function Help() {
  return (
    <div className="mx-auto max-w-[1100px] space-y-4 px-4 py-3">
      <h1 className="flex items-center gap-2 text-2xl font-bold text-brand-navy"><HelpCircle className="h-7 w-7 text-brand-purple" aria-hidden />How to use ISL Connect AI</h1>
      <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {STEPS.map(({ icon: Icon, title, text, cls }, i) => (
          <li key={title} className={`card p-3 ${cls}`}>
            <div className="mb-1 flex items-center gap-2 text-lg font-bold text-brand-navy">
              <span className="grid h-8 w-8 place-items-center rounded-full bg-white font-extrabold">{i + 1}</span>
              <Icon className="h-5 w-5" aria-hidden />{title}
            </div>
            <p className="text-base text-slate-800">{text}</p>
          </li>
        ))}
      </ol>
      <p className="card bg-brand-yellow p-3 text-base">
        <b>Please note:</b> this first version recognises <b>five separate signs</b> (Hello, Happy, Loud, Good Morning, Thank You).
        It does not translate full ISL sentences or grammar, and it can make mistakes. It only understands Indian Sign Language for these signs; the app's text is in English.
      </p>
      <section>
        <h2 className="mb-2 text-xl font-bold text-brand-navy">Something not working?</h2>
        <div className="space-y-2">
          {FIXES.map(([q, a]) => (
            <details key={q} className="card bg-white px-3 py-2">
              <summary className="cursor-pointer text-base font-semibold">{q}</summary>
              <p className="pt-1 text-base text-slate-800">{a}</p>
            </details>
          ))}
        </div>
      </section>
      <p className="text-sm text-slate-700">
        Privacy: webcam frames are sent to the configured recognition backend (cloud-hosted in production) only after
        you check the consent box. Unchecking it stops the camera and frame processing; frames are not saved as recordings by the app.
      </p>
    </div>
  )
}
