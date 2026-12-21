import { useEffect, useState } from 'react'
import { ArrowRight, Download, FileText, LineChart as LineIcon } from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api, backendUrl } from '../services/api'

// validated categorical palette (indigo, emerald, orange) - see README "Charts"
const C1 = '#4338CA', C2 = '#047857', C3 = '#C2410C'
const NA = 'Not available'
const pct = (v: unknown) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : NA)
const num = (v: unknown, d = 2) => (typeof v === 'number' ? v.toFixed(d) : NA)

function Stat({ label, value, note }: { label: string; value: React.ReactNode; note?: string }) {
  return (
    <div className="rounded-xl bg-white p-2.5 ring-1 ring-slate-200">
      <div className="text-sm text-slate-600">{label}</div>
      <div className="text-xl font-bold text-brand-navy">{value}</div>
      {note && <div className="text-xs text-slate-500">{note}</div>}
    </div>
  )
}

function Card({ title, children, className = '' }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`card bg-white p-3 ${className}`}>
      <h2 className="mb-2 text-lg font-bold text-brand-navy">{title}</h2>
      {children}
    </section>
  )
}

const PIPELINE: [string, string][] = [
  ['Webcam input', 'The browser camera shows live video on your screen.'],
  ['Frame capture', 'After consent, about 12 pictures per second are sent to the configured cloud or local Python backend (over TLS in production).'],
  ['MediaPipe landmarks', 'Google MediaPipe finds 21 points on each hand and 33 body points.'],
  ['Feature normalisation', 'Points are measured from the shoulders and scaled by shoulder width, so size and position do not matter.'],
  ['Temporal sequence', 'The last few seconds become 30 evenly-timed frames × 225 numbers.'],
  ['Trained LSTM model', 'A recurrent neural network reads the movement over time.'],
  ['Gesture classification', 'It gives a probability for each sign; confidence and stability rules decide.'],
  ['Recognized text', 'An accepted sign is added to Your Words.'],
  ['Text-to-speech', 'The browser reads the words aloud.'],
]

const REPORT_FILES = ['evaluation.json', 'classification_report.csv', 'confusion_matrix.png', 'training_history.json',
  'accuracy_curve.png', 'loss_curve.png', 'dataset_summary.json', 'reference_video_results.csv', 'calibration.json',
  'model_comparison.json', 'test_results.json']

export default function ProjectDetails() {
  const [perf, setPerf] = useState<Record<string, any> | null>(null)
  const [hist, setHist] = useState<Record<string, any> | null>(null)
  const [info, setInfo] = useState<Record<string, any> | null>(null)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    api.performance().then(setPerf).catch((e) => setErr(`Backend not reachable: ${e.message}`))
    api.history().then(setHist).catch(() => setHist(null))
    api.modelInfo().then(setInfo).catch(() => setInfo(null))
  }, [])

  const ev = perf?.evaluation
  const ds = perf?.dataset_summary
  const tests = perf?.test_results
  const h = hist?.history
  const curve = h ? h.loss.map((_: number, i: number) => ({
    epoch: i + 1, train_acc: h.accuracy[i], val_acc: h.val_accuracy[i], train_loss: h.loss[i], val_loss: h.val_loss[i],
  })) : []
  const dist = ds?.per_class ? Object.entries(ds.per_class).map(([name, v]: [string, any]) => ({
    name, train: v.train ?? 0, validation: v.validation ?? 0, test: v.test ?? 0,
  })) : []
  const perClass = ev?.per_class ? Object.entries(ev.per_class).map(([name, v]: [string, any]) => ({
    name, precision: v.precision, recall: v.recall, f1: v['f1-score'],
  })) : []
  const cm: number[][] | undefined = ev?.confusion_matrix
  const cmMax = cm ? Math.max(1, ...cm.flat()) : 1

  return (
    <div className="mx-auto max-w-[1400px] space-y-3 px-4 py-3">
      <h1 className="flex items-center gap-2 text-2xl font-bold text-brand-navy">
        <LineIcon className="h-7 w-7 text-brand-indigo" aria-hidden />Project Details – Real-Time Indian Sign Language Detection Using Deep Learning
      </h1>
      <p className="text-base text-slate-700">Breaking Communication Barriers Through Artificial Intelligence. All numbers below are read from the saved report files; missing values show “{NA}”.</p>
      {err && <p role="alert" className="rounded-lg bg-red-50 p-2 text-red-800">{err}</p>}

      <Card title="Key results (held-out evaluation)">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
          <Stat label="Training accuracy" value={pct(ev?.train_accuracy)} note="original training videos" />
          <Stat label="Validation accuracy" value={pct(ev?.validation_accuracy)} />
          <Stat label="Test accuracy" value={pct(ev?.test_accuracy)} note={ev ? `${ev.correct_predictions}/${ev.test_videos} test videos` : undefined} />
          <Stat label="Test loss" value={num(ev?.test_loss, 3)} />
          <Stat label="Precision (macro)" value={pct(ev?.precision_macro)} />
          <Stat label="Recall (macro)" value={pct(ev?.recall_macro)} />
          <Stat label="F1 (macro / weighted)" value={ev ? `${pct(ev.f1_macro)} / ${pct(ev.f1_weighted)}` : NA} />
          <Stat label="Inference latency" value={ev ? `${ev.inference_latency_ms_median} ms` : NA} note="median, one sequence, CPU" />
        </div>
        <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
          <Stat label="Dataset" value={ds?.dataset_short ?? NA} />
          <Stat label="Total videos" value={ds?.total_videos ?? NA} />
          <Stat label="Classes" value={ds?.classes?.length ?? NA} />
          <Stat label="Signers" value={ds?.num_signers ?? NA} note={ds?.signer_note} />
          <Stat label="Train / Val / Test" value={ds?.split_counts ? `${ds.split_counts.train} / ${ds.split_counts.validation} / ${ds.split_counts.test}` : NA} />
          <Stat label="Max epochs" value={hist?.max_epochs ?? NA} />
          <Stat label="Completed epochs" value={hist?.epochs_completed ?? NA} note={hist ? `best epoch ${hist.best_epoch}` : undefined} />
          <Stat label="Software tests" value={tests ? `${tests.passed}/${tests.total} passed` : NA} note={tests?.created} />
        </div>
      </Card>

      <div className="grid gap-3 lg:grid-cols-2">
        <Card title="Accuracy per epoch (actual training run)">
          {curve.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={curve} margin={{ top: 5, right: 16, bottom: 5, left: 0 }}>
                <CartesianGrid stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="epoch" tick={{ fill: '#334155' }} label={{ value: 'Epoch', position: 'insideBottomRight', offset: -2, fill: '#334155' }} />
                <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fill: '#334155' }} />
                <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
                <Legend />
                <Line type="monotone" dataKey="train_acc" name="Training (augmented)" stroke={C1} strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="val_acc" name="Validation" stroke={C2} strokeWidth={2} dot={false} strokeDasharray="6 3" />
              </LineChart>
            </ResponsiveContainer>
          ) : <p className="text-slate-600">{NA}</p>}
        </Card>
        <Card title="Loss per epoch (actual training run)">
          {curve.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={curve} margin={{ top: 5, right: 16, bottom: 5, left: 0 }}>
                <CartesianGrid stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="epoch" tick={{ fill: '#334155' }} />
                <YAxis tick={{ fill: '#334155' }} />
                <Tooltip formatter={(v) => Number(v).toFixed(3)} />
                <Legend />
                <Line type="monotone" dataKey="train_loss" name="Training (augmented)" stroke={C1} strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="val_loss" name="Validation" stroke={C2} strokeWidth={2} dot={false} strokeDasharray="6 3" />
              </LineChart>
            </ResponsiveContainer>
          ) : <p className="text-slate-600">{NA}</p>}
        </Card>
        <Card title="Dataset distribution and split (videos per sign)">
          {dist.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={dist} margin={{ top: 5, right: 16, bottom: 5, left: 0 }}>
                <CartesianGrid stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: '#334155' }} />
                <YAxis allowDecimals={false} tick={{ fill: '#334155' }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="train" name="Training" stackId="s" fill={C1} stroke="#fff" strokeWidth={2} />
                <Bar dataKey="validation" name="Validation" stackId="s" fill={C2} stroke="#fff" strokeWidth={2} />
                <Bar dataKey="test" name="Test" stackId="s" fill={C3} stroke="#fff" strokeWidth={2} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="text-slate-600">{NA}</p>}
        </Card>
        <Card title="Per-class performance on the test set">
          {perClass.length ? (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={perClass} margin={{ top: 5, right: 16, bottom: 5, left: 0 }} barGap={2}>
                <CartesianGrid stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: '#334155' }} />
                <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fill: '#334155' }} />
                <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
                <Legend />
                <Bar dataKey="precision" name="Precision" fill={C1} radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall" fill={C2} radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="F1-score" fill={C3} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="text-slate-600">{NA}</p>}
        </Card>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <Card title="Confusion matrix (held-out test set)">
          {cm && ev?.classes ? (
            <div className="overflow-auto">
              <table className="text-sm">
                <caption className="pb-1 text-left text-slate-600">Rows: true sign · Columns: predicted sign · Numbers: test videos</caption>
                <thead><tr><th />{ev.classes.map((c: string) => <th key={c} scope="col" className="px-2 py-1 font-semibold">{c}</th>)}</tr></thead>
                <tbody>
                  {cm.map((row, i) => (
                    <tr key={i}>
                      <th scope="row" className="pr-2 text-right font-semibold">{ev.classes[i]}</th>
                      {row.map((v, j) => {
                        const a = v / cmMax
                        return (
                          <td key={j} className={`h-11 w-20 border-2 border-white text-center text-base font-bold ${i === j ? 'outline outline-2 -outline-offset-2 outline-emerald-700' : ''}`}
                            style={{ background: `rgba(67,56,202,${0.08 + 0.85 * a})`, color: a > 0.5 ? '#fff' : '#172033' }}>{v}</td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="text-slate-600">{NA}</p>}
        </Card>
        <Card title="Reference-video pipeline test">
          {perf?.reference_videos?.length ? (
            <div className="max-h-64 overflow-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left">{['Sign', 'Video', 'Split', 'Predicted', 'Conf.', 'Accepted', 'Match'].map((t) => <th key={t} className="px-1">{t}</th>)}</tr></thead>
                <tbody>
                  {perf.reference_videos.map((r: any) => (
                    <tr key={r.video} className="border-t border-slate-200">
                      <td className="px-1">{r.expected}</td><td className="px-1 font-mono text-xs">{r.video}</td><td className="px-1">{r.split}</td>
                      <td className="px-1">{r.whole_clip_prediction}</td><td className="px-1">{(Number(r.whole_clip_confidence) * 100).toFixed(0)}%</td>
                      <td className="px-1">{r.live_simulation_accepted || '—'}</td>
                      <td className="px-1 font-semibold">{r.whole_clip_correct === 'True' ? '✓ yes' : '✗ no'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="text-slate-600">{NA}</p>}
        </Card>
      </div>

      <Card title="System architecture">
        <ol className="flex flex-wrap items-stretch gap-1.5">
          {PIPELINE.map(([t, d], i) => (
            <li key={t} className="flex items-center gap-1.5">
              <div className="w-40 rounded-xl bg-gradient-to-b from-brand-lavender to-brand-sky p-2 ring-1 ring-violet-200">
                <div className="text-sm font-bold text-brand-navy">{i + 1}. {t}</div>
                <div className="text-xs text-slate-700">{d}</div>
              </div>
              {i < PIPELINE.length - 1 && <ArrowRight className="h-5 w-5 shrink-0 text-brand-purple" aria-hidden />}
            </li>
          ))}
        </ol>
      </Card>

      <div className="grid gap-3 lg:grid-cols-3">
        <Card title="Problem & objectives">
          <p className="text-sm">Communication between Indian Sign Language users and people who do not know ISL can be hard. This system recognises supported ISL signs from a webcam and turns them into text and speech.</p>
          <ul className="mt-1 list-disc pl-5 text-sm">
            <li>Real-time recognition of 5 isolated ISL signs</li><li>Hand, finger, wrist and upper-body landmark tracking</li>
            <li>Temporal (moving) gestures with an LSTM</li><li>Text and speech output</li><li>Honest evaluation on held-out data</li><li>Accessible, simple interface</li>
          </ul>
        </Card>
        <Card title="Model & preprocessing">
          <p className="text-sm"><b>Architecture:</b> {hist?.selected_architecture ?? info?.training_config?.selected_architecture ?? NA}. Baseline: LSTM(64, sequences) → Dropout → LSTM(128) → Dense(64, ReLU) → Dropout → Softmax.</p>
          <p className="mt-1 text-sm"><b>Input:</b> {info?.input_shape ? JSON.stringify(info.input_shape) : NA} · <b>Output:</b> {info?.output_shape ? JSON.stringify(info.output_shape) : NA}</p>
          <p className="mt-1 text-sm">Per frame: 2 hands × 21 × (x,y,z) + 33 pose × (x,y,z) = 225 numbers, shoulder-centred and shoulder-width-scaled; missing parts are zeros. 30 frames sampled by timestamp over a {info?.preprocessing?.window_seconds ?? '?'} s window. One shared Python module does this for training and live use.</p>
          <p className="mt-1 text-sm"><b>Live rules:</b> confidence ≥ {info?.recognizer ? pct(info.recognizer.confidence_threshold) : NA}, same answer {info?.recognizer?.stability_count ?? NA}× in a row ({info?.recognizer?.calibrated_on ?? NA}).</p>
        </Card>
        <Card title="Technology">
          <p className="text-sm">React · TypeScript · Vite · Tailwind CSS · Lucide · Recharts · Python · FastAPI · WebSocket · OpenCV · MediaPipe Tasks · TensorFlow/Keras · scikit-learn · Pandas · Matplotlib · Browser Speech Synthesis · pyttsx3 (optional)</p>
          <p className="mt-2 text-sm"><b>Dataset:</b> {ds?.citation ?? 'Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. (2020). INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. ACM Multimedia 2020. Zenodo record 4010759.'}</p>
          {ds?.license && <p className="text-sm"><b>License:</b> {ds.license}</p>}
        </Card>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <Card title="Current limitations">
          <ul className="list-disc pl-5 text-sm">
            <li>Only {ds?.classes?.length ?? 5} isolated signs; no sentence grammar or continuous signing.</li>
            <li>Small dataset ({ds?.total_videos ?? '?'} videos); results on new people, rooms and cameras may be lower than the test score.</li>
            <li>{ds?.signer_note ?? 'Signer-independent evaluation could not be verified.'}</li>
            <li>A softmax classifier always picks one of the known signs; unsupported gestures can be accepted by mistake. Thresholds reduce, but cannot remove, this.</li>
            <li>Live confidence is a model probability, not a measured accuracy.</li>
          </ul>
        </Card>
        <Card title="Future improvements">
          <ul className="list-disc pl-5 text-sm">
            <li>More signs and more signers; record a “no sign / other” class.</li><li>Continuous sign spotting and sentence building.</li>
            <li>Transformer or graph-based landmark models.</li><li>Tamil and other Indian language text/speech output.</li>
            <li>Run fully in the browser (MediaPipe + TF.js) for mobile.</li>
          </ul>
        </Card>
      </div>

      <Card title="Download evaluation reports">
        <div className="flex flex-wrap gap-2">
          {REPORT_FILES.map((f) => (
            <a key={f} href={backendUrl(`/api/reports/${f}`)} className="btn-soft py-1.5 text-sm" download>
              {f.endsWith('.png') ? <Download className="h-4 w-4" aria-hidden /> : <FileText className="h-4 w-4" aria-hidden />}{f}
            </a>
          ))}
        </div>
      </Card>
    </div>
  )
}
