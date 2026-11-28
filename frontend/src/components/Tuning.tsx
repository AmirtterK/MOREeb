import { useState } from 'react'
import { useApp } from '../store'
import { send } from '../ws'

const PPO_KNOBS: { key: string; label: string; min: number; max: number; step: number; log?: boolean }[] = [
  { key: 'lr', label: 'Learning rate', min: 1e-5, max: 3e-3, step: 0, log: true },
  { key: 'ent_coef', label: 'Entropy coef', min: 0, max: 0.03, step: 0.0005 },
  { key: 'clip', label: 'Clip range', min: 0.05, max: 0.4, step: 0.01 },
  { key: 'gamma', label: 'Discount γ', min: 0.9, max: 0.999, step: 0.001 },
  { key: 'gae_lambda', label: 'GAE λ', min: 0.8, max: 1, step: 0.005 },
  { key: 'n_epochs', label: 'Epochs / update', min: 1, max: 20, step: 1 },
]
const REWARD_KNOBS: { key: string; label: string; min: number; max: number; step: number }[] = [
  { key: 'climb', label: 'Climb shaping', min: 0, max: 3, step: 0.05 },
  { key: 'frontier', label: 'New-best elevation bonus', min: 0, max: 2, step: 0.05 },
  { key: 'momentum', label: 'Momentum bonus', min: 0, max: 0.1, step: 0.002 },
  { key: 'wheelspin', label: 'Wheelspin penalty', min: 0, max: 0.3, step: 0.005 },
  { key: 'backslide', label: 'Backslide penalty', min: 0, max: 0.2, step: 0.005 },
  { key: 'time', label: 'Time cost / step', min: 0, max: 0.05, step: 0.0005 },
]

function Knob({ label, value, min, max, step, log, onChange }: { label: string; value: number; min: number; max: number; step: number; log?: boolean; onChange: (v: number) => void }) {
  const toPos = (v: number) => (log ? (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min)) : (v - min) / (max - min))
  const fromPos = (p: number) => (log ? Math.exp(Math.log(min) + p * (Math.log(max) - Math.log(min))) : min + p * (max - min))
  const [local, setLocal] = useState<number | null>(null)
  const shown = local ?? value
  return (
    <div className="grid grid-cols-[130px_1fr_58px] items-center gap-2 text-[11px]">
      <span className="text-zinc-100/70">{label}</span>
      <input
        type="range" min={0} max={1000} value={Math.round(Math.min(1, Math.max(0, toPos(shown))) * 1000)}
        onChange={(e) => {
          let v = fromPos(Number(e.target.value) / 1000)
          if (step) v = Math.round(v / step) * step
          setLocal(v)
        }}
        onPointerUp={() => { if (local != null) { onChange(local); setLocal(null) } }}
        onKeyUp={() => { if (local != null) { onChange(local); setLocal(null) } }}
      />
      <span className="text-right tabular-nums">{shown >= 0.01 || shown === 0 ? shown.toFixed(shown >= 1 ? 0 : 3) : shown.toExponential(1)}</span>
    </div>
  )
}

export default function Tuning() {
  const config = useApp((s) => s.config)
  const evals = useApp((s) => s.evals)
  const checkpoints = useApp((s) => s.checkpoints)
  const feedback = useApp((s) => s.feedback)
  const status = useApp((s) => s.status)
  const busy = status === 'evaluating'
  if (!config) return <div className="p-3 text-xs text-zinc-100/50">Waiting for the backend…</div>

  return (
    <div className="flex flex-col gap-3 pb-2 text-xs">
      <section className="rounded-lg bg-white/5 p-2">
        <div className="mb-1 font-semibold text-zinc-200">Analysis feedback</div>
        <div className="mb-1 text-[10px] text-zinc-100/45">Rule-based; every line is computed from recorded episode statistics.</div>
        <div className="flex max-h-44 flex-col gap-1 overflow-y-auto">
          {feedback.length === 0 && <div className="text-zinc-100/45">Nothing to report yet.</div>}
          {[...feedback].reverse().map((f, i) => (
            <div key={i} className="rounded bg-black/25 px-2 py-1 leading-4">
              <span className="mr-1 text-zinc-300">ep {f.episode}</span>{f.text}
            </div>
          ))}
        </div>
      </section>

      <section className="rounded-lg bg-white/5 p-2">
        <div className="mb-1 font-semibold text-zinc-200">Evaluations (deterministic, no learning)</div>
        <table className="w-full text-[11px] tabular-nums">
          <thead className="text-zinc-100/50"><tr><th className="text-left">Policy</th><th>Steps</th><th>Success</th><th>Mean max m</th><th>Best m</th></tr></thead>
          <tbody>
            {evals.slice(-8).reverse().map((e, i) => (
              <tr key={i} className="border-t border-white/5">
                <td className="truncate">{e.checkpoint}</td><td className="text-center">{(e.at_steps / 1000).toFixed(0)}k</td>
                <td className="text-center">{(e.success_rate * 100).toFixed(0)}%</td><td className="text-center">{e.mean_max_elev.toFixed(1)}</td><td className="text-center">{e.best_max_elev.toFixed(1)}</td>
              </tr>
            ))}
            {evals.length === 0 && <tr><td colSpan={5} className="pt-1 text-center text-zinc-100/45">None yet. Pause or stop training, then press Evaluate.</td></tr>}
          </tbody>
        </table>
      </section>

      <section className="rounded-lg bg-white/5 p-2">
        <div className="mb-1 font-semibold text-zinc-200">Checkpoints</div>
        <div className="flex max-h-40 flex-col gap-1 overflow-y-auto">
          {checkpoints.map((c) => (
            <div key={c.name} className="flex items-center gap-2 rounded bg-black/25 px-2 py-1">
              <div className="min-w-0 flex-1">
                <div className="truncate font-medium">{c.name}</div>
                <div className="text-[10px] text-zinc-100/50">
                  {c.steps != null ? `${(c.steps / 1000).toFixed(0)}k steps` : ''}{c.success_rate != null ? ` · ${(c.success_rate * 100).toFixed(0)}% success` : ''}{c.recent_max_elev != null ? ` · ${c.recent_max_elev.toFixed(0)} m` : ''}
                </div>
              </div>
              <button disabled={busy} className="rounded bg-white/10 px-1.5 py-0.5 hover:bg-white/20 disabled:opacity-35" onClick={() => send({ cmd: 'load', name: c.name })}>Load</button>
              <button disabled={busy || status === 'training'} className="rounded bg-white/10 px-1.5 py-0.5 hover:bg-white/20 disabled:opacity-35" onClick={() => send({ cmd: 'evaluate', checkpoint: c.name, episodes: 5 })}>Eval</button>
            </div>
          ))}
          {checkpoints.length === 0 && <div className="text-zinc-100/45">No checkpoints yet.</div>}
        </div>
      </section>

      <section className="rounded-lg bg-white/5 p-2">
        <div className="mb-1 font-semibold text-zinc-200">PPO hyper-parameters <span className="font-normal text-zinc-100/45">(applied live on release)</span></div>
        <div className="flex flex-col gap-1.5">
          {PPO_KNOBS.map((k) => (
            <Knob key={k.key} label={k.label} value={Number(config.ppo[k.key] ?? 0)} min={k.min} max={k.max} step={k.step} log={k.log}
              onChange={(v) => send({ cmd: 'set_hparams', values: { [k.key]: v } })} />
          ))}
        </div>
      </section>

      <section className="rounded-lg bg-white/5 p-2">
        <div className="mb-1 font-semibold text-zinc-200">Reward weights <span className="font-normal text-zinc-100/45">(changes apply to new steps)</span></div>
        <div className="flex flex-col gap-1.5">
          {REWARD_KNOBS.map((k) => (
            <Knob key={k.key} label={k.label} value={Number(config.reward[k.key] ?? 0)} min={k.min} max={k.max} step={k.step}
              onChange={(v) => send({ cmd: 'set_reward', values: { [k.key]: v } })} />
          ))}
        </div>
      </section>
    </div>
  )
}
