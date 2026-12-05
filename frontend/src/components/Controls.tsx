import { useState } from 'react'
import { useApp } from '../store'
import { live } from '../live'
import { send } from '../ws'

const SPEED_LABEL = (s: number) => (s === 0 ? 'Max' : `${s}x`)

const Btn = ({ children, onClick, disabled, tone = 'default' }: { children: React.ReactNode; onClick: () => void; disabled?: boolean; tone?: 'default' | 'go' | 'warn' }) => (
  <button
    onClick={onClick}
    disabled={disabled}
    className={`rounded px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-35 ${
      tone === 'go' ? 'bg-emerald-500 text-black hover:bg-emerald-400' : tone === 'warn' ? 'bg-red-500/80 hover:bg-red-500' : 'bg-white/10 hover:bg-white/20'
    }`}
  >
    {children}
  </button>
)

export default function Controls() {
  const status = useApp((s) => s.status)
  const conn = useApp((s) => s.conn)
  const config = useApp((s) => s.config)
  const stats = useApp((s) => s.stats)
  const [confirm, setConfirm] = useState(false)
  const off = conn !== 'connected'
  const training = status === 'training'
  const paused = status === 'paused'
  const evaluating = status === 'evaluating'
  const canStart = !off && ['idle', 'stopped', 'completed', 'paused'].includes(status)

  return (
    <div className="flex flex-col gap-2.5">
      <div className="text-[11px] uppercase tracking-wider text-zinc-200/70">Training</div>
      <div className="flex flex-wrap gap-1.5">
        {!paused ? (
          <Btn tone="go" disabled={!canStart} onClick={() => send({ cmd: 'start' })}>{status === 'stopped' ? 'Start again' : 'Start'}</Btn>
        ) : (
          <Btn tone="go" onClick={() => send({ cmd: 'resume' })}>Resume</Btn>
        )}
        <Btn disabled={off || !training} onClick={() => send({ cmd: 'pause' })}>Pause</Btn>
        <Btn disabled={off || !(training || paused)} onClick={() => send({ cmd: 'stop' })}>Stop</Btn>
        <Btn disabled={off || evaluating} onClick={() => send({ cmd: 'reset_env' })}>{live.demo ? 'Next episode' : 'Reset env'}</Btn>
        <Btn disabled={off || live.demo} onClick={() => send({ cmd: 'save' })}>Save</Btn>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <Btn disabled={off || evaluating || training || live.demo} onClick={() => send({ cmd: 'evaluate', checkpoint: 'current', episodes: 5 })}>
          Evaluate (5 eps, deterministic)
        </Btn>
        {!confirm ? (
          <Btn tone="warn" disabled={off} onClick={() => setConfirm(true)}>Reset training</Btn>
        ) : (
          <>
            <span className="text-[11px] text-red-300">Erase all learning?</span>
            <Btn tone="warn" onClick={() => { send({ cmd: 'reset_training' }); setConfirm(false) }}>Yes</Btn>
            <Btn onClick={() => setConfirm(false)}>No</Btn>
          </>
        )}
      </div>
      <div className="flex items-center gap-1 text-xs">
        <span className="mr-1 text-zinc-100/60">Sim speed</span>
        {(config?.speeds ?? [1, 2, 5, 10, 0]).map((s) => (
          <button
            key={s}
            disabled={off}
            onClick={() => send({ cmd: 'set_speed', speed: s })}
            className={`rounded px-1.5 py-0.5 ${stats && stats.sim_speed === s ? 'bg-zinc-200 text-black' : 'bg-white/10 hover:bg-white/20'}`}
          >
            {SPEED_LABEL(s)}
          </button>
        ))}
      </div>
      <div className="text-[10px] leading-4 text-zinc-100/50">
        {live.demo
          ? 'Recorded session: this plays back a real training run through the same screens as live. Saving, evaluating and changing settings need the live backend; “Next episode” skips ahead, and “Reset training” starts the recording over.'
          : 'Speed only paces wall-clock playback. Env steps, PPO updates and render frames are counted separately.'}
      </div>
    </div>
  )
}
