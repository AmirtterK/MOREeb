import { useMemo } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useApp } from '../store'

const MAX_PTS = 300

function thin<T>(a: T[]): T[] {
  if (a.length <= MAX_PTS) return a
  const step = Math.ceil(a.length / MAX_PTS)
  return a.filter((_, i) => i % step === 0 || i === a.length - 1)
}

function movAvg(vals: number[], w: number): number[] {
  const out: number[] = []
  let sum = 0
  for (let i = 0; i < vals.length; i++) {
    sum += vals[i]
    if (i >= w) sum -= vals[i - w]
    out.push(sum / Math.min(i + 1, w))
  }
  return out
}

const AX = { stroke: '#a1a1aa', fontSize: 10 }

function Card({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg bg-white/5 p-2">
      <div className="mb-1 flex items-baseline justify-between px-1">
        <span className="text-xs font-semibold text-zinc-200">{title}</span>
        {note && <span className="text-[10px] text-zinc-100/45">{note}</span>}
      </div>
      <div className="h-[140px]">{children}</div>
    </div>
  )
}

function Chart({ data, xKey, lines, xLabel }: { data: any[]; xKey: string; lines: { key: string; color: string; name: string; dash?: string }[]; xLabel?: string }) {
  if (data.length < 2) return <div className="flex h-full items-center justify-center text-[11px] text-zinc-100/40">No data yet — start training.</div>
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -18 }}>
        <CartesianGrid stroke="#ffffff14" />
        <XAxis dataKey={xKey} {...AX} tickFormatter={(v) => (typeof v === 'number' && v >= 1000 ? `${Math.round(v / 1000)}k` : v)} label={xLabel ? { value: xLabel, fontSize: 9, fill: '#a1a1aa99', position: 'insideBottomRight', offset: -2 } : undefined} />
        <YAxis {...AX} width={44} domain={['auto', 'auto']} />
        <Tooltip contentStyle={{ background: '#18181b', border: '1px solid #ffffff22', fontSize: 11 }} labelFormatter={(l) => `${xKey} ${l}`} formatter={(v: any) => (typeof v === 'number' ? v.toFixed(3) : v)} />
        {lines.length > 1 && <Legend wrapperStyle={{ fontSize: 10 }} />}
        {lines.map((l) => (
          <Line key={l.key} type="monotone" dataKey={l.key} name={l.name} stroke={l.color} dot={false} strokeWidth={1.6} strokeDasharray={l.dash} isAnimationActive={false} connectNulls />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

export default function Charts() {
  const episodes = useApp((s) => s.episodes)
  const updates = useApp((s) => s.updates)
  const evals = useApp((s) => s.evals)

  const epData = useMemo(() => {
    const r = movAvg(episodes.map((e) => e.reward), 20)
    const m = movAvg(episodes.map((e) => e.max_elev), 20)
    const sr = movAvg(episodes.map((e) => (e.success ? 100 : 0)), 30)
    const sl = movAvg(episodes.map((e) => e.mean_slip), 20)
    const bs = movAvg(episodes.map((e) => e.back_slide), 20)
    return thin(episodes.map((e, i) => ({
      ep: e.id, reward: e.reward, rewardAvg: r[i], maxElev: e.max_elev, maxElevAvg: m[i], success: sr[i], slip: sl[i], backSlide: bs[i], steps: e.step,
    })))
  }, [episodes])

  const upData = useMemo(
    () => thin(updates.map((u) => ({
      step: u.step, actor: u.actor_loss, critic: u.critic_loss, entropy: u.entropy, kl: u.approx_kl, clip: u.clip_fraction,
      ev: u.explained_variance, std0: u.policy_std?.[0], std1: u.policy_std?.[1], std2: u.policy_std?.[2],
    }))),
    [updates],
  )

  const evData = useMemo(() => evals.map((e, i) => ({ n: i + 1, success: e.success_rate * 100, elev: e.mean_max_elev, steps: e.at_steps })), [evals])

  return (
    <div className="grid grid-cols-1 gap-2 pb-2">
      <Card title="Episode reward" note="thin = raw, bold = 20-ep average">
        <Chart data={epData} xKey="ep" xLabel="episode" lines={[
          { key: 'reward', color: '#60a5fa66', name: 'raw' }, { key: 'rewardAvg', color: '#60a5fa', name: 'avg' }]} />
      </Card>
      <Card title="Max elevation reached per episode (m)">
        <Chart data={epData} xKey="ep" lines={[{ key: 'maxElev', color: '#7ee0a266', name: 'raw' }, { key: 'maxElevAvg', color: '#4ade80', name: 'avg' }]} />
      </Card>
      <Card title="Success rate (%)" note="rolling 30 training episodes">
        <Chart data={epData} xKey="ep" lines={[{ key: 'success', color: '#a78bfa', name: 'success %' }]} />
      </Card>
      <Card title="Deterministic evaluations" note="separate from training; policy is not updated">
        <Chart data={evData} xKey="n" xLabel="eval #" lines={[{ key: 'success', color: '#a78bfa', name: 'success %' }, { key: 'elev', color: '#4ade80', name: 'mean max elev (m)' }]} />
      </Card>
      <Card title="Wheel slip & backsliding (episode means)">
        <Chart data={epData} xKey="ep" lines={[{ key: 'slip', color: '#f87171', name: 'slip' }, { key: 'backSlide', color: '#facc15', name: 'backslide' }]} />
      </Card>
      <Card title="PPO losses">
        <Chart data={upData} xKey="step" xLabel="env steps" lines={[{ key: 'actor', color: '#60a5fa', name: 'actor' }, { key: 'critic', color: '#f472b6', name: 'critic' }]} />
      </Card>
      <Card title="Policy entropy" note="falls as the policy becomes decisive">
        <Chart data={upData} xKey="step" lines={[{ key: 'entropy', color: '#34d399', name: 'entropy' }]} />
      </Card>
      <Card title="Policy std per action (exploration)">
        <Chart data={upData} xKey="step" lines={[{ key: 'std0', color: '#facc15', name: 'throttle' }, { key: 'std1', color: '#60a5fa', name: 'steering' }, { key: 'std2', color: '#f87171', name: 'brake' }]} />
      </Card>
      <Card title="Approx KL & clip fraction">
        <Chart data={upData} xKey="step" lines={[{ key: 'kl', color: '#c084fc', name: 'approx KL' }, { key: 'clip', color: '#fb923c', name: 'clip fraction' }]} />
      </Card>
      <Card title="Critic explained variance" note="1.0 = perfect value prediction">
        <Chart data={upData} xKey="step" lines={[{ key: 'ev', color: '#2dd4bf', name: 'explained var' }]} />
      </Card>
    </div>
  )
}
