import { memo, useMemo } from 'react'
import { Line } from 'react-chartjs-2'
import {
  Chart as ChartJS, CategoryScale, Legend, LinearScale, LineElement, PointElement, Tooltip,
  type ChartData, type ChartOptions,
} from 'chart.js'
import { useApp } from '../store'
import { live } from '../live'

ChartJS.register(LinearScale, CategoryScale, PointElement, LineElement, Tooltip, Legend)

// Smoothness notes (see README): Chart.js mutates the existing canvas chart in place and tweens every
// update, new points slide out of the previous point, and the thinning stride only ever doubles so
// points keep their identity between updates instead of reshuffling.
const MAX_PTS = 300
const ANIM_MS = 450

type Pt = { x: number; y: number }

/** Stable thinning: stride is a power of two, so a point kept now stays kept as the series grows. */
function thin<T>(a: T[]): T[] {
  if (a.length <= MAX_PTS) return a
  const step = 2 ** Math.ceil(Math.log2(a.length / MAX_PTS))
  const out = a.filter((_, i) => i % step === 0)
  const last = a[a.length - 1]
  if (out[out.length - 1] !== last) out.push(last)
  return out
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

const GRID = 'rgba(255,255,255,0.08)'
const TICK = '#a1a1aa'

interface Line1 { name: string; color: string; pts: Pt[]; dash?: number[]; smooth?: boolean; width?: number }

function pts(rows: any[], xKey: string, key: string): Pt[] {
  const out: Pt[] = []
  for (const r of rows) {
    const y = r[key]
    if (typeof y === 'number' && Number.isFinite(y)) out.push({ x: r[xKey], y })
  }
  return out
}

/** New points start at the previous point's pixel position and slide out, instead of rising from the axis. */
const fromPrev = (axis: 'x' | 'y') => (ctx: any) => {
  try {
    if (ctx.type !== 'data' || !ctx.index) return undefined
    const prev = ctx.chart.getDatasetMeta(ctx.datasetIndex).data[ctx.index - 1]
    return prev ? prev.getProps([axis], true)[axis] : undefined
  } catch { return undefined }
}

function makeOptions(xLabel: string | undefined, multi: boolean, xKey: string): ChartOptions<'line'> {
  // Demo playback feeds ten charts several times a second: tweening them would keep ten canvases redrawing at 60 fps.
  const still = live.demo
  return {
    responsive: true,
    maintainAspectRatio: false,
    parsing: false,
    normalized: true,
    animation: still ? false : { duration: ANIM_MS, easing: 'easeOutCubic' },
    animations: (still ? undefined : {
      x: { type: 'number', easing: 'linear', duration: ANIM_MS, from: fromPrev('x') },
      y: { type: 'number', easing: 'linear', duration: ANIM_MS, from: fromPrev('y') },
    }) as any,
    transitions: { active: { animation: { duration: 0 } } },
    interaction: { mode: 'nearest', axis: 'x', intersect: false },
    elements: { point: { radius: 0, hoverRadius: 3 }, line: { borderWidth: 1.5 } },
    layout: { padding: { top: 2, right: 6, bottom: 0, left: 0 } },
    scales: {
      x: {
        type: 'linear',
        ticks: { color: TICK, font: { size: 10 }, maxTicksLimit: 6, maxRotation: 0, callback: (v) => (typeof v === 'number' && v >= 1000 ? `${Math.round(v / 1000)}k` : v) },
        grid: { color: GRID },
        title: xLabel ? { display: true, text: xLabel, color: 'rgba(161,161,170,0.6)', font: { size: 9 }, padding: 0 } : { display: false },
      },
      y: {
        type: 'linear',
        grace: '6%',
        ticks: { color: TICK, font: { size: 10 }, maxTicksLimit: 5 },
        grid: { color: GRID },
      },
    },
    plugins: {
      legend: multi ? { labels: { color: '#d4d4d8', boxWidth: 10, boxHeight: 2, font: { size: 10 } } } : { display: false },
      tooltip: {
        backgroundColor: '#18181b', borderColor: 'rgba(255,255,255,0.13)', borderWidth: 1, titleFont: { size: 11 }, bodyFont: { size: 11 },
        callbacks: {
          title: (items) => (items.length ? `${xKey} ${items[0].parsed.x}` : ''),
          label: (c) => `${c.dataset.label}: ${typeof c.parsed.y === 'number' ? c.parsed.y.toFixed(3) : c.parsed.y}`,
        },
      },
    },
  }
}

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

const Chart = memo(function Chart({ lines, xKey, xLabel }: { lines: Line1[]; xKey: string; xLabel?: string }) {
  const options = useMemo(() => makeOptions(xLabel, lines.length > 1, xKey), [xLabel, lines.length, xKey])
  const data = useMemo<ChartData<'line', Pt[]>>(() => ({
    datasets: lines.map((l) => ({
      label: l.name, data: l.pts, borderColor: l.color, backgroundColor: 'transparent', borderWidth: l.width ?? 1.5,
      borderDash: l.dash, pointRadius: 0, pointHoverRadius: 3, spanGaps: true,
      cubicInterpolationMode: l.smooth ? 'monotone' : 'default', tension: 0,
    })),
  }), [lines])
  if (lines.every((l) => l.pts.length < 2)) {
    return <div className="flex h-full items-center justify-center text-[11px] text-zinc-100/40">No data yet - start training.</div>
  }
  return <Line data={data as any} options={options} updateMode={live.demo ? 'none' : undefined} />
})

export default function Charts() {
  const episodes = useApp((s) => s.episodes)
  const updates = useApp((s) => s.updates)
  const evals = useApp((s) => s.evals)

  const ep = useMemo(() => {
    const r = movAvg(episodes.map((e) => e.reward), 20)
    const m = movAvg(episodes.map((e) => e.max_elev), 20)
    const sr = movAvg(episodes.map((e) => (e.success ? 100 : 0)), 30)
    const sl = movAvg(episodes.map((e) => e.mean_slip), 20)
    const bs = movAvg(episodes.map((e) => e.back_slide), 20)
    const rows = thin(episodes.map((e, i) => ({
      ep: e.id, reward: e.reward, rewardAvg: r[i], maxElev: e.max_elev, maxElevAvg: m[i], success: sr[i], slip: sl[i], backSlide: bs[i],
    })))
    const P = (k: string) => pts(rows, 'ep', k)
    return {
      reward: [{ name: 'raw', color: '#60a5fa55', pts: P('reward') }, { name: 'avg', color: '#60a5fa', pts: P('rewardAvg'), smooth: true, width: 2 }] as Line1[],
      elev: [{ name: 'raw', color: '#7ee0a255', pts: P('maxElev') }, { name: 'avg', color: '#4ade80', pts: P('maxElevAvg'), smooth: true, width: 2 }] as Line1[],
      success: [{ name: 'success %', color: '#a78bfa', pts: P('success'), smooth: true }] as Line1[],
      slip: [{ name: 'slip', color: '#f87171', pts: P('slip'), smooth: true }, { name: 'backslide', color: '#facc15', pts: P('backSlide'), smooth: true }] as Line1[],
    }
  }, [episodes])

  const up = useMemo(() => {
    const rows = thin(updates.map((u) => ({
      step: u.step, actor: u.actor_loss, critic: u.critic_loss, entropy: u.entropy, kl: u.approx_kl, clip: u.clip_fraction,
      ev: u.explained_variance, std0: u.policy_std?.[0], std1: u.policy_std?.[1], std2: u.policy_std?.[2],
    })))
    const P = (k: string) => pts(rows, 'step', k)
    return {
      loss: [{ name: 'actor', color: '#60a5fa', pts: P('actor') }, { name: 'critic', color: '#f472b6', pts: P('critic') }] as Line1[],
      entropy: [{ name: 'entropy', color: '#34d399', pts: P('entropy') }] as Line1[],
      std: [{ name: 'throttle', color: '#facc15', pts: P('std0') }, { name: 'steering', color: '#60a5fa', pts: P('std1') }, { name: 'brake', color: '#f87171', pts: P('std2') }] as Line1[],
      klclip: [{ name: 'approx KL', color: '#c084fc', pts: P('kl') }, { name: 'clip fraction', color: '#fb923c', pts: P('clip') }] as Line1[],
      ev: [{ name: 'explained var', color: '#2dd4bf', pts: P('ev') }] as Line1[],
    }
  }, [updates])

  const ev = useMemo(() => {
    const rows = evals.map((e, i) => ({ n: i + 1, success: e.success_rate * 100, elev: e.mean_max_elev }))
    return [{ name: 'success %', color: '#a78bfa', pts: pts(rows, 'n', 'success') }, { name: 'mean max elev (m)', color: '#4ade80', pts: pts(rows, 'n', 'elev') }] as Line1[]
  }, [evals])

  return (
    <div className="grid grid-cols-1 gap-2 pb-2">
      <Card title="Episode reward" note="thin = raw, bold = 20-ep average">
        <Chart xKey="ep" xLabel="episode" lines={ep.reward} />
      </Card>
      <Card title="Max elevation reached per episode (m)">
        <Chart xKey="ep" lines={ep.elev} />
      </Card>
      <Card title="Success rate (%)" note="rolling 30 training episodes">
        <Chart xKey="ep" lines={ep.success} />
      </Card>
      <Card title="Deterministic evaluations" note="separate from training; policy is not updated">
        <Chart xKey="n" xLabel="eval #" lines={ev} />
      </Card>
      <Card title="Wheel slip & backsliding (episode means)">
        <Chart xKey="ep" lines={ep.slip} />
      </Card>
      <Card title="PPO losses">
        <Chart xKey="step" xLabel="env steps" lines={up.loss} />
      </Card>
      <Card title="Policy entropy" note="falls as the policy becomes decisive">
        <Chart xKey="step" lines={up.entropy} />
      </Card>
      <Card title="Policy std per action (exploration)">
        <Chart xKey="step" lines={up.std} />
      </Card>
      <Card title="Approx KL & clip fraction">
        <Chart xKey="step" lines={up.klclip} />
      </Card>
      <Card title="Critic explained variance" note="1.0 = perfect value prediction">
        <Chart xKey="step" lines={up.ev} />
      </Card>
    </div>
  )
}