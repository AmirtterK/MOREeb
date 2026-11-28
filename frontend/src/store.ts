import { create } from 'zustand'
import type { CameraMode, Checkpoint, Config, EpisodeRec, EvalResult, Feedback, Stats, Tab, TerrainData, UpdateMetrics, VehicleConfig, VehicleState } from './types'

export type Conn = 'connecting' | 'connected' | 'disconnected'

interface AppState {
  terrain: TerrainData | null
  vehicleCfg: VehicleConfig | null
  /** Settled-suspension pose from the Python physics, shown only until the first live frame arrives. */
  vehicle: VehicleState | null
  loadError: string | null
  conn: Conn
  status: string
  evalLabel: string | null
  config: Config | null
  stats: Stats | null
  episodes: EpisodeRec[]
  updates: UpdateMetrics[]
  evals: EvalResult[]
  feedback: Feedback[]
  checkpoints: Checkpoint[]
  notice: string | null
  error: string | null
  paths: Record<number, number[][]>
  replayEp: number | null
  replayNote: string | null
  compareA: number | null
  compareB: number | null
  selectedEp: number | null
  showTraction: boolean
  showGhosts: boolean
  showTrail: boolean
  showForces: boolean
  showDust: boolean
  showNet: boolean
  cameraMode: CameraMode
  tab: Tab
  setData: (d: Partial<AppState>) => void
}

export const useApp = create<AppState>((set) => ({
  terrain: null, vehicleCfg: null, vehicle: null, loadError: null,
  conn: 'connecting', status: 'idle', evalLabel: null, config: null, stats: null,
  episodes: [], updates: [], evals: [], feedback: [], checkpoints: [],
  notice: null, error: null, paths: {},
  replayEp: null, replayNote: null, compareA: null, compareB: null, selectedEp: null,
  showTraction: false, showGhosts: true, showTrail: true, showForces: false, showDust: true, showNet: true,
  cameraMode: 'chase', tab: 'charts',
  setData: (d) => set(d),
}))
