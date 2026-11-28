export interface TerrainData {
  x0: number; z0: number; dx: number; nx: number; nz: number
  heights: number[]; mu: number[]
  summit: [number, number, number]; hmax: number
}

export interface VehicleConfig {
  wheel_radius: number; wheel_x: number; axle_front: number; axle_rear: number
  susp_len: number; susp_travel: number; max_steer: number
  [k: string]: number | string[] | number[]
}

/** Vehicle state exactly as produced by the Python physics (world frame, Y up, Z = climb direction). */
export interface VehicleState {
  p: [number, number, number]
  q: [number, number, number, number] // w, x, y, z
  v: [number, number, number]
  wa: number[]    // accumulated wheel angle (rad)
  om: number[]
  comp: number[]  // suspension compression (m)
  slip: number[]
  sink: number[]
  mu: number[]
  steer: number
  ctrl?: number[] // actuated throttle, steering(-1..1), brake
  speed?: number
}

export interface Viz { a: number[][]; c: number[][]; mean: number[]; value: number }

export interface Frame extends VehicleState {
  type: 'frame'; seq: number; mode: 'train' | 'eval'; ep: number; t: number
  act: number[]; elev: number; dist: number; slip_mean: number
  obs?: number[]; viz?: Viz
}

export interface Stats {
  status: string; mode: string
  total_steps: number; target_steps: number; episodes: number; updates: number
  train_seconds: number; env_steps_per_sec: number; sim_speed: number; sim_realtime: number; eps_per_min: number
  episode: number; ep_reward: number; ep_steps: number; ep_time: number
  elev: number; max_elev_now: number; dist: number; speed: number; slip: number
  best_reward: number | null; best_elev: number; best_time: number | null
  recent_reward: number | null; recent_max_elev: number | null; success_rate: number | null; recent_n: number
  policy_std: number[] | null
}

export interface EpisodeRec {
  id: number; step: number; wall: number
  reason: string; success: boolean; steps: number; time: number; reward: number
  max_elev: number; max_progress: number; final_dist: number; final_x: number
  mean_slip: number; spin_frac: number; mean_thr: number; back_slide: number; mean_mu: number; mean_speed: number
}

export interface UpdateMetrics {
  update: number; step: number; episodes: number; wall: number
  actor_loss: number; critic_loss: number; entropy: number; approx_kl: number; clip_fraction: number
  explained_variance: number | null; policy_std: number[]; lr: number
}

export interface EvalResult {
  checkpoint: string; at_steps: number; episodes: number; success_rate: number; mean_reward: number
  mean_max_elev: number; best_max_elev: number; mean_slip: number; mean_time: number
}

export interface Checkpoint {
  name: string; steps: number | null; episodes: number | null; kind: string | null
  recent_reward: number | null; recent_max_elev: number | null; success_rate: number | null
}

export interface Feedback { episode: number; kind: string; text: string }

export interface Arch { obs_dim: number; actor: number[]; critic: number[]; actions: string[]; parameters: number; activation: string }

export interface Config {
  env: Record<string, number>; vehicle: Record<string, any>; reward: Record<string, number>
  ppo: Record<string, any>; arch: Arch; algorithm: string
  obs_labels: string[]; obs_groups: [string, number, number][]; speeds: number[]
}

export type CameraMode = 'chase' | 'side' | 'orbit' | 'analysis'
export type Tab = 'charts' | 'network' | 'episodes' | 'eval'
