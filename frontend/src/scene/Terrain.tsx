import { useMemo } from 'react'
import * as THREE from 'three'
import { useApp } from '../store'
import type { TerrainData } from '../types'

/** Traction colour ramp. Thresholds match the legend (dark red < orange < yellow < green). */
export function tractionColor(mu: number, out: THREE.Color) {
  const stops: [number, [number, number, number]][] = [
    [0.22, [0.45, 0.02, 0.02]], // dark red  - poor
    [0.5, [0.85, 0.2, 0.05]],
    [0.62, [1.0, 0.55, 0.05]], // orange    - moderate
    [0.78, [1.0, 0.9, 0.1]], // yellow    - good
    [0.92, [0.15, 0.85, 0.2]], // green     - excellent
  ]
  if (mu <= stops[0][0]) return out.setRGB(...stops[0][1])
  for (let i = 1; i < stops.length; i++) {
    if (mu <= stops[i][0]) {
      const [a, ca] = stops[i - 1]
      const [b, cb] = stops[i]
      const t = (mu - a) / (b - a)
      return out.setRGB(ca[0] + (cb[0] - ca[0]) * t, ca[1] + (cb[1] - ca[1]) * t, ca[2] + (cb[2] - ca[2]) * t)
    }
  }
  return out.setRGB(...stops[stops.length - 1][1])
}

function sandTexture() {
  const s = 512
  const c = document.createElement('canvas')
  c.width = c.height = s
  const g = c.getContext('2d')!
  g.fillStyle = '#808080'
  g.fillRect(0, 0, s, s)
  const img = g.getImageData(0, 0, s, s)
  for (let y = 0; y < s; y++)
    for (let x = 0; x < s; x++) {
      const u = x / s * Math.PI * 2, v = y / s * Math.PI * 2
      const r = Math.sin(u * 6 + Math.sin(v * 3) * 1.8) * 0.5 + Math.sin(u * 13 + v * 2 + Math.sin(v * 5)) * 0.25
      const n = (Math.random() - 0.5) * 0.35
      const val = Math.max(0, Math.min(255, 128 + (r + n) * 90))
      const i = (y * s + x) * 4
      img.data[i] = img.data[i + 1] = img.data[i + 2] = val
      img.data[i + 3] = 255
    }
  g.putImageData(img, 0, 0)
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.anisotropy = 8
  return t
}

function build(t: TerrainData) {
  const { nx, nz, dx, x0, z0, heights, mu } = t
  const n = nx * nz
  const pos = new Float32Array(n * 3)
  const uv = new Float32Array(n * 2)
  const sandCol = new Float32Array(n * 3)
  const tracCol = new Float32Array(n * 3)
  const c = new THREE.Color()
  for (let j = 0; j < nz; j++)
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i
      const x = x0 + i * dx, z = z0 + j * dx
      pos.set([x, heights[k], z], k * 3)
      uv.set([x / 7, z / 7], k * 2)
      // wind-streaked golden sand (purely cosmetic variation)
      const hL = heights[j * nx + Math.max(0, i - 1)], hR = heights[j * nx + Math.min(nx - 1, i + 1)]
      const lee = Math.max(-1, Math.min(1, (hR - hL) / (2 * dx) * 1.5))
      const streak = Math.sin(x * 0.31 + z * 0.12) * Math.sin(z * 0.23 - x * 0.07) * 0.5 + 0.5
      const f = 0.55 + 0.25 * streak - 0.22 * lee
      sandCol.set([0.93 * f + 0.14, 0.64 * f + 0.1, 0.32 * f + 0.05], k * 3)
      tractionColor(mu[k], c)
      tracCol.set([c.r, c.g, c.b], k * 3)
    }
  const idx: number[] = []
  for (let j = 0; j < nz - 1; j++)
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, d = a + nx, e = d + 1
      idx.push(a, d, b, b, d, e)
    }
  // skirts so the dune never shows a hole at its borders
  const skirtY = -40
  const addSkirt = (ids: number[]) => {
    const base = pos.length / 3
    const extra: number[] = []
    ids.forEach((k) => extra.push(pos[k * 3], skirtY, pos[k * 3 + 2]))
    return { base, extra }
  }
  const edges = [
    Array.from({ length: nx }, (_, i) => i),
    Array.from({ length: nx }, (_, i) => (nz - 1) * nx + i),
    Array.from({ length: nz }, (_, j) => j * nx),
    Array.from({ length: nz }, (_, j) => j * nx + nx - 1),
  ]
  const P = Array.from(pos), U = Array.from(uv), S = Array.from(sandCol), T = Array.from(tracCol)
  edges.forEach((ids, e) => {
    const { base, extra } = addSkirt(ids)
    P.push(...extra)
    ids.forEach((k) => { U.push(0, 0); S.push(sandCol[k * 3] * 0.6, sandCol[k * 3 + 1] * 0.6, sandCol[k * 3 + 2] * 0.6); T.push(tracCol[k * 3], tracCol[k * 3 + 1], tracCol[k * 3 + 2]) })
    for (let m = 0; m < ids.length - 1; m++) {
      const a = ids[m], b = ids[m + 1], a2 = base + m, b2 = base + m + 1
      if (e % 2 === 0) idx.push(a, a2, b, b, a2, b2)
      else idx.push(a, b, a2, b, b2, a2)
    }
  })
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3))
  g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2))
  g.setAttribute('color', new THREE.Float32BufferAttribute(S, 3))
  g.setIndex(idx)
  g.computeVertexNormals()
  return { geometry: g, sand: new Float32Array(S), trac: new Float32Array(T) }
}

export default function Terrain() {
  const terrain = useApp((s) => s.terrain)!
  const showTraction = useApp((s) => s.showTraction)
  const built = useMemo(() => build(terrain), [terrain])
  const bump = useMemo(() => sandTexture(), [])
  const colorAttr = built.geometry.getAttribute('color') as THREE.BufferAttribute
  colorAttr.array.set(showTraction ? built.trac : built.sand)
  colorAttr.needsUpdate = true
  return (
    <mesh geometry={built.geometry} castShadow receiveShadow>
      <meshStandardMaterial
        vertexColors
        roughness={showTraction ? 0.95 : 0.92}
        metalness={0}
        bumpMap={showTraction ? null : bump}
        bumpScale={showTraction ? 0 : 2.2}
      />
    </mesh>
  )
}
