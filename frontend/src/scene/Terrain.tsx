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

/** Deterministic smooth value noise (no repeating pattern, no per-pixel speckle). */
function hash2(ix: number, iz: number) {
  let h = (ix * 374761393 + iz * 668265263) | 0
  h = Math.imul(h ^ (h >>> 13), 1274126177)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}
function vnoise(x: number, z: number) {
  const ix = Math.floor(x), iz = Math.floor(z)
  const fx = x - ix, fz = z - iz
  const u = fx * fx * (3 - 2 * fx), v = fz * fz * (3 - 2 * fz)
  const a = hash2(ix, iz), b = hash2(ix + 1, iz), c = hash2(ix, iz + 1), d = hash2(ix + 1, iz + 1)
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v // 0..1
}
function fbm(x: number, z: number) {
  return vnoise(x, z) * 0.55 + vnoise(x * 2.1 + 7.3, z * 2.1 - 3.1) * 0.3 + vnoise(x * 4.7 - 11.9, z * 4.7 + 5.5) * 0.15 // 0..1
}

/** Tileable, soft sand relief map: layered smooth noise stretched a little along the wind, no white-noise dots. */
function sandTexture() {
  const s = 256
  const c = document.createElement('canvas')
  c.width = c.height = s
  const g = c.getContext('2d')!
  const img = g.createImageData(s, s)
  const per = (x: number, z: number, p: number) => {
    // periodic value noise: wrap lattice coordinates so the texture tiles seamlessly
    const ix = Math.floor(x), iz = Math.floor(z)
    const fx = x - ix, fz = z - iz
    const u = fx * fx * (3 - 2 * fx), v = fz * fz * (3 - 2 * fz)
    const h = (i: number, j: number) => hash2(((i % p) + p) % p, ((j % p) + p) % p)
    const a = h(ix, iz), b = h(ix + 1, iz), cc = h(ix, iz + 1), d = h(ix + 1, iz + 1)
    return a + (b - a) * u + (cc - a) * v + (a - b - cc + d) * u * v
  }
  for (let y = 0; y < s; y++)
    for (let x = 0; x < s; x++) {
      const fx = x / s, fy = y / s
      const n = per(fx * 4, fy * 10, 4) * 0.5 + per(fx * 8 + 3, fy * 20, 8) * 0.3 + per(fx * 16, fy * 36, 16) * 0.2
      const val = Math.max(0, Math.min(255, 70 + n * 120))
      const i = (y * s + x) * 4
      img.data[i] = img.data[i + 1] = img.data[i + 2] = val
      img.data[i + 3] = 255
    }
  g.putImageData(img, 0, 0)
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.anisotropy = 4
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
      uv.set([x / 34, z / 34], k * 2)
      // golden sand: broad irregular patches + faint wind streaks + lee-side shading (purely cosmetic, not periodic)
      const hL = heights[j * nx + Math.max(0, i - 1)], hR = heights[j * nx + Math.min(nx - 1, i + 1)]
      const lee = Math.max(-1, Math.min(1, (hR - hL) / (2 * dx) * 1.5))
      const patch = fbm(x / 23, z / 31)
      const streak = vnoise(x / 3.2 + 40, z / 17 - 9)
      // steepness from central differences: steep faces get darker and warmer so the hill reads as a real climb
      const hD = heights[Math.max(0, j - 1) * nx + i], hU = heights[Math.min(nz - 1, j + 1) * nx + i]
      const steep = Math.min(1, Math.hypot((hR - hL) / (2 * dx), (hU - hD) / (2 * dx)) / 0.4)
      const f = (0.5 + 0.3 * patch + 0.12 * streak - 0.26 * lee) * (1 - 0.34 * steep * steep)
      sandCol.set([0.93 * f + 0.14, (0.64 * f + 0.1) * (1 - 0.1 * steep), (0.32 * f + 0.05) * (1 - 0.22 * steep)], k * 3)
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
    <mesh geometry={built.geometry} receiveShadow>
      <meshStandardMaterial
        vertexColors
        roughness={showTraction ? 0.95 : 0.92}
        metalness={0}
        bumpMap={showTraction ? null : bump}
        bumpScale={showTraction ? 0 : 1.2}
      />
    </mesh>
  )
}
