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

/** How far the decorative dune flank extends past the playable area, and the desert-floor height it settles to. */
export const APRON = 260
export const GROUND_Y = -12.5

/** Axis values going outward from `start`: steps grow geometrically so the far flank needs few vertices. */
function outward(start: number, dir: 1 | -1, dx: number) {
  const out: number[] = []
  let s = dx, d = 0
  while (d < APRON - 1e-6) {
    s = Math.min(s * 1.25, 45)
    d = Math.min(APRON, d + s)
    out.push(start + dir * d)
  }
  return out
}

/**
 * ONE watertight mesh. The inner part reproduces the Python heightfield sample-for-sample (this is what the physics
 * drives on). Outside the playable rectangle the surface is purely decorative: it continues from the edge height and
 * flows down to the desert floor, so the dune no longer ends in a slab with a visible cut-off edge.
 */
function build(t: TerrainData) {
  const { nx, nz, dx, x0, z0, heights, mu } = t
  const xL = x0 + (nx - 1) * dx, zL = z0 + (nz - 1) * dx
  const ox0 = outward(x0, -1, dx).reverse(), ox1 = outward(xL, 1, dx)
  const oz0 = outward(z0, -1, dx).reverse(), oz1 = outward(zL, 1, dx)
  const xs = [...ox0, ...Array.from({ length: nx }, (_, i) => x0 + i * dx), ...ox1]
  const zs = [...oz0, ...Array.from({ length: nz }, (_, j) => z0 + j * dx), ...oz1]
  const NX = xs.length, NZ = zs.length
  const n = NX * NZ
  const pos = new Float32Array(n * 3), uv = new Float32Array(n * 2)
  const H = new Float32Array(n)
  const edgeMu = new Float32Array(n)
  const inside = new Uint8Array(n)
  for (let j = 0; j < NZ; j++)
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i
      const X = xs[i], Z = zs[j]
      const ci = Math.min(nx - 1, Math.max(0, Math.round((X - x0) / dx)))
      const cj = Math.min(nz - 1, Math.max(0, Math.round((Z - z0) / dx)))
      const he = heights[cj * nx + ci]
      const d = Math.hypot(X - (x0 + ci * dx), Z - (z0 + cj * dx))
      const u = Math.min(1, d / APRON)
      const w = (1 - u) * (1 - u)
      H[k] = d < 1e-6 ? he : GROUND_Y + (he - GROUND_Y) * w
      edgeMu[k] = mu[cj * nx + ci]
      inside[k] = d < 1e-6 ? 1 : 0
      pos.set([X, H[k], Z], k * 3)
      uv.set([X / 7, Z / 7], k * 2)
    }
  const sand = new Float32Array(n * 3), trac = new Float32Array(n * 3)
  const c = new THREE.Color()
  for (let j = 0; j < NZ; j++)
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i
      const X = xs[i], Z = zs[j]
      const iL = Math.max(0, i - 1), iR = Math.min(NX - 1, i + 1)
      const lee = Math.max(-1, Math.min(1, (H[j * NX + iR] - H[j * NX + iL]) / (xs[iR] - xs[iL]) * 1.5))
      const streak = Math.sin(X * 0.31 + Z * 0.12) * Math.sin(Z * 0.23 - X * 0.07) * 0.5 + 0.5
      const f = 0.55 + 0.25 * streak - 0.22 * lee
      sand.set([0.93 * f + 0.14, 0.64 * f + 0.1, 0.32 * f + 0.05], k * 3)
      tractionColor(edgeMu[k], c)
      const dim = inside[k] ? 1 : 0.3 // the overlay is only meaningful where the physics runs
      trac.set([c.r * dim, c.g * dim, c.b * dim], k * 3)
    }
  const idx = new Uint32Array((NX - 1) * (NZ - 1) * 6)
  let p = 0
  for (let j = 0; j < NZ - 1; j++)
    for (let i = 0; i < NX - 1; i++) {
      const a = j * NX + i, b = a + 1, d = a + NX, e = d + 1
      idx[p++] = a; idx[p++] = d; idx[p++] = b; idx[p++] = b; idx[p++] = d; idx[p++] = e
    }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2))
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(sand), 3))
  g.setIndex(new THREE.BufferAttribute(idx, 1))
  g.computeVertexNormals()
  return { geometry: g, sand, trac }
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
