import { useMemo } from 'react'
import * as THREE from 'three'
import { useApp } from '../store'
import { APRON, GROUND_Y, TILE, getSandTexture } from './Terrain'
import type { TerrainData } from '../types'

/**
 * Decorative only (NOT part of the physics): ONE continuous sand hill that wraps all the way around the playable
 * hill like a bowl, as at Tal Moreeb where the hill sits inside a wall of giant dunes. It starts just outside the
 * terrain's decorative apron, climbs to a meandering crest, then falls back to the desert floor.
 * It uses the very same ripple texture (shared instance, same world-space UVs) and the same sand colouring as the
 * terrain mesh, so the two read as one material.
 */

const NA = 540 // segments around the ring
const NR = 64 // segments across the ring
const RING_WIDTH = 900 // m from the inner edge to the outer foot
const N_SUPER = 6 // superellipse exponent: a rounded rectangle that hugs the terrain footprint

const smooth = (x: number) => x * x * (3 - 2 * x)

/** Smooth periodic noise in the angle: the crest rises and falls, so it never looks like a ruler-straight wall. */
function ang(th: number) {
  return 0.5 * Math.sin(2 * th + 1.3) + 0.3 * Math.sin(3 * th + 0.4) + 0.2 * Math.sin(5 * th + 2.1) + 0.12 * Math.sin(8 * th + 0.7)
}

function buildRing(t: TerrainData) {
  const xMin = t.x0 - APRON, xMax = t.x0 + (t.nx - 1) * t.dx + APRON
  const zMin = t.z0 - APRON, zMax = t.z0 + (t.nz - 1) * t.dx + APRON
  const cx = (xMin + xMax) / 2, cz = (zMin + zMax) / 2
  const a = (xMax - xMin) / 2 + 70, b = (zMax - zMin) / 2 + 70
  const hillH = Math.max(10, t.summit[1] - GROUND_Y)
  const crest = Math.max(90, Math.min(190, hillH * 1.9)) // the surrounding wall is taller than the play hill

  const n = NA * (NR + 1)
  const pos = new Float32Array(n * 3), uv = new Float32Array(n * 2)
  const base = GROUND_Y - 0.1
  for (let i = 0; i < NA; i++) {
    const th = (i / NA) * Math.PI * 2
    const c = Math.cos(th), s = Math.sin(th)
    const rIn = Math.pow(Math.pow(Math.abs(c / a), N_SUPER) + Math.pow(Math.abs(s / b), N_SUPER), -1 / N_SUPER)
    const A = 0.8 + 0.2 * ang(th) // crest height varies around the ring
    const tc = 0.5 + 0.09 * Math.sin(3 * th + 2.0) // crest position varies too
    for (let j = 0; j <= NR; j++) {
      const u = j / NR
      const prof = u < tc ? smooth(u / tc) : 1 - smooth((u - tc) / (1 - tc))
      // secondary dune ridges riding on the big hill, running roughly parallel to the crest
      const rip = 1 + 0.1 * Math.sin(13 * th + 7 * u) + 0.06 * Math.sin(29 * th - 11 * u + 1.0)
      const h = crest * A * prof * rip * (0.55 + 0.45 * prof)
      const r = rIn + u * RING_WIDTH
      const k = i * (NR + 1) + j
      const X = cx + c * r, Z = cz + s * r
      pos.set([X, base + h, Z], k * 3)
      uv.set([X / TILE, Z / TILE], k * 2)
    }
  }
  const idx = new Uint32Array(NA * NR * 6)
  let p = 0
  for (let i = 0; i < NA; i++) {
    const i2 = (i + 1) % NA
    for (let j = 0; j < NR; j++) {
      const A = i * (NR + 1) + j, B = i2 * (NR + 1) + j, C = i * (NR + 1) + j + 1, D = i2 * (NR + 1) + j + 1
      idx[p++] = A; idx[p++] = B; idx[p++] = C
      idx[p++] = B; idx[p++] = D; idx[p++] = C
    }
  }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2))
  g.setIndex(new THREE.BufferAttribute(idx, 1))
  g.computeVertexNormals()

  // identical sand colouring to Terrain.build(): streaks + darker lee faces
  const nrm = g.getAttribute('normal') as THREE.BufferAttribute
  const col = new Float32Array(n * 3)
  for (let k = 0; k < n; k++) {
    const X = pos[k * 3], Z = pos[k * 3 + 2]
    const ny = Math.max(0.2, nrm.getY(k))
    const lee = Math.max(-1, Math.min(1, (-nrm.getX(k) / ny) * 1.5))
    const streak = Math.sin(X * 0.31 + Z * 0.12) * Math.sin(Z * 0.23 - X * 0.07) * 0.5 + 0.5
    const f = 0.58 + 0.18 * streak - 0.2 * lee
    col.set([0.93 * f + 0.14, 0.64 * f + 0.1, 0.32 * f + 0.05], k * 3)
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3))
  return g
}

export default function SurroundingHill() {
  const terrain = useApp((s) => s.terrain)!
  const geometry = useMemo(() => buildRing(terrain), [terrain])
  const bump = useMemo(() => getSandTexture(), [])
  // desert floor beyond the hill: same ripples (own repeat), colour matched to the terrain's average sand
  const floorBump = useMemo(() => {
    const t = bump.clone()
    t.repeat.set(8000 / TILE, 8000 / TILE)
    t.wrapS = t.wrapT = THREE.RepeatWrapping
    t.needsUpdate = true
    return t
  }, [bump])

  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, GROUND_Y - 0.15, 100]} receiveShadow>
        <circleGeometry args={[4000, 48]} />
        <meshStandardMaterial color="#c38743" roughness={0.93} metalness={0} bumpMap={floorBump} bumpScale={2.6} />
      </mesh>
      <mesh geometry={geometry}>
        <meshStandardMaterial vertexColors roughness={0.93} metalness={0} bumpMap={bump} bumpScale={2.6} />
      </mesh>
    </group>
  )
}
