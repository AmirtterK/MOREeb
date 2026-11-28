import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { Line } from '@react-three/drei'
import * as THREE from 'three'
import { live } from '../live'
import { useApp } from '../store'

/** Path of the truck in the current episode, built only from streamed Python frames. */
export function Trail() {
  const show = useApp((s) => s.showTrail)
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(12000), 3))
    g.setDrawRange(0, 0)
    return g
  }, [])
  const obj = useMemo(() => {
    const l = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: '#fff2a8', transparent: true, opacity: 0.9 }))
    l.frustumCulled = false
    return l
  }, [geo])
  const last = useRef(-1)
  useFrame(() => {
    const n = live.trail.length
    const stamp = live.frameAt + n
    if (stamp === last.current) return
    last.current = stamp
    const attr = geo.getAttribute('position') as THREE.BufferAttribute
    const arr = attr.array as Float32Array
    const len = Math.min(n, arr.length)
    for (let i = 0; i < len; i++) arr[i] = live.trail[i]
    attr.needsUpdate = true
    geo.setDrawRange(0, Math.floor(len / 3))
    geo.computeBoundingSphere()
  })
  if (!show) return null
  return (
    <primitive object={obj} />
  )
}

/** Past episodes the user picked, drawn from trajectories Python recorded. */
export function Ghosts() {
  const show = useApp((s) => s.showGhosts)
  const paths = useApp((s) => s.paths)
  const sel = useApp((s) => s.selectedEp)
  const a = useApp((s) => s.compareA)
  const b = useApp((s) => s.compareB)
  const items = useMemo(() => {
    const out: { id: number; color: string }[] = []
    if (sel != null && sel !== a && sel !== b) out.push({ id: sel, color: '#ffffff' })
    if (a != null) out.push({ id: a, color: '#22d3ee' })
    if (b != null) out.push({ id: b, color: '#e879f9' })
    return out
  }, [sel, a, b])
  const pts = useMemo(() => {
    const m: Record<number, THREE.Vector3[]> = {}
    for (const it of items) {
      const p = paths[it.id]
      if (p && p.length > 1) m[it.id] = p.map((q) => new THREE.Vector3(q[0], q[1] + 0.5, q[2]))
    }
    return m
  }, [items, paths])
  if (!show) return null
  return (
    <group>
      {items.map((it) => pts[it.id] && <Line key={it.id} points={pts[it.id]} color={it.color} lineWidth={2.5} transparent opacity={0.85} />)}
    </group>
  )
}
