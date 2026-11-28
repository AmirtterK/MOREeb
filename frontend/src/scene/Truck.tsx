import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import type { VehicleConfig, VehicleState } from '../types'

const UP = new THREE.Vector3(0, 1, 0)
// scratch objects: nothing is allocated per frame, so the garbage collector never causes a hitch
const _d = new THREE.Vector3(), _a = new THREE.Vector3(), _b = new THREE.Vector3()
const _hubIn = new THREE.Vector3(), _top = new THREE.Vector3()
const _qt = new THREE.Quaternion(), _sq = new THREE.Quaternion() // target / eased body attitude

function Bar({ innerRef, r = 0.04, color = '#111' }: { innerRef: React.Ref<THREE.Mesh>; r?: number; color?: string }) {
  return (
    <mesh ref={innerRef}>
      <cylinderGeometry args={[r, r, 1, 8]} />
      <meshStandardMaterial color={color} roughness={0.5} metalness={0.6} />
    </mesh>
  )
}

function setBar(m: THREE.Mesh | null, a: THREE.Vector3, b: THREE.Vector3) {
  if (!m) return
  const d = _d.copy(b).sub(a)
  const len = d.length()
  m.position.copy(a).addScaledVector(d, 0.5)
  m.quaternion.setFromUnitVectors(UP, d.normalize())
  m.scale.set(1, len, 1)
}

function Wheel({ r, w, innerRef }: { r: number; w: number; innerRef: React.Ref<THREE.Group> }) {
  // the 20 paddle lugs are merged into one mesh: 4 draw calls for all four wheels instead of 80
  const lugGeo = useMemo(() => {
    const parts: THREE.BufferGeometry[] = []
    for (let i = 0; i < 20; i++) {
      const a = (i / 20) * Math.PI * 2
      const g = new THREE.BoxGeometry(w * 0.96, r * 0.1, r * 0.2)
      g.applyMatrix4(new THREE.Matrix4().compose(
        new THREE.Vector3(0, Math.sin(a) * r * 0.99, Math.cos(a) * r * 0.99),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(-a + Math.PI / 2, 0, 0)),
        new THREE.Vector3(1, 1, 1)))
      parts.push(g)
    }
    const m = mergeGeometries(parts)!
    parts.forEach((p) => p.dispose())
    return m
  }, [r, w])
  return (
    <group ref={innerRef}>
      <group rotation={[0, 0, Math.PI / 2]}>
        <mesh castShadow>
          <cylinderGeometry args={[r * 0.94, r * 0.94, w, 24]} />
          <meshStandardMaterial color="#141414" roughness={0.95} />
        </mesh>
        <mesh>
          <cylinderGeometry args={[r * 0.55, r * 0.55, w * 1.02, 20]} />
          <meshStandardMaterial color="#b9b9b9" metalness={0.8} roughness={0.35} />
        </mesh>
        <mesh>
          <cylinderGeometry args={[r * 0.2, r * 0.2, w * 1.08, 12]} />
          <meshStandardMaterial color="#e0a020" metalness={0.6} roughness={0.4} />
        </mesh>
      </group>
      {/* paddle/knobby lugs: visible spin */}
      <mesh geometry={lugGeo}>
        <meshStandardMaterial color="#0c0c0c" roughness={1} />
      </mesh>
    </group>
  )
}

export default function Truck({ getState, cfg }: { getState: () => VehicleState | null; cfg: VehicleConfig }) {
  const root = useRef<THREE.Group>(null)
  const wheels = [useRef<THREE.Group>(null), useRef<THREE.Group>(null), useRef<THREE.Group>(null), useRef<THREE.Group>(null)]
  const arms = Array.from({ length: 16 }, () => useRef<THREE.Mesh>(null)) // 4 per wheel: upper, lower, shock, tie
  const R = cfg.wheel_radius
  const W = 0.55
  // per-frame low-pass state (same idea as the folio car: ease pitch/roll and the suspension spring every render frame)
  const att = useRef({ init: false, comp: [0, 0, 0, 0], px: 0, py: 0, pz: 0 })
  const mounts = useMemo(() => {
    const x = cfg.wheel_x
    return [
      new THREE.Vector3(x, 0, cfg.axle_front), new THREE.Vector3(-x, 0, cfg.axle_front),
      new THREE.Vector3(x, 0, cfg.axle_rear), new THREE.Vector3(-x, 0, cfg.axle_rear),
    ]
  }, [cfg])

  useFrame((_, dt) => {
    const s = getState()
    if (!s || !root.current) return
    root.current.position.set(s.p[0], s.p[1], s.p[2])
    const A = att.current
    const jump = !A.init || Math.hypot(s.p[0] - A.px, s.p[1] - A.py, s.p[2] - A.pz) > 6 // new episode / replay seek: snap, don't glide
    _qt.set(s.q[1], s.q[2], s.q[3], s.q[0])
    if (jump) {
      _sq.copy(_qt)
      for (let i = 0; i < 4; i++) A.comp[i] = s.comp[i]
      A.init = true
    } else {
      _sq.slerp(_qt, 1 - Math.exp(-Math.min(dt, 0.05) * 16))
    }
    A.px = s.p[0]; A.py = s.p[1]; A.pz = s.p[2]
    root.current.quaternion.copy(_sq)
    const kc = 1 - Math.exp(-Math.min(dt, 0.05) * 22)
    for (let i = 0; i < 4; i++) A.comp[i] += (s.comp[i] - A.comp[i]) * kc
    for (let i = 0; i < 4; i++) {
      const hubY = -(cfg.susp_len - A.comp[i] - R)
      const m = mounts[i]
      const side = Math.sign(m.x)
      const g = wheels[i].current
      if (g) {
        g.position.set(m.x, hubY, m.z)
        g.rotation.set(s.wa[i], i < 2 ? s.steer : 0, 0, 'YXZ')
        // wheel angle is rotation about axle after steering: YXZ order applies steer first
      }
      _hubIn.set(m.x - side * 0.28, hubY, m.z)
      setBar(arms[i * 4].current, _a.set(side * 0.55, -0.12, m.z), _top.copy(_hubIn).setY(hubY + 0.12))
      setBar(arms[i * 4 + 1].current, _a.set(side * 0.55, -0.45, m.z), _top.copy(_hubIn).setY(hubY - 0.12))
      setBar(arms[i * 4 + 2].current, _a.set(side * 0.75, 0.35, m.z), _top.set(_hubIn.x + side * 0.1, hubY + 0.25, m.z))
      setBar(arms[i * 4 + 3].current, _b.set(side * 0.3, -0.35, m.z + (i < 2 ? -0.35 : 0.35)), _hubIn)
    }
  })

  return (
    <group ref={root}>
      {/* reinforced ladder chassis */}
      <mesh position={[0, -0.28, 0]} castShadow>
        <boxGeometry args={[1.3, 0.22, 4.4]} />
        <meshStandardMaterial color="#1d1d1d" metalness={0.7} roughness={0.5} />
      </mesh>
      {/* skid plate */}
      <mesh position={[0, -0.42, 0.2]} castShadow>
        <boxGeometry args={[1.1, 0.06, 2.6]} />
        <meshStandardMaterial color="#8d8d8d" metalness={0.9} roughness={0.35} />
      </mesh>
      {/* hood */}
      <mesh position={[0, 0.22, 1.55]} castShadow>
        <boxGeometry args={[1.85, 0.5, 1.5]} />
        <meshStandardMaterial color="#d9461a" roughness={0.45} metalness={0.25} />
      </mesh>
      {/* cab */}
      <mesh position={[0, 0.72, -0.15]} castShadow>
        <boxGeometry args={[1.8, 0.8, 1.7]} />
        <meshStandardMaterial color="#d9461a" roughness={0.45} metalness={0.25} />
      </mesh>
      <mesh position={[0, 0.78, 0.69]} rotation={[0.35, 0, 0]}>
        <boxGeometry args={[1.6, 0.55, 0.05]} />
        <meshStandardMaterial color="#15232c" roughness={0.1} metalness={0.8} />
      </mesh>
      <mesh position={[0, 0.78, -0.2]}>
        <boxGeometry args={[1.84, 0.4, 1.2]} />
        <meshStandardMaterial color="#15232c" roughness={0.1} metalness={0.8} />
      </mesh>
      {/* bed */}
      <mesh position={[0, 0.3, -1.65]} castShadow>
        <boxGeometry args={[1.9, 0.5, 1.5]} />
        <meshStandardMaterial color="#f1ead9" roughness={0.5} />
      </mesh>
      {/* white racing stripe */}
      <mesh position={[0, 0.48, 1.55]}>
        <boxGeometry args={[0.35, 0.02, 1.5]} />
        <meshStandardMaterial color="#f7f2e6" />
      </mesh>
      {/* bumpers */}
      <mesh position={[0, -0.12, 2.45]} castShadow>
        <boxGeometry args={[1.9, 0.18, 0.15]} />
        <meshStandardMaterial color="#111" metalness={0.8} roughness={0.4} />
      </mesh>
      <mesh position={[0, -0.1, -2.5]} castShadow>
        <boxGeometry args={[1.9, 0.18, 0.15]} />
        <meshStandardMaterial color="#111" metalness={0.8} roughness={0.4} />
      </mesh>
      {/* roll cage */}
      {[[-0.8, -0.8], [0.8, -0.8], [-0.8, 0.55], [0.8, 0.55]].map(([x, z], i) => (
        <mesh key={i} position={[x, 0.95, z]} castShadow>
          <cylinderGeometry args={[0.035, 0.035, 0.7, 8]} />
          <meshStandardMaterial color="#111" metalness={0.7} roughness={0.4} />
        </mesh>
      ))}
      <mesh position={[0, 1.3, -0.12]} castShadow>
        <boxGeometry args={[1.7, 0.05, 1.5]} />
        <meshStandardMaterial color="#111" metalness={0.7} roughness={0.4} />
      </mesh>
      {/* roof light bar */}
      <mesh position={[0, 1.38, 0.55]}>
        <boxGeometry args={[1.3, 0.1, 0.12]} />
        <meshStandardMaterial color="#fff6c8" emissive="#ffd86a" emissiveIntensity={1.2} />
      </mesh>
      {/* suspension linkage + wheels */}
      {arms.map((r, i) => (
        <Bar key={i} innerRef={r} r={i % 4 === 2 ? 0.06 : 0.035} color={i % 4 === 2 ? '#f0b400' : '#222'} />
      ))}
      {wheels.map((r, i) => (
        <Wheel key={i} innerRef={r} r={R} w={W} />
      ))}
    </group>
  )
}
