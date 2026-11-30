import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import * as THREE from 'three'
import type { VehicleConfig, VehicleState } from '../types'

/**
 * Toyota Hilux single-cab pickup (2008) from public/models/hilux.glb.
 *
 * The original GLB had the wheels baked into the body and 1M triangles. It was rebuilt offline into
 * five parts (body + wheel_FL/FR/RL/RR, each wheel centred on its own hub) at about 119k triangles,
 * scaled to real size (length 5.3 m, track 1.47 m, wheelbase 2.93 m, tyre rolling radius 0.363 m),
 * and moved so the origin is the centre of mass (front axle 1.316 m ahead) with y = 0 at the tyre
 * contact line. Python physics drives the pose, wheel spin angle, steering and suspension; nothing
 * here feeds back into the simulation.
 */

const MODEL_URL = 'models/hilux.glb' // relative, so it also works when hosted in a sub-folder
const UP = new THREE.Vector3(0, 1, 0)
const WHEEL_NAMES = ['wheel_FL', 'wheel_FR', 'wheel_RL', 'wheel_RR'] // same order as the physics mounts

function Bar({ innerRef, r = 0.04, color = '#111' }: { innerRef: React.Ref<THREE.Mesh>; r?: number; color?: string }) {
  return (
    <mesh ref={innerRef} castShadow>
      <cylinderGeometry args={[r, r, 1, 10]} />
      <meshStandardMaterial color={color} roughness={0.55} metalness={0.6} />
    </mesh>
  )
}

function setBar(m: THREE.Mesh | null, a: THREE.Vector3, b: THREE.Vector3) {
  if (!m) return
  const d = b.clone().sub(a)
  const len = d.length()
  m.position.copy(a).addScaledVector(d, 0.5)
  m.quaternion.setFromUnitVectors(UP, d.normalize())
  m.scale.set(1, len, 1)
}

export default function Truck({ getState, cfg }: { getState: () => VehicleState | null; cfg: VehicleConfig }) {
  const { scene } = useGLTF(MODEL_URL)
  const root = useRef<THREE.Group>(null)
  const wheelRefs = [useRef<THREE.Group>(null), useRef<THREE.Group>(null), useRef<THREE.Group>(null), useRef<THREE.Group>(null)]
  const axleRefs = [useRef<THREE.Mesh>(null), useRef<THREE.Mesh>(null)]
  const diffRefs = [useRef<THREE.Mesh>(null), useRef<THREE.Mesh>(null)]
  const R = cfg.wheel_radius

  const mounts = useMemo(() => {
    const x = cfg.wheel_x
    return [
      new THREE.Vector3(x, 0, cfg.axle_front), new THREE.Vector3(-x, 0, cfg.axle_front),
      new THREE.Vector3(x, 0, cfg.axle_rear), new THREE.Vector3(-x, 0, cfg.axle_rear),
    ]
  }, [cfg])

  // where the ground sits in the body frame when the truck is at rest
  const G = useMemo(() => {
    const mass = Number(cfg.mass ?? 1800)
    const k = Number(cfg.susp_k ?? 23500)
    return -(cfg.susp_len - (mass * 9.81) / (4 * k))
  }, [cfg])

  // private copy of the model, split into the body and four independently driven wheels
  const parts = useMemo(() => {
    const clone = scene.clone(true)
    clone.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.isMesh) {
        m.castShadow = true
        m.receiveShadow = true
        const mat = m.material as THREE.MeshStandardMaterial
        mat.metalness = 0.12
        mat.roughness = 0.6
      }
    })
    const body = clone.getObjectByName('body') ?? clone
    const wheels = WHEEL_NAMES.map((n) => {
      const w = clone.getObjectByName(n) as THREE.Object3D
      w.removeFromParent()
      w.position.set(0, 0, 0) // the mesh is already centred on its hub; the hub moves with the suspension
      return w
    })
    body.removeFromParent()
    return { body, wheels }
  }, [scene])

  useFrame(() => {
    const s = getState()
    if (!s || !root.current) return
    root.current.position.set(s.p[0], s.p[1], s.p[2])
    root.current.quaternion.set(s.q[1], s.q[2], s.q[3], s.q[0])
    const hubs: THREE.Vector3[] = []
    for (let i = 0; i < 4; i++) {
      const hubY = -(cfg.susp_len - s.comp[i] - R)
      const m = mounts[i]
      const hub = new THREE.Vector3(m.x, hubY, m.z)
      hubs.push(hub)
      const g = wheelRefs[i].current
      if (g) {
        g.position.copy(hub)
        // YXZ: spin about the axle first, then steer about the vertical axis (front wheels only)
        g.rotation.set(s.wa[i], i < 2 ? s.steer : 0, 0, 'YXZ')
      }
    }
    // solid axle tubes + differential housings follow the hubs, so nothing floats under the body
    for (let a = 0; a < 2; a++) {
      const hr = hubs[a * 2]
      const hl = hubs[a * 2 + 1]
      setBar(axleRefs[a].current, new THREE.Vector3(hr.x - 0.2, hr.y, hr.z), new THREE.Vector3(hl.x + 0.2, hl.y, hl.z))
      const d = diffRefs[a].current
      if (d) d.position.set(0, (hr.y + hl.y) / 2, hr.z)
    }
  })

  return (
    <group ref={root}>
      <group position={[0, G, 0]}>
        <primitive object={parts.body} />
      </group>
      {parts.wheels.map((w, i) => (
        <group key={i} ref={wheelRefs[i]}>
          <primitive object={w} />
        </group>
      ))}
      {diffRefs.map((d, i) => (
        <mesh key={i} ref={d} scale={[1, 1, 0.85]}>
          <sphereGeometry args={[0.14, 14, 12]} />
          <meshStandardMaterial color="#262626" metalness={0.7} roughness={0.5} />
        </mesh>
      ))}
      {axleRefs.map((a, i) => (
        <Bar key={i} innerRef={a} r={0.045} color="#1c1c1c" />
      ))}
    </group>
  )
}

useGLTF.preload(MODEL_URL)
