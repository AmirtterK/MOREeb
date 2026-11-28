import { useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls, PerformanceMonitor, Sky } from '@react-three/drei'
import * as THREE from 'three'
import { useApp } from '../store'
import Terrain from './Terrain'
import Truck from './Truck'
import { Ghosts, Trail } from './Overlays'
import type { VehicleState } from '../types'

/** Flat desert floor around the hill. (The decorative background dune balls were removed.) */
function Ground() {
  return (
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -12.5, 100]} receiveShadow>
      <circleGeometry args={[4000, 32]} />
      <meshStandardMaterial color="#c88f4d" roughness={1} />
    </mesh>
  )
}
function Markers() {
  const t = useApp((s) => s.terrain)!
  const [sx, sy, sz] = t.summit
  return (
    <group>
      {/* summit flag */}
      <group position={[sx, sy, sz]}>
        <mesh position={[0, 5, 0]} castShadow>
          <cylinderGeometry args={[0.12, 0.12, 10, 8]} />
          <meshStandardMaterial color="#eee" />
        </mesh>
        <mesh position={[1.6, 8.6, 0]} castShadow>
          <boxGeometry args={[3.2, 1.8, 0.06]} />
          <meshStandardMaterial color="#e11d2e" emissive="#7a0a12" />
        </mesh>
        <mesh position={[0, 0.05, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[6, 7, 48]} />
          <meshBasicMaterial color="#ffffff" transparent opacity={0.7} side={THREE.DoubleSide} />
        </mesh>
      </group>
    </group>
  )
}

function StartLine() {
  const t = useApp((s) => s.terrain)!
  const y = useMemo(() => {
    const { nx, x0, z0, dx, heights } = t
    const i = Math.round((0 - x0) / dx), j = Math.round((6 - z0) / dx)
    return heights[j * nx + i]
  }, [t])
  return (
    <group position={[0, y, 6]}>
      <mesh position={[0, 0.06, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[34, 1.2]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.55} />
      </mesh>
    </group>
  )
}

const _p = new THREE.Vector3(), _fwd = new THREE.Vector3(), _want = new THREE.Vector3(), _tmp = new THREE.Vector3()
const _q = new THREE.Quaternion()
const _top = new THREE.Vector3(130, 100, -40), _topLook = new THREE.Vector3(0, 20, 78)

function Rig({ getState }: { getState: () => VehicleState | null }) {
  const mode = useApp((s) => s.cameraMode)
  const { camera } = useThree()
  const controls = useRef<any>(null)
  const smooth = useRef(new THREE.Vector3(0, 6, -20))
  const look = useRef(new THREE.Vector3(0, 3, 10))
  const sun = useRef<THREE.DirectionalLight>(null)

  useFrame((_, dt) => {
    const s = getState()
    const p = s ? _p.set(s.p[0], s.p[1], s.p[2]) : _p.set(0, 2, 6)
    if (s) _q.set(s.q[1], s.q[2], s.q[3], s.q[0]); else _q.identity()
    const fwd = _fwd.set(0, 0, 1).applyQuaternion(_q)
    fwd.y = 0
    if (fwd.lengthSq() < 1e-4) fwd.set(0, 0, 1)
    fwd.normalize()
    const k = 1 - Math.exp(-Math.min(dt, 0.1) * 4)
    if (mode === 'chase') {
      _want.copy(p).addScaledVector(fwd, -15).y += 6.5
      smooth.current.lerp(_want, k)
      camera.position.copy(smooth.current)
      _tmp.copy(p).addScaledVector(fwd, 8).y += 1.5
      look.current.lerp(_tmp, k)
      camera.lookAt(look.current)
    } else if (mode === 'side') {
      _want.copy(p); _want.x += 34; _want.y += 6; _want.z += 4
      smooth.current.lerp(_want, k)
      camera.position.copy(smooth.current)
      _tmp.copy(p); _tmp.y += 2; _tmp.z += 6
      look.current.lerp(_tmp, k)
      camera.lookAt(look.current)
    } else if (mode === 'analysis') {
      camera.position.lerp(_top, k)
      look.current.lerp(_topLook, k)
      camera.lookAt(look.current)
    } else if (controls.current) {
      _tmp.copy(p).y += 1.5
      controls.current.target.lerp(_tmp, k)
      controls.current.update()
    }
    if (sun.current) {
      sun.current.position.set(p.x + 125, p.y + 58, p.z - 98)
      sun.current.target.position.copy(p)
      sun.current.target.updateMatrixWorld()
    }
  })

  return (
    <>
      {mode === 'orbit' && <OrbitControls ref={controls} makeDefault enableDamping maxDistance={500} minDistance={5} maxPolarAngle={Math.PI * 0.495} />}
      <directionalLight
        ref={sun}
        intensity={3.0}
        color="#ffe2b0"
        castShadow
        shadow-mapSize={[2048, 2048]} shadow-radius={3}
        shadow-camera-left={-90}
        shadow-camera-right={90}
        shadow-camera-top={90}
        shadow-camera-bottom={-90}
        shadow-camera-near={1}
        shadow-camera-far={500}
        shadow-bias={-0.0004}
        shadow-normalBias={0.6}
      />
    </>
  )
}

export default function Scene({ getState }: { getState: () => VehicleState | null }) {
  const cfg = useApp((s) => s.vehicleCfg)
  const [dpr, setDpr] = useState(1.25)
  return (
    <Canvas shadows camera={{ position: [35, 14, -28], fov: 50, near: 0.5, far: 6000 }} dpr={dpr} gl={{ powerPreference: 'high-performance', antialias: dpr <= 1.5 }}>
      <PerformanceMonitor onDecline={() => setDpr((d) => Math.max(0.75, d - 0.25))} onIncline={() => setDpr((d) => Math.min(1.5, d + 0.25))} />
      <color attach="background" args={['#e9c99b']} />
      <fog attach="fog" args={['#eacb9d', 220, 2600]} />
      <Sky distance={450000} sunPosition={[125, 58, -98]} turbidity={9} rayleigh={1.6} mieCoefficient={0.012} mieDirectionalG={0.85} />
      <hemisphereLight args={['#bcd4ff', '#c98a45', 0.4]} />
      <Rig getState={getState} />
      <Ground />
      <Terrain />
      <Markers />
      <StartLine />
      <Trail />
      <Ghosts />
      {cfg && <Truck getState={getState} cfg={cfg} />}
    </Canvas>
  )
}
