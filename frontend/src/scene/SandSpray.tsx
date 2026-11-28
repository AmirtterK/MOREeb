import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { useApp } from '../store'
import type { VehicleConfig, VehicleState } from '../types'

/**
 * Sand spray ("roost") thrown by the tyres. Purely visual: it is derived every frame from the same Python
 * state that moves the truck (wheel angle, suspension compression, sinkage, traction mu, pose), never
 * from anything that feeds back into the physics.
 *
 *  - Sand leaves the rear of the contact arc at the tyre's surface velocity, so spinning the wheels hard
 *    (slip) throws it far back and up, while plain rolling only kicks up a light dusting.
 *  - Two particle kinds share one pool: hard grains (ballistic, bounce off the dune) and soft dust puffs
 *    (slow, draggy, expanding, low alpha) that hang behind the truck.
 *  - Nothing is emitted when a wheel is off the ground (compression <= 0) or the replay is paused.
 */
const N = 9000
const GRAV = 9.4

const VERT = `
attribute float aSize;
attribute float aAlpha;
attribute float aSoft;
attribute float aShade;
uniform float uScale;
varying float vAlpha;
varying float vSoft;
varying float vShade;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = aSize <= 0.0 ? 0.0 : clamp(aSize * uScale / max(-mv.z, 0.1), 1.6, 110.0);
  vAlpha = aAlpha;
  vSoft = aSoft;
  vShade = aShade;
}
`
const FRAG = `
uniform vec3 uColor;
varying float vAlpha;
varying float vSoft;
varying float vShade;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float edge = mix(0.8, 0.0, vSoft);
  float a = (1.0 - smoothstep(edge, 1.0, d)) * vAlpha;
  if (a < 0.01) discard;
  gl_FragColor = vec4(uColor * vShade, a);
}
`

const UPV = new THREE.Vector3(0, 1, 0)
const _q = new THREE.Quaternion()
const _P = new THREE.Vector3()
const _vHub = new THREE.Vector3()
const _hub = new THREE.Vector3()
const _fw = new THREE.Vector3()
const _lat = new THREE.Vector3()
const _pos = new THREE.Vector3()
const _vel = new THREE.Vector3()

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))

/** Bilinear ground height from the physics terrain grid (so grains land on the dune, not inside it). */
function groundY(t: { x0: number; z0: number; dx: number; nx: number; nz: number; heights: number[] }, x: number, z: number): number {
  const fx = (x - t.x0) / t.dx, fz = (z - t.z0) / t.dx
  if (fx < 0 || fz < 0 || fx > t.nx - 1.001 || fz > t.nz - 1.001) return -1e9
  const i = Math.floor(fx), j = Math.floor(fz)
  const ax = fx - i, az = fz - j
  const h = t.heights, nx = t.nx
  const h00 = h[j * nx + i], h10 = h[j * nx + i + 1], h01 = h[(j + 1) * nx + i], h11 = h[(j + 1) * nx + i + 1]
  return (h00 * (1 - ax) + h10 * ax) * (1 - az) + (h01 * (1 - ax) + h11 * ax) * az
}

export default function SandSpray({ getState, cfg }: { getState: () => VehicleState | null; cfg: VehicleConfig }) {
  const pts = useRef<THREE.Points>(null)

  const sim = useMemo(() => ({
    vx: new Float32Array(N), vy: new Float32Array(N), vz: new Float32Array(N),
    age: new Float32Array(N), life: new Float32Array(N), // life 0 = dead slot
    size0: new Float32Array(N), grow: new Float32Array(N), alpha0: new Float32Array(N), drag: new Float32Array(N), grav: new Float32Array(N),
    head: 0,
    acc: [0, 0, 0, 0], prevWa: [0, 0, 0, 0], om: [0, 0, 0, 0],
    prevP: new THREE.Vector3(), has: false,
  }), [])

  const { geo, mat } = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3))
    g.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(N), 1))
    g.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(N), 1))
    g.setAttribute('aSoft', new THREE.BufferAttribute(new Float32Array(N), 1))
    g.setAttribute('aShade', new THREE.BufferAttribute(new Float32Array(N).fill(1), 1))
    const m = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG,
      uniforms: { uScale: { value: 600 }, uColor: { value: new THREE.Color(0.93, 0.78, 0.54) } },
      transparent: true, depthWrite: false, depthTest: true,
    })
    return { geo: g, mat: m }
  }, [])
  useEffect(() => () => { geo.dispose(); mat.dispose() }, [geo, mat])

  useFrame((state, delta) => {
    const show = useApp.getState().showDust
    if (pts.current) pts.current.visible = show
    if (!show) { sim.has = false; return }

    const cam = state.camera as THREE.PerspectiveCamera
    mat.uniforms.uScale.value = (state.size.height * state.gl.getPixelRatio()) / (2 * Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2))

    const posA = geo.getAttribute('position') as THREE.BufferAttribute
    const sizeA = geo.getAttribute('aSize') as THREE.BufferAttribute
    const alphaA = geo.getAttribute('aAlpha') as THREE.BufferAttribute
    const softA = geo.getAttribute('aSoft') as THREE.BufferAttribute
    const shadeA = geo.getAttribute('aShade') as THREE.BufferAttribute
    const px = posA.array as Float32Array, aS = sizeA.array as Float32Array, aA = alphaA.array as Float32Array
    const aSoft = softA.array as Float32Array, aShade = shadeA.array as Float32Array
    const terrain = useApp.getState().terrain

    const dt = Math.min(delta, 0.05)
    const S = getState()

    // ---- emission -------------------------------------------------------------------------------------------
    if (S && delta > 1e-4 && delta < 0.1) {
      _P.set(S.p[0], S.p[1], S.p[2])
      let ok = sim.has
      if (ok) {
        _vHub.copy(_P).sub(sim.prevP)
        if (_vHub.length() > 4) ok = false // teleport (episode reset / replay seek): don't fling sand across the map
        _vHub.divideScalar(delta)
      }
      if (ok) {
        _q.set(S.q[1], S.q[2], S.q[3], S.q[0])
        const R = cfg.wheel_radius
        for (let i = 0; i < 4; i++) {
          const w = (S.wa[i] - sim.prevWa[i]) / delta
          sim.om[i] += (w - sim.om[i]) * 0.35
          const comp = S.comp[i]
          if (!(comp > 0.01)) { sim.acc[i] = 0; continue } // wheel in the air
          const om = sim.om[i]
          _fw.set(i < 2 ? Math.sin(S.steer) : 0, 0, i < 2 ? Math.cos(S.steer) : 1).applyQuaternion(_q)
          const vf = _vHub.dot(_fw)
          const u = om * R
          if (Math.abs(u) < 0.6 && Math.abs(vf) < 0.6) { sim.acc[i] = 0; continue }
          const slipI = clamp(Math.abs(u - vf) / 9, 0, 1)
          const roll = clamp(Math.abs(vf) / 18, 0, 1)
          const sink = S.sink ? S.sink[i] || 0 : 0
          const soft = S.mu ? clamp(1.3 - (S.mu[i] || 0.6), 0.6, 1.3) : 1
          const I = clamp((0.18 * roll + 0.9 * slipI) * (1 + 0.8 * sink) * soft, 0, 1.6)
          sim.acc[i] += 900 * I * delta
          let n = Math.min(24, Math.floor(sim.acc[i]))
          sim.acc[i] -= n

          const mx = i % 2 === 0 ? cfg.wheel_x : -cfg.wheel_x
          const mz = i < 2 ? cfg.axle_front : cfg.axle_rear
          _hub.set(mx, -(cfg.susp_len - comp - R), mz).applyQuaternion(_q).add(_P)
          _lat.crossVectors(UPV, _fw).normalize()
          const sgn = om >= 0 ? 1 : -1

          while (n-- > 0) {
            const k = sim.head
            sim.head = (sim.head + 1) % N
            const th = 0.05 + Math.random() * 0.9
            const ct = Math.cos(th), st = Math.sin(th)
            const off = (Math.random() - 0.5) * 0.5
            _pos.copy(_hub)
              .addScaledVector(_fw, -R * st * sgn)
              .addScaledVector(UPV, -R * ct + 0.05)
              .addScaledVector(_lat, off)
            const puff = Math.random() < 0.08
            // surface velocity of the tyre at the spawn angle (rear of the arc: back + up), capped so it never looks absurd
            const sp = Math.min(14, Math.abs(u)) * (0.25 + 0.4 * slipI) * (0.6 + 0.8 * Math.random())
            _vel.copy(_vHub).multiplyScalar(0.4)
              .addScaledVector(_fw, -ct * sgn * sp)
              .addScaledVector(UPV, st * sp + 0.8 + 2.2 * I * Math.random())
              .addScaledVector(_lat, (Math.random() - 0.5) * 3 * (0.3 + I))
            if (puff) _vel.multiplyScalar(0.55)
            posA.setXYZ(k, _pos.x, _pos.y, _pos.z)
            sim.vx[k] = _vel.x; sim.vy[k] = _vel.y; sim.vz[k] = _vel.z
            sim.age[k] = 0
            if (puff) {
              sim.life[k] = 1.2 + Math.random() * 1.0; sim.size0[k] = 0.7 + Math.random() * 0.7; sim.grow[k] = 2.6
              sim.alpha0[k] = 0.18 + Math.random() * 0.14; sim.drag[k] = 2.2; sim.grav[k] = 0.12; aSoft[k] = 1
            } else {
              sim.life[k] = 0.5 + Math.random() * 0.6; sim.size0[k] = 0.022 + Math.random() * 0.04; sim.grow[k] = 1
              sim.alpha0[k] = 0.55 + Math.random() * 0.35; sim.drag[k] = 0.4; sim.grav[k] = 1; aSoft[k] = 0
            }
            aShade[k] = 0.9 + Math.random() * 0.18
          }
        }
      }
      sim.prevP.copy(_P)
      for (let i = 0; i < 4; i++) sim.prevWa[i] = S.wa[i]
      sim.has = true
    } else if (!S) {
      sim.has = false
    } else {
      // long frame (tab was hidden) or zero-length frame: just resync, don't emit
      sim.prevP.set(S.p[0], S.p[1], S.p[2])
      for (let i = 0; i < 4; i++) sim.prevWa[i] = S.wa[i]
      sim.has = delta >= 1e-4
    }

    // ---- integrate -------------------------------------------------------------------------------------------
    for (let k = 0; k < N; k++) {
      const life = sim.life[k]
      if (life <= 0) { aS[k] = 0; aA[k] = 0; continue }
      sim.age[k] += dt
      const t = sim.age[k] / life
      if (t >= 1) { sim.life[k] = 0; aS[k] = 0; aA[k] = 0; continue }
      const f = Math.exp(-sim.drag[k] * dt)
      sim.vy[k] -= GRAV * sim.grav[k] * dt
      sim.vx[k] *= f; sim.vz[k] *= f
      sim.vy[k] *= sim.grav[k] < 0.5 ? f : Math.exp(-0.2 * dt)
      const x = px[k * 3] + sim.vx[k] * dt, z = px[k * 3 + 2] + sim.vz[k] * dt
      let y = px[k * 3 + 1] + sim.vy[k] * dt
      if (terrain) {
        const gy = groundY(terrain, x, z) + 0.06
        if (y < gy) {
          y = gy
          if (sim.vy[k] < 0) sim.vy[k] = -sim.vy[k] * 0.2
          sim.vx[k] *= 0.6; sim.vz[k] *= 0.6
          if (sim.grav[k] >= 0.5) sim.age[k] += life * dt * 3 // grains settle and vanish quickly
        }
      }
      px[k * 3] = x; px[k * 3 + 1] = y; px[k * 3 + 2] = z
      aS[k] = sim.size0[k] * (1 + (sim.grow[k] - 1) * t)
      aA[k] = sim.alpha0[k] * Math.pow(1 - t, 1.4) * (t < 0.08 ? t / 0.08 : 1)
    }
    posA.needsUpdate = true; sizeA.needsUpdate = true; alphaA.needsUpdate = true; softA.needsUpdate = true; shadeA.needsUpdate = true
  })

  return <points ref={pts} geometry={geo} material={mat} frustumCulled={false} renderOrder={5} />
}
