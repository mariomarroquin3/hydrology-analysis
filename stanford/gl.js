// A very small WebGL2 engine shared by the basin map and the river reach model. No libraries.

const VERT = `#version 300 es
layout(location = 0) in vec3 p;
layout(location = 1) in vec3 n;
layout(location = 2) in vec3 c;
uniform mat4 m;
uniform float time;
uniform float size;
uniform int mode;
uniform vec3 eye;
out vec3 vColor;
out vec3 vNormal;
out vec3 vPos;
out float vDist;
void main() {
  vec3 q = p;
  vec3 nn = n;
  if (mode == 1) {
    // moving water: two crossing waves
    float a = q.x * 0.9 + time * 1.7;
    float b = q.z * 1.3 - time * 1.2;
    q.y += (sin(a) + sin(b)) * n.x;
    nn = normalize(vec3(-cos(a) * n.x * 1.7, 1.0, -cos(b) * n.x * 1.7));
  }
  vColor = c;
  vNormal = nn;
  vPos = q;
  vDist = distance(q, eye);
  gl_Position = m * vec4(q, 1.0);
  gl_PointSize = clamp(size * 60.0 / vDist, 2.0, 9.0);
}`

const FRAG = `#version 300 es
precision highp float;
precision highp int;
in vec3 vColor;
in vec3 vNormal;
in vec3 vPos;
in float vDist;
uniform int mode;
uniform vec3 eye;
uniform vec3 sky;
uniform float dim;
uniform float contour;
uniform float fog;
uniform float time;
out vec4 o;
const vec3 sun = normalize(vec3(-0.55, 0.72, -0.42));
void main() {
  vec3 col = vColor;
  float alpha = 1.0;
  if (mode == 0) {
    vec3 nrm = normalize(vNormal);
    float d = max(dot(nrm, sun), 0.0);
    // sky light from above, warm bounce from the ground, direct sun on top
    vec3 amb = mix(vec3(0.22, 0.19, 0.16), vec3(0.30, 0.38, 0.52), nrm.y * 0.5 + 0.5);
    col *= (amb + d * vec3(1.0, 0.93, 0.80) * 0.92) * dim;
    if (contour > 0.0) {
      float level = vPos.y / contour;
      float line = 1.0 - smoothstep(0.0, 1.4, abs(fract(level - 0.5) - 0.5) / max(fwidth(level), 1e-4));
      col = mix(col, vec3(0.55, 0.85, 1.0), line * 0.16 * step(0.05, vPos.y));
    }
  } else if (mode == 1) {
    vec3 v = normalize(eye - vPos);
    // fine ripples, so the sea and the lakes catch the light even when the mesh is flat
    vec3 nrm = normalize(vNormal + vec3(cos(vPos.x * 0.9 + time * 0.9) * 0.012 + cos(vPos.z * 1.4 - time * 0.6) * 0.008, 0.0, cos(vPos.z * 0.8 + time * 0.7) * 0.012));
    vec3 h = normalize(sun + v);
    float spec = pow(max(dot(nrm, h), 0.0), 120.0);
    float fres = pow(1.0 - max(dot(nrm, v), 0.0), 3.0);
    col = col * (0.75 + 0.35 * max(dot(nrm, sun), 0.0)) * dim;
    col = mix(col, vec3(0.45, 0.62, 0.80), fres * 0.45) + vec3(spec * 0.22);
    alpha = 0.92;
  } else if (mode == 3) {
    float r = length(gl_PointCoord - 0.5);
    if (r > 0.5) discard;
    alpha = 1.0 - r * 1.2;
  } else if (mode == 4) {
    alpha = 0.75;
  } else if (mode == 5) {
    alpha = 0.3; // glow around a river that is close to flooding
  }
  col = mix(col, sky, clamp((vDist - fog) / (fog * 2.4), 0.0, 0.85));
  o = vec4(col, alpha);
}`

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const norm = (a) => {
  const l = Math.hypot(...a) || 1
  return a.map((v) => v / l)
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

/** Perspective * look-at, column-major, for an orbit camera. */
function cameraMatrix({ target, yaw, pitch, dist }, aspect) {
  const eye = [
    target[0] - Math.sin(yaw) * Math.cos(pitch) * dist,
    target[1] + Math.sin(pitch) * dist,
    target[2] + Math.cos(yaw) * Math.cos(pitch) * dist,
  ]
  const f = norm(sub(target, eye))
  const r = norm(cross(f, [0, 1, 0]))
  const u = cross(r, f)
  const view = [
    [r[0], r[1], r[2], -dot(r, eye)],
    [u[0], u[1], u[2], -dot(u, eye)],
    [-f[0], -f[1], -f[2], dot(f, eye)],
    [0, 0, 0, 1],
  ]
  const t = 1 / Math.tan((40 * Math.PI) / 360)
  const near = 0.5
  const far = 1500
  const proj = [
    [t / aspect, 0, 0, 0],
    [0, t, 0, 0],
    [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
    [0, 0, -1, 0],
  ]
  const matrix = new Float32Array(16)
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) matrix[j * 4 + i] = proj[i].reduce((s, v, k) => s + v * view[k][j], 0)
  return { matrix, eye }
}

/** Collects triangles with a flat normal per face; used to build boxes, banks, houses and trees. */
export function builder() {
  const pos = []
  const nor = []
  const col = []
  const tri = (a, b, c, color) => {
    let n = norm(cross(sub(b, a), sub(c, a)))
    if (n[1] < -0.01) n = n.map((v) => -v)
    for (const p of [a, b, c]) {
      pos.push(...p)
      nor.push(...n)
      col.push(...color)
    }
  }
  const quad = (a, b, c, d, color) => {
    tri(a, b, c, color)
    tri(a, c, d, color)
  }
  const box = ([x, y, z], [w, h, d], color, angle = 0) => {
    const corner = (i, j, k) => {
      const lx = (i * w) / 2
      const lz = (k * d) / 2
      return [x + lx * Math.cos(angle) - lz * Math.sin(angle), y + j * h, z + lx * Math.sin(angle) + lz * Math.cos(angle)]
    }
    quad(corner(-1, 1, -1), corner(-1, 1, 1), corner(1, 1, 1), corner(1, 1, -1), color)
    quad(corner(-1, 0, 1), corner(1, 0, 1), corner(1, 1, 1), corner(-1, 1, 1), color)
    quad(corner(1, 0, -1), corner(-1, 0, -1), corner(-1, 1, -1), corner(1, 1, -1), color)
    quad(corner(1, 0, 1), corner(1, 0, -1), corner(1, 1, -1), corner(1, 1, 1), color)
    quad(corner(-1, 0, -1), corner(-1, 0, 1), corner(-1, 1, 1), corner(-1, 1, -1), color)
  }
  return { tri, quad, box, data: () => ({ pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col) }) }
}

/** Returns the engine, or null when the browser has no WebGL2. */
export function createEngine(canvas) {
  const gl = canvas.getContext('webgl2', { antialias: true })
  if (!gl) return null
  const compile = (type, src) => {
    const s = gl.createShader(type)
    gl.shaderSource(s, src)
    gl.compileShader(s)
    return s
  }
  const program = gl.createProgram()
  gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT))
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG))
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.error('3D shader error:', gl.getProgramInfoLog(program))
    return null
  }
  const U = Object.fromEntries(['m', 'time', 'size', 'mode', 'eye', 'sky', 'dim', 'contour', 'fog'].map((n) => [n, gl.getUniformLocation(program, n)]))

  /** data: { pos, nor?, col, idx? }. Call update() to replace the vertices of an animated mesh. */
  function mesh(data, { mode = 0, primitive = 'TRIANGLES', size = 1 } = {}) {
    const vao = gl.createVertexArray()
    gl.bindVertexArray(vao)
    const buffers = {}
    ;['pos', 'nor', 'col'].forEach((name, location) => {
      if (!data[name]) return
      buffers[name] = gl.createBuffer()
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name])
      gl.bufferData(gl.ARRAY_BUFFER, data[name], gl.DYNAMIC_DRAW)
      gl.enableVertexAttribArray(location)
      gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 0, 0)
    })
    if (data.idx) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer())
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.idx, gl.STATIC_DRAW)
    }
    const self = {
      count: data.idx ? data.idx.length : data.pos.length / 3,
      update(next) {
        gl.bindVertexArray(vao)
        for (const name of Object.keys(next)) {
          if (!buffers[name]) continue
          gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name])
          gl.bufferData(gl.ARRAY_BUFFER, next[name], gl.DYNAMIC_DRAW)
        }
        if (!data.idx && next.pos) self.count = next.pos.length / 3
      },
      draw() {
        if (!self.count) return
        gl.uniform1i(U.mode, mode)
        gl.uniform1f(U.size, size)
        gl.bindVertexArray(vao)
        if (data.idx) gl.drawElements(gl[primitive], self.count, gl.UNSIGNED_INT, 0)
        else gl.drawArrays(gl[primitive], 0, self.count)
      },
    }
    return self
  }

  /** Clears the screen and sets the camera. Returns a function: world point -> screen pixel. */
  function begin(camera, { sky, time = 0, dim = 1, contour = 0, fog = 200, transparent = false }) {
    const w = canvas.clientWidth || 1
    const h = canvas.clientHeight || 1
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
    }
    gl.viewport(0, 0, canvas.width, canvas.height)
    gl.clearColor(...(transparent ? [0, 0, 0, 0] : [...sky, 1]))
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.enable(gl.DEPTH_TEST)
    gl.enable(gl.BLEND)
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.useProgram(program)
    const { matrix: m, eye } = cameraMatrix(camera, w / h)
    gl.uniformMatrix4fv(U.m, false, m)
    gl.uniform3fv(U.eye, eye)
    gl.uniform3fv(U.sky, sky)
    gl.uniform1f(U.time, time)
    gl.uniform1f(U.dim, dim)
    gl.uniform1f(U.contour, contour)
    gl.uniform1f(U.fog, fog)
    return ([x, y, z]) => {
      const cw = m[3] * x + m[7] * y + m[11] * z + m[15]
      if (cw <= 0) return null
      return [(((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw + 1) / 2) * w, ((1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / cw) / 2) * h]
    }
  }

  return { mesh, begin }
}

/** Mouse and touch control of an orbit camera held in a ref. Returns a cleanup function. */
export function attachOrbit(el, camera, { min = 8, max = 400, onGrab = () => {} } = {}) {
  const pointers = new Map()
  const clampDist = (d) => Math.min(Math.max(d, min), max)
  const down = (e) => {
    onGrab()
    el.setPointerCapture(e.pointerId)
    pointers.set(e.pointerId, [e.clientX, e.clientY])
  }
  const move = (e) => {
    const last = pointers.get(e.pointerId)
    if (!last) return
    const dx = e.clientX - last[0]
    const dy = e.clientY - last[1]
    const cam = camera.current
    if (pointers.size === 2) {
      const other = [...pointers.entries()].find(([id]) => id !== e.pointerId)[1]
      const before = Math.hypot(last[0] - other[0], last[1] - other[1])
      const after = Math.hypot(e.clientX - other[0], e.clientY - other[1])
      cam.dist = clampDist((cam.dist * before) / (after || 1))
    } else if (e.shiftKey || e.buttons === 2) {
      const k = cam.dist / 700
      cam.target = [
        cam.target[0] - (Math.cos(cam.yaw) * dx - Math.sin(cam.yaw) * dy) * k,
        cam.target[1],
        cam.target[2] - (Math.sin(cam.yaw) * dx + Math.cos(cam.yaw) * dy) * k,
      ]
    } else {
      cam.yaw += dx * 0.006
      cam.pitch = Math.min(Math.max(cam.pitch + dy * 0.005, 0.15), 1.5)
    }
    pointers.set(e.pointerId, [e.clientX, e.clientY])
  }
  const up = (e) => pointers.delete(e.pointerId)
  const wheel = (e) => {
    e.preventDefault()
    onGrab()
    camera.current.dist = clampDist(camera.current.dist * (e.deltaY > 0 ? 1.12 : 0.89))
  }
  const menu = (e) => e.preventDefault()
  const events = { pointerdown: down, pointermove: move, pointerup: up, pointercancel: up, contextmenu: menu }
  for (const [name, fn] of Object.entries(events)) el.addEventListener(name, fn)
  el.addEventListener('wheel', wheel, { passive: false })
  return () => {
    for (const [name, fn] of Object.entries(events)) el.removeEventListener(name, fn)
    el.removeEventListener('wheel', wheel)
  }
}
