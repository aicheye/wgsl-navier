// Orbit camera and the small amount of vector math the page needs.
export const v3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
};

export class OrbitCamera {
  constructor() {
    this.target = [2.4, -0.25, 1.2];
    this.yaw = 0.62; this.pitch = 0.52; this.dist = 5.6;
    this.fovY = (40 * Math.PI) / 180;
    this.near = 0.05; this.far = 200;
  }

  // Camera state for the renderer. Projection is right-handed with depth in [0, 1].
  view(aspect) {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const dir = [Math.sin(this.yaw) * cp, sp, Math.cos(this.yaw) * cp];
    const camPos = v3.add(this.target, v3.scale(dir, this.dist));
    const fwd = v3.norm(v3.sub(this.target, camPos));
    const right = v3.norm(v3.cross(fwd, [0, 1, 0]));
    const up = v3.cross(right, fwd);
    const f = 1 / Math.tan(this.fovY / 2), n = this.near, fa = this.far;
    const tx = -v3.dot(right, camPos), ty = -v3.dot(up, camPos), tz = v3.dot(fwd, camPos);
    // viewProj = P * V, column-major.
    const V = [right[0], up[0], -fwd[0], 0, right[1], up[1], -fwd[1], 0, right[2], up[2], -fwd[2], 0, tx, ty, tz, 1];
    const P = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, fa / (n - fa), -1, 0, 0, (n * fa) / (n - fa), 0];
    const viewProj = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += P[k * 4 + r] * V[c * 4 + k];
      viewProj[c * 4 + r] = s;
    }
    return { camPos, right, up, fwd, fovY: this.fovY, near: n, far: fa, viewProj, aspect };
  }

  // World-space ray through a point given in normalised device coordinates.
  ray(view, ndcX, ndcY) {
    const t = Math.tan(this.fovY / 2);
    const d = v3.add(view.fwd, v3.add(v3.scale(view.right, ndcX * view.aspect * t), v3.scale(view.up, ndcY * t)));
    return { origin: view.camPos, dir: v3.norm(d) };
  }
}
