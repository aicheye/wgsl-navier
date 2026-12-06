// Draws a Fluid: coarse occupancy blocks, light rays from the lamp, the floor
// irradiance they produce, the ray-marched view, and tone mapping.
import { volumeWgsl, rangesWgsl, foldsWgsl, photonWgsl, ballPhotonWgsl, causticWgsl, ballCausticWgsl, sceneWgsl, sliceWgsl, sliceScaleWgsl, SLICE_BINS, BLUR_WGSL, POST_WGSL, LAMP_POINT } from './shaders.js';

export const RENDER_PRESETS = {
  low: { photons: [256, 128], caustic: [256, 128] },
  medium: { photons: [384, 192], caustic: [384, 192] },
  high: { photons: [512, 256] },
  ultra: { photons: [640, 320] },
};

const DEFAULTS = {
  // caustic: the map of the light on the floor. Its texel, 2.3 mm, is the
  // width of the lamp's penumbra on the floor (a Gaussian of about 2 mm under
  // 0.3 m of water with the lamp 0.65 m above the surface), so a finer map
  // holds no more. The presets with fewer rays use a map of one texel per ray,
  // which is two texels between neighbouring rays of one lamp point.
  photons: [256, 128], caustic: [512, 256], margin: 0.35,
  // ballPhotons: the rays of a ball's batch. ballMap: the side of a ball's
  // map in texels: 1 mm on a ball of 65 mm, which is the width of the lamp's
  // penumbra on it under 0.2 m of water.
  ballPhotons: [128, 128], ballMap: 256,
  // Absorption per metre at 611, 549 and 464 nm, the dominant wavelengths of
  // the display's red, green and blue. Water: Pope and Fry 1997. Glass: clear
  // float glass, 4 pi k / wavelength with k from Rubin 1985, and its index.
  absorption: [0.265, 0.0554, 0.0101],
  glassAbsorption: [10.7, 5.0, 4.6], glassIndex: 1.52, wall: 0.010,
  lampRadius: 0.018,
  // glassEvents: faces of the glass a ray is followed over. guideHits: pairs
  // of reflections it is followed over while it runs along a pane that water
  // may wet (each pair is at least 26 mm of glass, so 32 pairs leave 2% of
  // the light at most). follow: share of the light a reflection must carry
  // to be the branch followed.
  maxSteps: 72, maxEvents: 8, glassEvents: 12, guideHits: 32, follow: 0.1,
};
// Pipeline descriptors by name: ['compute' or 'render', descriptor].
// Each descriptor is a function, so that its shader module is made when the
// pipeline is asked for.
const pipelineDescs = (device, format, sim, o) => {
  const mod = (code, label) => {
    const module = device.createShaderModule({ code, label });
    module.getCompilationInfo().then((info) => {
      for (const m of info.messages) if (m.type === 'error') console.error(`[${label}] ${m.lineNum}:${m.linePos} ${m.message}\n${code.split('\n')[m.lineNum - 1]}`);
    });
    return module;
  };
  const compute = (code, label) => ['compute', () => ({ layout: 'auto', compute: { module: mod(code, label), entryPoint: 'main' } })];
  const render = (code, label, target, primitive, entry = 'vs') => ['render', () => { const module = mod(code, label); return { layout: 'auto', vertex: { module, entryPoint: entry }, fragment: { module, entryPoint: 'fs', targets: [target] }, ...(primitive ? { primitive } : {}) }; }];
  const add = { srcFactor: 'one', dstFactor: 'one' };
  return {
    volume: compute(volumeWgsl(sim, o), 'volume'),
    ranges: compute(rangesWgsl(sim, o), 'ranges'),
    photon: compute(photonWgsl(sim, o), 'photon'),
    ballPhoton: compute(ballPhotonWgsl(sim, o), 'ballPhoton'),
    ballCaustic: render(ballCausticWgsl(sim, o), 'ballCaustic', { format: 'rgba16float', blend: { color: add, alpha: add } }, { topology: 'triangle-list', cullMode: 'none' }),
    caustic: render(causticWgsl(sim, o), 'caustic', { format: 'rgba16float', blend: { color: add, alpha: add } }, { topology: 'triangle-list', cullMode: 'none' }),
    causticFold: render(causticWgsl(sim, o), 'causticFold', { format: 'rgba16float', blend: { color: add, alpha: add } }, { topology: 'triangle-list', cullMode: 'none' }, 'vsFold'),
    folds: compute(foldsWgsl(sim, o), 'folds'),
    blur: render(BLUR_WGSL, 'blur', { format: 'rgba16float' }),
    scene: render(sceneWgsl(sim, o), 'scene', { format: 'rgba16float' }),
    post: render(POST_WGSL, 'post', { format }),
  };
};

export class Renderer {
  // The same Renderer with its pipelines compiled off the main thread.
  // gentle: one pipeline at a time (see Fluid.create).
  static async create(device, format, sim, opts = {}, gentle = false) {
    const d = pipelineDescs(device, format, sim, { ...DEFAULTS, ...opts });
    const keys = Object.keys(d), made = [];
    const make = (k) => d[k][0] === 'compute' ? device.createComputePipelineAsync(d[k][1]()) : device.createRenderPipelineAsync(d[k][1]());
    const built = [];
    if (gentle) for (const k of keys) {
      const t = performance.now();
      made.push(await make(k)); built.push([k, performance.now() - t]);
      if (typeof gentle === 'function') await gentle();
    }
    else made.push(...await Promise.all(keys.map(make)));
    const r = new Renderer(device, format, sim, opts, Object.fromEntries(keys.map((k, i) => [k, made[i]])));
    r.built = built;
    return r;
  }
  destroy() { this.gone = true; this.directPipe = null; this.slice = null; for (const r of this.resources) r.destroy(); this.hdr?.destroy(); }

  constructor(device, format, sim, opts = {}, pipes = null) {
    const o = this.opts = { ...DEFAULTS, ...opts };
    this.device = device; this.sim = sim; this.format = format;
    const g = sim.grid;
    if (!pipes) {
      pipes = {};
      for (const [k, [type, desc]] of Object.entries(pipelineDescs(device, format, sim, o))) pipes[k] = type === 'compute' ? device.createComputePipeline(desc()) : device.createRenderPipeline(desc());
    }
    // coarseRaw: the range of the field in each block of 4x4x4 cells.
    // coarseTex: the same beside the range of the block of 16x16x16 around it.
    [this.coarseRaw, this.coarseTex] = [0, 1].map(() => device.createTexture({
      size: [g.nx / 4, g.ny / 4, g.nz / 4], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    }));
    // The gradient of the field and the field, which the solver hands over as a buffer.
    this.volTex = device.createTexture({
      size: [g.nx, g.ny, g.nz], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.photonBuf = device.createBuffer({ size: o.photons[0] * o.photons[1] * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    // The balls' batches of rays, the floor nodes whose rays met each ball,
    // and the balls' maps side by side.
    const nb = Math.max(sim.nBodies, 1);
    this.ballPhotonBuf = device.createBuffer({ size: nb * o.ballPhotons[0] * o.ballPhotons[1] * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.ballDirBuf = device.createBuffer({ size: nb * o.ballPhotons[0] * o.ballPhotons[1] * 16, usage: GPUBufferUsage.STORAGE });
    this.boxBuf = device.createBuffer({ size: 16 * nb, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.boxClear = new Uint32Array(4 * nb); for (let b = 0; b < nb; b++) this.boxClear.set([0xffffffff, 0xffffffff, 0, 0], 4 * b);
    const btex = () => device.createTexture({
      size: [nb * o.ballMap, o.ballMap], format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this.ballRaw = btex(); this.ballTmp = btex(); this.ballTex = btex();
    this.ballBlurBuf = Array.from({ length: 2 * nb }, () => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    const ctex = () => device.createTexture({
      size: o.caustic, format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.causticRaw = ctex(); this.causticTmp = ctex(); this.causticTex = ctex();
    this.blurBuf = [0, 1].map(() => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.sceneBuf = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.postBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sliceBuf = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.histBuf = device.createBuffer({ size: 4 * SLICE_BINS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.lin = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

    const bind = (pipeline, entries) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
    this.bind = bind;
    const field = this.volTex.createView(), coarse = this.coarseTex.createView();
    this.volumePipe = pipes.volume;
    this.volumeGroup = bind(this.volumePipe, [sim.fieldBuf, field, this.coarseRaw.createView()]);
    this.rangesPipe = pipes.ranges;
    this.rangesGroup = bind(this.rangesPipe, [this.coarseRaw.createView(), coarse]);
    this.photonPipe = pipes.photon;
    this.photonGroup = bind(this.photonPipe, [this.sceneBuf, field, coarse, this.lin, sim.bodyBuf, this.photonBuf, this.boxBuf]);
    this.ballPhotonPipe = pipes.ballPhoton;
    this.ballPhotonGroup = bind(this.ballPhotonPipe, [this.sceneBuf, field, coarse, this.lin, sim.bodyBuf, this.ballPhotonBuf, this.boxBuf, this.ballDirBuf]);
    this.ballCausticPipe = pipes.ballCaustic;
    this.ballCausticGroup = bind(this.ballCausticPipe, [this.sceneBuf, this.ballPhotonBuf, this.boxBuf, sim.bodyBuf, this.ballDirBuf]);
    this.ballVerts = (Math.floor(o.ballPhotons[0] / 2) - 1) * (Math.floor(o.ballPhotons[1] / 2) - 1) * 6;
    this.causticPipe = pipes.caustic;
    this.causticGroup = bind(this.causticPipe, [this.sceneBuf, this.photonBuf]);
    // The triangles that lie across a wall of the tank, listed by a compute
    // pass that also counts them into the arguments of an indirect draw. Room
    // for every triangle twice.
    const tris = (Math.floor(o.photons[0] / 2) - 1) * (Math.floor(o.photons[1] / 2) - 1) * 2 * 4;
    this.foldArgs = device.createBuffer({ size: 16, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.foldList = device.createBuffer({ size: tris * 2 * 4, usage: GPUBufferUsage.STORAGE });
    this.foldsPipe = pipes.folds;
    this.foldsGroup = bind(this.foldsPipe, [this.photonBuf, this.foldArgs, this.foldList]);
    this.foldPipe = pipes.causticFold;
    this.foldGroup = bind(this.foldPipe, [this.sceneBuf, this.photonBuf, this.foldList]);
    // One mesh per lamp point, of every second ray each way.
    this.causticVerts = (Math.floor(o.photons[0] / 2) - 1) * (Math.floor(o.photons[1] / 2) - 1) * 6;
    this.blurPipe = pipes.blur;
    this.blurGroup = [bind(this.blurPipe, [this.causticRaw.createView(), this.lin, this.blurBuf[0]]), bind(this.blurPipe, [this.causticTmp.createView(), this.lin, this.blurBuf[1]])];
    // The same blur on the balls' maps, each with its own width: [2 b] across, [2 b + 1] down.
    this.ballBlurGroup = this.ballBlurBuf.map((buf, i) => bind(this.blurPipe, [(i % 2 ? this.ballTmp : this.ballRaw).createView(), this.lin, buf]));
    this.scenePipe = pipes.scene;
    this.sceneGroup = bind(this.scenePipe, [this.sceneBuf, field, coarse, this.lin, sim.bodyBuf, this.causticTex.createView(), this.ballTex.createView()]);
    this.postPipe = pipes.post;
    // The scene written straight to the screen, used when the frame is drawn
    // at the screen's size. It compiles after the start and is used once it
    // is there.
    const sceneViews = [this.sceneBuf, field, coarse, this.lin, sim.bodyBuf, this.causticTex.createView(), this.ballTex.createView()];
    const module = device.createShaderModule({ code: sceneWgsl(sim, o, true), label: 'scene-direct' });
    device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] } }).then((pipe) => {
      if (this.gone) return;
      this.directGroup = bind(pipe, sceneViews); this.directPipe = pipe;
    }, (e) => console.error('[scene-direct]', e.message));
    this.resources = [this.coarseRaw, this.coarseTex, this.volTex, this.photonBuf, this.foldArgs, this.foldList, this.causticRaw, this.causticTmp, this.causticTex, ...this.blurBuf, this.sceneBuf, this.postBuf, this.sliceBuf, this.histBuf,
      this.ballPhotonBuf, this.ballDirBuf, this.boxBuf, this.ballRaw, this.ballTmp, this.ballTex, ...this.ballBlurBuf];
    this.hdr = null;
  }

  // The cut through the solver's fields (sliceWgsl) and the pass that
  // measures its scale. The pipelines are compiled the first time a cut is
  // asked for, and the cut is drawn once they are there.
  cutPass() {
    if (this.slice !== undefined) return this.slice;
    this.slice = null;
    const sim = this.sim, device = this.device;
    const module = device.createShaderModule({ code: sliceWgsl(sim), label: 'slice' });
    const blend = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
    Promise.all([
      device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: this.format, blend }] } }),
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: sliceScaleWgsl(sim), label: 'slice-scale' }), entryPoint: 'main' } }),
    ]).then(([pipe, scalePipe]) => {
      if (this.gone) return;
      // The volume fraction is in one of two buffers, by turns.
      const fields = (phi) => [this.sliceBuf, phi, ...sim.vel, sim.p, sim.kind];
      this.slice = { pipe, scalePipe, groups: sim.phi.map((phi) => this.bind(pipe, fields(phi))), scaleGroups: sim.phi.map((phi) => this.bind(scalePipe, [...fields(phi), this.histBuf])) };
    }, (e) => console.error('[slice]', e.message));
    return null;
  }

  // HDR target of the given size in pixels.
  resize(w, h) {
    w = Math.max(8, Math.round(w)); h = Math.max(8, Math.round(h));
    if (this.hdr && this.hdr.width === w && this.hdr.height === h) return;
    this.hdr?.destroy();
    this.hdr = this.device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.hdrView = this.hdr.createView();
    this.postGroup = this.device.createBindGroup({
      layout: this.postPipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: this.hdrView }, { binding: 1, resource: this.lin }, { binding: 2, resource: { buffer: this.postBuf } }],
    });
  }

  // view: from OrbitCamera.view(). lamp: { pos, intensity }. target: canvas view.
  // timing: { querySet, first, last } writes a GPU timestamp at the start of
  // the first pass and at the end of the last one.
  // cut: { mode, axis, plane, range } draws a plane of the solver's cells over
  // the picture (see sliceWgsl): mode 1 to 4, the axis the plane is normal
  // to, where it lies along that axis in metres, and the value at the end of
  // the scale. this.hist then holds, a few frames later, how the values of
  // that cut are spread: { mode, axis, bins } (see sliceScaleWgsl).
  draw(encoder, view, lamp, target, outW, outH, time = 0, exposure = 1, timing = null, cut = null) {
    const u = new Float32Array(24);
    const tanY = Math.tan(view.fovY / 2), tanX = tanY * view.aspect;
    u.set(view.camPos, 0); u[3] = time;
    u.set(view.right, 4); u[7] = tanX;
    u.set(view.up, 8); u[11] = tanY;
    u.set(view.fwd, 12); u[15] = (2 * tanY) / this.hdr.height;
    u.set(lamp.pos, 16); u[19] = lamp.intensity;
    u[20] = this.hdr.width; u[21] = this.hdr.height; u[22] = exposure;
    // The Gaussian around each lamp point, as wide as it falls on the floor
    // for a feature made at the water surface: moving the lamp by s moves
    // such a feature by s h / (n (H - h)), with h the depth of the water and
    // H the height of the lamp. Between 0.8 and 6 texels, which is what nine
    // taps on this map can represent.
    const h = this.sim.opts.depth, o = this.opts;
    const sigma = LAMP_POINT * o.lampRadius * h / (1.333 * Math.max(lamp.pos[1] - h, 0.05));
    const tap = Math.min(Math.max(sigma / (this.sim.size[0] / o.caustic[0]), 0.8), 6) / 2;
    this.device.queue.writeBuffer(this.sceneBuf, 0, u);
    this.device.queue.writeBuffer(this.blurBuf[0], 0, new Float32Array([tap / o.caustic[0], 0, 0, 0]));
    this.device.queue.writeBuffer(this.blurBuf[1], 0, new Float32Array([0, tap / o.caustic[1], 0, 0]));
    this.device.queue.writeBuffer(this.postBuf, 0, new Float32Array([outW, outH, 0, 0]));
    this.device.queue.writeBuffer(this.boxBuf, 0, this.boxClear);
    this.device.queue.writeBuffer(this.foldArgs, 0, new Uint32Array([0, 1, 0, 0]));
    // The same Gaussian on a ball's map, for the depth of the ball's centre.
    for (let b = 0; b < this.sim.nBodies; b++) {
      const y = this.sim.bodies[16 * b + 1], rad = this.sim.bodies[16 * b + 3] || 1;
      const s = LAMP_POINT * o.lampRadius * Math.max(h - y, 0) / (1.333 * Math.max(lamp.pos[1] - h, 0.05));
      const t = Math.min(Math.max(s / (rad * 4.1 / o.ballMap), 0.8), 6) / 2;
      this.device.queue.writeBuffer(this.ballBlurBuf[2 * b], 0, new Float32Array([t / (Math.max(this.sim.nBodies, 1) * o.ballMap), 0, 0, 0]));
      this.device.queue.writeBuffer(this.ballBlurBuf[2 * b + 1], 0, new Float32Array([0, t / o.ballMap, 0, 0]));
    }

    const g = this.sim.grid;
    const cp = encoder.beginComputePass(timing ? { timestampWrites: { querySet: timing.querySet, beginningOfPassWriteIndex: timing.first } } : undefined);
    cp.setPipeline(this.volumePipe); cp.setBindGroup(0, this.volumeGroup);
    cp.dispatchWorkgroups(Math.ceil(g.nx / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4));
    cp.setPipeline(this.rangesPipe); cp.setBindGroup(0, this.rangesGroup);
    cp.dispatchWorkgroups(Math.ceil(g.nx / 16), Math.ceil(g.ny / 16), Math.ceil(g.nz / 16));
    cp.setPipeline(this.photonPipe); cp.setBindGroup(0, this.photonGroup);
    cp.dispatchWorkgroups(Math.ceil(o.photons[0] / 8), Math.ceil(o.photons[1] / 8));
    cp.setPipeline(this.foldsPipe); cp.setBindGroup(0, this.foldsGroup);
    cp.dispatchWorkgroups(Math.ceil((Math.floor(o.photons[0] / 2) - 1) / 8), Math.ceil((Math.floor(o.photons[1] / 2) - 1) / 8), 4);
    if (this.sim.nBodies > 0) {
      cp.setPipeline(this.ballPhotonPipe); cp.setBindGroup(0, this.ballPhotonGroup);
      cp.dispatchWorkgroups(Math.ceil(o.ballPhotons[0] / 8), Math.ceil(o.ballPhotons[1] / 8), this.sim.nBodies);
    }
    cp.end();

    const ca = encoder.beginRenderPass({ colorAttachments: [{ view: this.causticRaw.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }] });
    ca.setPipeline(this.causticPipe); ca.setBindGroup(0, this.causticGroup);
    ca.draw(this.causticVerts, 4);
    ca.setPipeline(this.foldPipe); ca.setBindGroup(0, this.foldGroup);
    ca.drawIndirect(this.foldArgs, 0);
    ca.end();
    [this.causticTmp, this.causticTex].forEach((t, i) => {
      const bp = encoder.beginRenderPass({ colorAttachments: [{ view: t.createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
      bp.setPipeline(this.blurPipe); bp.setBindGroup(0, this.blurGroup[i]); bp.draw(3);
      bp.end();
    });
    const ba = encoder.beginRenderPass({ colorAttachments: [{ view: this.ballRaw.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }] });
    ba.setPipeline(this.ballCausticPipe); ba.setBindGroup(0, this.ballCausticGroup);
    if (this.sim.nBodies > 0) ba.draw(this.ballVerts, 4 * this.sim.nBodies);
    ba.end();
    [this.ballTmp, this.ballTex].forEach((t, i) => {
      const bp = encoder.beginRenderPass({ colorAttachments: [{ view: t.createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
      bp.setPipeline(this.blurPipe);
      for (let b = 0; b < this.sim.nBodies; b++) { bp.setScissorRect(b * o.ballMap, 0, o.ballMap, o.ballMap); bp.setBindGroup(0, this.ballBlurGroup[2 * b + i]); bp.draw(3); }
      bp.end();
    });

    // timing.scene: the start of the passes whose time goes with the number of pixels.
    const stamp = (first, last) => timing ? { timestampWrites: { querySet: timing.querySet, ...(first !== undefined ? { beginningOfPassWriteIndex: first } : {}), ...(last !== undefined ? { endOfPassWriteIndex: last } : {}) } } : {};
    const to = (v) => [{ view: v, loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }];
    // The cut is the last pass when it is drawn, and the last timestamp is its end.
    const slice = cut && cut.mode > 0 ? this.cutPass() : null, end = slice ? undefined : timing?.last;
    if (this.directPipe && this.hdr.width === outW && this.hdr.height === outH) {
      const sp = encoder.beginRenderPass({ colorAttachments: to(target), ...stamp(timing?.scene, end) });
      sp.setPipeline(this.directPipe); sp.setBindGroup(0, this.directGroup);
      sp.draw(3);
      sp.end();
    } else {
      const sp = encoder.beginRenderPass({ colorAttachments: to(this.hdrView), ...(timing?.scene !== undefined ? stamp(timing.scene) : {}) });
      sp.setPipeline(this.scenePipe); sp.setBindGroup(0, this.sceneGroup);
      sp.draw(3);
      sp.end();

      const pp = encoder.beginRenderPass({ colorAttachments: to(target), ...stamp(undefined, end) });
      pp.setPipeline(this.postPipe); pp.setBindGroup(0, this.postGroup); pp.draw(3);
      pp.end();
    }
    if (!slice) return;
    const s = new Float32Array(20);
    s.set(view.camPos, 0); s[3] = cut.mode;
    s.set(view.right, 4); s[7] = tanX;
    s.set(view.up, 8); s[11] = tanY;
    s.set(view.fwd, 12); s[15] = cut.axis;
    s[16] = outW; s[17] = outH; s[18] = cut.plane; s[19] = cut.range;
    this.device.queue.writeBuffer(this.sliceBuf, 0, s);
    // The spread of the cut's values, counted when the last count has been read.
    if (cut.mode < 4 && !this.counting) {
      this.counting = true;
      this.device.queue.writeBuffer(this.histBuf, 0, new Uint32Array(SLICE_BINS));
      const g = this.sim.grid, n = Math.ceil(Math.max(g.nx, g.ny, g.nz) / 8);
      const hp = encoder.beginComputePass();
      hp.setPipeline(slice.scalePipe); hp.setBindGroup(0, slice.scaleGroups[this.sim.phiCur]); hp.dispatchWorkgroups(n, n);
      hp.end();
      const { mode, axis } = cut;
      // Read after this frame's commands have been submitted.
      queueMicrotask(() => (this.gone ? Promise.reject() : this.sim.read(this.histBuf, Uint32Array)).then((bins) => { this.hist = { mode, axis, bins }; this.counting = false; }, () => { this.counting = false; }));
    }
    const cp2 = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }], ...stamp(undefined, timing?.last) });
    cp2.setPipeline(slice.pipe); cp2.setBindGroup(0, slice.groups[this.sim.phiCur]); cp2.draw(3);
    cp2.end();
  }
}
