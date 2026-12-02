// Draws a Fluid: coarse occupancy blocks, light rays from the lamp, the floor
// irradiance they produce, the ray-marched view, and tone mapping.
import { coarseWgsl, gradWgsl, photonWgsl, causticWgsl, sceneWgsl, BLUR_WGSL, POST_WGSL } from './shaders.js';

export const RENDER_PRESETS = {
  low: { photons: [256, 128], caustic: [512, 256] },
  medium: { photons: [384, 192], caustic: [768, 384] },
  high: { photons: [512, 256], caustic: [1024, 512] },
  ultra: { photons: [640, 320], caustic: [1024, 512] },
};

const DEFAULTS = {
  photons: [256, 128], caustic: [512, 256], margin: 0.35, maxFocus: 24,
  absorption: [0.75, 0.14, 0.07], wall: 0.008, lampRadius: 0.018,
  maxSteps: 72, maxEvents: 8,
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
  const render = (code, label, target, primitive) => ['render', () => { const module = mod(code, label); return { layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [target] }, ...(primitive ? { primitive } : {}) }; }];
  const add = { srcFactor: 'one', dstFactor: 'one' };
  return {
    grad: compute(gradWgsl(sim, o), 'grad'),
    coarse: compute(coarseWgsl(sim, o), 'coarse'),
    photon: compute(photonWgsl(sim, o), 'photon'),
    caustic: render(causticWgsl(sim, o), 'caustic', { format: 'rgba16float', blend: { color: add, alpha: add } }, { topology: 'triangle-list', cullMode: 'none' }),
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
    if (gentle) for (const k of keys) made.push(await make(k));
    else made.push(...await Promise.all(keys.map(make)));
    return new Renderer(device, format, sim, opts, Object.fromEntries(keys.map((k, i) => [k, made[i]])));
  }
  destroy() { for (const r of this.resources) r.destroy(); this.hdr?.destroy(); }

  constructor(device, format, sim, opts = {}, pipes = null) {
    const o = this.opts = { ...DEFAULTS, ...opts };
    this.device = device; this.sim = sim; this.format = format;
    const g = sim.grid;
    if (!pipes) {
      pipes = {};
      for (const [k, [type, desc]] of Object.entries(pipelineDescs(device, format, sim, o))) pipes[k] = type === 'compute' ? device.createComputePipeline(desc()) : device.createRenderPipeline(desc());
    }
    this.coarseTex = device.createTexture({
      size: [g.nx / 4, g.ny / 4, g.nz / 4], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.gradTex = device.createTexture({
      size: [g.nx, g.ny, g.nz], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.photonBuf = device.createBuffer({ size: o.photons[0] * o.photons[1] * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const ctex = () => device.createTexture({
      size: o.caustic, format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.causticRaw = ctex(); this.causticTmp = ctex(); this.causticTex = ctex();
    this.blurBuf = [0, 1].map(() => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.sceneBuf = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.postBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lin = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });

    const bind = (pipeline, entries) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
    });
    const field = sim.fieldTex.createView(), coarse = this.coarseTex.createView(), grad = this.gradTex.createView();
    this.gradPipe = pipes.grad;
    this.gradGroup = bind(this.gradPipe, [field, grad]);
    this.coarsePipe = pipes.coarse;
    this.coarseGroup = bind(this.coarsePipe, [field, coarse]);
    this.photonPipe = pipes.photon;
    this.photonGroup = bind(this.photonPipe, [this.sceneBuf, field, coarse, this.lin, sim.bodyBuf, this.photonBuf, grad]);
    this.causticPipe = pipes.caustic;
    this.causticGroup = bind(this.causticPipe, [this.sceneBuf, this.photonBuf]);
    this.causticVerts = (o.photons[0] - 1) * (o.photons[1] - 1) * 6;
    this.blurPipe = pipes.blur;
    this.blurGroup = [bind(this.blurPipe, [this.causticRaw.createView(), this.lin, this.blurBuf[0]]), bind(this.blurPipe, [this.causticTmp.createView(), this.lin, this.blurBuf[1]])];
    this.scenePipe = pipes.scene;
    this.sceneGroup = bind(this.scenePipe, [this.sceneBuf, field, coarse, this.lin, sim.bodyBuf, this.causticTex.createView(), grad]);
    this.postPipe = pipes.post;
    this.resources = [this.coarseTex, this.gradTex, this.photonBuf, this.causticRaw, this.causticTmp, this.causticTex, ...this.blurBuf, this.sceneBuf, this.postBuf];
    this.hdr = null;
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
  draw(encoder, view, lamp, target, outW, outH, time = 0, exposure = 1, timing = null) {
    const u = new Float32Array(24);
    const tanY = Math.tan(view.fovY / 2), tanX = tanY * view.aspect;
    u.set(view.camPos, 0); u[3] = time;
    u.set(view.right, 4); u[7] = tanX;
    u.set(view.up, 8); u[11] = tanY;
    u.set(view.fwd, 12); u[15] = (2 * tanY) / this.hdr.height;
    u.set(lamp.pos, 16); u[19] = lamp.intensity;
    u[20] = this.hdr.width; u[21] = this.hdr.height; u[22] = exposure;
    // Width of the lamp's penumbra on the floor for an edge at the water surface.
    const h = this.sim.opts.depth, o = this.opts;
    const sigma = 0.5 * o.lampRadius * h / Math.max(lamp.pos[1] - h, 0.05);
    const tap = Math.min(Math.max(sigma / (this.sim.size[0] / o.caustic[0]), 0.8), 6) / 2;
    this.device.queue.writeBuffer(this.sceneBuf, 0, u);
    this.device.queue.writeBuffer(this.blurBuf[0], 0, new Float32Array([tap / o.caustic[0], 0, 0, 0]));
    this.device.queue.writeBuffer(this.blurBuf[1], 0, new Float32Array([0, tap / o.caustic[1], 0, 0]));
    this.device.queue.writeBuffer(this.postBuf, 0, new Float32Array([outW, outH, 0, 0]));

    const g = this.sim.grid;
    const cp = encoder.beginComputePass(timing ? { timestampWrites: { querySet: timing.querySet, beginningOfPassWriteIndex: timing.first } } : undefined);
    cp.setPipeline(this.coarsePipe); cp.setBindGroup(0, this.coarseGroup);
    cp.dispatchWorkgroups(Math.ceil(g.nx / 16), Math.ceil(g.ny / 16), Math.ceil(g.nz / 16));
    cp.setPipeline(this.gradPipe); cp.setBindGroup(0, this.gradGroup);
    cp.dispatchWorkgroups(Math.ceil(g.nx / 4), Math.ceil(g.ny / 4), Math.ceil(g.nz / 4));
    cp.setPipeline(this.photonPipe); cp.setBindGroup(0, this.photonGroup);
    cp.dispatchWorkgroups(Math.ceil(o.photons[0] / 8), Math.ceil(o.photons[1] / 8));
    cp.end();

    const ca = encoder.beginRenderPass({ colorAttachments: [{ view: this.causticRaw.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }] });
    ca.setPipeline(this.causticPipe); ca.setBindGroup(0, this.causticGroup); ca.draw(this.causticVerts, 5);
    ca.end();
    [this.causticTmp, this.causticTex].forEach((t, i) => {
      const bp = encoder.beginRenderPass({ colorAttachments: [{ view: t.createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
      bp.setPipeline(this.blurPipe); bp.setBindGroup(0, this.blurGroup[i]); bp.draw(3);
      bp.end();
    });

    const sp = encoder.beginRenderPass({ colorAttachments: [{ view: this.hdrView, loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }] });
    sp.setPipeline(this.scenePipe); sp.setBindGroup(0, this.sceneGroup); sp.draw(3);
    sp.end();

    const pp = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', clearValue: [0, 0, 0, 1], storeOp: 'store' }], ...(timing ? { timestampWrites: { querySet: timing.querySet, endOfPassWriteIndex: timing.last } } : {}) });
    pp.setPipeline(this.postPipe); pp.setBindGroup(0, this.postGroup); pp.draw(3);
    pp.end();
  }
}
