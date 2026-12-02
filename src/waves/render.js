// Render passes: caustic slices, water depth, scene, display transform.
import { CAUSTIC_WGSL, WATER_DEPTH_WGSL, SCENE_WGSL, POST_WGSL, FRAME_FLOATS } from './shaders.js';

export class Renderer {
  constructor(device, context, format, sim, opts = {}) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.sim = sim;
    this.opts = {
      causticRes: [768, 384],
      causticGrid: [512, 256],
      waterGrid: [256, 128],
      slices: 8,
      raySteps: 10,
      ...opts,
    };
    this.frame = new Float32Array(FRAME_FLOATS);
    this.frameBuf = device.createBuffer({ size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.postBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.width = 0; this.height = 0;
    this._pipelines();
    this._causticTargets();
  }

  _pipelines() {
    const d = this.device;
    const mod = (code, label) => d.createShaderModule({ code, label });
    const caustic = mod(CAUSTIC_WGSL, 'caustic');
    this.pCaustic = d.createRenderPipeline({
      label: 'caustic', layout: 'auto',
      vertex: { module: caustic, entryPoint: 'vs' },
      fragment: {
        module: caustic, entryPoint: 'fs',
        targets: [{ format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } } }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const depth = mod(WATER_DEPTH_WGSL, 'waterDepth');
    this.pDepth = d.createRenderPipeline({
      label: 'waterDepth', layout: 'auto',
      vertex: { module: depth, entryPoint: 'vs' },
      fragment: { module: depth, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const scene = mod(SCENE_WGSL, 'scene');
    this.pScene = d.createRenderPipeline({
      label: 'scene', layout: 'auto',
      vertex: { module: scene, entryPoint: 'vs' },
      fragment: { module: scene, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
    });
    const post = mod(POST_WGSL, 'post');
    this.pPost = d.createRenderPipeline({
      label: 'post', layout: 'auto',
      vertex: { module: post, entryPoint: 'vs' },
      fragment: { module: post, entryPoint: 'fs', targets: [{ format: this.format }] },
    });
    this.modules = { caustic, depth, scene, post };
  }

  async compileErrors() {
    const out = [];
    for (const [name, m] of Object.entries(this.modules)) {
      const info = await m.getCompilationInfo();
      for (const msg of info.messages) if (msg.type === 'error') out.push(`${name}:${msg.lineNum}:${msg.linePos} ${msg.message}`);
    }
    return out;
  }

  _causticTargets() {
    const d = this.device, o = this.opts;
    this.causticTex?.destroy();
    this.causticTex = d.createTexture({
      size: [o.causticRes[0], o.causticRes[1], 5 + o.slices], format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.causticLayers = [];
    for (let k = 0; k < 5 + o.slices; k++) this.causticLayers.push(this.causticTex.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 }));
    this.causticView = this.causticTex.createView({ dimension: '2d-array' });
    this._groups = null;
  }

  resize(width, height) {
    width = Math.max(8, Math.floor(width)); height = Math.max(8, Math.floor(height));
    if (width === this.width && height === this.height) return;
    this.width = width; this.height = height;
    const d = this.device;
    this.hdrTex?.destroy(); this.depthTex?.destroy();
    this.hdrTex = d.createTexture({ size: [width, height], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.depthTex = d.createTexture({ size: [width, height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this._groups = null;
  }

  _bind() {
    const d = this.device, s = this.sim;
    const surf = s.surfaceTex.createView();
    const make = (parity) => ({
      caustic: d.createBindGroup({ layout: this.pCaustic.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.frameBuf } }, { binding: 1, resource: surf }, { binding: 2, resource: this.sampler }, { binding: 3, resource: { buffer: s.bodyBufs[parity] } }] }),
      depth: d.createBindGroup({ layout: this.pDepth.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.frameBuf } }, { binding: 1, resource: surf }, { binding: 2, resource: this.sampler }] }),
      scene: d.createBindGroup({ layout: this.pScene.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.frameBuf } }, { binding: 1, resource: surf }, { binding: 2, resource: this.sampler }, { binding: 3, resource: { buffer: s.bodyBufs[parity] } },
        { binding: 4, resource: this.causticView }, { binding: 5, resource: this.depthTex.createView() }] }),
    });
    this._groups = [make(0), make(1)];
    this._post = d.createBindGroup({ layout: this.pPost.getBindGroupLayout(0), entries: [
      { binding: 0, resource: this.hdrTex.createView() }, { binding: 1, resource: this.sampler }, { binding: 2, resource: { buffer: this.postBuf } }] });
    this._boundSim = s;
  }

  // view: { camPos, right, up, fwd, fovY, near, far, viewProj }
  // scene: { lightPos, lightDir, lightRadius, lightColor, sunMode, absorb, scatter, skyZenith, skyHorizon, dispersion, exposure, causticGain }
  draw(encoder, view, scene, time, frameIndex) {
    const d = this.device, s = this.sim, o = this.opts;
    if (!this._groups || this._boundSim !== s) this._bind();
    const f = this.frame;
    f.set(view.camPos, 0); f[3] = time;
    f.set(view.right, 4); f[7] = Math.tan(view.fovY / 2);
    f.set(view.up, 8); f[11] = this.width / this.height;
    f.set(view.fwd, 12); f[15] = scene.exposure;
    f.set(scene.lightPos, 16); f[19] = scene.lightRadius;
    f.set(scene.lightColor, 20); f[23] = s.nBodies;
    f[24] = s.lx; f[25] = s.lz; f[26] = s.depth; f[27] = s.rim;
    f[28] = this.width; f[29] = this.height; f[30] = view.near; f[31] = view.far;
    f.set(scene.absorb, 32); f[35] = scene.scatter;
    f.set(scene.skyZenith, 36); f[39] = scene.dispersion;
    f.set(scene.skyHorizon, 40); f[43] = o.slices;
    f[44] = o.causticGrid[0]; f[45] = o.causticGrid[1]; f[46] = -0.04; f[47] = scene.sunMode ? 1 : 0;
    f[48] = o.waterGrid[0]; f[49] = o.waterGrid[1]; f[50] = frameIndex % 1024; f[51] = o.raySteps;
    f.set(scene.lightDir, 52); f[55] = scene.causticGain ?? 1;
    f.set(view.viewProj, 64);
    d.queue.writeBuffer(this.frameBuf, 0, f);
    d.queue.writeBuffer(this.postBuf, 0, new Float32Array([scene.exposure, frameIndex % 256, 0, 0]));

    const g = this._groups[s.parity];
    for (let k = 0; k < 5 + o.slices; k++) {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.causticLayers[k], loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] });
      pass.setPipeline(this.pCaustic); pass.setBindGroup(0, g.caustic);
      pass.draw(6 * o.causticGrid[0] * o.causticGrid[1], 1, 0, k);
      pass.end();
    }
    {
      const pass = encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      pass.setPipeline(this.pDepth); pass.setBindGroup(0, g.depth);
      pass.draw(6 * o.waterGrid[0] * o.waterGrid[1]);
      pass.end();
    }
    {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.hdrTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(this.pScene); pass.setBindGroup(0, g.scene);
      pass.draw(3);
      pass.end();
    }
    {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(this.pPost); pass.setBindGroup(0, this._post);
      pass.draw(3);
      pass.end();
    }
  }
}
