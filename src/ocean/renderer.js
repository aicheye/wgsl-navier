import { size, lengths, spectrum } from './spectrum.js';

function indices(rings, sectors) {
  const list = new Uint32Array(rings * sectors * 6);
  for (let i = 0; i < rings * sectors; i++) {
    const j = (i+1) % sectors ? i+1 : i+1-sectors;
    list.set([i, j, i+sectors, j, j+sectors, i+sectors], 6*i);
  }
  return list;
}

export async function createRenderer(canvas, low) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('This ocean needs a browser and GPU with WebGPU support.');
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const rings = low ? 270 : 400, sectors = low ? 448 : 768;
  const res = low ? 128 : 192, planes = low ? 8 : 12, rays = res * 4;
  const bedRes = low ? 256 : 512; // Power of two for wrapping photon deposits.
  const bedLevels = 1+Math.log2(bedRes);
  const foamRes = low ? 384 : 768;
  const constants = `
    const N = ${size}u;
    const logN = ${Math.log2(size)}u;
    const period = vec4f(${lengths});
    const res = ${res}u;
    const planes = ${planes}u;
    const foamRes = ${foamRes}u;
    const bedRes = ${bedRes}u;
    const rays = ${rays}u;`;
  const sources = await Promise.all(['common','waves','surface','finish'].map(async name => {
    const response = await fetch(new URL(name+'.wgsl', import.meta.url));
    if (!response.ok) throw Error('Cannot load '+name+'.wgsl');
    return response.text();
  }));
  async function shader(label, code) {
    const module = device.createShaderModule({ label, code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === 'error') throw Error(label+' line '+m.lineNum+' '+m.message);
    }
    return module;
  }
  const base = constants + sources[0];
  const [waves, ocean, finish] = await Promise.all([
    shader('FFT',base+sources[1]),shader('Ocean',base+sources[2]),shader('Lens',sources[3]),
  ]);

  function buffer(usage, data) {
    const init = typeof data !== 'number';
    const b = device.createBuffer({ size: init ? data.byteLength : data, usage, mappedAtCreation: init });
    if (init) {
      new data.constructor(b.getMappedRange()).set(data);
      b.unmap();
    }
    return b;
  }
  const B = GPUBufferUsage, T = GPUTextureUsage;
  const grid = indices(rings,sectors);
  const elements = buffer(B.INDEX,grid);
  const scene = buffer(B.UNIFORM|B.COPY_DST,112);
  const initial = buffer(B.STORAGE,spectrum());
  const tmp = buffer(B.STORAGE,initial.size);
  const foam = buffer(B.STORAGE,initial.size/4);
  const residual = buffer(B.STORAGE,foamRes*foamRes*8);
  const photons = buffer(B.STORAGE,(res*res*planes*3+2*bedRes*bedRes)*4);
  const hdr = 'rgba16float';
  const storage = T.STORAGE_BINDING|T.TEXTURE_BINDING;
  const tiles = device.createSampler({ magFilter:'linear', minFilter:'linear', mipmapFilter:'linear',
    addressModeU:'repeat', addressModeV:'repeat' });
  const anisotropic = device.createSampler({ magFilter:'linear', minFilter:'linear', mipmapFilter:'linear',
    addressModeU:'repeat', addressModeV:'repeat', maxAnisotropy:low ? 2 : 4 });
  const linear = device.createSampler({ magFilter:'linear', minFilter:'linear' });
  const wavesTexture = device.createTexture({ size:[size,size,lengths.length], usage:storage|T.COPY_SRC, format:hdr, mipLevelCount:8 });
  const field = wavesTexture.createView();
  const slopes = device.createTexture({ size:[size,size,lengths.length], usage:storage, format:hdr, mipLevelCount:8 });
  const horizons = device.createTexture({size:[size,size,3], usage:storage, format:hdr}).createView();
  const film = device.createTexture({size:[foamRes,foamRes], usage:storage, format:hdr}).createView();
  const receiverMap = device.createTexture({size:[bedRes,bedRes,2], usage:storage, format:hdr, mipLevelCount:bedLevels});
  const atmosphere = device.createTexture({ size:[256,128], usage:storage, format:hdr }).createView();
  const skylight = device.createTexture({size:[32,16], usage:storage, format:hdr}).createView();
  const flux = device.createTexture({ size:[res,res,planes], dimension:'3d', usage:storage, format:hdr }).createView();
  const level = (tex, baseMipLevel) => tex.createView({ baseMipLevel, mipLevelCount:1 });

  function compute(module, entryPoint) {
    return device.createComputePipelineAsync({ layout:'auto', compute:{ module, entryPoint } });
  }
  function render(module, entryPoint, target = hdr, depth = false) {
    return device.createRenderPipelineAsync({ layout:'auto',
      vertex:{ module, entryPoint:depth ? 'grid' : entryPoint==='develop' ? 'meter' : 'quad' },
      fragment:{ module, entryPoint, targets:[{ format:target }] },
      depthStencil: depth ? { format:'depth32float', depthWriteEnabled:true, depthCompare:'greater' } : undefined,
    });
  }
  const [rows, columns, normal, mip, horizon, breakWaves, trace, traceTile, resolve, receiver, scatter, integrateSky, mesh, shade, reduce, develop] = await Promise.all([
    ...['rows','columns','slopes','mip','horizon'].map(name => compute(waves,name)),
    ...['breakWaves','trace','traceTile','resolve','receiver','scatter','integrateSky'].map(name => compute(ocean,name)),
    render(ocean,'hit',hdr,true),
    render(ocean,'shade'),render(finish,'reduce'),render(finish,'develop',format),
  ]);
  const additive = { srcFactor:'one', dstFactor:'one' };
  const motes = await device.createRenderPipelineAsync({ layout:'auto',
    vertex:{ module:ocean, entryPoint:'suspended' },
    fragment:{ module:ocean, entryPoint:'particle', targets:[{ format:hdr, blend:{color:additive,alpha:additive} }] },
  });
  function group(pipe, resources) {
    const entries = Object.entries(resources).map(([binding, v]) =>
      ({ binding:Number(binding), resource:v instanceof GPUBuffer ? { buffer:v } : v }));
    return device.createBindGroup({ layout:pipe.getBindGroupLayout(0), entries });
  }
  const jobs = [];
  const displacement = level(wavesTexture,0);
  const sea = {0:scene,1:tiles,2:field,3:slopes.createView(),13:horizons};
  const whitecaps = group(breakWaves,{0:scene,1:tiles,3:sea[3],15:residual,16:film});
  const shadows = group(horizon,{0:scene,3:horizons,4:displacement,6:tiles});
  const sky = group(scatter,{0:scene,11:atmosphere});
  const diffuseSky = group(integrateSky,{7:linear,12:atmosphere,18:skylight});
  const sunRays = group(trace,{...sea,4:photons,7:linear,17:film});
  const volume = group(resolve,{4:photons,5:flux});
  const tileRays = group(traceTile,{...sea,4:photons});
  const bed = group(receiver,{4:photons,9:level(receiverMap,0)});
  const bedMips = Array.from({length:bedLevels-1},(_,i) =>
    group(mip,{3:level(receiverMap,i+1),4:level(receiverMap,i)}));
  function dispatch(pipe, resources, ...dims) {
    const bindings = group(pipe,resources);
    jobs.push(pass => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0,bindings);
      pass.dispatchWorkgroups(...dims);
    });
  }

  dispatch(rows,{0:scene,1:initial,2:tmp},1,size,lengths.length);
  dispatch(columns,{2:tmp,3:displacement},1,size,lengths.length);
  dispatch(normal,{0:scene,3:level(slopes,0),4:displacement,5:foam},size/8,size/8,lengths.length);
  for (let i=1; i<8; i++) {
    const n = Math.ceil((size >> i)/8);
    for (const texture of [slopes,wavesTexture]) {
      dispatch(mip,{3:level(texture,i),4:level(texture,i-1)},n,n,lengths.length);
    }
  }

  const geometry = group(mesh,{0:scene,1:tiles,2:field});

  let targets = [], depth, hits, pyramid, lighting, particles, lens;
  function resize(w,h) {
    canvas.width = w;
    canvas.height = h;
    targets.forEach(t => t.destroy());
    targets = [];
    function attachment(format, mipLevelCount=1) {
      const texture = device.createTexture({ size:[w,h],format,mipLevelCount,
        usage:T.RENDER_ATTACHMENT|T.TEXTURE_BINDING });
      targets.push(texture);
      return texture;
    }
    depth = attachment('depth32float').createView();
    hits = attachment(hdr).createView();
    lighting = group(shade,{...sea,6:flux,7:linear,8:hits,10:receiverMap.createView(),12:atmosphere,14:anisotropic,17:film,19:skylight});
    particles = group(motes,{0:scene,6:flux,7:linear,8:hits});
    const color = attachment(hdr,7);
    pyramid = Array.from({ length:7 },(_,i) => ({
      view:level(color,i), bindings:i && group(reduce,[level(color,i-1),linear]),
    }));
    lens = group(develop,[color.createView(),linear]);
  }

  let elevation, lastTime;
  function draw(data) {
    device.queue.writeBuffer(scene,0,data);
    const cmd = device.createCommandEncoder();
    const computePass = cmd.beginComputePass();
    function run(pipe,bindings,...dimensions) {
      computePass.setPipeline(pipe);
      computePass.setBindGroup(0,bindings);
      computePass.dispatchWorkgroups(...dimensions);
    }
    if (elevation !== data[17]) {
      elevation = data[17];
      run(scatter,sky,32,16);
      run(integrateSky,diffuseSky,4,2);
    }
    if (data[3] !== lastTime) {
      jobs.forEach(job => job(computePass));
      lastTime = data[3];
    }
    run(breakWaves,whitecaps,foamRes/8,foamRes/8);
    run(horizon,shadows,size/8,size/8,3);
    const sand = data[19] > 0;
    // The detailed receiver contributes within 15 m of the eye. At
    // 8 m above the surface even the nearest sand is outside this range.
    const nearBed = sand && data[1]<8;
    if (nearBed || data[1] < 4) {
      const groups = (nearBed ? bedRes*3 : rays)/8;
      run(trace,sunRays,groups,groups,nearBed ? 2 : 1);
      run(resolve,volume,res/8,res/8,planes);
    }
    if (sand) {
      // Layer 0 wraps across the ocean. Layer 1 resolves nearby waves.
      const layers = nearBed ? 2 : 1;
      run(traceTile,tileRays,bedRes/4,bedRes/4);
      run(receiver,bed,bedRes/8,bedRes/8,layers);
      bedMips.forEach((bindings,i) => {
        const n = Math.ceil((bedRes >> (i+1))/8);
        run(mip,bindings,n,n,layers);
      });
    }
    computePass.end();
    function drawPass(pipe, bindings, view, geometry = false) {
      const pass = cmd.beginRenderPass({
        colorAttachments:[{ view, loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0] }],
        depthStencilAttachment:geometry ? { view:depth,depthLoadOp:'clear',depthClearValue:0,depthStoreOp:'discard' } : undefined,
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(0,bindings);
      if (geometry) {
        pass.setIndexBuffer(elements,'uint32');
        pass.drawIndexed(grid.length);
      } else pass.draw(3);
      if (pipe===shade && data[1]<-0.5) {
        pass.setPipeline(motes);
        pass.setBindGroup(0,particles);
        pass.draw(3,8000);
      }
      pass.end();
    }
    drawPass(mesh,geometry,hits,true);
    drawPass(shade,lighting,pyramid[0].view);
    for (const { view, bindings } of pyramid) if (bindings) drawPass(reduce,bindings,view);
    drawPass(develop,lens,context.getCurrentTexture().createView());
    device.queue.submit([cmd.finish()]);
  }

  return { device, resize, draw, rings, sectors, wavesTexture };
}
