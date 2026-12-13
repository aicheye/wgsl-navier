// Numerical checks against a direct Fourier sum and analytic Fresnel limits,
// plus an end-to-end pass through the interactive demo.
import assert from 'node:assert/strict';
import { open } from './browser.mjs';
import { spectrum, lengths, size } from '../src/ocean/spectrum.js';

// A second swell tile must disrupt the old repeat without doubling energy.
// Average over deterministic seeds, both travelling directions, and phase.
let variance = 0, covariance = 0;
const seeds = 24;
for (let seed = 3819; seed < 3819+seeds; seed++) {
  const data = spectrum(seed);
  for (const band of [0,3]) {
    for (let i = 0; i < size*size; i++) {
      const offset = 4*(band*size*size+i);
      const power = 2*(data[offset]**2+data[offset+1]**2);
      if (!power) continue;
      const x = i%size;
      const kx = 2*Math.PI*(x<size/2 ? x : x-size)/lengths[band];
      variance += power;
      covariance += power*Math.cos(kx*lengths[0]);
    }
  }
}
const expectedVariance = .0081/(4*.74)*(12**2/9.81)**2;
console.log('Mean swell variance (m²), correlation at 241 m',variance/seeds,covariance/variance);
assert.ok(Math.abs(variance/seeds/expectedVariance-1)<.1);
assert.ok(Math.abs(covariance/variance)<.7);

const {page, close} = await open('/tools/blank.html', {width:800,height:500});
const errors = [];
page.on('pageerror', e => errors.push(e.message));
page.on('console', m => {
  if (m.type()==='error' && !m.text().includes('404')) errors.push(m.text());
});
try {
  const results = await page.evaluate(async () => {
    const {createRenderer} = await import('/src/ocean/renderer.js');
    const {spectrum,size,lengths} = await import('/src/ocean/spectrum.js');
    const target = document.createElement('canvas');
    const r = await createRenderer(target,true);
    const {device, wavesTexture} = r;
    r.resize(160,100);
    const read = device.createBuffer({size:size*size*8*lengths.length,
      usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const data = spectrum();
    const worst = lengths.map(() => 0);
    for (const t of [0,3.25]) {
      r.draw(new Float32Array([0,3,0,t,0,0,-1,0,1,0,0,1.6,0,1,0,.6,0,1,0,0,160,100,r.rings,r.sectors]));
      const cmd = device.createCommandEncoder();
      cmd.copyTextureToBuffer({texture:wavesTexture},
        {buffer:read,bytesPerRow:8*size,rowsPerImage:size},[size,size,lengths.length]);
      device.queue.submit([cmd.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const field = new Float16Array(read.getMappedRange());
      for (const [u,v] of [[0,0],[41,13],[87,203],[255,117]]) for (let b=0;b<lengths.length;b++) {
        let sum = 0;
        for (let j=0;j<size;j++) for (let i=0;i<size;i++) {
          const offset = 4*((b*size+j)*size+i);
          if (!data[offset] && !data[offset+1]) continue;
          const x = i<size/2 ? i : i-size, y = j<size/2 ? j : j-size;
          const k = 2*Math.PI*Math.hypot(x,y)/lengths[b];
          const phase = 2*Math.PI*(x*u+y*v)/size - Math.sqrt(9.81*k)*t;
          sum += 2*(data[offset]*Math.cos(phase)-data[offset+1]*Math.sin(phase));
        }
        const actual = field[4*((b*size+v)*size+u)+1];
        worst[b] = Math.max(worst[b],Math.abs(sum-actual));
      }
      read.unmap();
    }
    // In a fixed view of only water, sweep the sun without moving a
    // single wave. A bright patch of diffuse foam must not masquerade
    // as the solar highlight when the sun is behind the viewer.
    const width = 512, height = 264;
    r.resize(width,height);
    const capture = document.createElement('canvas');
    capture.width = width;
    capture.height = height;
    const context = capture.getContext('2d',{willReadFrequently:true});
    const direction = (a,b) => [Math.sin(a)*Math.cos(b),Math.sin(b),-Math.cos(a)*Math.cos(b)];
    const yaw = 2.9, pitch = -.58;
    function sweep(bearing, elevation, time=4, dt=0, hideFoam=false) {
      r.draw(new Float32Array([0,3.6,0,time,...direction(yaw,pitch),dt,
        ...direction(yaw+Math.PI/2,0),width/height,...direction(yaw,pitch+Math.PI/2),Math.tan(31*Math.PI/180),
        ...direction(yaw+bearing*Math.PI/180,elevation*Math.PI/180),0,width,height,r.rings,r.sectors,Number(hideFoam)]));
    }
    for (let i=0;i<40;i++) {
      sweep(155,61,2+i*.05,.05);
      await device.queue.onSubmittedWorkDone();
    }
    function pixels(bearing,elevation,hideFoam=false) {
      sweep(bearing,elevation,4,0,hideFoam);
      context.drawImage(target,0,0);
      return context.getImageData(0,0,width,height).data;
    }
    function highlight(image) {
      let count = 0, total = 0;
      for (let i=0;i<width*height;i++) {
        // Exclude the strip nearest the horizon.
        if (i>=width*16 && Math.min(image[i*4],image[i*4+1],image[i*4+2])>226) {
          total += i%width;
          count++;
        }
      }
      return {count, center:count ? total/count/width : null};
    }
    const away = pixels(155,61);
    const clear = pixels(155,61,true);
    const changed = away.reduce((n,x,i) => n+Number(i%4===1 && x-clear[i]>12),0);
    const lighting = {left:highlight(pixels(-25,29)),right:highlight(pixels(25,29)),
      away:highlight(away), changed};
    // Look straight down from 40 m with frozen waves. Sweep the sun
    // across the short axis to keep most glare outside the samples.
    // At the sides, the visible sand is beyond the local photon grid.
    const overhead = (azimuth) => {
      r.draw(new Float32Array([0,40,0,4,0,-1,0,0,1,0,0,width/height,
        0,0,-1,Math.tan(31*Math.PI/180),...direction(azimuth,.72),1,width,height,r.rings,r.sectors,1]));
      context.drawImage(target,0,0);
      return context.getImageData(0,0,width,height).data;
    };
    const north = overhead(0), south = overhead(Math.PI);
    function response(center) {
      let n = 0, sum = 0;
      for (let y=height/2-32;y<height/2+32;y++) {
        for (let x=center-32;x<center+32;x++) {
          const i = 4*(y*width+x)+1;
          sum += Math.min(50,Math.abs(north[i]-south[i]));
          n++;
        }
      }
      return sum/n;
    }
    const caustics = [response(64),response(width/2),response(width-64)];
    const common = await (await fetch('/src/ocean/common.wgsl')).text();
    const module = device.createShaderModule({code:common+`
      @group(0) @binding(1) var<storage,read_write> test: vec4f;
      @compute @workgroup_size(1) fn check() {
        test = vec4f(fresnel(1.,1./eta), fresnel(0.,1./eta), fresnel(.5,eta), fresnel(1.,eta));
      }`});
    const pipe = await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'check'}});
    const buffer = device.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0,device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:1,resource:{buffer}}]}));
    pass.dispatchWorkgroups(1);
    pass.end();
    cmd.copyBufferToBuffer(buffer,0,read,0,16);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    return {worst, lighting, caustics, fresnel:[...new Float32Array(read.getMappedRange(),0,4)]};
  });
  console.log('Ocean measurements', results);
  const {left,right,away,changed} = results.lighting;
  assert.ok(left.count>100 && right.count>100,'Expected visible sun glitter');
  assert.ok(left.center<.4 && right.center>.6,'Highlight should follow the sun');
  assert.ok(away.count<.05*Math.min(left.count,right.count),'Persistent white patches with sun behind camera');
  assert.ok(changed>100,'Whitecaps should remain visible in diffuse light');
  const [west,center,east] = results.caustics;
  assert.ok(center>8 && Math.min(west,east)>.55*center,
    'Sunlight should shift the caustics across the entire visible seabed');
  results.worst.forEach((error,i) => assert.ok(error < [0.002,0.0002,0.00002,0.002][i]));
  const expected = ((1.333-1)/(1.333+1))**2;
  results.fresnel.forEach((value,i) => assert.ok(Math.abs(value-[expected,1,1,expected][i])<1e-6));
  await page.goto(new URL('/?paused&q=low',page.url()).href);
  await page.waitForSelector('#message[hidden]',{state:'attached',timeout:10000});
  const canvas = page.locator('canvas');
  const snap = () => canvas.screenshot();
  const start = await snap();
  const initialElevation = await page.inputValue('#elevation');
  await page.click('#keys');
  await page.uncheck('#whitecaps');
  await page.click('#close');
  assert.ok(!start.equals(await snap()),'Whitecap toggle should change the water');
  await page.click('#keys');
  await page.check('#whitecaps');
  await page.click('#close');
  await page.keyboard.down('Alt');
  await page.mouse.move(500,145);
  await page.mouse.down();
  await page.mouse.move(360,55);
  await page.mouse.up();
  await page.keyboard.up('Alt');
  assert.notEqual(await page.inputValue('#elevation'),initialElevation);
  assert.ok(!start.equals(await snap()));
  await page.click('#caustics');
  await page.getByText('Surface',{exact:true}).waitFor({timeout:10000});
  assert.ok(await page.isChecked('#sand'));
  await page.waitForTimeout(1600);
  const seabed = await snap();
  assert.equal(await page.inputValue('#elevation'),'52');
  assert.ok(!seabed.equals(start));
  assert.ok(seabed.equals(await snap()),'Paused lighting should be stable');
  await page.click('#dive');
  await page.getByText('Dive',{exact:true}).waitFor({timeout:10000});
  await page.keyboard.press('r');
  await page.keyboard.down('w');
  await page.waitForTimeout(300);
  await page.keyboard.up('w');
  const moved = await snap();
  await page.keyboard.press('r');
  assert.ok(!moved.equals(await snap()));
  await page.setViewportSize({width:375,height:812});
  assert.ok(await page.evaluate(() => document.querySelector('nav').getBoundingClientRect().right<=innerWidth));
  await page.keyboard.press('Space');
  assert.equal(await page.getAttribute('#play','title'),'Pause waves (Space)');
  await page.waitForTimeout(300);
  assert.deepEqual(errors,[]);
  console.log('Ocean controls passed');
} finally { await close(); }
