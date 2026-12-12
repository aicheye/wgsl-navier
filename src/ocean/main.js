import { createRenderer } from './renderer.js';

const $ = id => document.getElementById(id);
const canvas = $('c');
const params = new URLSearchParams(location.search);
const rad = Math.PI/180;
const clamp = (x, min, max) => Math.max(min,Math.min(max,x));
const direction = (yaw,pitch) => [Math.sin(yaw)*Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw)*Math.cos(pitch)];
const startView = { x:0,y:2.35,z:0,yaw:0,pitch:-.1 };
const camera = { ...startView };
const keys = new Set(), touches = new Map();
let time = 4, paused = params.has('paused'), flight, drag, joystick, dirty = true;
if (innerWidth < innerHeight) $('bearing').value = 6;
const tanFov = Math.tan(31*rad);
function updateSun() {
  if (flight) delete flight.sunStart;
  document.querySelector('output').value = $('elevation').value+'°';
  dirty = true;
}
function pause() {
  $('playIcon').setAttribute('d',paused ? 'M7 5v14l11-7Z' : 'M8 5v14M16 5v14');
  $('play').title = (paused ? 'Play' : 'Pause')+' waves (Space)';
  $('play').setAttribute('aria-label',$('play').title);
}
function help(show) {
  $('help').hidden = !show;
  $('keys').setAttribute('aria-expanded',String(show));
}
$('elevation').oninput = $('bearing').oninput = updateSun;
$('whitecaps').onchange = $('sand').onchange = () => { dirty = true; };
$('play').onclick = () => { paused = !paused; pause(); };
$('keys').onclick = () => help($('help').hidden);
$('close').onclick = () => help(false);
$('full').hidden = !document.fullscreenEnabled;
$('full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
$('dive').onclick = () => {
  const down = camera.y >= 0;
  flight = { ...camera, t:0, yEnd:down ? -4.5 : startView.y, pitchEnd:down ? .58 : startView.pitch };
};
$('caustics').onclick = () => {
  $('sand').checked = true;
  flight = { ...camera, t:0, yEnd:-4.4, pitchEnd:-.82, sunStart:+$('elevation').value };
  dirty = true;
};
pause();

// Keep keyboard flight shortcuts active after a pointer click in the dock.
document.querySelector('main').addEventListener('click', e => {
  if (e.detail && e.target.closest('button')) e.target.closest('button').blur();
});
function key(e) {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code==='Space' && e.target.matches('input[type=checkbox],button')) return;
  keys.add(e.code);
  if (e.repeat) return;
  if (e.code==='Space') { e.preventDefault(); $('play').click(); }
  if (e.code==='KeyR') { $('sand').checked = false; Object.assign(camera,startView); flight = null; dirty = true; }
  if (e.code==='KeyH') document.querySelector('main').hidden = !document.querySelector('main').hidden;
  if (e.code==='Escape') help(false);
}
window.addEventListener('keydown',key);
window.addEventListener('keyup',e => keys.delete(e.code));
window.addEventListener('blur',() => { keys.clear(); touches.clear(); drag = joystick = null; });

function sunDirection() { return direction(+$('bearing').value*rad,+$('elevation').value*rad); }
function lookAt(e) {
  const f = direction(camera.yaw,camera.pitch), r = direction(camera.yaw+Math.PI/2,0);
  const u = direction(camera.yaw,camera.pitch+Math.PI/2);
  const x = (2*e.clientX-innerWidth)*tanFov/innerHeight;
  const y = (innerHeight-2*e.clientY)*tanFov/innerHeight;
  return f.map((v,i) => (v+x*r[i]+y*u[i])/Math.hypot(x,y,1));
}
canvas.onpointerdown = e => {
  help(false);
  document.activeElement.blur();
  canvas.setPointerCapture(e.pointerId);
  touches.set(e.pointerId,e);
  const sun = sunDirection();
  const light = e.altKey || lookAt(e).reduce((a,v,i) => a+v*sun[i],0)>.998;
  if (e.pointerType==='touch' && e.clientX<innerWidth*.33 && !light) {
    joystick = { id:e.pointerId, x:e.clientX, y:e.clientY };
  } else drag = { id:e.pointerId,light };
  flight = null;
};
canvas.onpointermove = e => {
  const old = touches.get(e.pointerId);
  if (!old) return;
  touches.set(e.pointerId,e);
  if (drag?.id!==e.pointerId) return;
  if (drag.light) {
    const [x,y,z] = lookAt(e);
    $('bearing').value = Math.atan2(x,-z)/rad;
    $('elevation').value = Math.asin(y)/rad;
    updateSun();
  } else {
    const scale = 2*tanFov/innerHeight;
    camera.yaw -= (e.clientX-old.clientX)*scale;
    camera.pitch = clamp(camera.pitch+(e.clientY-old.clientY)*scale,-1.569,1.569);
    dirty = true;
  }
};
canvas.onlostpointercapture = e => {
  touches.delete(e.pointerId);
  if (drag?.id===e.pointerId) drag = null;
  if (joystick?.id===e.pointerId) joystick = null;
};
canvas.onwheel = e => {
  e.preventDefault();
  flight = null;
  const f = direction(camera.yaw,camera.pitch);
  const step = -clamp(e.deltaY,-150,150)*.014;
  camera.x += f[0]*step;
  camera.y += f[1]*step;
  camera.z += f[2]*step;
  dirty = true;
};

function move(dt) {
  const axis = (a,b) => Number(keys.has(a))-Number(keys.has(b));
  let forward = axis('KeyW','KeyS'), side = axis('KeyD','KeyA');
  const lift = axis('KeyE','KeyQ');
  if (joystick) {
    const e = touches.get(joystick.id);
    forward += clamp((joystick.y-e.clientY)/60,-1,1);
    side += clamp((e.clientX-joystick.x)/60,-1,1);
  }
  if (forward || side || lift) {
    flight = null;
    const speed = (keys.has('ShiftLeft') || keys.has('ShiftRight')) ? 25 : 4;
    const step = dt*speed/Math.max(1,Math.hypot(forward,side,lift));
    const f = direction(camera.yaw,camera.pitch);
    camera.x += (f[0]*forward+Math.cos(camera.yaw)*side)*step;
    camera.y += (f[1]*forward+lift)*step;
    camera.z += (f[2]*forward+Math.sin(camera.yaw)*side)*step;
    dirty = true;
  }
  if (flight) {
    const t = flight.t = Math.min(1,flight.t+dt/2.3);
    const w = t*t*(3-2*t);
    camera.y = flight.y+(flight.yEnd-flight.y)*w;
    camera.pitch = flight.pitch+(flight.pitchEnd-flight.pitch)*w;
    if (flight.sunStart !== undefined) {
      $('elevation').value = flight.sunStart+(52-flight.sunStart)*w;
      document.querySelector('output').value = $('elevation').value+'°';
    }
    if (t===1) flight = null;
    dirty = true;
  }
  camera.y = clamp(camera.y,$('sand').checked ? -7.8 : -150,1500);
  const label = $('dive').querySelector('span');
  const action = camera.y<0 ? 'Surface' : 'Dive';
  if (label.textContent !== action) label.textContent = action;
}

function fail(e) {
  $('message').hidden = false;
  $('message').textContent = e.message;
  console.error(e);
}
async function start() {
  const low = params.get('q')==='low' || (!params.has('q') && matchMedia('(pointer:coarse)').matches);
  const renderer = await createRenderer(canvas,low);
  const {device,rings,sectors} = renderer;
  device.addEventListener('uncapturederror',e => fail(e.error));
  device.lost.then(() => fail(Error('GPU disconnected. Reload to restart the ocean.')));
  function resize() {
    const budget = low ? 780000 : params.get('q')==='high' ? 4000000 : 1900000;
    // On 1x displays, spend spare pixels on antialiasing fine reflections.
    const scale = Math.min(Math.max(low ? 1 : 1.4,devicePixelRatio),Math.sqrt(budget/(innerWidth*innerHeight)));
    renderer.resize(Math.max(64,Math.round(innerWidth*scale)),Math.max(64,Math.round(innerHeight*scale)));
    dirty = true;
  }
  resize();
  window.addEventListener('resize',resize);
  let last, pending = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    if (pending>=2) return;
    const dt = Math.min(.1,(now-(last??now))/1000);
    last = now;
    move(dt);
    if (paused && !dirty) return;
    if (!paused) time += dt;
    const {x,y,z,yaw,pitch} = camera;
    renderer.draw(new Float32Array([
      x,y,z,time, ...direction(yaw,pitch),paused ? 0 : dt,
      ...direction(yaw+Math.PI/2,0),innerWidth/innerHeight,
      ...direction(yaw,pitch+Math.PI/2),tanFov,
      ...sunDirection(),Number($('sand').checked),canvas.width,canvas.height,rings,sectors,
      Number(!$('whitecaps').checked),
    ]));
    dirty = false;
    pending++;
    device.queue.onSubmittedWorkDone().then(() => pending--);
  }
  $('message').hidden = true;
  requestAnimationFrame(frame);
}
start().catch(fail);
