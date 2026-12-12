// Two inverse FFTs in parallel. Pack height and x displacement as one
// complex signal and z displacement as the real part of the other.
@group(0) @binding(1) var<storage,read> input: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> scratch: array<vec4f>;
@group(0) @binding(3) var result: texture_storage_2d_array<rgba16float,write>;

fn mul(a: vec2f, b: vec2f) -> vec2f {
  return a.x*b + a.y*vec2f(-b.y,b.x);
}

fn evolve(id: vec3u) -> vec4f {
  let pair = input[(id.z*N+id.y)*N+id.x];
  let k = vec2f((id.xy+N/2)%N) - f32(N/2);
  let r = length(k);
  let omega = sqrt(9.81*2*PI*r/period[id.z]);
  let phase = ocean.time * omega;
  let rot = vec2f(cos(phase), sin(phase));
  let h = mul(pair.xy,rot*vec2f(1,-1)) + mul(pair.zw,rot);
  let chop = k * vec4f(1.65,1.32,0.85,1.65)[id.z] / max(1.,r);
  return vec4f(h*(1.-chop.x),vec2f(-h.y,h.x)*chop.y);
}

var<workgroup> line: array<vec4f,N>;
fn transform(i: u32, value: vec4f) -> vec4f {
  line[reverseBits(i) >> (32u-logN)] = value;
  workgroupBarrier();
  for (var span=1u; span<N; span*=2) {
    let a = line[i & ~span];
    let b = line[i | span];
    let angle = PI*f32(i & (2*span-1))/f32(span);
    let w = vec2f(cos(angle),sin(angle));
    workgroupBarrier();
    line[i] = a + vec4f(mul(w,b.xy),mul(w,b.zw));
    workgroupBarrier();
  }
  return line[i];
}

@compute @workgroup_size(N)
fn rows(@builtin(global_invocation_id) id: vec3u) {
  scratch[(id.z*N+id.y)*N+id.x] = transform(id.x,evolve(id));
}

@compute @workgroup_size(N)
fn columns(@builtin(global_invocation_id) id: vec3u) {
  let d = transform(id.x,scratch[(id.z*N+id.x)*N+id.y]);
  textureStore(result,id.yx,id.z,vec4f(d.yxz,0));
}

@group(0) @binding(4) var field: texture_2d_array<f32>;
@group(0) @binding(5) var<storage,read_write> history: array<f32>;
fn sampleAt(p: vec2i, band: i32) -> vec3f {
  return textureLoad(field,p & vec2i(i32(N)-1),band,0).xyz;
}

// Finite differences of the displaced surface. Compression (small
// determinant of d(x',z')/d(x,z)) generates foam in material coordinates.
@compute @workgroup_size(8,8)
fn slopes(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  let band = i32(id.z);
  let scale = 0.5*f32(N)/period[band];
  let dx = vec3f(1,0,0) + scale*(sampleAt(p+vec2i(1,0),band)-sampleAt(p-vec2i(1,0),band));
  let dz = vec3f(0,0,1) + scale*(sampleAt(p+vec2i(0,1),band)-sampleAt(p-vec2i(0,1),band));
  let n = cross(dz,dx);
  let i = (id.z*N+id.y)*N+id.x;
  let foam = max(history[i]*exp(-ocean.dt*vec4f(0.53,1.05,3.,0.53)[band]),
                 1.-smoothstep(0.36,0.60,n.y));
  history[i] = foam;
  textureStore(result,p,band,vec4f(n.xz/max(0.32,n.y),foam,n.y));
}

@compute @workgroup_size(8,8)
fn mip(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(result))) { return; }
  let p = vec2u(id.xy)*2;
  let b = id.z;
  let avg = textureLoad(field,p,b,0)+textureLoad(field,p+vec2u(1,0),b,0)
          + textureLoad(field,p+vec2u(0,1),b,0)+textureLoad(field,p+1,b,0);
  textureStore(result,id.xy,b,0.25*avg);
}

// Apparent horizon in the direction of the sun. Compute this per tile so
// the forward photon pass and the camera see the same occluding crests.
@group(0) @binding(6) var repeatSampler: sampler;
@compute @workgroup_size(8,8)
fn horizon(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  // The shortest ripples are unresolved in the shadow calculation.
  let band = select(i32(id.z),3,id.z==2u);
  let cell = period[band]/f32(N);
  let dir = ocean.sun.xz/max(length(ocean.sun.xz),1e-6);
  let start = sampleAt(p,band);
  var highest = -1.;
  var distance = 1.;
  for (var i=0; i<20; i++) {
    let uv = (vec2f(p)+.5+dir*distance)/f32(N);
    let delta = textureSampleLevel(field,repeatSampler,uv,band,0).xyz-start;
    let run = max(.25*cell,distance*cell+dot(delta.xz,dir));
    highest = max(highest,delta.y/run);
    distance = distance*1.14+1.;
  }
  textureStore(result,id.xy,id.z,vec4f(highest,0,0,1));
}
