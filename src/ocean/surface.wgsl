@group(0) @binding(1) var tiles: sampler;
@group(0) @binding(2) var displacement: texture_2d_array<f32>;
@group(0) @binding(3) var normals: texture_2d_array<f32>;

fn shift(p: vec2f, step: f32) -> vec3f {
  var d = vec3f(0);
  for (var i=0; i<3; i++) {
    let uv = p/period[i]+0.5/f32(N);
    // Filter out wavelengths the local grid cannot represent. Retain
    // long swells even when the spacing exceeds the finest texel.
    let cells = step*f32(N)/period[i];
    let lod = log2(max(1.,cells));
    let fade = 1.-smoothstep(64.,128.,cells);
    d += textureSampleLevel(displacement,tiles,uv,i,lod).xyz*fade;
  }
  return d;
}
fn surface(p: vec2f, band: i32, footprint: f32) -> vec4f {
  let uv = p/period[band]+0.5/f32(N);
  return textureSampleLevel(normals,tiles,uv,band,log2(footprint*f32(N)/period[band]));
}

@group(0) @binding(14) var anisotropic: sampler;
fn ripple(p: vec2f, band: i32, along: vec2f, across: vec2f) -> vec4f {
  let scale = 1./period[band];
  return textureSampleGrad(normals,anisotropic,p*scale+.5/f32(N),band,along*scale,across*scale);
}

@group(0) @binding(13) var horizons: texture_2d_array<f32>;
fn visibility(q: vec2f) -> f32 {
  let run = length(ocean.sun.xz);
  let a = textureSampleLevel(horizons,tiles,q/period.x+.5/f32(N),0,0).x;
  let b = textureSampleLevel(horizons,tiles,q/period.y+.5/f32(N),1,0).x;
  // Average over unresolved ripples at the edge of a shadow.
  let clearance = ocean.sun.y-run*a;
  return smoothstep(-.045,.045,clearance)*smoothstep(-.08,.08,clearance-run*b);
}

// Camera-relative concentric rings, distributed logarithmically from the
// lens to the horizon. Reverse Z keeps the near clip small at the waterline.
struct Vertex {
  @builtin(position) pos: vec4f,
  @location(0) material: vec2f,
}
@vertex fn grid(@builtin(vertex_index) index: u32) -> Vertex {
  let sector = f32(index % u32(ocean.sectors));
  let ring = f32(index / u32(ocean.sectors));
  let theta = 2.*PI*sector/ocean.sectors;
  let r = 0.35*(exp(11.5*ring/ocean.rings)-1.);
  let p = r*vec2f(cos(theta),sin(theta));
  let d = shift(ocean.eye.xz+p, r*11.5/ocean.rings);
  let relative = vec3f(p.x,-ocean.eye.y,p.y)+d;
  let xy = vec2f(dot(relative,ocean.right)/ocean.aspect,dot(relative,ocean.vertical));
  return Vertex(vec4f(xy/ocean.tanFov,0.045,dot(relative,ocean.forward)),p);
}
@fragment fn hit(v: Vertex,@builtin(front_facing) air: bool) -> @location(0) vec4f {
  return vec4f(v.material,1./v.pos.w,select(-1.,1.,air));
}

// Forward-trace sunlight through the moving interface. Count flux in
// horizontal slices, sheared along the mean refracted direction. This
// keeps shafts aligned when interpolating between slices.
@group(0) @binding(4) var<storage,read_write> photons: array<atomic<u32>>;
@group(0) @binding(5) var irradiance: texture_storage_3d<rgba16float,write>;
const width = 38.;
const bedWidth = 32.;
const bedStart = planes*res*res;
@group(0) @binding(9) var caustics: texture_storage_2d<rgba16float,write>;
@group(0) @binding(10) var causticMap: texture_2d<f32>;
fn beam() -> vec3f { return -refract(-ocean.sun,up,1./eta); }
fn origin() -> vec2f {
  let b = beam();
  return ocean.eye.xz+b.xz/b.y*clamp(-ocean.eye.y,0.,bed);
}
@compute @workgroup_size(8,8)
fn trace(@builtin(global_invocation_id) id: vec3u) {
  // Trace additional rays to a finer receiver only when the bed is visible.
  let fine = id.z>0u;
  let count = select(rays,bedRes*3,fine);
  if (any(id.xy>=vec2u(count))) { return; }
  let span = select(width,bedWidth,fine);
  let p = ((vec2f(id.xy)+0.5)/f32(count)-0.5)*(span*1.5);
  let q = origin()+p;
  let d = shift(q,0.16);
  let a = surface(q,0,0.12);
  let b = surface(q,1,0.16);
  let slope = a.xy+b.xy;
  let n = normalize(vec3f(slope.x,1,slope.y));
  let l = max(0.,dot(ocean.sun,n));
  let flux = visibility(q)*l*(1.-fresnel(l,1./eta))*max(0.,a.w*b.w)/n.y;
  if (flux <= 0.) { return; }
  let ray = refract(-ocean.sun,n,1./eta);
  let base = beam();
  let start = p+d.xz-ray.xz/ray.y*d.y;
  let bend = base.xz/base.y-ray.xz/ray.y;
  if (fine) {
    let xy = ((start+bend*bed)/bedWidth+.5)*f32(bedRes)-.5;
    let cell = vec2i(floor(xy));
    if (all(cell>=vec2i(0)) && all(cell<vec2i(i32(bedRes)-1))) {
      let k = bedStart+u32(cell.y)*bedRes+u32(cell.x);
      let w = fract(xy);
      let mass = flux*1024.;
      atomicAdd(&photons[k],u32(mass*(1.-w.x)*(1.-w.y)));
      atomicAdd(&photons[k+1],u32(mass*w.x*(1.-w.y)));
      atomicAdd(&photons[k+bedRes],u32(mass*(1.-w.x)*w.y));
      atomicAdd(&photons[k+bedRes+1],u32(mass*w.x*w.y));
    }
    return;
  }
  for (var i=0u; i<planes; i++) {
    let z = bed*f32(i)/f32(planes-1);
    let uv = (start+bend*z)/width+0.5;
    let xy = vec2u(uv*f32(res));
    if (all(uv>=vec2f(0)) && all(xy<vec2u(res))) {
      atomicAdd(&photons[(i*res+xy.y)*res+xy.x],u32(flux*1024.));
    }
  }
}
@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let count = atomicExchange(&photons[(id.z*res+id.y)*res+id.x],0u);
  let ratio = 1.5*f32(res)/f32(rays);
  textureStore(irradiance,id,vec4f(f32(count)*ratio*ratio/1024.));
}

@compute @workgroup_size(8,8)
fn receiver(@builtin(global_invocation_id) id: vec3u) {
  let count = atomicExchange(&photons[bedStart+id.y*bedRes+id.x],0u);
  textureStore(caustics,id.xy,vec4f(f32(count)/4096.));
}

@group(0) @binding(6) var fluxMap: texture_3d<f32>;
@group(0) @binding(7) var linear: sampler;
@group(0) @binding(8) var hits: texture_2d<f32>;

fn flux(p: vec3f) -> f32 {
  let b = beam();
  let z = clamp(-p.y,0.,bed);
  let uv = (p.xz-origin()+b.xz/b.y*z)/width;
  let edge = smoothstep(0.37,0.49,max(abs(uv.x),abs(uv.y)));
  let w = (0.5+z/bed*f32(planes-1))/f32(planes);
  let value = textureSampleLevel(fluxMap,linear,vec3f(uv+0.5,w),0).x;
  return mix(value,ocean.sun.y,max(edge,smoothstep(bed,bed*1.75,-p.y)));
}

fn sunColor() -> vec3f {
  let mass = 1./sqrt(0.0025+ocean.sun.y*ocean.sun.y);
  return 9.*exp(-mass*vec3f(.075,.16,.285));
}

// Single scattering in a spherical clear atmosphere. Integrate altitude
// density along the view ray, with slant optical depth to the sun.
// The table depends only on sun elevation, never on camera orientation.
@group(0) @binding(11) var atmosphere: texture_storage_2d<rgba16float,write>;
@group(0) @binding(12) var skyMap: texture_2d<f32>;
const earth = 6371000.;
const betaR = vec3f(5.8,13.5,33.1)*1e-6;
const betaM = vec3f(11e-6);
const heights = vec2f(8000,1200);

@compute @workgroup_size(8,8)
fn scatter(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy)/vec2f(255,127);
  let y = uv.y*uv.y;
  let horizontal = sqrt(1.-y*y);
  let mu = y*ocean.sun.y+horizontal*length(ocean.sun.xz)*cos(uv.x*PI);
  let g = .77;
  let phaseR = 3.*(1.+mu*mu)/(16.*PI);
  let phaseM = (1.-g*g)/(4.*PI*pow(1.+g*g-2.*g*mu,1.5));
  let end = sqrt(earth*earth*y*y+2.*earth*80000.+80000.*80000.)-earth*y;
  var total = vec2f(0);
  var radiance = vec3f(0);
  for (var i=0; i<32; i++) {
    let f = (f32(i)+.5)/32.;
    let t = end*f*f;
    let altitude = sqrt(earth*earth+t*(t+2.*earth*y))-earth;
    let density = exp(-altitude/heights);
    let segment = density*(2.*end*f/32.);
    let cosSun = (earth*ocean.sun.y+t*mu)/(earth+altitude);
    let optical = total+.5*segment+heights*density/sqrt(cosSun*cosSun+heights/earth);
    // Approximate the ozone column on the solar path.
    let ozone = vec3f(.014,.041,.002)*exp(-altitude/25000.)/max(.06,cosSun);
    let transmittance = exp(-betaR*optical.x-betaM*optical.y-ozone);
    radiance += transmittance*(phaseR*betaR*segment.x+phaseM*betaM*segment.y*.91);
    total += segment;
  }
  textureStore(atmosphere,id.xy,vec4f(8.5*radiance,1));
}
fn sky(dir: vec3f, disk: f32) -> vec3f {
  let cosAz = dot(dir.xz,ocean.sun.xz)/max(1e-7,length(dir.xz)*length(ocean.sun.xz));
  let uv = vec2f(acos(clamp(cosAz,-1.,1.))/PI,sqrt(max(0.,dir.y)));
  let air = textureSampleLevel(skyMap,linear,(uv*vec2f(255,127)+.5)/vec2f(256,128),0).rgb;
  let gamma = length(dir-ocean.sun);
  let glare = .063*exp(-gamma*18.)+.65*exp(-gamma*72.)+2.6*exp(-gamma*155.);
  return air+vec3f(.008,.019,.048) + sunColor()*(glare+disk*12.*(1.-smoothstep(.0038,.0055,gamma)));
}

// RGB attenuation coefficients (inverse metres). Diffuse downwelling
// irradiance falls as exp(-Kd * depth), direct beams as exp(-sigmaT * s).
const sigmaT = vec3f(.33,.142,.103);
const kd = vec3f(.28,.089,.061);
fn multiple(o: vec3f, ray: vec3f, lengthM: f32) -> vec3f {
  // Closed-form integral of exp(-sigmaT*s) exp(kd*(o.y+s*ray.y)).
  let rate = sigmaT-kd*ray.y;
  let integral = (1.-exp(-rate*lengthM))/rate;
  let ambient = vec3f(.16,.37,.57)+sunColor()*(.095*ocean.sun.y);
  return ambient*vec3f(.009,.015,.017)*exp(kd*min(0.,o.y))*integral*(.72+.42*ray.y);
}
fn single(o: vec3f, ray: vec3f, lengthM: f32) -> vec3f {
  let light = beam();
  let g = .8;
  let denom = 1.+g*g-2.*g*dot(light,ray);
  let phase = (1.-g*g)/(4.*PI*denom*sqrt(denom));
  let extent = min(lengthM,36.);
  var sum = vec3f(0);
  for (var i=0; i<16; i++) {
    // Spend more samples close to the camera where transmittance
    // changes most quickly.
    let a = f32(i)/16.;
    let b = f32(i+1)/16.;
    let t = extent*.5*(a*a+b*b);
    let p = o+ray*t;
    let transmittance = exp(-sigmaT*(t+max(0.,-p.y)/light.y));
    sum += extent*(b*b-a*a)*flux(p)*transmittance;
  }
  return sum*phase*sunColor()*vec3f(.035,.042,.046)/light.y;
}

fn grain(p: vec2f) -> f32 {
  var v = fract(p.xyx*vec3f(.1031,.103,.0973));
  v += dot(v,v.yzx+33.33);
  return fract((v.x+v.y)*v.z);
}
fn noise(p: vec2f) -> f32 {
  let q = floor(p);
  let t = smoothstep(vec2f(0),vec2f(1),fract(p));
  return mix(mix(grain(q),grain(q+vec2f(1,0)),t.x),
             mix(grain(q+vec2f(0,1)),grain(q+1.),t.x),t.y);
}
// Ripples have a broad stoss face and narrow lee face. Slowly varying
// phase and amplitude break up the ridges.
fn sandProfile(q: vec2f) -> vec2f {
  let across = dot(q,vec2f(.8,.6));
  let along = dot(q,vec2f(-.6,.8));
  let p = vec2f(across,along);
  let drift = .24*noise(p*.62)+.075*noise(p*vec2f(1.8,1.2));
  let phi = (across+drift)*17.;
  let amp = .010+.013*noise(p*vec2f(.36,.53));
  let wave = sin(phi)+.24*sin(2.*phi-.7);
  let slope = cos(phi)+.48*cos(2.*phi-.7);
  return vec2f(amp*wave,17.*amp*slope);
}
fn sandLight(p: vec3f, distance: f32) -> vec3f {
  let detail = 1.-smoothstep(7.,25.,distance);
  let profile = sandProfile(p.xz);
  let grains = noise(190.*p.xz);
  let patches = .58*noise(p.xz*.85)+.28*noise(p.xz*4.)+.14*noise(28.*p.xz);
  let albedo = mix(vec3f(.36,.285,.18),vec3f(.91,.81,.63),patches)
             * (1.+detail*(.29*(grains-.5)+.24*(noise(p.xz*56.)-.5)));
  let s = profile.y*detail;
  let normal = normalize(vec3f(-.8*s,1.,-.6*s));
  let diffuse = vec3f(.38,.53,.74)*exp(-kd*bed)*normal.y*(1.+6.*profile.x*detail);
  let b = beam();
  let uv = (p.xz-origin()-b.xz/b.y*p.y)/bedWidth;
  let edge = smoothstep(.30,.49,max(abs(uv.x),abs(uv.y)));
  // Integrate the finite solar disk over the receiver footprint.
  let dx = vec2f(.42/f32(bedRes),0);
  let focused = .25*(textureSampleLevel(causticMap,linear,uv+.5+dx,0).r
    +textureSampleLevel(causticMap,linear,uv+.5-dx,0).r
    +textureSampleLevel(causticMap,linear,uv+.5+dx.yx,0).r
    +textureSampleLevel(causticMap,linear,uv+.5-dx.yx,0).r);
  let power = mix(focused,flux(p),edge)*max(0.,dot(normal,b))/b.y;
  return albedo*(diffuse+power*sunColor()*exp(sigmaT*p.y/b.y))/PI;
}
fn bottom(o: vec3f, ray: vec3f) -> f32 {
  if (ocean.sand<=0. || ray.y>=-.001) { return 1e5; }
  let flat = (-bed-o.y)/ray.y;
  // Iterate the intersection twice where the ripple relief is resolved.
  let fade = smoothstep(.08,.5,-ray.y)*(1.-smoothstep(7.,25.,flat));
  if (fade<=0.) { return flat; }
  var t = flat;
  for (var i=0; i<2; i++) {
    t = flat+fade*sandProfile(o.xz+t*ray.xz).x/ray.y;
  }
  return t;
}
fn below(o: vec3f, ray: vec3f, distance: f32, source: vec3f, shafts: bool) -> vec3f {
  let floorT = bottom(o,ray);
  let t = min(floorT,distance);
  var light = source;
  if (floorT<distance && floorT<100.) { light = sandLight(o+ray*t,t); }
  var c = light*exp(-sigmaT*t)+multiple(o,ray,t);
  if (shafts) { c += single(o,ray,t); }
  return c;
}

// GGX reflection of the solar disk. Transfer the variance of unresolved
// slopes into the lobe width as the footprint expands.
fn glint(v: vec3f, n: vec3f, footprint: f32) -> vec3f {
  let l = ocean.sun;
  let h = normalize(l+v);
  let nv = max(.001,dot(n,v));
  let nl = max(0.,dot(n,l));
  let nh = max(0.,dot(n,h));
  let a2 = .00042+.0031*smoothstep(.003,.055,footprint)+.004*smoothstep(.055,.7,footprint)
                +.005*smoothstep(.7,7.,footprint);
  let root = (a2-1.)*nh*nh+1.;
  let D = a2/(PI*root*root);
  let mask = 2.*nl/(nl+sqrt(a2+(1.-a2)*nl*nl));
  let spec = fresnel(max(0.,dot(v,h)),1./eta)*D*mask/(2.*(nv+sqrt(a2+(1.-a2)*nv*nv)));
  return sunColor()*spec;
}

// Stretch the residual bubble film in the wind direction. The field
// follows displaced material coordinates, including in a paused frame.
fn foamCover(p: vec2f, slope: vec2f, history: f32, area: f32, footprint: f32) -> f32 {
  let breaking = 1.-smoothstep(.42,.65,area);
  let coverage = max(history,breaking);
  if (coverage<.005) { return 0.; }
  let wind = vec2f(dot(p,vec2f(.6,.8)),dot(p,vec2f(-.8,.6)));
  let q = wind*vec2f(1.7,3.4)+.36*slope;
  let warped = q+.68*vec2f(noise(q*2.),noise(q*2.+3.4));
  let strands = noise(warped);
  let bubbles = mix(noise(q*21.),.5,smoothstep(.004,.04,footprint));
  let pattern = .46*strands+.32*noise(warped*4.)+.22*bubbles;
  let froth = smoothstep(.44,.95,.67*coverage+pattern-.11);
  return froth*(.18+.82*bubbles);
}

@vertex fn quad(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.,0,1);
}
@fragment fn shade(@builtin(position) pix: vec4f) -> @location(0) vec4f {
  let uv = pix.xy/ocean.screen;
  let d = (uv*2.-1.)*vec2f(ocean.aspect,-1)*ocean.tanFov;
  let look = ocean.forward+ocean.right*d.x+ocean.vertical*d.y;
  let ray = normalize(look);
  let eye = ocean.eye;
  let h = textureLoad(hits,vec2i(pix.xy),0);
  if (h.w==0.) {
    // The near plane can straddle the waves. Evaluate its medium per
    // pixel by inverting the horizontal displacement at the lens.
    let o = eye+.045*look;
    var water = o.y<0.;
    if (abs(o.y)<4.) {
      var p = o.xz;
      for (var i=0;i<4;i++) { p = o.xz-shift(p,.005).xz; }
      water = o.y < shift(p,.005).y;
    }
    if (water) { return vec4f(below(o,ray,1e5,vec3f(0),true),1); }
    return vec4f(sky(ray,1.),1);
  }

  let p = eye.xz+h.xy;
  let pos = eye+look*h.z;
  let t = length(look)*h.z;
  // A grazing pixel sees a long strip along the view direction. Estimate
  // its projection from the underlying swell before adding shorter waves.
  let pixel = max(.0001,2.*h.z*ocean.tanFov/ocean.screen.y);
  let a = surface(p,0,pixel/sqrt(max(.035,abs(ray.y))));
  let grazing = abs(dot(ray.xz,a.xy)+ray.y);
  let footprint = pixel/sqrt(max(.028,grazing));
  let axis = select(vec2f(1,0),ray.xz/max(.001,length(ray.xz)),abs(ray.y)<.999);
  let along = axis*pixel/max(.05,grazing);
  let across = vec2f(-axis.y,axis.x)*pixel;
  let b = ripple(p,1,along,across);
  let c = ripple(p,2,along,across);
  let sunlight = visibility(p);
  let slope = a.xy+b.xy+c.xy;
  var n = normalize(vec3f(slope.x,1,slope.y))*h.w;
  // Unresolved troughs hide back-facing facets. Use the mean projected
  // slope of the visible side, with a smooth limit at grazing incidence.
  let facing = -dot(ray,n);
  let roughness = .045+.105*smoothstep(.005,.45,footprint);
  let projected = .5*(facing+sqrt(facing*facing+4.*roughness*roughness));
  n = normalize(n+ray*(facing-projected));
  let cosI = clamp(dot(-ray,n),0.,1.);
  let reflected = reflect(ray,n);
  let foamSeed = a.z+.72*b.z+.2*c.z;
  let foam = foamCover(p,slope,foamSeed,a.w*b.w,footprint);
  if (h.w<0.) {
    let F = fresnel(cosI,eta);
    var light = below(pos,reflected,1e5,vec3f(0),false);
    if (F<1.) { light = mix(sky(refract(ray,n,eta),1.)*eta*eta,light,F); }
    light = mix(light,vec3f(.65,.82,.84)*(.4+ocean.sun.y),foam);
    return vec4f(below(eye,ray,t,light,true),1);
  }

  let F = fresnel(cosI,1./eta);
  let through = refract(ray,n,1./eta);
  var body = below(pos,through,1e5,vec3f(0),false)/(eta*eta);
  // Water seen through the surface receives a directional component too.
  // Integrate the direct beam over a homogeneous column, accounting for
  // extinction along both its incoming path and the submerged view ray.
  let light = beam();
  let mu = dot(through,light);
  let phase = .36/(4.*PI*pow(1.64-1.6*mu,1.5));
  let path = select(1e5,(-bed-pos.y)/through.y,ocean.sand>0.);
  let column = (1.-exp(-sigmaT*(1.-through.y/light.y)*path))
               /(sigmaT*(1.-through.y/light.y));
  let beamPower = sunColor()*max(.0,dot(n,ocean.sun))*(1.-fresnel(max(0.,dot(n,ocean.sun)),1./eta));
  body += beamPower*sunlight*phase*column*vec3f(.035,.042,.046)/(eta*eta*light.y);
  // Forward scattering through backlit, compressed crests.
  let crest = max(0.,1.-a.w)*max(0.,dot(ray,ocean.sun));
  let rim = max(0.,-dot(ocean.sun,n));
  body += vec3f(.005,.121,.116)*sunColor()*crest*(crest+rim);
  // Near-horizontal reflections meet another part of the sea before
  // reaching the sky. Approximate that second bounce by diffuse water.
  let openSky = smoothstep(-.12,.17,reflected.y);
  let bounce = mix(body+vec3f(.007,.023,.036),sky(reflected,0.),openSky);
  var color = mix(body,bounce,F)+sunlight*glint(-ray,n,footprint);
  let white = sky(up,0.)*.7+sunColor()*sunlight*max(0.,dot(n,ocean.sun))*.18;
  color = mix(color,white,foam);
  let air = sky(normalize(vec3f(ray.x,.001,ray.z)),0.);
  return vec4f(mix(air,color,exp(-t*.00042)),1);
}

// Resolve a sparse population of larger suspended scatterers individually.
// Small particles are included in the homogeneous scattering coefficients.
struct Speck {
  @builtin(position) pos: vec4f,
  @location(0) radiance: vec3f,
  @location(1) uv: vec2f,
}
@vertex fn suspended(@builtin(vertex_index) i: u32,@builtin(instance_index) id: u32) -> Speck {
  let cell = vec3f(vec3u(id%20,id/20%20,id/400));
  let offset = vec3f(grain(cell.xy+cell.z*17.),grain(cell.yz+cell.x*29.),grain(cell.zx+cell.y*7.));
  let drift = vec3f(.032,-.009,.019)*ocean.time;
  let r = (fract((cell+offset+drift-ocean.eye)/20.)-.5)*20.;
  let p = r+ocean.eye;
  let z = dot(r,ocean.forward);
  let t = length(r);
  let uv = vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.;
  let xy = vec2f(dot(r,ocean.right)/ocean.aspect,dot(r,ocean.vertical))/ocean.tanFov;
  let radius = (0.001+0.003*offset.y)*ocean.screen.y/(2.*ocean.tanFov*max(z,.3));
  let scale = clamp(radius,1.,5.);
  let clip = vec4f(xy+2.*uv*scale*z/ocean.screen,.045,z);
  let fade = smoothstep(.5,2.,-ocean.eye.y)*(1.-smoothstep(6.,10.,t))*smoothstep(.1,.6,t)*min(1.,radius*radius);
  let energy = sunColor()*(.015+.18*flux(p))*exp(-sigmaT*(t+max(0.,-p.y)/beam().y));
  return Speck(clip,energy*fade,uv);
}
@fragment fn particle(v: Speck) -> @location(0) vec4f {
  let h = textureLoad(hits,vec2i(v.pos.xy),0);
  if (h.w>0. || (h.w<0. && h.z*v.pos.w<1.)) { discard; }
  let d = (v.pos.xy/ocean.screen*2.-1.)*vec2f(ocean.aspect,-1.)*ocean.tanFov;
  let y = ocean.eye.y+(ocean.forward.y+d.y*ocean.vertical.y)/v.pos.w;
  if (ocean.sand>0. && y < -bed) { discard; }
  return vec4f(v.radiance*max(0.,1.-dot(v.uv,v.uv)),0.);
}
