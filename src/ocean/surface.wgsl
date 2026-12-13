@group(0) @binding(1) var tiles: sampler;
@group(0) @binding(2) var displacement: texture_2d_array<f32>;
@group(0) @binding(3) var normals: texture_2d_array<f32>;

fn shift(p: vec2f, step: f32) -> vec3f {
  var d = vec3f(0);
  for (var i=0; i<4; i++) {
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

// Slopes and residual foam overlap in material coordinates. Combine
// the two long-wave area changes to first order about unit area.
fn swell(p: vec2f, footprint: f32) -> vec4f {
  let a = surface(p,0,footprint);
  let b = surface(p,3,footprint);
  return vec4f(a.xy+b.xy,max(a.z,b.z),max(.0,a.w+b.w-1.));
}

@group(0) @binding(14) var anisotropic: sampler;
fn ripple(p: vec2f, band: i32, along: vec2f, across: vec2f) -> vec4f {
  let scale = 1./period[band];
  return textureSampleGrad(normals,anisotropic,p*scale+.5/f32(N),band,along*scale,across*scale);
}

@group(0) @binding(13) var horizons: texture_2d_array<f32>;
fn swellHorizon(q: vec2f) -> f32 {
  let a = textureSampleLevel(horizons,tiles,q/period.x+.5/f32(N),0,0).x;
  let c = textureSampleLevel(horizons,tiles,q/period.w+.5/f32(N),2,0).x;
  return max(a,c);
}
fn visibility(q: vec2f) -> f32 {
  let run = length(ocean.sun.xz);
  let b = textureSampleLevel(horizons,tiles,q/period.y+.5/f32(N),1,0).x;
  // Average over unresolved ripples at the edge of a shadow.
  let clearance = ocean.sun.y-run*swellHorizon(q);
  return smoothstep(-.045,.045,clearance)*smoothstep(-.08,.08,clearance-run*b);
}

// Camera-relative concentric rings, distributed logarithmically from the
// lens to the horizon. Reverse Z keeps the near clip small at the waterline.
struct Vertex {
  @builtin(position) pos: vec4f,
  @location(0) offset: vec2f,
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
  return Vertex(vec4f(xy/ocean.tanFov,0.045,dot(relative,ocean.forward)),-d.xz);
}
@fragment fn hit(v: Vertex,@builtin(front_facing) air: bool) -> @location(0) vec4f {
  // Keep the subpixel remainder of eye depth in the side channel. The
  // horizontal material offset stays small even far from the camera.
  let depth = 1./v.pos.w;
  let high = quantizeToF16(depth);
  let side = select(-1.,1.,air);
  return vec4f(v.offset,high,side*(1.+1024.*(depth-high)/high));
}

// Forward-trace sunlight through the moving interface. Count flux in
// horizontal slices, sheared along the mean refracted direction. This
// keeps shafts aligned when interpolating between slices.
@group(0) @binding(4) var<storage,read_write> photons: array<atomic<u32>>;
@group(0) @binding(5) var irradiance: texture_storage_3d<rgba16float,write>;
const width = 38.;
const bedWidth = 32.;
const bedStart = 3*planes*res*res;
@group(0) @binding(9) var caustics: texture_storage_2d_array<rgba16float,write>;
@group(0) @binding(10) var causticMap: texture_2d_array<f32>;
fn beam() -> vec3f { return -refract(-ocean.sun,up,1./eta); }
fn origin(fine: bool) -> vec2f {
  let b = beam();
  let center = ocean.eye.xz+b.xz/b.y*select(clamp(-ocean.eye.y,0.,bed),bed,fine);
  // Move by whole numbers of both emission samples and receiver cells.
  // A bed texel spans two emission samples. Three volume texels span eight.
  let step = select(3.*width/f32(res),bedWidth/f32(bedRes),fine);
  return round(center/step)*step;
}
// Each receiver texel gets four rays before refraction. Distribute each
// ray over its bilinear footprint, wrapping the short-wave tile at its
// actual landing point, including rays crossing more than one edge.
fn deposit(xy: vec2f, flux: f32, layer: u32) {
  let cell = vec2i(floor(xy));
  let mask = vec2u(bedRes-1);
  let a = vec2u(cell) & mask;
  let b = (a+1u) & mask;
  let k = bedStart+layer*bedRes*bedRes;
  let w = fract(xy);
  let mass = flux*1024.;
  atomicAdd(&photons[k+a.y*bedRes+a.x],u32(round(mass*(1.-w.x)*(1.-w.y))));
  atomicAdd(&photons[k+a.y*bedRes+b.x],u32(round(mass*w.x*(1.-w.y))));
  atomicAdd(&photons[k+b.y*bedRes+a.x],u32(round(mass*(1.-w.x)*w.y)));
  atomicAdd(&photons[k+b.y*bedRes+b.x],u32(round(mass*w.x*w.y)));
}

// Trace one periodic wind-wave band over its entire domain. The two
// long swells displace this solution in world space at lookup time.
@compute @workgroup_size(8,8)
fn traceTile(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy)+.5)/f32(2u*bedRes);
  let q = uv*period.y;
  let lod = log2(.16*f32(N)/period.y);
  let d = textureSampleLevel(displacement,tiles,uv+.5/f32(N),1,lod).xyz;
  let wave = surface(q,1,.16);
  let n = normalize(vec3f(wave.x,1.,wave.y));
  let l = dot(ocean.sun,n);
  let horizon = textureSampleLevel(horizons,tiles,uv+.5/f32(N),1,0).x;
  let lit = smoothstep(-.08,.08,ocean.sun.y-length(ocean.sun.xz)*horizon);
  if (l<=0. || lit<=0.) { return; }
  let ray = refract(-ocean.sun,n,1./eta);
  if (ray.y>=0.) { return; }
  let b = beam();
  let landing = q+d.xz-ray.xz/ray.y*(bed+d.y)+b.xz/b.y*bed;
  let fresh = crestFoam(wave.w);
  let foam = select(meanFoamCover(vec2f(fresh,wave.z*(1.-fresh))),0.,ocean.hideFoam>0.);
  let flux = (1.-foam)*lit*l*(1.-fresnel(l,1./eta))*max(0.,wave.w)/n.y;
  deposit(landing*(f32(bedRes)/period.y)-.5,flux,0u);
}

@compute @workgroup_size(8,8)
fn trace(@builtin(global_invocation_id) id: vec3u) {
  // Trace additional rays to a finer receiver only when the bed is visible.
  let fine = id.z>0u;
  let count = select(rays,bedRes*3,fine);
  if (any(id.xy>=vec2u(count))) { return; }
  let span = select(width,bedWidth,fine);
  let p = ((vec2f(id.xy)+0.5)/f32(count)-0.5)*(span*1.5);
  let q = origin(fine)+p;
  let d = shift(q,0.16);
  let a = swell(q,0.12);
  let b = surface(q,1,0.16);
  let slope = a.xy+b.xy;
  let n = normalize(vec3f(slope.x,1,slope.y));
  let l = max(0.,dot(ocean.sun,n));
  // Bubbles scatter part of the direct beam out of the caustic.
  let density = foamDensity(q,max(a.z,b.z),a.w*b.w);
  let clear = 1.-meanFoamCover(density);
  let flux = clear*visibility(q)*l*(1.-fresnel(l,1./eta))*max(0.,a.w*b.w)/n.y;
  if (flux <= 0.) { return; }
  let ray = refract(-ocean.sun,n,1./eta);
  if (ray.y>=0.) { return; }
  let base = beam();
  let start = p+d.xz-ray.xz/ray.y*d.y;
  let bend = base.xz/base.y-ray.xz/ray.y;
  if (fine) {
    let xy = ((start+bend*bed)/bedWidth+.5)*f32(bedRes)-.5;
    let cell = vec2i(floor(xy));
    if (all(cell>=vec2i(0)) && all(cell<vec2i(i32(bedRes)-1))) {
      deposit(xy,flux,1u);
    }
    return;
  }
  // Store energy and the first angular moment of the upward light
  // direction. Offset the horizontal components for unsigned atomics.
  let energy = u32(round(flux*4096.));
  let moment = vec2u(round((1.-ray.xz)*f32(energy)));
  for (var i=0u; i<planes; i++) {
    let z = bed*f32(i)/f32(planes-1);
    let uv = (start+bend*z)/width+0.5;
    let xy = vec2u(uv*f32(res));
    if (all(uv>=vec2f(0)) && all(xy<vec2u(res))) {
      let k = 3*(i*res+xy.y)*res+3*xy.x;
      atomicAdd(&photons[k],energy);
      atomicAdd(&photons[k+1],moment.x);
      atomicAdd(&photons[k+2],moment.y);
    }
  }
}
@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let k = 3*((id.z*res+id.y)*res+id.x);
  let energy = f32(atomicExchange(&photons[k],0u));
  let moment = vec2f(f32(atomicExchange(&photons[k+1],0u)),f32(atomicExchange(&photons[k+2],0u)))-energy;
  let ratio = 1.5*f32(res)/f32(rays);
  textureStore(irradiance,id,vec4f(energy,moment,0)*(ratio*ratio/4096.));
}

@compute @workgroup_size(8,8)
fn receiver(@builtin(global_invocation_id) id: vec3u) {
  let count = atomicExchange(&photons[bedStart+(id.z*bedRes+id.y)*bedRes+id.x],0u);
  textureStore(caustics,id.xy,id.z,vec4f(f32(count)/4096.));
}

@group(0) @binding(6) var fluxMap: texture_3d<f32>;
@group(0) @binding(7) var linear: sampler;
@group(0) @binding(8) var hits: texture_2d<f32>;

fn incident(p: vec3f) -> vec3f {
  let b = beam();
  let z = clamp(-p.y,0.,bed);
  let uv = (p.xz-origin(false)+b.xz/b.y*z)/width;
  let edge = smoothstep(.30,.49,length(uv));
  let w = (0.5+z/bed*f32(planes-1))/f32(planes);
  let value = textureSampleLevel(fluxMap,linear,vec3f(uv+0.5,w),0).xyz;
  let mean = vec3f(1.,b.xz)*ocean.sun.y*(1.-fresnel(ocean.sun.y,1./eta));
  return mix(value,mean,max(edge,smoothstep(bed,bed*1.75,-p.y)));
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
  let glare = .045*exp(-gamma*16.)+.23*exp(-gamma*72.)+.68*exp(-gamma*155.);
  return air+vec3f(.008,.019,.048) + sunColor()*(glare+disk*12.*(1.-smoothstep(.0038,.0055,gamma)));
}

// Sky irradiance on tilted patches of water. Integrate the sky dome
// without the solar disk, which is shadowed and evaluated separately.
// The sky is symmetric around the sun azimuth, so only half a turn of
// normals is needed. Store irradiance divided by pi for diffuse shading.
@group(0) @binding(18) var lightingOut: texture_storage_2d<rgba16float,write>;
@group(0) @binding(19) var skylight: texture_2d<f32>;

@compute @workgroup_size(8,8)
fn integrateSky(@builtin(global_invocation_id) id: vec3u) {
  let azimuth = PI*f32(id.x)/31.;
  let y = f32(id.y)/15.;
  let normal = vec3f(cos(azimuth)*sqrt(1.-y*y),y,sin(azimuth)*sqrt(1.-y*y));
  var sum = vec3f(0);
  for (var i=0; i<8; i++) {
    let h = (f32(i)+.5)/8.;
    for (var j=0; j<16; j++) {
      let az = (f32(j)+.5)/16.;
      let dir = vec3f(cos(az*PI)*sqrt(1.-h*h),h,sin(az*PI)*sqrt(1.-h*h));
      let uv = (vec2f(az,sqrt(h))*vec2f(255,127)+.5)/vec2f(256,128);
      let skyLight = textureSampleLevel(skyMap,linear,uv,0).rgb+vec3f(.008,.019,.048);
      let weight = max(0.,dot(dir,normal))+max(0.,dot(dir*vec3f(1,1,-1),normal));
      sum += weight*skyLight;
    }
  }
  textureStore(lightingOut,id.xy,vec4f(sum/128.,1));
}

fn foamLight(n: vec3f, sunlight: f32) -> vec3f {
  let mu = dot(n.xz,ocean.sun.xz)/max(1e-7,length(n.xz)*length(ocean.sun.xz));
  let uv = vec2f(acos(clamp(mu,-1.,1.))/PI,n.y);
  let diffuse = textureSampleLevel(skylight,linear,(uv*vec2f(31,15)+.5)/vec2f(32,16),0).rgb;
  return diffuse+sunlight*max(0.,dot(n,ocean.sun))*sunColor()/PI;
}

// A finite path to the water samples only part of the atmosphere.
// Integrate an exponential density profile between the camera and sea
// level. Use the view/light angle in 3D, including at the nadir where
// a horizontal bearing (and therefore a horizon sky lookup) is undefined.
fn aerialPerspective(ray: vec3f, t: f32, color: vec3f) -> vec3f {
  let y = max(0.,ocean.eye.y);
  let column = t*exp(-.5*y/heights);
  let depth = betaR*column.x+betaM*column.y;
  let mu = clamp(dot(ray,ocean.sun),-1.,1.);
  let g = .77;
  let phaseR = 3.*(1.+mu*mu)/(16.*PI);
  let phaseM = (1.-g*g)/(4.*PI*pow(1.+g*g-2.*g*mu,1.5));
  let scatter = (phaseR*betaR*column.x+phaseM*betaM*column.y*.91)/max(vec3f(1e-7),depth);
  let nearAir = scatter*sunColor()+vec3f(.008,.019,.048);
  let rim = sky(normalize(vec3f(ray.x,.001,ray.z)),0.);
  let horizon = (1.-smoothstep(.0,.14,abs(ray.y)))*smoothstep(150.,4500.,t);
  let air = mix(nearAir,rim,horizon);
  // At grazing angles the unresolved distant sea disappears into haze.
  let extinction = exp(-depth-vec3f(.00032*t*horizon));
  return mix(air,color,extinction);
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
  let g = .8;
  let extent = min(lengthM,36.);
  var sum = vec3f(0);
  for (var i=0; i<16; i++) {
    // Spend more samples close to the camera where transmittance
    // changes most quickly.
    let a = f32(i)/16.;
    let b = f32(i+1)/16.;
    let t = extent*.5*(a*a+b*b);
    let p = o+ray*t;
    let energy = incident(p);
    let horizontal = energy.yz/max(energy.x,1e-5);
    let vertical = sqrt(max(1e-4,1.-dot(horizontal,horizontal)));
    let mu = clamp(dot(ray.xz,horizontal)+ray.y*vertical,-1.,1.);
    let denom = 1.+g*g-2.*g*mu;
    let phase = (1.-g*g)/(4.*PI*denom*sqrt(denom));
    let transmittance = exp(-sigmaT*(t+max(0.,-p.y)/vertical));
    sum += extent*(b*b-a*a)*energy.x*phase*transmittance/vertical;
  }
  return sum*sunColor()*vec3f(.035,.042,.046);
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
// Invert the long-wave part of the same ray projection used in trace.
// This shifts the small caustics with both swells and the sun, without
// moving the repeating domain with the viewer.
fn distantFlux(source: vec2f, b: vec3f, pixel: f32) -> f32 {
  var q = source;
  var slope = vec2f(0);
  for (var i=0;i<2;i++) {
    let d = textureSampleLevel(displacement,tiles,q/period.x+.5/f32(N),0,0).xyz
          + textureSampleLevel(displacement,tiles,q/period.w+.5/f32(N),3,0).xyz;
    slope = swell(q,1.).xy;
    let n = normalize(vec3f(slope.x,1.,slope.y));
    let ray = refract(-ocean.sun,n,1./eta);
    q = source-d.xz+ray.xz/min(-.35,ray.y)*(bed+d.y)-b.xz/b.y*bed;
  }
  let lod = log2(pixel*f32(bedRes)/period.y);
  let power = textureSampleLevel(causticMap,tiles,q/period.y,0,lod).x;
  // Short-wave shadows were traced into the tile. Apply the two
  // swell horizons at the estimated point of entry into the water.
  let clearance = ocean.sun.y-length(ocean.sun.xz)*swellHorizon(q);
  let lit = smoothstep(-.08,.08,clearance);
  let incidence = dot(ocean.sun.xz,slope);
  return power*lit*clamp(1.+incidence/max(.14,ocean.sun.y),0.,2.);
}

fn bedFlux(source: vec2f, b: vec3f, range: f32, pixel: f32) -> f32 {
  let weight = smoothstep(8.,15.,range);
  if (weight>=1.) { return distantFlux(source,b,pixel); }
  let uv = (source-origin(true))/bedWidth+.5;
  let lod = log2(pixel*f32(bedRes)/bedWidth);
  let focused = textureSampleLevel(causticMap,tiles,uv,1,lod).x;
  if (weight<=0.) { return focused; }
  return mix(focused,distantFlux(source,b,pixel),weight);
}

// Attenuate fine sediment texture before its wavelength falls below
// a pixel. Broad changes in sand reflectance remain visible from the air.
fn sediment(p: vec2f, frequency: f32, pixel: f32) -> f32 {
  return (noise(p*frequency)-.5)*(1.-smoothstep(.25,1.,pixel*frequency));
}
fn sandLight(p: vec3f, distance: f32, blur: f32) -> vec3f {
  let view = p-ocean.eye;
  let spread = 2.*ocean.tanFov*max(0.,dot(view,ocean.forward))/ocean.screen.y;
  let projected = spread*sqrt(length(view)/max(.2,abs(view.y)));
  let pixel = length(vec2f(projected,blur));
  let detail = (1.-smoothstep(7.,25.,distance))*(1.-smoothstep(.035,.18,pixel));
  let profile = sandProfile(p.xz);
  let q = vec2f(dot(p.xz,vec2f(.8,.6)),dot(p.xz,vec2f(-.6,.8)));
  let patches = .5+.47*sediment(q,.032,pixel)+.33*sediment(p.xz,.17,pixel)
    +.4*sediment(q,.85,pixel)+.28*sediment(p.xz,4.,pixel)+.14*sediment(p.xz,28.,pixel);
  let albedo = mix(vec3f(.30,.226,.143),vec3f(.92,.82,.64),clamp(patches,0.,1.))
             * (1.+detail*(.40*sediment(p.xz,92.,pixel)+.31*sediment(p.xz,39.,pixel)));
  let s = profile.y*detail;
  let normal = normalize(vec3f(-.8*s,1.,-.6*s));
  let diffuse = vec3f(.38,.53,.74)*exp(-kd*bed)*normal.y*(1.+6.*profile.x*detail);
  let b = beam();
  // Vary the optical path with the height of the illuminated swell.
  let entry = p.xz-b.xz/b.y*p.y;
  let height = textureSampleLevel(displacement,tiles,entry/period.x+.5/f32(N),0,0).y
             + textureSampleLevel(displacement,tiles,entry/period.w+.5/f32(N),3,0).y;
  // The finite solar disk subtends about 7.5 cm at the sand bed.
  let power = bedFlux(entry,b,length(view),max(.075,pixel))*max(0.,dot(normal,b))/b.y;
  return albedo*(diffuse+power*sunColor()*exp(sigmaT*(p.y-height)/b.y))/PI;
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
fn below(o: vec3f, ray: vec3f, distance: f32, source: vec3f, shafts: bool, blur: f32) -> vec3f {
  let floorT = bottom(o,ray);
  let t = min(floorT,distance);
  var light = source;
  if (floorT<distance && floorT<100.) { light = sandLight(o+ray*t,t,blur); }
  var c = light*exp(-sigmaT*t)+multiple(o,ray,t);
  if (shafts) { c += single(o,ray,t); }
  return c;
}

fn slopeVariance(footprint: f32) -> f32 {
  // Each unresolved octave of a gravity-wave spectrum contributes
  // comparable slope variance. Integrate in log wavelength space.
  let octaves = clamp(log2(max(1.,footprint/(period.z/f32(N)))),0.,12.);
  return .00019+.00092*octaves;
}

// Microfacet reflection of the solar disk. Transfer the variance of unresolved
// slopes into the lobe width as the footprint expands.
fn glint(v: vec3f, n: vec3f, footprint: f32) -> vec3f {
  let l = ocean.sun;
  let h = normalize(l+v);
  let nv = max(.001,dot(n,v));
  let nl = max(0.,dot(n,l));
  let nh = max(0.,dot(n,h));
  let a2 = slopeVariance(footprint);
  // Beckmann slopes for the glitter core, with a smaller GGX tail for
  // rough facets. Keep the combined microfacet distribution normalized.
  let nh2 = clamp(nh*nh,1e-4,1.);
  let beckmann = exp((nh2-1.)/(nh2*a2))/(PI*a2*nh2*nh2);
  let root = (a2-1.)*nh2+1.;
  let D = mix(beckmann,a2/(PI*root*root),.18);
  let mask = 2.*nl/(nl+sqrt(a2+(1.-a2)*nl*nl));
  let spec = fresnel(max(0.,dot(v,h)),1./eta)*D*mask/(2.*(nv+sqrt(a2+(1.-a2)*nv*nv)));
  return sunColor()*spec;
}

// A crest can form where different wavelengths converge. Keep the
// resulting foam in a window of material space. Each invocation owns
// one slot, tagged by its world tile to reject stale data after flight.
@group(0) @binding(15) var<storage,read_write> residual: array<vec2u>;
@group(0) @binding(16) var filmOut: texture_storage_2d<rgba16float,write>;
@group(0) @binding(17) var film: texture_2d<f32>;
const foamWidth = 96.;
const foamCell = foamWidth/f32(foamRes);
fn foamOrigin() -> vec2i {
  return vec2i(floor(ocean.eye.xz/foamCell))-i32(foamRes/2);
}
@compute @workgroup_size(8,8)
fn breakWaves(@builtin(global_invocation_id) id: vec3u) {
  let cell = foamOrigin()+vec2i(id.xy);
  let p = (vec2f(cell)+.5)*foamCell;
  let tile = vec2i(floor(vec2f(cell)/f32(foamRes)));
  let local = vec2u(cell-tile*i32(foamRes));
  let key = (u32(tile.x)<<16u) | (u32(tile.y)&65535u);
  let idx = local.y*foamRes+local.x;
  let old = residual[idx];
  let amount = select(0.,bitcast<f32>(old.y),old.x==key);
  let area = swell(p,foamCell).w*surface(p,1,foamCell).w;
  let born = crestFoam(area);
  let left = max(born,amount*exp(-ocean.dt*.78));
  residual[idx] = vec2u(key,bitcast<u32>(left));
  textureStore(filmOut,id.xy,vec4f(left,0,0,1));
}

// The whitecap core forms where the wave compresses strongly. The
// history stores a thinner bubble trail, not a second opaque crest.
fn crestFoam(area: f32) -> f32 {
  return 1.-smoothstep(.36,.615,area);
}

fn foamDensity(p: vec2f, history: f32, area: f32) -> vec2f {
  if (ocean.hideFoam>0.) { return vec2f(0); }
  let uv = (p-vec2f(foamOrigin())*foamCell)/foamWidth;
  let wake = textureSampleLevel(film,linear,uv,0).x;
  let weight = 1.-smoothstep(.31,.47,length(uv-.5));
  let fresh = crestFoam(area);
  let trail = max(history,wake*weight)*(1.-fresh);
  return vec2f(fresh,trail);
}

fn meanFoamCover(density: vec2f) -> f32 {
  return dot(density,vec2f(.52,.09));
}

// Model partial coverage at the scale of a pixel. Keep the pattern in
// material coordinates so moving the sun cannot move the bubbles.
fn foamCover(p: vec2f, density: vec2f, footprint: f32) -> f32 {
  if (density.x+density.y<.005) { return 0.; }
  let wind = vec2f(dot(p,vec2f(.6,.8)),dot(p,vec2f(-.8,.6)));
  let q = wind*vec2f(1.6,2.8);
  let warped = q+.8*vec2f(noise(q*1.9),noise(q*2.1+3.4));
  let strands = noise(warped*1.5);
  let cells = vec2f(q.x+q.y,q.y-q.x)*13.+warped;
  let detail = .55*noise(cells)+.45*noise(q*31.+2.*warped);
  let bubbles = mix(detail,.5,smoothstep(.004,.035,footprint));
  let pattern = .4*strands+.32*noise(warped*5.)+.28*bubbles;
  let crest = density.x*smoothstep(.28,.81,pattern+.18*density.x);
  let wash = density.y*smoothstep(.34,.83,pattern+.08*density.y);
  let fine = .73*crest+.29*wash;
  return mix(fine,meanFoamCover(density),smoothstep(.04,.25,footprint));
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
  let depth = h.z*(1.+(abs(h.w)-1.)/1024.);
  let relative = look*depth;
  let pos = eye+relative;
  let material = relative.xz+h.xy;
  let p = eye.xz+material;
  // Measure the material patch seen by one pixel, including the
  // stretch from horizontal displacement. Evaluate before diverging.
  let dx = dpdx(material);
  let dy = dpdy(material);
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
    if (water) { return vec4f(below(o,ray,1e5,vec3f(0),true,0.),1); }
    return vec4f(sky(ray,1.),1);
  }

  let t = length(look)*depth;
  // A grazing pixel sees a long strip along the view direction. Estimate
  // its projection from the underlying swell before adding shorter waves.
  let pixel = max(.0001,2.*h.z*ocean.tanFov/ocean.screen.y);
  let a = swell(p,pixel/sqrt(max(.035,abs(ray.y))));
  let grazing = abs(dot(ray.xz,a.xy)+ray.y);
  let footprint = pixel/sqrt(max(.028,grazing));
  let axis = select(vec2f(1,0),ray.xz/max(.001,length(ray.xz)),abs(ray.y)<.999);
  let along = axis*pixel/max(.05,grazing);
  let across = vec2f(-axis.y,axis.x)*pixel;
  // A derivative can span two unrelated waves at silhouettes.
  // Fall back to the swell projection across such discontinuities.
  let continuous = max(length(dx),length(dy))<pixel*32.;
  let u = select(along,dx,continuous);
  let v = select(across,dy,continuous);
  let b = ripple(p,1,u,v);
  let c = ripple(p,2,u*1.2,v*1.2);
  let sunlight = visibility(p);
  let slope = a.xy+b.xy+c.xy;
  var n = normalize(vec3f(slope.x,1,slope.y))*sign(h.w);
  // Unresolved troughs hide back-facing facets. Use the mean projected
  // slope of the visible side, with a smooth limit at grazing incidence.
  let facing = -dot(ray,n);
  let roughness = .045+.105*smoothstep(.005,.45,footprint);
  let projected = .5*(facing+sqrt(facing*facing+4.*roughness*roughness));
  n = normalize(n+ray*(facing-projected));
  let cosI = clamp(dot(-ray,n),0.,1.);
  let reflected = reflect(ray,n);
  let density = foamDensity(p,max(a.z,b.z),a.w*b.w);
  let foam = foamCover(p,density,footprint);
  // Shade foam with the actual surface orientation. The view-dependent
  // normal correction above belongs only to the specular interface.
  let foamNormal = normalize(vec3f(slope.x,1.,slope.y));
  let illumination = foamLight(foamNormal,sunlight);
  // Thin residual foam is wetter and transmits more light. Koepke (1984)
  // reports an effective visible whitecap reflectance of about 0.22.
  let albedo = mix(vec3f(.10,.16,.18),vec3f(.29,.32,.33),sqrt(density.x));
  if (h.w<0.) {
    let F = fresnel(cosI,eta);
    var light = below(pos,reflected,1e5,vec3f(0),false,0.);
    if (F<1.) { light = mix(sky(refract(ray,n,eta),sunlight)*eta*eta,light,F); }
    light = mix(light,illumination*(1.-albedo)*eta*eta,foam);
    return vec4f(below(eye,ray,t,light,true,0.),1);
  }

  let F = fresnel(cosI,1./eta);
  let through = refract(ray,n,1./eta);
  // Unresolved surface slopes spread the refracted ray across the
  // bottom. Linearize Snell's law around this facet and project that
  // cone through the water column. A submerged observer bypasses it.
  let variance = slopeVariance(footprint);
  let sensitivity = 1.-cosI/sqrt(eta*eta-1.+cosI*cosI);
  let blur = 1.28*sqrt(variance)*sensitivity*max(0.,bed+pos.y)/max(.2,-through.y);
  var body = below(pos,through,1e5,vec3f(0),false,blur)/(eta*eta);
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
  // Integrate the horizon over an unresolved angular footprint, so
  // grazing ripples do not switch abruptly between sky and dark water.
  let horizonWidth = .13+roughness;
  let openSky = smoothstep(.025-horizonWidth,.025+horizonWidth,reflected.y);
  let bounce = mix(body+vec3f(.007,.023,.036),sky(reflected,0.),openSky);
  var color = mix(body,bounce,F)+sunlight*glint(-ray,n,footprint);
  color = mix(color,illumination*albedo,foam);
  // Keep grazing highlights finite in the half-float HDR attachment.
  return vec4f(min(aerialPerspective(ray,t,color),vec3f(65504.)),1);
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
  let energy = sunColor()*(.015+.18*incident(p).x)*exp(-sigmaT*(t+max(0.,-p.y)/beam().y));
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
