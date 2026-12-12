const PI = 3.14159265359;
const eta = 1.333;
const up = vec3f(0,1,0);
const bed = 8.;
struct Scene {
  eye: vec3f, time: f32,
  forward: vec3f, dt: f32,
  right: vec3f, aspect: f32,
  vertical: vec3f, tanFov: f32,
  sun: vec3f, sand: f32,
  screen: vec2f, rings: f32, sectors: f32,
  hideFoam: f32,
}
@group(0) @binding(0) var<uniform> ocean: Scene;

// Unpolarized Fresnel power. etaI/etaT changes when crossing the surface.
fn fresnel(c: f32, ratio: f32) -> f32 {
  let t = sqrt(max(0.,1.-ratio*ratio*(1.-c*c)));
  let s = (ratio*c-t)/max(1e-6,ratio*c+t);
  let p = (c-ratio*t)/max(1e-6,c+ratio*t);
  return 0.5*(s*s+p*p);
}
