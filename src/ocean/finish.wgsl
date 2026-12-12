@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@vertex fn quad(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.,0,1);
}
@fragment fn reduce(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let uv = p.xy/vec2f(textureDimensions(frame)/2);
  return min(textureSample(frame,linear,uv),vec4f(10));
}
@fragment fn develop(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let uv = p.xy/vec2f(textureDimensions(frame));
  var x = textureLoad(frame,vec2i(p.xy),0).rgb;
  // Scatter a fraction of the light into neighbouring pixels before
  // compressing highlights. Work in linear radiance until this point.
  let bloom = textureSampleLevel(frame,linear,uv,2.).rgb
            + textureSampleLevel(frame,linear,uv,4.).rgb
            + textureSampleLevel(frame,linear,uv,6.).rgb;
  x = (.93*x+.023*bloom)*(1.13-.52*dot(uv-.5,uv-.5));
  let film = x*(2.51*x+.03)/(x*(2.43*x+.59)+.14);
  let dither = fract(52.982*fract(dot(p.xy,vec2f(.06711,.005837))))-.5;
  return vec4f(pow(max(film,vec3f(0)),vec3f(1./2.2))+dither/255.,1);
}
