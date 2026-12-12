@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@vertex fn quad(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.,0,1);
}
@fragment fn reduce(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let uv = p.xy/vec2f(textureDimensions(frame)/2);
  return min(textureSample(frame,linear,uv),vec4f(10));
}
struct FilmVertex {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) exposure: f32,
}

// A small log-average meter over the linear image. Soft limits preserve
// dark water at depth and let direct sunlight exceed the display range.
// Using the same mip pyramid as the lens avoids a CPU readback.
@vertex fn meter(@builtin(vertex_index) i: u32) -> FilmVertex {
  var sum = 0.;
  for (var y=0; y<6; y++) {
    for (var x=0; x<10; x++) {
      let uv = (vec2f(f32(x),f32(y))+.5)/vec2f(10,6);
      let sample = textureSampleLevel(frame,linear,uv,6.).rgb;
      sum += log2(.005+dot(sample,vec3f(.2126,.7152,.0722)));
    }
  }
  let stops = clamp(.68*(log2(.17)-sum/60.),-2.,.5);
  let xy = vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.;
  return FilmVertex(vec4f(xy,0,1),exp2(stops));
}
@fragment fn develop(@builtin(position) p: vec4f, @location(0) @interpolate(flat) exposure: f32) -> @location(0) vec4f {
  let uv = p.xy/vec2f(textureDimensions(frame));
  // Suppress isolated, subpixel changes in the reflected sky. Limit the
  // neighbourhood to keep bright solar glints from bleeding into shadows.
  let center = textureLoad(frame,vec2i(p.xy),0).rgb;
  let offset = .65/vec2f(textureDimensions(frame));
  let across = vec2f(offset.x,-offset.y);
  let surrounding = .25*(textureSampleLevel(frame,linear,uv+offset,0).rgb
                      + textureSampleLevel(frame,linear,uv-offset,0).rgb
                      + textureSampleLevel(frame,linear,uv+across,0).rgb
                      + textureSampleLevel(frame,linear,uv-across,0).rgb);
  let luma = vec3f(.2126,.7152,.0722);
  let variation = abs(dot(center-surrounding,luma))/(.02+dot(center+surrounding,luma));
  var x = mix(center,min(surrounding,2.*center+.08),.47*smoothstep(.045,.36,variation));
  // Scatter a fraction of the light into neighbouring pixels before
  // compressing highlights. Work in linear radiance until this point.
  let bloom = textureSampleLevel(frame,linear,uv,2.).rgb
            + textureSampleLevel(frame,linear,uv,4.).rgb
            + textureSampleLevel(frame,linear,uv,6.).rgb;
  x = exposure*(.93*x+.023*bloom)*(1.05-.54*dot(uv-.5,uv-.5));
  // The film curve has already reached display white at this point.
  x = min(x,vec3f(64.));
  let film = x*(2.51*x+.03)/(x*(2.43*x+.59)+.14);
  let dither = fract(52.982*fract(dot(p.xy,vec2f(.06711,.005837))))-.5;
  return vec4f(pow(max(film,vec3f(0)),vec3f(1./2.2))+dither/255.,1);
}
