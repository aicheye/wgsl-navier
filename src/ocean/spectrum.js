// The fourth tile carries an independent realization of the long swells.
// Split their variance across different periods to avoid a repeated grid
// of identical crests. Keep at least 4.7 cells per resolved wavelength.
export const size = 256;
export const lengths = [241, 21.7, 1.93, 329.7];

export function spectrum(seed = 3819) {
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  }

  // Pierson–Moskowitz (1964), wind measured at 19.5 m, SI units.
  // Store the two travelling waves separately so h(-k,t) = conj(h(k,t)).
  const data = new Float32Array(size * size * lengths.length * 4);
  const wind = 12;
  const L = wind * wind / 9.81;
  const index = i => i < size/2 ? i : i-size;
  lengths.forEach((length, band) => {
    const dk = 2 * Math.PI / length;
    const min = band===1 || band===2 ? 54 * 2 * Math.PI / lengths[band-1] : dk;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const k = dk * Math.hypot(index(x), index(y));
      if (k < min || k >= 54 * dk) continue;
      const align = dk * (0.6 * index(x) + 0.8 * index(y)) / k;
      // S(omega) d omega = 0.0081 exp(-0.74/(kL)^2) dk / (2 k^3).
      // Divide by k for Cartesian cells, and by two for the conjugate pair.
      const spreading = 2 / Math.PI * Math.max(0, align)**2;
      const power = 0.0081 * Math.exp(-0.74 / (k*L)**2) * spreading / (4*k**4);
      const shared = (band===0 || band===3) && k < 54 * 2 * Math.PI / lengths[3];
      const amplitude = dk * Math.sqrt(-Math.log(random()) * power * (shared ? 0.5 : 1));
      const phase = random() * Math.PI * 2;
      const a = 4 * ((band * size + y) * size + x);
      const b = 4 * ((band * size + (-y & (size-1))) * size + (-x & (size-1)));
      data[a] = data[b+2] = amplitude * Math.cos(phase);
      data[a+1] = -(data[b+3] = amplitude * Math.sin(phase));
    }
  });
  return data;
}
