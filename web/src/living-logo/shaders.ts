// GLSL ES 3.00 sources for the three passes.
//
// The state lives in K = channels/4 RGBA float textures; texture k holds
// channels 4k..4k+3, so texture 0 is the visible RGBA. One step is two passes:
//
//   update  read the 3x3 neighbourhood, run the network on the cells the hash
//           picks, write the new state (not yet masked)
//   mask    keep a cell only if it had a living neighbour before the update
//           and still has one after it (alpha above the threshold in its
//           3x3 block), and apply the eraser
//
// That matches nca/model.py exactly, including the order of operations.

import { LOWBIAS32_GLSL } from './hash'

const range = (n: number) => Array.from({ length: n }, (_, i) => i)

export const VERTEX_SHADER = /* glsl */ `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`

const HEADER = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`

const CELL = /* glsl */ `
uniform ivec2 uSize;

vec4 cell(sampler2D s, ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= uSize.x || p.y >= uSize.y) return vec4(0.0);
  return texelFetch(s, p, 0);
}
`

export function updateShader(channels: number, hidden: number): string {
  const k = channels / 4
  const textures = range(k)
  const bias = 3 * k
  const inputs = [
    ...textures.map((t) => `id${t}`),
    ...textures.map((t) => `sx${t}`),
    ...textures.map((t) => `sy${t}`),
  ]
  return `${HEADER}
${textures.map((t) => `uniform sampler2D uState${t};`).join('\n')}
uniform sampler2D uWeights;
uniform uint uStep;
uniform uint uHashSeed;
uniform uint uThreshold;
uniform float uAliveThreshold;
${textures.map((t) => `layout(location = ${t}) out vec4 out${t};`).join('\n')}
${CELL}
${LOWBIAS32_GLSL}

// A cell's new value only matters if a cell within two of it is alive now.
// If none is, the mask pass clears the cell, and every neighbour that reads
// its alpha there is cleared as well. Skipping the network for such cells
// (most of the empty grid) leaves the result exactly as it was.
bool nearLife(ivec2 c) {
  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      if (cell(uState0, c + ivec2(dx, dy)).a > uAliveThreshold) return true;
    }
  }
  return false;
}

// Identity and Sobel filters (divided by 8) over the 3x3 neighbourhood.
// y grows with the row index, as in the PyTorch tensor.
void perceive(sampler2D s, ivec2 c, out vec4 id, out vec4 sx, out vec4 sy) {
  vec4 a = cell(s, c + ivec2(-1, -1));
  vec4 b = cell(s, c + ivec2(0, -1));
  vec4 d = cell(s, c + ivec2(1, -1));
  vec4 e = cell(s, c + ivec2(-1, 0));
  vec4 f = cell(s, c + ivec2(1, 0));
  vec4 g = cell(s, c + ivec2(-1, 1));
  vec4 h = cell(s, c + ivec2(0, 1));
  vec4 i = cell(s, c + ivec2(1, 1));
  id = cell(s, c);
  sx = ((d + 2.0 * f + i) - (a + 2.0 * e + g)) * 0.125;
  sy = ((g + 2.0 * h + i) - (a + 2.0 * b + d)) * 0.125;
}

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  uint h = lowbias32(uint(c.x) ^ lowbias32(uint(c.y) ^ lowbias32(uStep ^ uHashSeed)));
  if ((h >> 8u) >= uThreshold || !nearLife(c)) {
${textures.map((t) => `    out${t} = cell(uState${t}, c);`).join('\n')}
    return;
  }

${textures
  .map(
    (t) =>
      `  vec4 id${t}, sx${t}, sy${t};\n  perceive(uState${t}, c, id${t}, sx${t}, sy${t});`
  )
  .join('\n')}

${textures.map((t) => `  vec4 d${t} = vec4(0.0);`).join('\n')}
  for (int u = 0; u < ${hidden}; u++) {
    float v = texelFetch(uWeights, ivec2(${bias}, u), 0).x
${inputs
  .map(
    (name, j) => `      + dot(texelFetch(uWeights, ivec2(${j}, u), 0), ${name})`
  )
  .join('\n')};
    v = max(v, 0.0);
${textures
  .map(
    (t) =>
      `    d${t} += v * texelFetch(uWeights, ivec2(${bias + 1 + t}, u), 0);`
  )
  .join('\n')}
  }
${textures.map((t) => `  out${t} = id${t} + d${t};`).join('\n')}
}
`
}

export function maskShader(channels: number): string {
  const textures = range(channels / 4)
  return `${HEADER}
uniform sampler2D uBefore;
${textures.map((t) => `uniform sampler2D uAfter${t};`).join('\n')}
uniform float uAliveThreshold;
uniform int uErase;
uniform vec2 uEraseFrom;
uniform vec2 uEraseTo;
uniform float uEraseRadius;
${textures.map((t) => `layout(location = ${t}) out vec4 out${t};`).join('\n')}
${CELL}

float maxAlpha(sampler2D s, ivec2 c) {
  float m = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      m = max(m, cell(s, c + ivec2(dx, dy)).a);
    }
  }
  return m;
}

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  bool alive = maxAlpha(uBefore, c) > uAliveThreshold
    && maxAlpha(uAfter0, c) > uAliveThreshold;
  if (uErase == 1) {
    vec2 p = vec2(c) + 0.5;
    vec2 seg = uEraseTo - uEraseFrom;
    float t = clamp(dot(p - uEraseFrom, seg) / max(dot(seg, seg), 1e-6), 0.0, 1.0);
    if (distance(p, uEraseFrom + t * seg) < uEraseRadius) alive = false;
  }
  float keep = alive ? 1.0 : 0.0;
${textures.map((t) => `  out${t} = texelFetch(uAfter${t}, c, 0) * keep;`).join('\n')}
}
`
}

export const DISPLAY_SHADER = `${HEADER}
uniform sampler2D uState0;
uniform vec2 uCanvas;
uniform int uSmooth;
uniform vec4 uTint;
out vec4 outColor;
${CELL}

void main() {
  vec2 uv = gl_FragCoord.xy / uCanvas;
  // The canvas counts rows from the bottom; the grid counts them from the top.
  vec2 g = vec2(uv.x, 1.0 - uv.y) * vec2(uSize);
  vec4 s;
  if (uSmooth == 1) {
    vec2 q = g - 0.5;
    ivec2 i = ivec2(floor(q));
    vec2 f = q - floor(q);
    s = mix(
      mix(cell(uState0, i), cell(uState0, i + ivec2(1, 0)), f.x),
      mix(cell(uState0, i + ivec2(0, 1)), cell(uState0, i + ivec2(1, 1)), f.x),
      f.y
    );
  } else {
    s = cell(uState0, ivec2(floor(g)));
  }
  float a = clamp(s.a, 0.0, 1.0);
  // Premultiplied output: colour never exceeds alpha.
  vec3 rgb = uTint.a > 0.5 ? uTint.rgb * a : min(clamp(s.rgb, 0.0, 1.0), vec3(a));
  outColor = vec4(rgb, a);
}
`
