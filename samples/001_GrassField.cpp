/*
 * LightweightVK
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Vegetation demo: 1M grass blades + procedural trees.
//
// Tree generation and rendering follow "Real-Time GPU Tree Generation" (Kuth et al., HPG 2025):
//  - Weber-Penn stem levels with curvature, clones (splits), phyllotaxis, crown shapes and upward attraction
//  - stems are rendered as smooth cubic Hermite spline tubes, thin stems are culled by projected size
//  - procedural bark (clamped Worley + fractal Perlin) evaluated as a normal map
//  - leaves are quadratic Bezier lobes evaluated per pixel (Loop-Blinn), with multiple lobes, strands (veins) and needles
//  - seasons: budding, autumn colors, shedding, blossoms, fruits and snow
//  - hierarchical wind animation: every segment bends away from the wind and its children inherit the bent transform
//  - continuous leaf LOD: distant leaves are thinned out while the remaining ones grow to preserve coverage

#include "VulkanApp.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <string>

constexpr uint32_t kNumBlades = 1000000;
constexpr float kFieldSize = 20.0f;
constexpr uint32_t kWindTexSize = 256;
constexpr uint32_t kBladesPerStrip = 7;
constexpr uint32_t kGridSize = 128; // terrain grid: kGridSize x kGridSize quads
constexpr uint32_t kMSAASamples = 4;
constexpr uint32_t kShadowMapSize = 4096;
constexpr uint32_t kNumTrees = 52;
constexpr uint32_t kMaxStemLevels = 4;
constexpr uint32_t kLeafVerts = 4; // quad (triangle strip)
constexpr uint32_t kNoParent = 0xFFFFFFFFu;
constexpr float kMinStemRadius = 0.0012f;

// tube tessellation per stem level: {sides, rings}; drawn as triangle lists of sides * rings * 6 vertices
constexpr uint32_t kStemTessellation[kMaxStemLevels][2] = {{16, 4}, {10, 3}, {6, 2}, {4, 1}};

// clang-format off

// Shared GLSL: per-frame data (injected as %PER_FRAME%)
const char* codePerFrame = R"(
layout(std430, buffer_reference) readonly buffer PerFrame {
  mat4 proj;
  mat4 view;
  mat4 light;
  vec4 cameraPos;    // xyz = main camera position (also in the shadow pass), w = viewport height in pixels
  vec4 lightDir;     // xyz = direction towards the sun, w = shadow depth bias
  float time;
  uint windTex;
  uint windSamp;
  float fieldSize;
  uint gridSize;
  uint texShadow;
  uint sampShadow;
  uint texSSAO;
  uint sampSSAO;
  float season;      // [0..4): 0 = winter, 1 = spring, 2 = summer, 3 = fall
  float snow;        // [0..1] snow cover
  float leafLodDist; // distance where leaf thinning starts
};
)";

// Shared GLSL: PCF shadow lookup (fragment shaders only, injected as %SHADOW_FUNC%)
const char* codeShadowFunc = R"(
float PCF3(vec3 uvw) {
  float size = 1.0 / textureBindlessSize2D(pc.perFrame.texShadow).x;
  float shadow = 0.0;
  for (int v=-1; v<=+1; v++)
    for (int u=-1; u<=+1; u++)
      shadow += textureBindless2DShadow(pc.perFrame.texShadow, pc.perFrame.sampShadow, uvw + size * vec3(u, v, 0));
  return shadow / 9;
}

float shadow(vec4 s) {
  s = s / s.w;
  if (s.z > -1.0 && s.z < 1.0) {
    float shadowSample = PCF3(vec3(s.x, 1.0 - s.y, s.z + pc.perFrame.lightDir.w));
    return mix(0.4, 1.0, shadowSample);
  }
  return 1.0;
}

float sampleSSAO() {
  vec2 ssaoUV = gl_FragCoord.xy / vec2(textureBindlessSize2D(pc.perFrame.texSSAO));
  return textureBindless2D(pc.perFrame.texSSAO, pc.perFrame.sampSSAO, ssaoUV).r;
}
)";

// Shared GLSL: wind texture lookup for vertex/compute shaders (injected as %WIND_FUNC%)
const char* codeWindFunc = R"(
layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 1) uniform sampler   kSamplers[];

vec2 sampleWind(PerFrame pf, vec2 xz) {
  vec2 uv = xz / (2.0 * pf.fieldSize) + 0.5;
  return textureLod(nonuniformEXT(sampler2D(kTextures2D[pf.windTex], kSamplers[pf.windSamp])), uv, 0.0).xy;
}
)";

// Shared GLSL: hashes, gradient noise and Worley noise; 'period' makes the noise tile along x (injected as %NOISE_FUNC%)
const char* codeNoiseFunc = R"(
float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

// 1D gradient noise in [-1..1]
float noise1(float x) {
  float i = floor(x);
  float f = fract(x);
  float u = f * f * (3.0 - 2.0 * f);
  float g0 = hash11(i) * 2.0 - 1.0;
  float g1 = hash11(i + 1.0) * 2.0 - 1.0;
  return 2.0 * mix(g0 * f, g1 * (f - 1.0), u);
}

// 2D gradient (Perlin) noise, periodic in x
float pnoise(vec2 p, float period) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float x0 = mod(i.x, period);
  float x1 = mod(i.x + 1.0, period);
  vec2 g00 = hash22(vec2(x0, i.y)) * 2.0 - 1.0;
  vec2 g10 = hash22(vec2(x1, i.y)) * 2.0 - 1.0;
  vec2 g01 = hash22(vec2(x0, i.y + 1.0)) * 2.0 - 1.0;
  vec2 g11 = hash22(vec2(x1, i.y + 1.0)) * 2.0 - 1.0;
  return mix(mix(dot(g00, f), dot(g10, f - vec2(1.0, 0.0)), u.x),
             mix(dot(g01, f - vec2(0.0, 1.0)), dot(g11, f - vec2(1.0, 1.0)), u.x), u.y);
}

float pfbm(vec2 p, float period) {
  return 0.5 * pnoise(p, period) + 0.25 * pnoise(p * 2.0, period * 2.0) + 0.125 * pnoise(p * 4.0, period * 4.0);
}

// Worley noise, periodic in x: returns (F1, F2)
vec2 pworley(vec2 p, float period) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  float F1 = 8.0, F2 = 8.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 c = i + vec2(x, y);
      vec2 d = vec2(x, y) + hash22(vec2(mod(c.x, period), c.y)) - f;
      float dd = dot(d, d);
      if (dd < F1) { F2 = F1; F1 = dd; } else if (dd < F2) { F2 = dd; }
    }
  }
  return sqrt(vec2(F1, F2));
}
)";

// Shared GLSL: tree data structures and hierarchical animation helpers (injected as %TREE_COMMON%)
const char* codeTreeCommon = R"(
// one cubic Hermite spline piece of a stem
struct TreeSegment {
  vec3 p0; float r0;          // start position, radius
  vec3 p1; float r1;          // end position, radius
  vec3 t0; uint parent;       // start tangent (scaled), parent segment (0xFFFFFFFF for the trunk base)
  vec3 t1; uint tree;         // end tangent (scaled), tree index
  vec3 n0; float stemLength;  // ring reference direction at start, length of the whole stem
  vec3 n1; float level;       // ring reference direction at end, stem level (0 = trunk)
  float arc0, arc1;           // distance along the stem at both ends
  float attachT;              // where on the parent segment this one is attached [0..1]
  float stemRadius;           // base radius of the stem (bark cell size)
  float ao0, ao1;             // canopy occlusion at both ends
  float seed, pad;
};

// animated transform of a segment: parent chain (quaternion + translation) and its own bend (axis, angle) around p0
struct SegmentAnim {
  vec4 rot;
  vec4 trans;
  vec4 bend;
};

struct TreeInfo {
  vec4 base;   // xyz = base position, w = species
  vec4 params; // x = season offset, y = evergreen, z = trunk lobes, w = lobe depth
  vec4 extra;  // x = tree height
};

struct TreeLeaf {
  vec3 pos; float size;      // rest position of the leaf base, size (leaf length)
  vec3 dir; uint segment;    // growth direction, segment the leaf is attached to
  vec3 normal; float segT;   // blade normal, attachment parameter on the segment
  float rnd; uint shape; float ao; uint kind; // kind: 0 = leaf, 1 = blossom, 2 = fruit
};

layout(std430, buffer_reference) readonly buffer Segments { TreeSegment segments[]; };
layout(std430, buffer_reference) readonly buffer SegmentAnims { SegmentAnim anims[]; };
layout(std430, buffer_reference) readonly buffer Trees { TreeInfo trees[]; };
layout(std430, buffer_reference) readonly buffer Leaves { TreeLeaf leaves[]; };

vec3 quatRotate(vec4 q, vec3 v) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

vec3 axisAngleRotate(vec3 axis, float angle, vec3 v) {
  float c = cos(angle), s = sin(angle);
  return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

// the bend is distributed along the segment so consecutive segments stay connected
vec3 animatePoint(SegmentAnim a, vec3 pivot, float s, vec3 p) {
  vec3 local = axisAngleRotate(a.bend.xyz, a.bend.w * s, p - pivot) + pivot;
  return quatRotate(a.rot, local) + a.trans.xyz;
}

vec3 animateVector(SegmentAnim a, float s, vec3 v) {
  return quatRotate(a.rot, axisAngleRotate(a.bend.xyz, a.bend.w * s, v));
}
)";

// Shared GLSL: leaf shapes from quadratic Bezier lobes (Kuth et al. 2025, Sec. 3.3, Figs. 5-6) (injected as %LEAF_SHAPE%)
const char* codeLeafShape = R"(
struct LeafShape {
  vec2 v[10];   // half-lobe outline: control points v0..v8 of four quadratic Beziers; v[9] = (midrib width, side strand width)
  vec4 bbox;    // quad extents in leaf space (minX, minY, maxX, maxY)
  vec4 lobe;    // x = lobe count, y = angle between lobes, z = lobe scale falloff, w = 1 for needles
  vec4 strand;  // x = side strand angle, y = spacing, z = offset from base, w = curvature exponent
};
layout(std430, buffer_reference) readonly buffer LeafShapes { LeafShape shapes[]; };

// Loop-Blinn inside test for one quadratic Bezier triangle (a, c, b): toggles 'inside' between chord and curve
void bezierTri(vec2 p, vec2 a, vec2 c, vec2 b, inout bool inside, inout float dist) {
  vec2 e0 = c - a;
  vec2 e1 = b - a;
  float det = e0.x * e1.y - e0.y * e1.x;
  if (abs(det) < 1e-8) return;
  vec2 g0 = vec2(e1.y, -e1.x) / det; // gradient of barycentric coordinate of c
  vec2 g1 = vec2(-e0.y, e0.x) / det; // gradient of barycentric coordinate of b
  float lc = dot(g0, p - a);
  float lb = dot(g1, p - a);
  if (lc < 0.0 || lb < 0.0 || lc + lb > 1.0) return;
  float u = 0.5 * lc + lb;
  float f = u * u - lb;
  vec2 grad = 2.0 * u * (0.5 * g0 + g1) - g1;
  if (f < 0.0) inside = !inside;
  dist = min(dist, abs(f) / max(length(grad), 1e-6));
}

bool crossesRay(vec2 p, vec2 a, vec2 b) {
  return ((a.y > p.y) != (b.y > p.y)) && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x);
}

// signed distance (positive inside) to the outline of a symmetric lobe
float lobeSD(LeafShape sh, vec2 p) {
  p.x = abs(p.x);
  // inner polygon v0-v2-v4-v6-v8, closed along the leaf axis
  bool inside = false;
  if (crossesRay(p, sh.v[0], sh.v[2])) inside = !inside;
  if (crossesRay(p, sh.v[2], sh.v[4])) inside = !inside;
  if (crossesRay(p, sh.v[4], sh.v[6])) inside = !inside;
  if (crossesRay(p, sh.v[6], sh.v[8])) inside = !inside;
  float dist = 1.0;
  bezierTri(p, sh.v[0], sh.v[1], sh.v[2], inside, dist);
  bezierTri(p, sh.v[2], sh.v[3], sh.v[4], inside, dist);
  bezierTri(p, sh.v[4], sh.v[5], sh.v[6], inside, dist);
  bezierTri(p, sh.v[6], sh.v[7], sh.v[8], inside, dist);
  return inside ? dist : -dist;
}

// union of all lobes; returns the coordinates inside the dominant lobe
float leafSD(LeafShape sh, vec2 p, out vec2 lobeP, out float lobeScale) {
  int n = int(sh.lobe.x);
  float best = -1e4;
  lobeP = p;
  lobeScale = 1.0;
  for (int i = 0; i < n; i++) {
    float k = float(i) - 0.5 * float(n - 1);
    float ang = k * sh.lobe.y;
    float scale = pow(sh.lobe.z, abs(k));
    float c = cos(ang), s = sin(ang);
    vec2 q = vec2(c * p.x + s * p.y, -s * p.x + c * p.y) / scale;
    float d = lobeSD(sh, q) * scale;
    if (d > best) {
      best = d;
      lobeP = q;
      lobeScale = scale;
    }
  }
  return best;
}

// signed distance to the nearest strand (negative on a strand): a midrib and parabolic side strands (Fig. 6a)
float strandSD(LeafShape sh, vec2 q) {
  float x = abs(q.x);
  float y = q.y;
  float tip = sh.v[8].y;
  float t = clamp(y / tip, 0.0, 1.0);
  float dMid = x - sh.v[9].x * (1.0 - 0.8 * t);
  float c = 1.0 / tan(sh.strand.x);
  float pw = sh.strand.w;
  float y0 = y - c * pow(x, pw);
  float kMax = max(floor((tip * 0.92 - sh.strand.z) / sh.strand.y), 0.0);
  float k = clamp(round((y0 - sh.strand.z) / sh.strand.y), 0.0, kMax);
  float slope = c * pw * pow(max(x, 1e-3), pw - 1.0);
  float dSide = abs(y0 - (sh.strand.z + k * sh.strand.y)) / sqrt(1.0 + slope * slope) - sh.v[9].y * (1.0 - 0.4 * t);
  return min(dMid, dSide);
}
)";

// Compute shader: generates a 2D wind displacement texture using FBM noise
const char* codeWindCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  float time;
  float windStrength;
  float windFreq;
  float windSpeed;
  float gustStrength;
  float gustFreq;
  float windDirX;
  float windDirY;
  uint texOut;
  uint texSize;
} pc;

// smooth gradient noise (quintic interpolation, no sin())
vec2 hash2(vec2 p) {
  p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return -1.0 + 2.0 * fract(sin(p) * 43758.5453123);
}

float gradientNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  // quintic Hermite for C2 continuity (no jerky derivative discontinuities)
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  return mix(mix(dot(hash2(i + vec2(0.0, 0.0)), f - vec2(0.0, 0.0)),
                 dot(hash2(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0)), u.x),
             mix(dot(hash2(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0)),
                 dot(hash2(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0)), u.x), u.y);
}

float fbm(vec2 p) {
  float value = 0.0;
  float amplitude = 0.5;
  float frequency = 1.0;
  for (int i = 0; i < 5; i++) {
    value += amplitude * gradientNoise(p * frequency);
    frequency *= 2.0;
    amplitude *= 0.5;
  }
  return value;
}

void main() {
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  if (pos.x >= int(pc.texSize) || pos.y >= int(pc.texSize))
    return;

  vec2 uv = vec2(pos) / float(pc.texSize);

  // wind direction vector
  vec2 windDir = vec2(pc.windDirX, pc.windDirY);
  vec2 windPerp = vec2(-windDir.y, windDir.x); // perpendicular for cross-flow

  // scroll noise along wind direction
  float scrollT = pc.time * pc.windSpeed * 0.15;
  vec2 windUV = uv * pc.windFreq + windDir * scrollT + windPerp * scrollT * 0.3;

  // domain warp: distort sampling coords with high-freq noise scaled by wind strength
  // produces turbulent eddies at strong wind (Ghost of Tsushima technique)
  float warpScale = 0.4 * pc.windStrength;
  vec2 warpUV = uv * pc.windFreq * 3.0 + windDir * pc.time * 0.2;
  vec2 warp = vec2(gradientNoise(warpUV), gradientNoise(warpUV + vec2(7.3, 2.9)));
  windUV += warp * warpScale;

  float noiseX = fbm(windUV);
  float noiseZ = fbm(windUV + vec2(5.2, 1.3));

  // broad rolling gusts (low frequency, slow movement)
  vec2 gustUV = uv * pc.gustFreq + windDir * pc.time * 0.07;
  float gust = fbm(gustUV + vec2(17.0, 31.0));
  gust = smoothstep(-0.3, 0.6, gust); // soft gust envelope

  // directional base wind + noise variation + gusts along wind direction
  vec2 wind = windDir * pc.windStrength * 0.5
            + vec2(noiseX, noiseZ) * pc.windStrength
            + windDir * gust * pc.gustStrength;

  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(wind, 0.0, 1.0));
}
)";

// Terrain height function (GLSL snippet, included in both ground and grass shaders)
// Layered sine waves creating gentle rolling hills and mounds
const char* codeTerrainFunc = R"(
float terrainHeight(vec2 p) {
  return 0.45 * sin(p.x * 0.25) * sin(p.y * 0.20)
       + 0.25 * sin(p.x * 0.55 + 1.3) * sin(p.y * 0.45 + 2.1)
       + 0.12 * sin(p.x * 1.1 + 3.7) * cos(p.y * 0.9 + 0.8)
       + 0.06 * cos(p.x * 2.3 + 0.5) * sin(p.y * 1.8 + 1.5);
}

vec3 terrainNormal(vec2 p) {
  float eps = 0.1;
  float hC = terrainHeight(p);
  float hR = terrainHeight(p + vec2(eps, 0.0));
  float hU = terrainHeight(p + vec2(0.0, eps));
  return normalize(vec3(hC - hR, eps, hC - hU));
}
)";

// Ground vertex shader: tessellated grid with terrain height
// Each instance = one row of triangle strip connecting row i to row i+1
const char* codeGroundVS = R"(
layout (location=0) out vec2 v_WorldXZ;
layout (location=1) out vec3 v_Normal;
layout (location=2) out vec4 v_ShadowCoords;
layout (location=3) out vec3 v_WorldPos;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%TERRAIN_FUNC%

void main() {
  uint N = pc.perFrame.gridSize;
  float s = pc.perFrame.fieldSize;

  // gl_InstanceIndex = row index, gl_VertexIndex encodes column + top/bottom
  uint col = gl_VertexIndex / 2;
  uint isTop = gl_VertexIndex % 2;
  uint row = gl_InstanceIndex + isTop;

  vec2 xz = vec2(float(col) / float(N), float(row) / float(N)) * 2.0 - 1.0;
  xz *= s;

  float y = terrainHeight(xz);
  v_WorldXZ = xz;
  v_Normal = terrainNormal(xz);
  v_WorldPos = vec3(xz.x, y, xz.y);
  v_ShadowCoords = pc.perFrame.light * vec4(v_WorldPos, 1.0);
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(v_WorldPos, 1.0);
}
)";

// Ground fragment shader with terrain-aware lighting and shadows
const char* codeGroundFS = R"(
layout (location=0) in vec2 v_WorldXZ;
layout (location=1) in vec3 v_Normal;
layout (location=2) in vec4 v_ShadowCoords;
layout (location=3) in vec3 v_WorldPos;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%SHADOW_FUNC%

void main() {
  // earthy brown with subtle variation
  float n = fract(sin(dot(floor(v_WorldXZ * 4.0), vec2(12.9898, 78.233))) * 43758.5453);
  vec3 albedo = mix(vec3(0.28, 0.20, 0.10), vec3(0.35, 0.25, 0.12), n);

  vec3 N = normalize(v_Normal);
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);

  // snow cover
  float snowCover = pc.perFrame.snow * smoothstep(0.55, 0.85, N.y + 0.15 * n);
  albedo = mix(albedo, vec3(0.86, 0.89, 0.94), snowCover);

  // hemisphere ambient: sky blue from above, warm ground bounce from below
  float skyBlend = N.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.10, 0.08, 0.05), vec3(0.20, 0.25, 0.35), skyBlend);

  // wrapped diffuse (softer shadow transition than hard Lambertian)
  vec3 sunColor = vec3(1.4, 1.3, 1.1);
  float wrapDiffuse = max(0.0, (dot(N, L) + 0.3) / 1.3);
  vec3 diffuse = sunColor * wrapDiffuse;

  // subtle specular (moist earth sheen)
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 24.0) * 0.08;

  float shd = shadow(v_ShadowCoords);
  float ao = sampleSSAO();

  vec3 color = albedo * (ambient * ao + diffuse * shd) + sunColor * spec * shd;
  out_FragColor = vec4(color, 1.0);
}
)";

// Grass vertex shader: instanced 7-vertex triangle strips
// Manually declares bindless texture arrays for vertex-stage texture sampling
const char* codeGrassVS = R"(
layout (location=0) out vec3 v_Color;
layout (location=1) out float v_AO;
layout (location=2) out vec3 v_Normal;
layout (location=3) out float v_BendAmount;
layout (location=4) out vec4 v_ShadowCoords;
layout (location=5) out vec3 v_WorldPos;

struct GrassBlade {
  float posX, posZ;
  float height, width;
  float lean, phase;
  float stiffness;
  float colorVariation;
  float curvature; // natural rest bend amount
  float padding;
};

%PER_FRAME%
%WIND_FUNC%

layout(std430, buffer_reference) readonly buffer BladeData {
  GrassBlade blades[];
};

layout(push_constant) uniform constants {
  PerFrame perFrame;
  BladeData bladeData;
} pc;

%TERRAIN_FUNC%

void main() {
  GrassBlade blade = pc.bladeData.blades[gl_InstanceIndex];

  // 7 vertices form a tapered blade: wide at base, pointed at tip
  // Pairs: (0,1), (2,3), (4,5) then 6 is the tip
  int segment = gl_VertexIndex / 2;
  int side = gl_VertexIndex % 2;
  float t; // 0 at base, 1 at tip
  float widthScale;

  if (gl_VertexIndex == 6) {
    // tip vertex
    t = 1.0;
    widthScale = 0.0;
  } else {
    t = float(segment) / 3.0;
    widthScale = (side == 0) ? -1.0 : 1.0;
  }

  // taper varies with blade height: short blades stay wide, tall blades narrow quickly
  float taperRate = mix(0.5, 0.9, clamp(blade.height / 0.8, 0.0, 1.0));
  float bladeWidth = blade.width * (1.0 - t * taperRate);

  // sample wind texture
  vec2 windDisplacement = sampleWind(pc.perFrame, vec2(blade.posX, blade.posZ));

  // wind-alignment attenuation: blades facing into/away from wind bend less
  // than blades perpendicular to it (Jahrmann-Wimmer model)
  vec2 bladeDir = normalize(vec2(cos(blade.phase), sin(blade.phase)));
  float windLen = length(windDisplacement);
  float alignment = (windLen > 0.001)
    ? 1.0 - 0.6 * abs(dot(bladeDir, windDisplacement / windLen))
    : 1.0;

  // --- main bending: smooth cubic arc from wind ---
  float bendFactor = t * t * t * alignment / blade.stiffness;

  // --- detail flutter: 4 SmoothTriangleWaves at different frequencies (Crysis model) ---
  // per-blade phase from world position + random phase; per-vertex variation from segment
  float objPhase = blade.posX * 0.7 + blade.posZ * 1.3 + blade.phase;
  float vtxPhase = float(segment) * 0.37 + objPhase;
  float time = pc.perFrame.time;

  // SmoothTriangleWave: abs(frac(x+0.5)*2-1) smoothed by x*x*(3-2*x)
  vec4 wavesIn = vec4(vtxPhase + time, objPhase + time,
                      vtxPhase + time, objPhase + time);
  vec4 freqs = vec4(1.975, 0.793, 0.375, 0.193);
  vec4 waves = fract(wavesIn * freqs) * 2.0 - 1.0;       // triangle wave
  waves = abs(waves);
  waves = waves * waves * (3.0 - 2.0 * waves) * 2.0 - 1.0; // smooth + remap to [-1,1]

  // combine: x-pair for lateral flutter, y-pair for vertical bob
  float detailLateral = (waves.x + waves.y) * 0.015;
  float detailVertical = (waves.z + waves.w) * 0.008;
  // only upper segments flutter (scale by t^2), attenuated by stiffness
  float detailAtten = t * t / blade.stiffness;

  // billboard: orient blade width to face the camera (XZ plane only)
  mat4 view = pc.perFrame.view;
  vec2 camRightXZ = normalize(vec2(view[0][0], view[2][0]));
  float halfW = widthScale * bladeWidth * 0.5;

  // --- arc-based bending ---
  // natural rest curvature: blade droops in its lean direction even without wind
  vec2 restBend = bladeDir * blade.curvature;

  // compute total horizontal bend at this vertex's height as an arc angle
  // rest curvature + wind bend + lean + detail flutter all contribute
  vec2 totalBendXZ = restBend
                   + windDisplacement * bendFactor
                   + vec2(blade.lean * 0.3) * alignment
                   + vec2(detailLateral, detailLateral * 0.7) * detailAtten;
  float bendMag = length(totalBendXZ);

  // convert displacement to arc angle (clamp to prevent over-rotation)
  // angle = displacement / radius, where radius = blade height
  float h = blade.height;
  float arcAngle = clamp(bendMag / max(h, 0.01), 0.0, 1.2) * t;

  // bend direction in XZ plane
  vec2 bendDir = (bendMag > 0.001) ? totalBendXZ / bendMag : vec2(1.0, 0.0);

  // rotate the vertex along the bend arc: base stays fixed, upper verts arc over
  // sin(angle) = horizontal offset, cos(angle) = height factor
  float arcY = cos(arcAngle) * t * h;
  float arcH = sin(arcAngle) * t * h;

  vec3 pos;
  pos.x = blade.posX + halfW * camRightXZ.x + bendDir.x * arcH;
  pos.y = arcY;
  pos.z = blade.posZ + halfW * camRightXZ.y + bendDir.y * arcH;

  // detail vertical bob
  pos.y += detailVertical * detailAtten;

  // terrain height offset
  pos.y += terrainHeight(vec2(blade.posX, blade.posZ));

  // rich meadow color palette: interpolate across multiple hues based on colorVariation
  float cv = blade.colorVariation;
  vec3 baseColor, tipColor;
  if (cv < 0.3) {
    // dark green / emerald
    float f = cv / 0.3;
    baseColor = mix(vec3(0.03, 0.10, 0.02), vec3(0.05, 0.14, 0.02), f);
    tipColor  = mix(vec3(0.15, 0.40, 0.05), vec3(0.25, 0.55, 0.10), f);
  } else if (cv < 0.6) {
    // bright green / spring
    float f = (cv - 0.3) / 0.3;
    baseColor = mix(vec3(0.05, 0.14, 0.02), vec3(0.08, 0.13, 0.03), f);
    tipColor  = mix(vec3(0.25, 0.55, 0.10), vec3(0.40, 0.65, 0.12), f);
  } else if (cv < 0.85) {
    // olive / warm green
    float f = (cv - 0.6) / 0.25;
    baseColor = mix(vec3(0.08, 0.13, 0.03), vec3(0.12, 0.11, 0.04), f);
    tipColor  = mix(vec3(0.40, 0.65, 0.12), vec3(0.50, 0.50, 0.15), f);
  } else {
    // dried golden / straw
    float f = (cv - 0.85) / 0.15;
    baseColor = mix(vec3(0.12, 0.11, 0.04), vec3(0.18, 0.14, 0.05), f);
    tipColor  = mix(vec3(0.55, 0.50, 0.18), vec3(0.70, 0.60, 0.25), f);
  }
  v_Color = mix(baseColor, tipColor, t);

  // seasons: grass dries out in late fall and winter and gets dusted with snow
  float S = pc.perFrame.season;
  float dry = max(smoothstep(2.9, 3.7, S), 1.0 - smoothstep(0.6, 1.4, S)) * (0.4 + 0.4 * cv);
  v_Color = mix(v_Color, vec3(0.42, 0.36, 0.18) * (0.35 + 0.65 * t), dry);
  v_Color = mix(v_Color, vec3(0.80, 0.84, 0.90), pc.perFrame.snow * smoothstep(0.2, 1.0, t) * 0.75);

  v_AO = mix(0.6, 1.0, t); // ambient occlusion: darker at base
  v_BendAmount = length(windDisplacement) * bendFactor;
  // normal faces camera in XZ, with vertical and wind tilt
  vec3 faceNormal = vec3(-camRightXZ.y, 0.0, camRightXZ.x); // perpendicular to camRight in XZ
  v_Normal = normalize(faceNormal * widthScale * 0.3 + vec3(windDisplacement.x * 0.2, 1.0, windDisplacement.y * 0.2));

  v_WorldPos = pos;
  v_ShadowCoords = pc.perFrame.light * vec4(pos, 1.0);
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(pos, 1.0);
}
)";

// Grass fragment shader
const char* codeGrassFS = R"(
layout (location=0) in vec3 v_Color;
layout (location=1) in float v_AO;
layout (location=2) in vec3 v_Normal;
layout (location=3) in float v_BendAmount;
layout (location=4) in vec4 v_ShadowCoords;
layout (location=5) in vec3 v_WorldPos;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%SHADOW_FUNC%

void main() {
  vec3 N = normalize(v_Normal);
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);

  // hemisphere ambient: sky blue from above, warm ground bounce from below
  float skyBlend = N.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.10, 0.08, 0.05), vec3(0.18, 0.22, 0.30), skyBlend);

  // wrapped diffuse (softer than hard Lambertian cutoff)
  vec3 sunColor = vec3(1.4, 1.3, 1.1);
  float wrapDiffuse = max(0.0, (dot(N, L) + 0.4) / 1.4);
  vec3 diffuse = sunColor * wrapDiffuse;

  // subsurface translucency: light transmits through thin blades when backlit
  vec3 transLightDir = L + N * 0.3;
  float transDot = max(0.0, dot(-normalize(transLightDir), V));
  float translucency = pow(transDot, 6.0) * 0.5;
  translucency *= v_AO; // tips are thinner, transmit more light
  vec3 transColor = v_Color * sunColor * translucency;

  // subtle Blinn-Phong specular (blade sheen)
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.12;

  // wind-driven AO: bent blades darken (self-shadowing)
  float windAO = 1.0 - clamp(v_BendAmount * 0.6, 0.0, 0.35);

  float shd = shadow(v_ShadowCoords);
  float ao = sampleSSAO();

  vec3 color = v_Color * (ambient * ao + diffuse * shd) * v_AO * windAO
             + transColor * shd
             + sunColor * spec * shd;
  out_FragColor = vec4(color, 1.0);
}
)";

// Shadow pass: depth-only ground vertex shader (light perspective)
const char* codeShadowGroundVS = R"(
%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%TERRAIN_FUNC%

void main() {
  uint N = pc.perFrame.gridSize;
  float s = pc.perFrame.fieldSize;

  uint col = gl_VertexIndex / 2;
  uint isTop = gl_VertexIndex % 2;
  uint row = gl_InstanceIndex + isTop;

  vec2 xz = vec2(float(col) / float(N), float(row) / float(N)) * 2.0 - 1.0;
  xz *= s;

  float y = terrainHeight(xz);
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(xz.x, y, xz.y, 1.0);
}
)";

// Shadow pass: depth-only grass vertex shader (light perspective)
// Simplified: wind + arc bending + terrain offset + billboarding, no detail flutter or color
const char* codeShadowGrassVS = R"(
struct GrassBlade {
  float posX, posZ;
  float height, width;
  float lean, phase;
  float stiffness;
  float colorVariation;
  float curvature;
  float padding;
};

%PER_FRAME%
%WIND_FUNC%

layout(std430, buffer_reference) readonly buffer BladeData {
  GrassBlade blades[];
};

layout(push_constant) uniform constants {
  PerFrame perFrame;
  BladeData bladeData;
} pc;

%TERRAIN_FUNC%

void main() {
  GrassBlade blade = pc.bladeData.blades[gl_InstanceIndex];

  int segment = gl_VertexIndex / 2;
  int side = gl_VertexIndex % 2;
  float t;
  float widthScale;

  if (gl_VertexIndex == 6) {
    t = 1.0;
    widthScale = 0.0;
  } else {
    t = float(segment) / 3.0;
    widthScale = (side == 0) ? -1.0 : 1.0;
  }

  float taperRate = mix(0.5, 0.9, clamp(blade.height / 0.8, 0.0, 1.0));
  float bladeWidth = blade.width * (1.0 - t * taperRate);

  // sample wind texture
  vec2 windDisplacement = sampleWind(pc.perFrame, vec2(blade.posX, blade.posZ));

  // wind-alignment attenuation
  vec2 bladeDir = normalize(vec2(cos(blade.phase), sin(blade.phase)));
  float windLen = length(windDisplacement);
  float alignment = (windLen > 0.001)
    ? 1.0 - 0.6 * abs(dot(bladeDir, windDisplacement / windLen))
    : 1.0;

  float bendFactor = t * t * t * alignment / blade.stiffness;

  // billboard: orient blade width to face the light (via view matrix)
  mat4 view = pc.perFrame.view;
  vec2 camRightXZ = normalize(vec2(view[0][0], view[2][0]));
  float halfW = widthScale * bladeWidth * 0.5;

  // arc-based bending
  vec2 restBend = bladeDir * blade.curvature;
  vec2 totalBendXZ = restBend
                   + windDisplacement * bendFactor
                   + vec2(blade.lean * 0.3) * alignment;
  float bendMag = length(totalBendXZ);

  float h = blade.height;
  float arcAngle = clamp(bendMag / max(h, 0.01), 0.0, 1.2) * t;
  vec2 bendDir = (bendMag > 0.001) ? totalBendXZ / bendMag : vec2(1.0, 0.0);

  float arcY = cos(arcAngle) * t * h;
  float arcH = sin(arcAngle) * t * h;

  vec3 pos;
  pos.x = blade.posX + halfW * camRightXZ.x + bendDir.x * arcH;
  pos.y = arcY;
  pos.z = blade.posZ + halfW * camRightXZ.y + bendDir.y * arcH;

  // terrain height offset
  pos.y += terrainHeight(vec2(blade.posX, blade.posZ));

  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(pos, 1.0);
}
)";

// Shadow pass: empty fragment shader (depth-only)
const char* codeShadowFS = R"(
void main() {}
)";

// SSAO compute shader: hemisphere sampling from depth buffer
const char* codeSSAOCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 1) uniform sampler   kSamplers[];
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  uint texDepth;
  uint sampDepth;
  uint texOut;
  uint width;
  uint height;
  float proj00;
  float proj11;
  float proj22;
  float proj32;
  float radius;
  float bias;
  float intensity;
} pc;

vec3 viewPosFromDepth(vec2 uv, float d) {
  float z_ndc = 2.0 * d - 1.0;
  float z_eye = -pc.proj32 / (z_ndc + pc.proj22);
  float negZ = -z_eye;
  return vec3(
    (2.0 * uv.x - 1.0) * negZ / pc.proj00,
    -(2.0 * uv.y - 1.0) * negZ / pc.proj11,
    z_eye
  );
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

// 16 hemisphere samples biased toward the surface (cosine-weighted)
const int KERNEL_SIZE = 16;
const vec3 kernel[KERNEL_SIZE] = vec3[](
  vec3( 0.04, 0.04, 0.06),
  vec3(-0.08, 0.10, 0.12),
  vec3( 0.12,-0.04, 0.10),
  vec3(-0.05,-0.12, 0.18),
  vec3( 0.16, 0.08, 0.08),
  vec3(-0.12, 0.18, 0.14),
  vec3( 0.08,-0.16, 0.12),
  vec3( 0.22, 0.00, 0.10),
  vec3(-0.18,-0.08, 0.22),
  vec3( 0.00, 0.22, 0.18),
  vec3( 0.26,-0.12, 0.08),
  vec3(-0.08, 0.26, 0.14),
  vec3( 0.14, 0.14, 0.28),
  vec3(-0.26, 0.04, 0.18),
  vec3( 0.04,-0.28, 0.22),
  vec3( 0.18, 0.18, 0.20)
);

void main() {
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  if (pos.x >= int(pc.width) || pos.y >= int(pc.height)) return;

  vec2 texelSize = 1.0 / vec2(pc.width, pc.height);
  vec2 uv = (vec2(pos) + 0.5) * texelSize;

  float depth = texture(
    nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampDepth])), uv).r;
  if (depth >= 1.0) {
    imageStore(kTextures2DInOut[pc.texOut], pos, vec4(1.0));
    return;
  }

  vec3 P = viewPosFromDepth(uv, depth);

  // reconstruct normal from depth neighbors
  float dR = texture(
    nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampDepth])),
    uv + vec2(texelSize.x, 0)).r;
  float dU = texture(
    nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampDepth])),
    uv + vec2(0, texelSize.y)).r;
  vec3 PR = viewPosFromDepth(uv + vec2(texelSize.x, 0), dR);
  vec3 PU = viewPosFromDepth(uv + vec2(0, texelSize.y), dU);
  vec3 N = normalize(cross(PR - P, PU - P));
  if (dot(N, P) > 0.0) N = -N;

  // per-pixel random rotation
  float angle = hash(vec2(pos)) * 6.2831853;
  float cosA = cos(angle), sinA = sin(angle);

  // build TBN from normal
  vec3 T = abs(N.z) < 0.99 ? normalize(cross(N, vec3(0, 0, 1))) : normalize(cross(N, vec3(1, 0, 0)));
  vec3 B = cross(N, T);
  mat3 TBN = mat3(T, B, N);

  float occlusion = 0.0;
  for (int i = 0; i < KERNEL_SIZE; i++) {
    // rotate sample in tangent plane
    vec3 k = kernel[i];
    vec2 rotated = vec2(k.x * cosA - k.y * sinA, k.x * sinA + k.y * cosA);
    vec3 sampleDir = TBN * vec3(rotated, k.z);

    vec3 samplePos = P + sampleDir * pc.radius;

    // project to screen
    float clipX = samplePos.x * pc.proj00;
    float clipY = samplePos.y * pc.proj11;
    float clipZ = samplePos.z * pc.proj22 + pc.proj32;
    float clipW = -samplePos.z;

    vec2 sampleUV = vec2(clipX / clipW * 0.5 + 0.5, 0.5 - clipY / clipW * 0.5);
    sampleUV = clamp(sampleUV, vec2(0.001), vec2(0.999));

    float sampleDepth = texture(
      nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampDepth])),
      sampleUV).r;
    float sampleZ = viewPosFromDepth(sampleUV, sampleDepth).z;

    float rangeCheck = smoothstep(0.0, 1.0, pc.radius / abs(P.z - sampleZ));
    occlusion += (sampleZ >= samplePos.z + pc.bias ? 1.0 : 0.0) * rangeCheck;
  }

  float ao = 1.0 - (occlusion / float(KERNEL_SIZE)) * pc.intensity;
  ao = clamp(ao, 0.0, 1.0);
  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(ao, ao, ao, 1.0));
}
)";

// SSAO blur compute shader: 5x5 box blur
const char* codeSSAOBlurCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 1) uniform sampler   kSamplers[];
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  uint texIn;
  uint sampIn;
  uint texOut;
  uint width;
  uint height;
} pc;

void main() {
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  if (pos.x >= int(pc.width) || pos.y >= int(pc.height)) return;

  vec2 texelSize = 1.0 / vec2(pc.width, pc.height);
  float sum = 0.0;
  for (int y = -2; y <= 2; y++) {
    for (int x = -2; x <= 2; x++) {
      vec2 uv = (vec2(pos) + vec2(x, y) + 0.5) * texelSize;
      uv = clamp(uv, vec2(0.0), vec2(1.0));
      sum += texture(
        nonuniformEXT(sampler2D(kTextures2D[pc.texIn], kSamplers[pc.sampIn])), uv).r;
    }
  }
  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(sum / 25.0, 0, 0, 1));
}
)";

// Tree animation compute shader (Kuth et al. 2025, Sec. 3.5): every segment rotates away from the wind with a chaotic
// Perlin oscillation; the amplitude scales with the inverse radius and the frequency with the inverse square root of
// the stem length. Pass 0 computes the bend of every segment, pass 1 accumulates the bends of all ancestors so that
// children follow the animated transformation of their parents (an implicit skeleton with one bone per segment).
const char* codeTreeAnimCompute = R"(
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

%PER_FRAME%
%WIND_FUNC%
%TREE_COMMON%
%NOISE_FUNC%

layout(std430, buffer_reference) buffer SegmentAnimsRW { SegmentAnim anims[]; };

layout(push_constant) uniform constants {
  PerFrame perFrame;
  Segments segs;
  SegmentAnimsRW anims;
  uint numSegments;
  uint pass;
  float treeWind;
} pc;

vec4 quatAxisAngle(vec3 axis, float angle) {
  return vec4(axis * sin(0.5 * angle), cos(0.5 * angle));
}

vec4 quatMul(vec4 a, vec4 b) {
  return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

vec4 segmentBend(TreeSegment s) {
  vec2 w = sampleWind(pc.perFrame, s.p0.xz) * pc.treeWind;
  float windMag = length(w);
  vec3 dir = normalize(s.p1 - s.p0);
  vec3 windDir = windMag > 1e-4 ? vec3(w.x, 0.0, w.y) / windMag : vec3(1.0, 0.0, 0.0);
  // rotating around cross(dir, wind) pushes the segment downwind
  vec3 axis = cross(dir, windDir);
  float sinAngle = length(axis);
  axis = sinAngle > 1e-3 ? axis / sinAngle : normalize(cross(dir, abs(dir.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
  vec3 sideAxis = cross(dir, axis);
  float freq = 1.1 / sqrt(max(s.stemLength, 0.05));
  float phase = s.seed * 97.0;
  float t = pc.perFrame.time;
  float n1 = noise1(t * freq + phase);
  float n2 = noise1(t * freq * 1.37 + phase + 17.0);
  float amp = 0.0005 / max(s.r0, 0.002);
  float angleWind = amp * windMag * max(sinAngle, 0.3) * (0.7 + 0.6 * n1);
  float angleSide = amp * (0.3 * windMag + 0.03) * n2;
  vec3 v = axis * angleWind + sideAxis * angleSide;
  float angle = min(length(v), 0.3);
  return angle > 1e-6 ? vec4(normalize(v), angle) : vec4(1.0, 0.0, 0.0, 0.0);
}

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.numSegments) return;

  TreeSegment s = pc.segs.segments[i];

  if (pc.pass == 0u) {
    pc.anims.anims[i].bend = segmentBend(s);
    return;
  }

  // walk up the hierarchy: M = R_root * ... * R_parent, where R_k rotates around the rest position of p0
  vec4 q = vec4(0.0, 0.0, 0.0, 1.0);
  vec3 t = vec3(0.0);
  float attach = s.attachT;
  uint k = s.parent;
  for (int guard = 0; guard < 128 && k != 0xFFFFFFFFu; guard++) {
    TreeSegment ps = pc.segs.segments[k];
    vec4 b = pc.anims.anims[k].bend;
    vec4 r = quatAxisAngle(b.xyz, b.w * attach);
    q = quatMul(r, q);
    t = quatRotate(r, t - ps.p0) + ps.p0;
    attach = ps.attachT;
    k = ps.parent;
  }
  pc.anims.anims[i].rot = q;
  pc.anims.anims[i].trans = vec4(t, 0.0);
}
)";

// Stem vertex shader: smooth cubic Hermite spline tube (Kuth et al. 2025, Sec. 3.2), drawn as a triangle list
const char* codeStemVS = R"(
layout (location=0) out vec3 v_Normal;
layout (location=1) out vec3 v_Tangent;
layout (location=2) out vec3 v_WorldPos;
layout (location=3) out vec4 v_ShadowCoords;
layout (location=4) out vec2 v_BarkUV; // x = around [0..1], y = distance along the stem
layout (location=5) out float v_AO;
layout (location=6) out float v_HeightAboveBase;
layout (location=7) flat out uint v_Species;
layout (location=8) flat out float v_StemRadius;

%PER_FRAME%
%TREE_COMMON%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  Segments segs;
  SegmentAnims anims;
  Trees trees;
  uint sides;
  uint rings;
} pc;

void main() {
  TreeSegment s = pc.segs.segments[gl_InstanceIndex];

  // cull segments thinner than a fraction of a pixel (also in the shadow map)
  vec4 clipMid = pc.perFrame.proj * pc.perFrame.view * vec4(0.5 * (s.p0 + s.p1), 1.0);
  float pixelRadius = max(s.r0, s.r1) * pc.perFrame.proj[1][1] * 0.5 * pc.perFrame.cameraPos.w / max(clipMid.w, 1e-3);
  if (pixelRadius < 0.2) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  const uvec2 kCorner[6] = uvec2[6](uvec2(0, 0), uvec2(0, 1), uvec2(1, 0), uvec2(1, 0), uvec2(0, 1), uvec2(1, 1));
  uint quad = uint(gl_VertexIndex) / 6u;
  uint corner = uint(gl_VertexIndex) % 6u;
  uint side = quad % pc.sides + kCorner[corner].x;
  uint ring = quad / pc.sides + kCorner[corner].y;
  float u = float(ring) / float(pc.rings);
  float theta = float(side) / float(pc.sides) * 6.2831853;

  // cubic Hermite spline between the two ring transforms
  float u2 = u * u, u3 = u2 * u;
  vec3 P = (2.0 * u3 - 3.0 * u2 + 1.0) * s.p0 + (u3 - 2.0 * u2 + u) * s.t0 + (-2.0 * u3 + 3.0 * u2) * s.p1 + (u3 - u2) * s.t1;
  vec3 dP = (6.0 * u2 - 6.0 * u) * s.p0 + (3.0 * u2 - 4.0 * u + 1.0) * s.t0 + (6.0 * u - 6.0 * u2) * s.p1 + (3.0 * u2 - 2.0 * u) * s.t1;
  vec3 T = normalize(dP);
  vec3 N = mix(s.n0, s.n1, u);
  N = normalize(N - T * dot(N, T));
  vec3 B = cross(T, N);

  TreeInfo tree = pc.trees.trees[s.tree];
  float r = mix(s.r0, s.r1, u);
  float arc = mix(s.arc0, s.arc1, u);
  if (s.level < 0.5) {
    // trunk lobes (Weber & Penn 1995), fading out with height
    float lobeFade = 1.0 - smoothstep(0.0, 0.3 * tree.extra.x, arc);
    r *= 1.0 + tree.params.w * sin(tree.params.z * theta) * lobeFade;
  }
  vec3 radial = cos(theta) * N + sin(theta) * B;
  vec3 restPos = P + radial * r;

  SegmentAnim a = pc.anims.anims[gl_InstanceIndex];
  vec3 pos = animatePoint(a, s.p0, u, restPos);

  v_Normal = animateVector(a, u, radial);
  v_Tangent = animateVector(a, u, T);
  v_WorldPos = pos;
  v_ShadowCoords = pc.perFrame.light * vec4(pos, 1.0);
  v_BarkUV = vec2(float(side) / float(pc.sides), arc);
  v_AO = mix(s.ao0, s.ao1, u);
  v_HeightAboveBase = restPos.y - tree.base.y;
  v_Species = uint(tree.base.w + 0.5);
  v_StemRadius = s.stemRadius;
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(pos, 1.0);
}
)";

// Stem fragment shader: procedural bark (Kuth et al. 2025, Fig. 3) evaluated as a normal map, moss and snow
const char* codeStemFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec3 v_Tangent;
layout (location=2) in vec3 v_WorldPos;
layout (location=3) in vec4 v_ShadowCoords;
layout (location=4) in vec2 v_BarkUV;
layout (location=5) in float v_AO;
layout (location=6) in float v_HeightAboveBase;
layout (location=7) flat in uint v_Species;
layout (location=8) flat in float v_StemRadius;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%SHADOW_FUNC%
%NOISE_FUNC%

// species: 0 = oak, 1 = maple, 2 = birch, 3 = spruce, 4 = apple
float barkHeight(vec2 p, float period, uint species) {
  if (species == 2u) {
    // birch: smooth papery bark with dark horizontal lenticels
    float n = pnoise(vec2(p.x * 2.0, p.y * 9.0), period * 2.0);
    return 1.0 - 0.85 * smoothstep(0.25, 0.42, n);
  }
  // clamped Worley (bark plates) + multiple frequencies of Perlin noise
  vec2 stretch = species == 0u ? vec2(1.0, 0.3) : species == 3u ? vec2(1.0, 1.0) : vec2(1.0, 0.5);
  float crack = species == 0u ? 0.25 : 0.12;
  vec2 w = pworley(p * stretch, period);
  float plates = smoothstep(0.0, crack, w.y - w.x);
  float rough = pfbm(p * vec2(4.0, 2.0), period * 4.0);
  return clamp(plates * (0.8 + 0.4 * rough) + 0.1 * rough, 0.0, 1.0);
}

void main() {
  vec3 N = normalize(v_Normal);
  vec3 T = normalize(v_Tangent);
  vec3 B = cross(T, N);
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);

  uint species = v_Species;
  float cellSize = species == 0u ? 0.06 : species == 2u ? 0.09 : species == 3u ? 0.035 : 0.05;
  float bumpDepth = species == 0u ? 0.010 : species == 2u ? 0.002 : 0.006;
  float period = max(3.0, round(6.2831853 * v_StemRadius / cellSize));
  vec2 p = vec2(v_BarkUV.x * period, v_BarkUV.y / cellSize);

  // fade out the bark detail once cells become smaller than a few pixels
  float detail = 1.0 - smoothstep(0.15, 0.6, fwidth(p.y));
  float h = 0.6;
  if (detail > 0.0) {
    const float e = 0.04;
    h = barkHeight(p, period, species);
    float hx = barkHeight(p + vec2(e, 0.0), period, species);
    float hy = barkHeight(p + vec2(0.0, e), period, species);
    vec2 grad = vec2(hx - h, hy - h) / (e * cellSize);
    N = normalize(N - detail * bumpDepth * (grad.x * B + grad.y * T));
    h = mix(0.6, h, detail);
  }

  vec3 plate, crevice;
  if (species == 0u)      { plate = vec3(0.42, 0.36, 0.29); crevice = vec3(0.13, 0.10, 0.08); }
  else if (species == 1u) { plate = vec3(0.48, 0.45, 0.40); crevice = vec3(0.20, 0.17, 0.14); }
  else if (species == 2u) { plate = vec3(0.84, 0.82, 0.77); crevice = vec3(0.12, 0.11, 0.10); }
  else if (species == 3u) { plate = vec3(0.38, 0.24, 0.16); crevice = vec3(0.14, 0.08, 0.06); }
  else                    { plate = vec3(0.40, 0.33, 0.27); crevice = vec3(0.17, 0.13, 0.10); }
  vec3 albedo = mix(crevice, plate, h);

  if (species == 2u) {
    // birch: dark furrowed base, dark thin twigs
    float base = 1.0 - smoothstep(0.2, 0.9 + 0.4 * pnoise(p * 0.3, period), v_HeightAboveBase);
    albedo = mix(albedo, mix(vec3(0.10, 0.09, 0.08), vec3(0.32, 0.30, 0.27), h), base);
    albedo = mix(albedo, vec3(0.28, 0.18, 0.13), 1.0 - smoothstep(0.004, 0.012, v_StemRadius));
  } else if (species != 3u) {
    // moss on the lower trunk, in the crevices
    float moss = (1.0 - smoothstep(0.0, 1.4, v_HeightAboveBase)) * smoothstep(-0.1, 0.4, pnoise(p * 0.25, max(1.0, round(period * 0.25)))) * (1.0 - h * 0.6);
    albedo = mix(albedo, vec3(0.16, 0.24, 0.06), clamp(moss, 0.0, 1.0) * 0.8);
  }

  // snow settles on upward-facing parts
  float snowCover = pc.perFrame.snow * smoothstep(0.1, 0.5, normalize(v_Normal).y + 0.2 * (h - 0.5));
  albedo = mix(albedo, vec3(0.88, 0.90, 0.95), snowCover);

  float skyBlend = N.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.14, 0.12, 0.08), vec3(0.26, 0.31, 0.40), skyBlend);

  vec3 sunColor = vec3(1.4, 1.3, 1.1);
  float wrapDiffuse = max(0.0, (dot(N, L) + 0.2) / 1.2);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 16.0) * (0.03 + 0.25 * snowCover);

  float shd = shadow(v_ShadowCoords);
  float ao = sampleSSAO() * v_AO * mix(0.6, 1.0, h);

  vec3 color = albedo * (ambient * ao + sunColor * wrapDiffuse * shd) + sunColor * spec * shd;
  out_FragColor = vec4(color, 1.0);
}
)";

// Leaf vertex shader: leaves, blossoms and fruits attached to animated stem segments
const char* codeLeafVS = R"(
layout (location=0) out vec2 v_Local;
layout (location=1) out vec3 v_Color;
layout (location=2) out vec3 v_Normal;
layout (location=3) out vec3 v_WorldPos;
layout (location=4) out vec4 v_ShadowCoords;
layout (location=5) flat out uint v_Shape;
layout (location=6) flat out uint v_Kind;
layout (location=7) out float v_AO;

%PER_FRAME%
%WIND_FUNC%
%TREE_COMMON%
%LEAF_SHAPE%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  Segments segs;
  SegmentAnims anims;
  Trees trees;
  Leaves leaves;
  LeafShapes shapes;
} pc;

// species: 0 = oak, 1 = maple, 2 = birch, 3 = spruce, 4 = apple
vec3 seasonalLeafColor(int species, float S, float cv) {
  vec3 summer;
  if (species == 0)      summer = mix(vec3(0.14, 0.28, 0.05), vec3(0.26, 0.42, 0.08), cv);
  else if (species == 1) summer = mix(vec3(0.16, 0.34, 0.06), vec3(0.30, 0.48, 0.09), cv);
  else if (species == 2) summer = mix(vec3(0.24, 0.44, 0.08), vec3(0.38, 0.56, 0.12), cv);
  else if (species == 3) summer = mix(vec3(0.07, 0.18, 0.10), vec3(0.12, 0.26, 0.14), cv);
  else                   summer = mix(vec3(0.18, 0.36, 0.07), vec3(0.30, 0.50, 0.10), cv);
  if (species == 3) return summer;
  vec3 spring = summer * 0.55 + vec3(0.17, 0.24, 0.02);
  vec3 fall;
  if (species == 0)      fall = mix(vec3(0.40, 0.22, 0.06), vec3(0.55, 0.36, 0.08), cv);
  else if (species == 1) fall = mix(vec3(0.70, 0.08, 0.03), vec3(0.88, 0.42, 0.04), cv);
  else if (species == 2) fall = mix(vec3(0.76, 0.58, 0.08), vec3(0.90, 0.74, 0.16), cv);
  else                   fall = mix(vec3(0.66, 0.52, 0.10), vec3(0.70, 0.34, 0.07), cv);
  float s = S + (cv - 0.5) * 0.35; // leaves do not change simultaneously
  vec3 c = mix(spring, summer, smoothstep(1.0, 1.7, s));
  c = mix(c, mix(summer, fall, 0.5) + vec3(0.10, 0.08, 0.0), smoothstep(2.45, 2.8, s));
  c = mix(c, fall, smoothstep(2.7, 3.05, s));
  c = mix(c, vec3(0.30, 0.18, 0.07), smoothstep(3.2, 3.6, s));
  return c;
}

void main() {
  TreeLeaf leaf = pc.leaves.leaves[gl_InstanceIndex];
  TreeSegment seg = pc.segs.segments[leaf.segment];
  TreeInfo tree = pc.trees.trees[seg.tree];
  int species = int(tree.base.w + 0.5);
  bool evergreen = tree.params.y > 0.5;

  // seasonal growth (Kuth et al. 2025, Sec. 3.4): per-tree offset plus per-leaf variation
  float S = mod(pc.perFrame.season + tree.params.x + (leaf.rnd - 0.5) * 0.3 + 4.0, 4.0);
  float grow = 1.0;
  if (leaf.kind == 0u) {
    // budding in spring, shedding in fall
    if (!evergreen) grow = smoothstep(0.7, 1.3, S) * (1.0 - smoothstep(3.2 + 0.5 * leaf.rnd, 3.25 + 0.5 * leaf.rnd, S));
  } else if (leaf.kind == 1u) {
    // blossoms in spring
    grow = smoothstep(0.8, 1.0, S) * (1.0 - smoothstep(1.35, 1.6, S));
  } else {
    // fruits grow from the blossoms over the summer
    grow = smoothstep(1.45, 2.3, S) * (1.0 - step(3.2 + 0.5 * leaf.rnd, S));
  }

  // continuous LOD: thin out distant leaves and scale up the remaining ones
  float dist = length(leaf.pos - pc.perFrame.cameraPos.xyz);
  float keep = clamp(pc.perFrame.leafLodDist / max(dist, 1e-3), 0.0, 1.0);
  keep = max(keep * keep, 0.12);
  float lodRnd = fract(leaf.rnd * 7.31 + 0.13);
  float fade = clamp((keep - lodRnd) / (0.2 * keep), 0.0, 1.0);
  float scale = grow * fade * (leaf.kind == 0u ? inversesqrt(keep) : 1.0);
  if (scale < 0.01) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  float size = leaf.size * scale;

  LeafShape sh = pc.shapes.shapes[leaf.shape];
  vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
  vec2 local = mix(sh.bbox.xy, sh.bbox.zw, corner);

  SegmentAnim a = pc.anims.anims[leaf.segment];
  vec2 wind = sampleWind(pc.perFrame, leaf.pos.xz);
  float t = pc.perFrame.time;
  mat4 view = pc.perFrame.view;

  vec3 pos;
  vec3 normal;
  if (leaf.kind == 2u) {
    // fruit: sphere impostor hanging below the twig
    vec3 center = animatePoint(a, seg.p0, leaf.segT, leaf.pos);
    center.xz += wind * 0.01 * sin(t * 2.0 + leaf.rnd * 30.0);
    vec3 camRight = vec3(view[0][0], view[1][0], view[2][0]);
    vec3 camUp = vec3(view[0][1], view[1][1], view[2][1]);
    pos = center + (camRight * local.x + camUp * local.y) * size;
    normal = vec3(view[0][2], view[1][2], view[2][2]);
  } else {
    // leaf flutter: rotate the blade around its petiole
    float windMag = length(wind);
    float flutter = (0.10 + 0.45 * windMag) * sin(t * (5.0 + 4.0 * leaf.rnd) + leaf.rnd * 61.0) * (0.6 + 0.4 * sin(t * 1.3 + leaf.rnd * 13.0));
    vec3 side = normalize(cross(leaf.normal, leaf.dir));
    vec3 dir = axisAngleRotate(side, flutter, leaf.dir);
    vec3 n = axisAngleRotate(side, flutter, leaf.normal);
    vec3 restPos = leaf.pos + (side * local.x + dir * local.y) * size;
    pos = animatePoint(a, seg.p0, leaf.segT, restPos);
    normal = animateVector(a, leaf.segT, n);
  }

  float cv = fract(leaf.rnd * 13.17);
  if (leaf.kind == 0u) {
    v_Color = seasonalLeafColor(species, S, cv);
  } else if (leaf.kind == 1u) {
    v_Color = mix(vec3(0.95, 0.93, 0.92), vec3(0.95, 0.62, 0.74), cv * cv);
  } else {
    v_Color = mix(vec3(0.42, 0.58, 0.12), mix(vec3(0.72, 0.08, 0.05), vec3(0.85, 0.55, 0.10), cv * 0.7), smoothstep(1.9, 2.7, S));
  }

  v_Local = local;
  v_Normal = normal;
  v_WorldPos = pos;
  v_ShadowCoords = pc.perFrame.light * vec4(pos, 1.0);
  v_Shape = leaf.shape;
  v_Kind = leaf.kind;
  v_AO = leaf.ao;
  gl_Position = pc.perFrame.proj * view * vec4(pos, 1.0);
}
)";

// Leaf fragment shader: per-pixel Bezier leaf outline, strands, cellular detail and two-sided foliage lighting
const char* codeLeafFS = R"(
layout (location=0) in vec2 v_Local;
layout (location=1) in vec3 v_Color;
layout (location=2) in vec3 v_Normal;
layout (location=3) in vec3 v_WorldPos;
layout (location=4) in vec4 v_ShadowCoords;
layout (location=5) flat in uint v_Shape;
layout (location=6) flat in uint v_Kind;
layout (location=7) in float v_AO;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%
%LEAF_SHAPE%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  uvec2 segs;
  uvec2 anims;
  uvec2 trees;
  uvec2 leaves;
  LeafShapes shapes;
} pc;

%SHADOW_FUNC%
%NOISE_FUNC%

void main() {
  float px = max(length(fwidth(v_Local)), 1e-5); // leaf-space size of a pixel
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);
  vec3 sunColor = vec3(1.4, 1.3, 1.1);

  if (v_Kind == 2u) {
    // fruit: shaded sphere impostor
    float r = length(v_Local);
    float alpha = clamp((1.0 - r) / px + 0.5, 0.0, 1.0);
    if (alpha <= 0.0) discard;
    mat4 view = pc.perFrame.view;
    vec3 camRight = vec3(view[0][0], view[1][0], view[2][0]);
    vec3 camUp = vec3(view[0][1], view[1][1], view[2][1]);
    vec3 camBack = vec3(view[0][2], view[1][2], view[2][2]);
    vec3 N = normalize(camRight * v_Local.x + camUp * v_Local.y + camBack * sqrt(max(1.0 - r * r, 0.0)));
    float streaks = pnoise(vec2(atan(v_Local.x, 1.0) * 6.0, v_Local.y * 2.0), 1e4);
    vec3 albedo = v_Color * (0.85 + 0.3 * streaks);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 60.0) * 0.5;
    float shd = shadow(v_ShadowCoords);
    vec3 ambient = mix(vec3(0.10, 0.08, 0.05), vec3(0.18, 0.22, 0.30), N.y * 0.5 + 0.5);
    vec3 color = albedo * (ambient * v_AO + sunColor * max(dot(N, L), 0.0) * shd) + sunColor * spec * shd;
    out_FragColor = vec4(color, alpha);
    return;
  }

  LeafShape sh = pc.shapes.shapes[v_Shape];
  vec2 q;
  float lobeScale;
  float sd = leafSD(sh, v_Local, q, lobeScale);
  float alpha = clamp(sd / px + 0.5, 0.0, 1.0);
  float strand = strandSD(sh, q) * lobeScale;
  bool needles = sh.lobe.w > 0.5;
  if (needles) {
    // needles: opacity mapped from the strands, prefiltered to the average coverage once a pixel spans several needles
    float sharp = clamp(-strand / px + 0.5, 0.0, 1.0);
    alpha = min(alpha, mix(sharp, 1.0, smoothstep(0.3, 1.0, px / sh.strand.y)));
  }
  if (alpha < 0.02) discard;

  vec3 N = normalize(v_Normal);
  bool backFace = dot(N, V) < 0.0;
  if (backFace) N = -N;

  vec3 albedo = v_Color;
  if (v_Kind == 1u) {
    // blossom: yellow stamens in the center
    albedo = mix(vec3(0.85, 0.70, 0.15), albedo, smoothstep(0.12, 0.22, length(v_Local)));
  }
  if (backFace) albedo = albedo * vec3(1.05, 1.1, 0.85) + vec3(0.02, 0.025, 0.0); // paler underside

  float vein = needles ? 0.0 : 1.0 - smoothstep(-px, px, strand);
  albedo = mix(albedo, albedo * 1.3 + vec3(0.02, 0.025, 0.0), vein * 0.5);

  // close up: cellular detail (Worley)
  float detail = clamp(1.0 - px * 30.0, 0.0, 1.0);
  if (detail > 0.0 && !needles) {
    vec2 w = pworley(q * 22.0, 1e4);
    albedo *= 1.0 - 0.15 * detail * (1.0 - smoothstep(0.0, 0.2, w.y - w.x));
  }

  // evergreen needles collect snow on top
  if (needles) albedo = mix(albedo, vec3(0.86, 0.89, 0.94), pc.perFrame.snow * smoothstep(0.1, 0.6, N.y));

  float NdotL = dot(N, L);
  float diffuse = max(0.0, (NdotL + 0.25) / 1.25);
  // light transmitted through the thin blade when lit from behind
  float trans = (pow(max(dot(-L, V), 0.0), 4.0) * 0.6 + 0.35) * max(-NdotL, 0.0);
  vec3 transColor = albedo * vec3(1.1, 1.2, 0.55);
  vec3 H = normalize(L + V);
  float spec = backFace ? 0.0 : pow(max(dot(N, H), 0.0), 40.0) * 0.18 * (1.0 - 0.5 * vein);

  vec3 ambient = mix(vec3(0.16, 0.15, 0.10), vec3(0.30, 0.36, 0.45), N.y * 0.5 + 0.5);
  float shd = shadow(v_ShadowCoords);
  float ao = sampleSSAO() * v_AO;

  vec3 color = albedo * (ambient * ao + sunColor * diffuse * shd) + transColor * sunColor * trans * shd + sunColor * spec * shd;
  out_FragColor = vec4(color, alpha);
}
)";

// Leaf fragment shader for the shadow and depth passes: same outline test, binary coverage
const char* codeLeafShadowFS = R"(
layout (location=0) in vec2 v_Local;
layout (location=5) flat in uint v_Shape;
layout (location=6) flat in uint v_Kind;

%LEAF_SHAPE%

layout(push_constant) uniform constants {
  uvec2 perFrame;
  uvec2 segs;
  uvec2 anims;
  uvec2 trees;
  uvec2 leaves;
  LeafShapes shapes;
} pc;

void main() {
  if (v_Kind == 2u) {
    if (dot(v_Local, v_Local) > 1.0) discard;
    return;
  }
  LeafShape sh = pc.shapes.shapes[v_Shape];
  vec2 q;
  float lobeScale;
  float sd = leafSD(sh, v_Local, q, lobeScale);
  if (sh.lobe.w > 0.5) sd = min(sd, -strandSD(sh, q) * lobeScale);
  if (sd < 0.0) discard;
}
)";

// clang-format on

struct GrassBlade {
  float posX, posZ;
  float height, width;
  float lean, phase;
  float stiffness;
  float colorVariation;
  float curvature;
  float padding;
};

struct PerFrame {
  mat4 proj;
  mat4 view;
  mat4 light;
  vec4 cameraPos;
  vec4 lightDir;
  float time;
  uint32_t windTex;
  uint32_t windSamp;
  float fieldSize;
  uint32_t gridSize;
  uint32_t texShadow;
  uint32_t sampShadow;
  uint32_t texSSAO;
  uint32_t sampSSAO;
  float season;
  float snow;
  float leafLodDist;
};

struct WindParams {
  float time;
  float windStrength;
  float windFreq;
  float windSpeed;
  float gustStrength;
  float gustFreq;
  float windDirX;
  float windDirY;
  uint32_t texOut;
  uint32_t texSize;
};

// GPU tree data (must match the GLSL structs in codeTreeCommon)
struct TreeSegment {
  vec3 p0;
  float r0;
  vec3 p1;
  float r1;
  vec3 t0;
  uint32_t parent;
  vec3 t1;
  uint32_t tree;
  vec3 n0;
  float stemLength;
  vec3 n1;
  float level;
  float arc0, arc1;
  float attachT;
  float stemRadius;
  float ao0, ao1;
  float seed, pad;
};
static_assert(sizeof(TreeSegment) == 128);

struct SegmentAnim {
  vec4 rot;
  vec4 trans;
  vec4 bend;
};

struct TreeInfo {
  vec4 base;
  vec4 params;
  vec4 extra;
};

enum LeafKind : uint32_t { LeafKind_Leaf, LeafKind_Blossom, LeafKind_Fruit };

struct TreeLeaf {
  vec3 pos;
  float size;
  vec3 dir;
  uint32_t segment;
  vec3 normal;
  float segT;
  float rnd;
  uint32_t shape;
  float ao;
  uint32_t kind;
};
static_assert(sizeof(TreeLeaf) == 64);

struct LeafShape {
  vec2 v[10];
  vec4 bbox;
  vec4 lobe;
  vec4 strand;
};
static_assert(sizeof(LeafShape) == 128);

enum LeafShapeId : uint32_t {
  LeafShape_Oak,
  LeafShape_Maple,
  LeafShape_Birch,
  LeafShape_Needles,
  LeafShape_Apple,
  LeafShape_Blossom,
  LeafShape_Fruit,
  LeafShape_Count,
};

// Weber-Penn stem level parameters (angles in degrees)
struct StemLevelParams {
  float length = 1.0f, lengthV = 0.0f; // child length relative to its parent (nLength)
  float taper = 1.0f; // 1 = cone
  int curveRes = 3; // sub-segments per stem
  float curve = 0.0f, curveBack = 0.0f, curveV = 0.0f;
  float segSplits = 0.0f, splitAngle = 0.0f; // clone probability per sub-segment
  float downAngle = 0.0f, downAngleV = 0.0f; // angle from the parent stem
  float rotate = 140.0f, rotateV = 0.0f; // rotation around the parent; negative = opposite pairs
  int branches = 0; // stems of this level per parent stem
};

struct Species {
  const char* name;
  int levels;
  float scale, scaleV; // tree height
  float baseSize; // fraction of the trunk without branches
  int shape; // crown shape (Weber-Penn shape ratio)
  float ratio, ratioPower; // trunk radius / height, child radius exponent
  float flare;
  int lobes;
  float lobeDepth;
  float attractionUp;
  int baseSplits; // trunk clones at the crown base
  int leavesPerStem;
  float leafScale, leafScaleV;
  float leafDownAngle, leafRotate;
  uint32_t leafShape;
  bool evergreen;
  float blossoms, fruits; // probabilities per leaf / per blossom
  StemLevelParams lv[kMaxStemLevels];
};

enum SpeciesId { Species_Oak, Species_Maple, Species_Birch, Species_Spruce, Species_Apple, Species_Count };

static Species makeSpecies(SpeciesId id) {
  switch (id) {
  case Species_Oak:
    return {
        .name = "Oak",
        .levels = 4,
        .scale = 4.3f,
        .scaleV = 0.8f,
        .baseSize = 0.28f,
        .shape = 2,
        .ratio = 0.024f,
        .ratioPower = 1.25f,
        .flare = 0.7f,
        .lobes = 5,
        .lobeDepth = 0.07f,
        .attractionUp = 0.5f,
        .leavesPerStem = 12,
        .leafScale = 0.13f,
        .leafScaleV = 0.2f,
        .leafDownAngle = 50.0f,
        .leafRotate = 140.0f,
        .leafShape = LeafShape_Oak,
        .lv = {{.taper = 0.9f, .curveRes = 10, .curveV = 25.0f},
               {.length = 0.55f, .lengthV = 0.15f, .curveRes = 5, .curve = 10.0f, .curveV = 60.0f, .segSplits = 0.12f,
                .splitAngle = 30.0f, .downAngle = 62.0f, .downAngleV = 18.0f, .rotate = 140.0f, .rotateV = 15.0f, .branches = 26},
               {.length = 0.5f, .lengthV = 0.1f, .curveRes = 3, .curveV = 70.0f, .downAngle = 45.0f, .downAngleV = 15.0f,
                .rotate = 140.0f, .rotateV = 20.0f, .branches = 9},
               {.length = 0.45f, .lengthV = 0.1f, .curveRes = 2, .curveV = 40.0f, .downAngle = 45.0f, .downAngleV = 10.0f,
                .rotate = 140.0f, .rotateV = 20.0f, .branches = 6}},
    };
  case Species_Maple:
    return {
        .name = "Maple",
        .levels = 4,
        .scale = 4.8f,
        .scaleV = 0.8f,
        .baseSize = 0.3f,
        .shape = 1,
        .ratio = 0.021f,
        .ratioPower = 1.3f,
        .flare = 0.5f,
        .lobes = 3,
        .lobeDepth = 0.04f,
        .attractionUp = 0.8f,
        .baseSplits = 2,
        .leavesPerStem = 10,
        .leafScale = 0.16f,
        .leafScaleV = 0.2f,
        .leafDownAngle = 45.0f,
        .leafRotate = -90.0f,
        .leafShape = LeafShape_Maple,
        .lv = {{.taper = 0.9f, .curveRes = 10, .curveV = 20.0f},
               {.length = 0.5f, .lengthV = 0.1f, .curveRes = 5, .curveV = 40.0f, .segSplits = 0.1f, .splitAngle = 25.0f,
                .downAngle = 50.0f, .downAngleV = 15.0f, .rotate = -90.0f, .rotateV = 10.0f, .branches = 20},
               {.length = 0.5f, .lengthV = 0.1f, .curveRes = 3, .curveV = 50.0f, .downAngle = 45.0f, .downAngleV = 10.0f,
                .rotate = -90.0f, .rotateV = 10.0f, .branches = 8},
               {.length = 0.45f, .lengthV = 0.1f, .curveRes = 2, .curveV = 40.0f, .downAngle = 40.0f, .downAngleV = 10.0f,
                .rotate = -90.0f, .rotateV = 10.0f, .branches = 5}},
    };
  case Species_Birch:
    return {
        .name = "Birch",
        .levels = 4,
        .scale = 5.6f,
        .scaleV = 1.0f,
        .baseSize = 0.32f,
        .shape = 7,
        .ratio = 0.014f,
        .ratioPower = 1.2f,
        .flare = 0.3f,
        .attractionUp = -1.6f, // weeping twigs
        .leavesPerStem = 12,
        .leafScale = 0.09f,
        .leafScaleV = 0.2f,
        .leafDownAngle = 40.0f,
        .leafRotate = 137.5f,
        .leafShape = LeafShape_Birch,
        .lv = {{.taper = 0.95f, .curveRes = 12, .curveV = 15.0f},
               {.length = 0.42f, .lengthV = 0.1f, .curveRes = 5, .curve = -10.0f, .curveV = 30.0f, .downAngle = 45.0f,
                .downAngleV = 10.0f, .rotate = 137.5f, .rotateV = 10.0f, .branches = 30},
               {.length = 0.6f, .lengthV = 0.1f, .curveRes = 4, .curveV = 40.0f, .downAngle = 40.0f, .downAngleV = 10.0f,
                .rotate = 137.5f, .rotateV = 10.0f, .branches = 8},
               {.length = 0.55f, .lengthV = 0.1f, .curveRes = 3, .curveV = 30.0f, .downAngle = 30.0f, .downAngleV = 10.0f,
                .rotate = 137.5f, .rotateV = 10.0f, .branches = 5}},
    };
  case Species_Spruce:
    return {
        .name = "Spruce",
        .levels = 3,
        .scale = 6.0f,
        .scaleV = 1.2f,
        .baseSize = 0.06f,
        .shape = 0,
        .ratio = 0.018f,
        .ratioPower = 1.3f,
        .flare = 0.6f,
        .lobes = 4,
        .lobeDepth = 0.05f,
        .leavesPerStem = 26,
        .leafScale = 0.13f,
        .leafScaleV = 0.15f,
        .leafDownAngle = 35.0f,
        .leafRotate = 180.0f,
        .leafShape = LeafShape_Needles,
        .evergreen = true,
        .lv = {{.taper = 1.0f, .curveRes = 12, .curveV = 6.0f},
               {.length = 0.33f, .lengthV = 0.08f, .curveRes = 5, .curve = -30.0f, .curveBack = 45.0f, .curveV = 15.0f,
                .downAngle = 75.0f, .downAngleV = -25.0f, .rotate = 137.5f, .rotateV = 10.0f, .branches = 72},
               {.length = 0.45f, .lengthV = 0.1f, .curveRes = 3, .curveV = 15.0f, .downAngle = 50.0f, .downAngleV = 10.0f,
                .rotate = 180.0f, .rotateV = 10.0f, .branches = 15}},
    };
  case Species_Apple:
  default:
    return {
        .name = "Apple",
        .levels = 4,
        .scale = 3.0f,
        .scaleV = 0.5f,
        .baseSize = 0.3f,
        .shape = 1,
        .ratio = 0.026f,
        .ratioPower = 1.3f,
        .flare = 0.4f,
        .lobes = 3,
        .lobeDepth = 0.05f,
        .attractionUp = 0.3f,
        .baseSplits = 2,
        .leavesPerStem = 11,
        .leafScale = 0.11f,
        .leafScaleV = 0.2f,
        .leafDownAngle = 50.0f,
        .leafRotate = 140.0f,
        .leafShape = LeafShape_Apple,
        .blossoms = 0.35f,
        .fruits = 0.12f,
        .lv = {{.taper = 0.9f, .curveRes = 8, .curveV = 30.0f},
               {.length = 0.65f, .lengthV = 0.15f, .curveRes = 5, .curve = -20.0f, .curveV = 50.0f, .segSplits = 0.1f,
                .splitAngle = 30.0f, .downAngle = 55.0f, .downAngleV = 15.0f, .rotate = 140.0f, .rotateV = 15.0f, .branches = 16},
               {.length = 0.5f, .lengthV = 0.1f, .curveRes = 3, .curveV = 60.0f, .downAngle = 45.0f, .downAngleV = 15.0f,
                .rotate = 140.0f, .rotateV = 20.0f, .branches = 9},
               {.length = 0.4f, .lengthV = 0.1f, .curveRes = 2, .curveV = 40.0f, .downAngle = 40.0f, .downAngleV = 10.0f,
                .rotate = 140.0f, .rotateV = 20.0f, .branches = 6}},
    };
  }
}

// Leaf lobe from three angles and the widest point (Kuth et al. 2025, Fig. 5a); the tip is at (0, 1)
static LeafShape makeLeafShape(float alphaDeg,
                               float betaDeg,
                               float gammaDeg,
                               vec2 v4,
                               int lobes,
                               float lobeAngleDeg,
                               float lobeFalloff,
                               float strandAngleDeg,
                               float strandSpacing,
                               float strandOffset,
                               float strandCurvature,
                               float midribWidth,
                               float strandWidth,
                               bool needles) {
  auto dir = [](float deg) { return vec2(sinf(glm::radians(deg)), cosf(glm::radians(deg))); };
  const vec2 v0(0.0f, 0.0f);
  const vec2 v8(0.0f, 1.0f);
  const float lLow = glm::length(v4 - v0) * 0.5f;
  const float lUp = glm::length(v8 - v4) * 0.5f;
  const vec2 v1 = v0 + 0.5f * lLow * dir(alphaDeg);
  const vec2 v3 = v4 - 0.5f * lLow * dir(betaDeg);
  const vec2 v5 = v4 + 0.5f * lUp * dir(betaDeg);
  const vec2 v7 = v8 + 0.5f * lUp * vec2(sinf(glm::radians(gammaDeg)), -cosf(glm::radians(gammaDeg)));

  LeafShape s = {
      .v = {v0, v1, 0.5f * (v1 + v3), v3, v4, v5, 0.5f * (v5 + v7), v7, v8, vec2(midribWidth, strandWidth)},
      .lobe = vec4(float(lobes), glm::radians(lobeAngleDeg), lobeFalloff, needles ? 1.0f : 0.0f),
      .strand = vec4(glm::radians(strandAngleDeg), strandSpacing, strandOffset, strandCurvature),
  };

  // bounding quad of all lobes (the curves lie inside the convex hull of their control points)
  vec2 bbMin(1e6f), bbMax(-1e6f);
  for (int i = 0; i < lobes; i++) {
    const float k = float(i) - 0.5f * float(lobes - 1);
    const float ang = k * glm::radians(lobeAngleDeg);
    const float scale = powf(lobeFalloff, fabsf(k));
    const float c = cosf(ang), sn = sinf(ang);
    for (int j = 0; j != 9; j++) {
      for (float sx : {-1.0f, 1.0f}) {
        const vec2 p = vec2(s.v[j].x * sx, s.v[j].y) * scale;
        const vec2 r(c * p.x - sn * p.y, sn * p.x + c * p.y);
        bbMin = glm::min(bbMin, r);
        bbMax = glm::max(bbMax, r);
      }
    }
  }
  s.bbox = vec4(bbMin - vec2(0.03f), bbMax + vec2(0.03f));
  return s;
}

static std::vector<LeafShape> makeLeafShapes() {
  std::vector<LeafShape> shapes(LeafShape_Count);
  // clang-format off
  //                                           alpha  beta  gamma  widest point               lobes angle falloff  strand: angle spacing offset curv midrib side  needles
  shapes[LeafShape_Oak]     = makeLeafShape(40.0f,  5.0f, 55.0f, vec2(0.30f, 0.58f),       1,  0.0f, 1.0f,    55.0f, 0.13f, 0.10f, 1.4f, 0.012f, 0.005f, false);
  shapes[LeafShape_Maple]   = makeLeafShape(60.0f, -5.0f, 25.0f, vec2(0.21f, 0.45f),       5, 36.0f, 0.72f,   50.0f, 0.16f, 0.12f, 1.3f, 0.012f, 0.005f, false);
  shapes[LeafShape_Birch]   = makeLeafShape(85.0f,-15.0f, 20.0f, vec2(0.38f, 0.30f),       1,  0.0f, 1.0f,    50.0f, 0.12f, 0.08f, 1.2f, 0.012f, 0.005f, false);
  shapes[LeafShape_Needles] = makeLeafShape(88.0f,  0.0f, 70.0f, vec2(0.17f, 0.45f),       1,  0.0f, 1.0f,    62.0f, 0.028f, 0.03f, 1.0f, 0.025f, 0.012f, true);
  shapes[LeafShape_Apple]   = makeLeafShape(55.0f,  0.0f, 35.0f, vec2(0.30f, 0.48f),       1,  0.0f, 1.0f,    55.0f, 0.12f, 0.10f, 1.4f, 0.012f, 0.005f, false);
  shapes[LeafShape_Blossom] = makeLeafShape(25.0f,  5.0f, 80.0f, vec2(0.32f, 0.55f),       5, 72.0f, 1.0f,    50.0f, 0.30f, 0.20f, 1.5f, 0.008f, 0.003f, false);
  // clang-format on
  shapes[LeafShape_Fruit] = LeafShape{.bbox = vec4(-1.0f, -1.0f, 1.0f, 1.0f), .lobe = vec4(1.0f, 0.0f, 1.0f, 0.0f)};
  return shapes;
}

// Weber-Penn crown shapes: ratio = 1 at the crown base, 0 at the top
static float shapeRatio(int shape, float r) {
  r = glm::clamp(r, 0.0f, 1.0f);
  switch (shape) {
  case 0: // conical
    return 0.2f + 0.8f * r;
  case 1: // spherical
    return 0.2f + 0.8f * sinf(float(M_PI) * r);
  case 2: // hemispherical
    return 0.2f + 0.8f * sinf(0.5f * float(M_PI) * r);
  case 3: // cylindrical
    return 1.0f;
  case 4: // tapered cylindrical
    return 0.5f + 0.5f * r;
  case 5: // flame
    return r <= 0.7f ? r / 0.7f : (1.0f - r) / 0.3f;
  case 6: // inverse conical
    return 1.0f - 0.8f * r;
  case 7: // tend flame
  default:
    return r <= 0.7f ? 0.5f + 0.5f * r / 0.7f : 0.5f + 0.5f * (1.0f - r) / 0.3f;
  }
}

static vec3 rotateAround(const vec3& v, const vec3& axis, float angle) {
  const float c = cosf(angle), s = sinf(angle);
  return v * c + glm::cross(axis, v) * s + axis * glm::dot(axis, v) * (1.0f - c);
}

static vec3 anyPerpendicular(const vec3& n) {
  return glm::normalize(glm::cross(n, fabsf(n.y) < 0.9f ? vec3(0, 1, 0) : vec3(1, 0, 0)));
}

static vec3 orthonormalize(const vec3& v, const vec3& n) {
  const vec3 r = v - n * glm::dot(v, n);
  const float len = glm::length(r);
  return len > 1e-4f ? r / len : anyPerpendicular(n);
}

// rotate 'v' towards 'target' by at most 'angle' radians (negative angles rotate away)
static vec3 rotateTowards(const vec3& v, const vec3& target, float angle) {
  const vec3 axis = glm::cross(v, target);
  const float len = glm::length(axis);
  if (len < 1e-4f)
    return v;
  const float maxAngle = acosf(glm::clamp(glm::dot(v, target), -1.0f, 1.0f));
  return glm::normalize(rotateAround(v, axis / len, std::min(angle, maxAngle)));
}

static vec3 hermite(const vec3& p0, const vec3& t0, const vec3& p1, const vec3& t1, float u) {
  const float u2 = u * u, u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * t0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * t1;
}

static vec3 hermiteTangent(const vec3& p0, const vec3& t0, const vec3& p1, const vec3& t1, float u) {
  const float u2 = u * u;
  return (6 * u2 - 6 * u) * p0 + (3 * u2 - 4 * u + 1) * t0 + (6 * u - 6 * u2) * p1 + (3 * u2 - 2 * u) * t1;
}

// segment references are encoded as (level << 28 | index within level) during generation and remapped at the end
static uint32_t encodeSegment(int level, size_t index) {
  return (uint32_t(level) << 28) | uint32_t(index);
}

// Weber-Penn tree generator (Weber & Penn 1995) with the extensions of Kuth et al. 2025
class TreeBuilder {
 public:
  TreeBuilder(const Species& sp,
              uint32_t treeIndex,
              std::mt19937& rng,
              std::vector<TreeSegment> (&segments)[kMaxStemLevels],
              std::vector<TreeLeaf>& leaves)
  : sp_(sp), treeIndex_(treeIndex), rng_(rng), segments_(segments), leaves_(leaves) {}

  float build(const vec3& base) {
    const float height = std::max(sp_.scale + rndS() * sp_.scaleV, 1.0f);
    const vec3 dir = glm::normalize(vec3(rndS() * 0.04f, 1.0f, rndS() * 0.04f));
    growStem({
        .level = 0,
        .pos = base,
        .dir = dir,
        .right = anyPerpendicular(dir),
        .length = height,
        .radius = sp_.ratio * height,
    });
    return height;
  }

 private:
  struct StemStart {
    int level = 0;
    vec3 pos, dir, right;
    float length = 1.0f;
    float radius = 0.1f;
    uint32_t parent = kNoParent;
    float attachT = 0.0f;
    int firstSub = 0; // clones continue a stem from the middle
    float arc = 0.0f;
    float lengthNorm = 1.0f; // stem length relative to the maximum for its level
    float density = 1.0f; // children density (reduced for clones)
    vec3 cloneTarget = vec3(0.0f);
    float cloneCorrection = 0.0f; // radians per sub-segment that bend a clone back
  };

  float rnd01() { return dist01_(rng_); }
  float rndS() { return dist01_(rng_) * 2.0f - 1.0f; }

  float radiusAt(const StemStart& st, float z) const {
    float r = st.radius * (1.0f - sp_.lv[st.level].taper * z);
    if (st.level == 0) {
      // Weber-Penn trunk flare
      const float y = std::max(0.0f, 1.0f - 8.0f * z);
      r *= 1.0f + sp_.flare * (powf(100.0f, y) - 1.0f) / 100.0f;
    }
    return std::max(r, kMinStemRadius);
  }

  // phyllotaxis: accumulated rotation around the parent; negative rotations produce opposite pairs
  float nextRotation(float rotate, float rotateV, float& acc, int& counter) {
    float angle;
    if (rotate < 0.0f) {
      if (counter % 2 == 0)
        acc += -rotate;
      angle = acc + (counter % 2) * 180.0f;
    } else {
      acc += rotate;
      angle = acc;
    }
    counter++;
    return glm::radians(angle + rndS() * rotateV);
  }

  void growStem(const StemStart& st) {
    const StemLevelParams& L = sp_.lv[st.level];
    const int res = L.curveRes;
    const float segLen = st.length / float(res);
    const int baseSplitSub = std::max(1, (int)lroundf(sp_.baseSize * res));

    // 1. trajectory: bend each sub-segment (curve, curve back, random), upward attraction, clone correction
    std::vector<vec3> nodes = {st.pos};
    std::vector<vec3> dirs;
    vec3 dir = st.dir;
    vec3 right = orthonormalize(st.right, dir);
    int numClones = 0;
    const int half = (res + 1) / 2;
    for (int i = st.firstSub; i < res; i++) {
      float curveDeg = (L.curveBack == 0.0f) ? L.curve / res
                                              : (i < half ? L.curve / half : L.curveBack / std::max(1, res - half));
      curveDeg += rndS() * L.curveV / res;
      dir = glm::normalize(rotateAround(dir, right, glm::radians(curveDeg)));
      right = glm::normalize(rotateAround(right, dir, rndS() * 0.25f));
      if (st.level >= 2 && sp_.attractionUp != 0.0f) {
        const float declination = acosf(glm::clamp(dir.y, -1.0f, 1.0f));
        const float angle = sp_.attractionUp * declination / res;
        if (angle > 0.0f || dir.y > -0.9f)
          dir = rotateTowards(dir, vec3(0, 1, 0), angle);
      }
      if (st.cloneCorrection > 0.0f)
        dir = rotateTowards(dir, st.cloneTarget, st.cloneCorrection);
      right = orthonormalize(right, dir);
      nodes.push_back(nodes.back() + dir * segLen);
      dirs.push_back(dir);
      if (i < res - 1) {
        if (st.level == 0 && sp_.baseSplits > 0 && i + 1 == baseSplitSub)
          numClones = sp_.baseSplits;
        else if (L.segSplits > 0.0f && rnd01() < L.segSplits)
          numClones = 1;
        if (numClones)
          break;
      }
    }
    const int numSubs = (int)dirs.size();

    // 2. ring transforms: Hermite tangents and parallel-transported reference directions (no cracks between rings)
    std::vector<vec3> tangents(numSubs + 1);
    std::vector<vec3> frames(numSubs + 1);
    tangents[0] = glm::normalize(st.dir + dirs[0]);
    for (int k = 1; k < numSubs; k++)
      tangents[k] = glm::normalize(dirs[k - 1] + dirs[k]);
    tangents[numSubs] = dirs.back();
    frames[0] = orthonormalize(st.right, tangents[0]);
    for (int k = 0; k < numSubs; k++)
      frames[k + 1] = orthonormalize(frames[k], tangents[k + 1]);

    // 3. emit segments
    std::vector<uint32_t> segIds(numSubs);
    uint32_t prev = st.parent;
    for (int k = 0; k < numSubs; k++) {
      const int i = st.firstSub + k;
      const float arc0 = st.arc + float(k) * segLen;
      auto& out = segments_[st.level];
      segIds[k] = encodeSegment(st.level, out.size());
      out.push_back({
          .p0 = nodes[k],
          .r0 = radiusAt(st, float(i) / res),
          .p1 = nodes[k + 1],
          .r1 = radiusAt(st, float(i + 1) / res),
          .t0 = tangents[k] * segLen,
          .parent = prev,
          .t1 = tangents[k + 1] * segLen,
          .tree = treeIndex_,
          .n0 = frames[k],
          .stemLength = st.length,
          .n1 = frames[k + 1],
          .level = float(st.level),
          .arc0 = arc0,
          .arc1 = arc0 + segLen,
          .attachT = k == 0 ? st.attachT : 1.0f,
          .stemRadius = st.radius,
          .ao0 = 1.0f,
          .ao1 = 1.0f,
          .seed = rnd01(),
      });
      prev = segIds[k];
    }

    // 4. children (next stem level) or leaves (last stem level) along every sub-segment
    const bool lastLevel = st.level == sp_.levels - 1;
    float carry = rnd01();
    float rotAcc = rnd01() * 360.0f;
    int counter = 0;
    for (int k = 0; k < numSubs; k++) {
      const int i = st.firstSub + k;
      const float z0 = float(i) / res;
      const float z1 = float(i + 1) / res;
      float tStart = 0.0f;
      float density;
      if (lastLevel) {
        if (z1 <= 0.15f)
          continue;
        density = float(sp_.leavesPerStem) * (0.2f + 0.8f * st.lengthNorm) / res;
      } else if (st.level == 0) {
        if (z1 <= sp_.baseSize)
          continue;
        tStart = std::max(0.0f, (sp_.baseSize - z0) * res);
        density = float(sp_.lv[1].branches) / (res * (1.0f - sp_.baseSize)) * (1.0f - tStart);
      } else {
        density = float(sp_.lv[st.level + 1].branches) * (0.2f + 0.8f * st.lengthNorm) / res;
      }
      carry += density * st.density;
      const int n = (int)carry;
      carry -= float(n);

      const vec3 t0 = tangents[k] * segLen;
      const vec3 t1 = tangents[k + 1] * segLen;
      for (int c = 0; c < n; c++) {
        const float t = glm::mix(tStart, 1.0f, glm::clamp((float(c) + 0.5f + rndS() * 0.35f) / float(n), 0.02f, 0.98f));
        const float z = (float(i) + t) / res;
        const vec3 p = hermite(nodes[k], t0, nodes[k + 1], t1, t);
        const vec3 pd = glm::normalize(hermiteTangent(nodes[k], t0, nodes[k + 1], t1, t));
        const vec3 frame = orthonormalize(glm::mix(frames[k], frames[k + 1], t), pd);
        const float rHere = radiusAt(st, z);

        if (lastLevel) {
          const float angle = nextRotation(sp_.leafRotate, 15.0f, rotAcc, counter);
          const vec3 radial = rotateAround(frame, pd, angle);
          const float down = glm::radians(sp_.leafDownAngle + rndS() * 10.0f);
          addLeaf(p + radial * rHere, glm::normalize(cosf(down) * pd + sinf(down) * radial), radial, segIds[k], t);
          continue;
        }

        const int childLevel = st.level + 1;
        const StemLevelParams& C = sp_.lv[childLevel];
        const float offset = z * st.length;
        float childLength, maxLength;
        float ratioPos = 0.0f;
        if (st.level == 0) {
          ratioPos = (st.length - offset) / (st.length * (1.0f - sp_.baseSize));
          maxLength = st.length * C.length;
          childLength = maxLength * (1.0f + rndS() * C.lengthV) * shapeRatio(sp_.shape, ratioPos);
        } else {
          maxLength = C.length * st.length;
          childLength = C.length * (1.0f + rndS() * C.lengthV) * (st.length - 0.6f * offset);
        }
        if (childLength < 0.03f)
          continue;

        const float angle = nextRotation(C.rotate, C.rotateV, rotAcc, counter);
        const vec3 radial = rotateAround(frame, pd, angle);
        // Weber-Penn: a negative variation makes the down angle depend on the position along the trunk
        const float downDeg = (st.level == 0 && C.downAngleV < 0.0f)
                                  ? C.downAngle + C.downAngleV * (1.0f - 2.0f * shapeRatio(0, ratioPos))
                                  : C.downAngle + rndS() * C.downAngleV;
        const float down = glm::radians(downDeg);
        const vec3 childDir = glm::normalize(cosf(down) * pd + sinf(down) * radial);
        const float childRadius = std::max(std::min(st.radius * powf(childLength / st.length, sp_.ratioPower), rHere * 0.9f),
                                           kMinStemRadius);
        growStem({
            .level = childLevel,
            .pos = p,
            .dir = childDir,
            .right = orthonormalize(glm::cross(childDir, pd), childDir),
            .length = childLength,
            .radius = childRadius,
            .parent = segIds[k],
            .attachT = t,
            .lengthNorm = glm::clamp(childLength / maxLength, 0.0f, 1.2f),
        });
      }
    }

    if (numClones == 0) {
      // terminal leaf at the tip of the twig
      if (lastLevel)
        addLeaf(nodes.back(), dirs.back(), frames.back(), segIds.back(), 1.0f);
      return;
    }

    // 5. clones: split the stem, rotate the clones apart and bend them back over the remaining sub-segments
    const int nextSub = st.firstSub + numSubs;
    const int remaining = res - nextSub;
    const float splitAngle = glm::radians(st.level == 0 ? 25.0f + rndS() * 5.0f : L.splitAngle + rndS() * 8.0f);
    const float spin = rnd01() * 6.2831853f;
    const int numStems = numClones + 1;
    const vec3 endDir = dirs.back();
    for (int c = 0; c < numStems; c++) {
      const vec3 away = rotateAround(frames.back(), endDir, spin + 6.2831853f * float(c) / float(numStems));
      const vec3 cloneDir = glm::normalize(cosf(splitAngle) * endDir + sinf(splitAngle) * away);
      StemStart clone = st;
      clone.pos = nodes.back();
      clone.dir = cloneDir;
      clone.right = orthonormalize(frames.back(), cloneDir);
      clone.radius = st.radius / sqrtf(float(numStems)) * 1.15f;
      clone.parent = segIds.back();
      clone.attachT = 1.0f;
      clone.firstSub = nextSub;
      clone.arc = st.arc + float(numSubs) * segLen;
      clone.density = std::min(1.0f, st.density * 1.5f / float(numStems));
      clone.cloneTarget = st.level == 0 ? vec3(0, 1, 0) : endDir;
      clone.cloneCorrection = splitAngle * 0.5f / float(std::max(remaining, 1));
      growStem(clone);
    }
  }

  void addLeaf(const vec3& p, const vec3& dir, const vec3& radial, uint32_t segment, float t) {
    const vec3 up(0.0f, 1.0f, 0.0f);
    // leaves turn their blades towards the sky, needle shoots surround the twig
    vec3 normal = orthonormalize(up, dir);
    normal = rotateAround(normal, dir, rndS() * (sp_.leafShape == LeafShape_Needles ? 1.6f : 0.6f));
    leaves_.push_back({
        .pos = p,
        .size = sp_.leafScale * (1.0f + rndS() * sp_.leafScaleV),
        .dir = dir,
        .segment = segment,
        .normal = normal,
        .segT = t,
        .rnd = rnd01(),
        .shape = sp_.leafShape,
        .ao = 1.0f,
        .kind = LeafKind_Leaf,
    });
    if (sp_.blossoms > 0.0f && rnd01() < sp_.blossoms) {
      // blossom facing outwards and up; a fraction of the blossoms turns into fruits
      const vec3 facing = glm::normalize(radial * 0.6f + up * 0.8f);
      leaves_.push_back({
          .pos = p + facing * 0.01f,
          .size = sp_.leafScale * 0.45f,
          .dir = anyPerpendicular(facing),
          .segment = segment,
          .normal = facing,
          .segT = t,
          .rnd = rnd01(),
          .shape = LeafShape_Blossom,
          .ao = 1.0f,
          .kind = LeafKind_Blossom,
      });
      if (rnd01() < sp_.fruits) {
        const float radius = 0.032f * (1.0f + rndS() * 0.15f);
        leaves_.push_back({
            .pos = p - up * (radius + 0.02f),
            .size = radius,
            .dir = dir,
            .segment = segment,
            .normal = normal,
            .segT = t,
            .rnd = rnd01(),
            .shape = LeafShape_Fruit,
            .ao = 1.0f,
            .kind = LeafKind_Fruit,
        });
      }
    }
  }

  const Species& sp_;
  uint32_t treeIndex_;
  std::mt19937& rng_;
  std::vector<TreeSegment> (&segments_)[kMaxStemLevels];
  std::vector<TreeLeaf>& leaves_;
  std::uniform_real_distribution<float> dist01_{0.0f, 1.0f};
};

// canopy occlusion: elements deep inside the crown receive less skylight
static void computeCanopyAO(std::vector<TreeSegment> (&segments)[kMaxStemLevels],
                            const size_t (&segStart)[kMaxStemLevels],
                            std::vector<TreeLeaf>& leaves,
                            size_t leafStart) {
  vec3 center(0.0f);
  uint32_t count = 0;
  for (size_t i = leafStart; i < leaves.size(); i++) {
    center += leaves[i].pos;
    count++;
  }
  if (!count)
    return;
  center /= float(count);
  float sumSq = 0.0f;
  for (size_t i = leafStart; i < leaves.size(); i++) {
    const vec3 d = leaves[i].pos - center;
    sumSq += glm::dot(d, d);
  }
  const float crownRadius = std::max(sqrtf(sumSq / float(count)), 0.1f);
  auto ao = [&](const vec3& p) {
    const float d = glm::length(p - center) / crownRadius;
    const float upper = glm::clamp((p.y - center.y) / crownRadius * 0.5f + 0.5f, 0.0f, 1.0f);
    return glm::mix(0.45f, 1.0f, glm::smoothstep(0.1f, 1.1f, d)) * glm::mix(0.85f, 1.0f, upper);
  };
  for (size_t i = leafStart; i < leaves.size(); i++)
    leaves[i].ao = ao(leaves[i].pos);
  for (uint32_t l = 0; l != kMaxStemLevels; l++) {
    for (size_t i = segStart[l]; i < segments[l].size(); i++) {
      segments[l][i].ao0 = ao(segments[l][i].p0);
      segments[l][i].ao1 = ao(segments[l][i].p1);
    }
  }
}

float terrainHeightCPP(float px, float pz) {
  return 0.45f * sinf(px * 0.25f) * sinf(pz * 0.20f)
       + 0.25f * sinf(px * 0.55f + 1.3f) * sinf(pz * 0.45f + 2.1f)
       + 0.12f * sinf(px * 1.1f + 3.7f) * cosf(pz * 0.9f + 0.8f)
       + 0.06f * cosf(px * 2.3f + 0.5f) * sinf(pz * 1.8f + 1.5f);
}

// snow cover as a function of the season [0..4)
static float snowFromSeason(float s) {
  return std::max(1.0f - glm::smoothstep(0.35f, 0.8f, s), glm::smoothstep(3.75f, 3.98f, s));
}

static const char* seasonName(float s) {
  const char* names[] = {"Winter", "Spring", "Summer", "Fall"};
  return names[std::clamp(int(s + 0.5f) % 4, 0, 3)];
}

VULKAN_APP_MAIN {
  const VulkanAppConfig cfg{
      .width = -90,
      .height = -90,
      .resizable = true,
      .initialCameraPos = vec3(0.0f, 2.2f, 11.0f),
      .initialCameraTarget = vec3(0.0f, 2.0f, 0.0f),
  };
  VULKAN_APP_DECLARE(app, cfg);

  lvk::IContext* ctx = app.ctx_.get();

  // Generate blade data with 3 grass types for meadow-like variety
  std::vector<GrassBlade> blades(kNumBlades);
  {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> distPos(-kFieldSize, kFieldSize);
    std::uniform_real_distribution<float> distLean(-1.0f, 1.0f);
    std::uniform_real_distribution<float> distPhase(0.0f, 6.2831853f);
    std::uniform_real_distribution<float> distColor(0.0f, 1.0f);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

    // Type A: short grass (45%) — thin blades, stiff, slight droop
    std::uniform_real_distribution<float> distHeightA(0.12f, 0.30f);
    std::uniform_real_distribution<float> distWidthA(0.010f, 0.022f);
    std::uniform_real_distribution<float> distStiffA(1.5f, 3.0f);
    std::uniform_real_distribution<float> distCurvA(0.03f, 0.12f);

    // Type B: medium grass (35%) — moderate height, slender
    std::uniform_real_distribution<float> distHeightB(0.30f, 0.60f);
    std::uniform_real_distribution<float> distWidthB(0.008f, 0.018f);
    std::uniform_real_distribution<float> distStiffB(0.8f, 1.8f);
    std::uniform_real_distribution<float> distCurvB(0.08f, 0.22f);

    // Type C: tall grass (20%) — thin, flexible, graceful droop
    std::uniform_real_distribution<float> distHeightC(0.55f, 1.00f);
    std::uniform_real_distribution<float> distWidthC(0.006f, 0.014f);
    std::uniform_real_distribution<float> distStiffC(0.4f, 1.0f);
    std::uniform_real_distribution<float> distCurvC(0.15f, 0.40f);

    for (uint32_t i = 0; i < kNumBlades; i++) {
      const float typeRoll = dist01(rng);
      float h, w, stiff, curv;
      if (typeRoll < 0.45f) {
        h = distHeightA(rng); w = distWidthA(rng); stiff = distStiffA(rng); curv = distCurvA(rng);
      } else if (typeRoll < 0.80f) {
        h = distHeightB(rng); w = distWidthB(rng); stiff = distStiffB(rng); curv = distCurvB(rng);
      } else {
        h = distHeightC(rng); w = distWidthC(rng); stiff = distStiffC(rng); curv = distCurvC(rng);
      }
      blades[i] = {
          .posX = distPos(rng),
          .posZ = distPos(rng),
          .height = h,
          .width = w,
          .lean = distLean(rng),
          .phase = distPhase(rng),
          .stiffness = stiff,
          .colorVariation = distColor(rng),
          .curvature = curv,
      };
    }
  }

  lvk::Holder<lvk::BufferHandle> bufBlades = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = blades.size() * sizeof(GrassBlade),
      .data = blades.data(),
      .debugName = "Buffer: blade data",
  });

  // Generate trees
  std::vector<TreeSegment> treeSegments;
  std::vector<TreeLeaf> treeLeaves;
  std::vector<TreeInfo> treeInfos;
  uint32_t levelOffset[kMaxStemLevels] = {};
  uint32_t levelCount[kMaxStemLevels] = {};
  uint32_t speciesCount[Species_Count] = {};
  {
    std::mt19937 treeRng(123);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
    std::uniform_real_distribution<float> distTree(-kFieldSize + 1.5f, kFieldSize - 1.5f);

    Species species[Species_Count];
    for (int i = 0; i != Species_Count; i++)
      species[i] = makeSpecies(SpeciesId(i));
    const float speciesWeights[Species_Count] = {0.25f, 0.2f, 0.2f, 0.2f, 0.15f};

    // place trees with minimum spacing, keeping a clearing in front of the initial camera
    std::vector<vec3> positions;
    for (int attempt = 0; positions.size() < kNumTrees && attempt < 100000; attempt++) {
      const vec3 candidate(distTree(treeRng), 0.0f, distTree(treeRng));
      if (glm::length(vec2(candidate.x, candidate.z - 3.0f)) < 6.5f)
        continue;
      bool tooClose = false;
      for (const vec3& p : positions) {
        const float dx = candidate.x - p.x, dz = candidate.z - p.z;
        if (dx * dx + dz * dz < 3.2f * 3.2f) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose)
        positions.push_back(candidate);
    }

    std::vector<TreeSegment> segmentsByLevel[kMaxStemLevels];
    for (uint32_t t = 0; t != positions.size(); t++) {
      float roll = dist01(treeRng);
      int id = 0;
      while (id < Species_Count - 1 && roll >= speciesWeights[id]) {
        roll -= speciesWeights[id];
        id++;
      }
      const Species& sp = species[id];
      speciesCount[id]++;

      vec3 base = positions[t];
      base.y = terrainHeightCPP(base.x, base.z) - 0.15f; // sink the trunk into the ground

      size_t segStart[kMaxStemLevels];
      for (uint32_t l = 0; l != kMaxStemLevels; l++)
        segStart[l] = segmentsByLevel[l].size();
      const size_t leafStart = treeLeaves.size();

      TreeBuilder builder(sp, t, treeRng, segmentsByLevel, treeLeaves);
      const float height = builder.build(base);
      computeCanopyAO(segmentsByLevel, segStart, treeLeaves, leafStart);

      treeInfos.push_back({
          .base = vec4(base, float(id)),
          .params = vec4((dist01(treeRng) - 0.5f) * 0.25f, sp.evergreen ? 1.0f : 0.0f, float(sp.lobes), sp.lobeDepth),
          .extra = vec4(height, 0.0f, 0.0f, 0.0f),
      });
    }

    // concatenate stem levels (one draw call per level) and remap the encoded segment references
    for (uint32_t l = 0; l != kMaxStemLevels; l++) {
      levelOffset[l] = (uint32_t)treeSegments.size();
      levelCount[l] = (uint32_t)segmentsByLevel[l].size();
      treeSegments.insert(treeSegments.end(), segmentsByLevel[l].begin(), segmentsByLevel[l].end());
    }
    auto remap = [&levelOffset](uint32_t encoded) {
      return encoded == kNoParent ? kNoParent : levelOffset[encoded >> 28] + (encoded & 0x0FFFFFFFu);
    };
    for (TreeSegment& s : treeSegments)
      s.parent = remap(s.parent);
    for (TreeLeaf& l : treeLeaves)
      l.segment = remap(l.segment);
  }
  const uint32_t totalSegments = (uint32_t)treeSegments.size();
  const uint32_t totalLeaves = (uint32_t)treeLeaves.size();
  const std::vector<LeafShape> leafShapes = makeLeafShapes();

  LLOGL("Trees: %u, stem segments: %u, leaves/blossoms/fruits: %u\n", (uint32_t)treeInfos.size(), totalSegments, totalLeaves);

  lvk::Holder<lvk::BufferHandle> bufTreeSegments = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = treeSegments.size() * sizeof(TreeSegment),
      .data = treeSegments.data(),
      .debugName = "Buffer: tree segments",
  });

  lvk::Holder<lvk::BufferHandle> bufSegmentAnims = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = treeSegments.size() * sizeof(SegmentAnim),
      .debugName = "Buffer: tree segment animation",
  });

  lvk::Holder<lvk::BufferHandle> bufTreeInfos = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = treeInfos.size() * sizeof(TreeInfo),
      .data = treeInfos.data(),
      .debugName = "Buffer: tree infos",
  });

  lvk::Holder<lvk::BufferHandle> bufLeaves = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = treeLeaves.size() * sizeof(TreeLeaf),
      .data = treeLeaves.data(),
      .debugName = "Buffer: tree leaves",
  });

  lvk::Holder<lvk::BufferHandle> bufLeafShapes = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = leafShapes.size() * sizeof(LeafShape),
      .data = leafShapes.data(),
      .debugName = "Buffer: leaf shapes",
  });

  lvk::Holder<lvk::BufferHandle> bufPerFrame = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(PerFrame),
      .debugName = "Buffer: per frame",
  });

  // Wind displacement texture (256x256 RGBA16F storage image)
  lvk::Holder<lvk::TextureHandle> windTexture = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_RGBA_F16,
      .dimensions = {kWindTexSize, kWindTexSize},
      .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
      .debugName = "Texture: wind",
  });

  lvk::Holder<lvk::SamplerHandle> windSampler = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Repeat,
      .wrapV = lvk::SamplerWrap_Repeat,
      .debugName = "Sampler: wind",
  });

  // Shadow map resources
  lvk::Holder<lvk::TextureHandle> shadowMap = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_UN16,
      .dimensions = {kShadowMapSize, kShadowMapSize},
      .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
      .numMipLevels = 1,
      .debugName = "Texture: shadow map",
  });

  lvk::Holder<lvk::SamplerHandle> shadowSampler = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .depthCompareOp = lvk::CompareOp_LessEqual,
      .depthCompareEnabled = true,
      .debugName = "Sampler: shadow",
  });

  lvk::Holder<lvk::BufferHandle> bufPerFrameShadow = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(PerFrame),
      .debugName = "Buffer: per frame (shadow)",
  });

  // SSAO resources: clamp sampler for depth texture reading
  lvk::Holder<lvk::SamplerHandle> ssaoSampler = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: SSAO clamp",
  });

  // 1x1 white texture used as SSAO fallback when disabled
  const uint16_t whitePixel[] = {0x3C00, 0x3C00, 0x3C00, 0x3C00}; // fp16 1.0
  lvk::Holder<lvk::TextureHandle> whiteTex = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_RGBA_F16,
      .dimensions = {1, 1},
      .usage = lvk::TextureUsageBits_Sampled,
      .numMipLevels = 1,
      .data = whitePixel,
      .debugName = "Texture: white 1x1",
  });

  // Inject shared GLSL snippets into %PLACEHOLDER%s
  auto buildShader = [](const char* src) -> std::string {
    const std::pair<const char*, const char*> snippets[] = {
        {"%PER_FRAME%", codePerFrame},
        {"%TERRAIN_FUNC%", codeTerrainFunc},
        {"%SHADOW_FUNC%", codeShadowFunc},
        {"%WIND_FUNC%", codeWindFunc},
        {"%NOISE_FUNC%", codeNoiseFunc},
        {"%TREE_COMMON%", codeTreeCommon},
        {"%LEAF_SHAPE%", codeLeafShape},
    };
    std::string s(src);
    for (const auto& [placeholder, code] : snippets) {
      const size_t pos = s.find(placeholder);
      if (pos != std::string::npos)
        s.replace(pos, strlen(placeholder), code);
    }
    return s;
  };
  auto createShader = [&](const char* src, lvk::ShaderStage stage, const char* debugName) {
    const std::string code = buildShader(src);
    return ctx->createShaderModule({code.c_str(), stage, debugName});
  };

  // Shader modules
  lvk::Holder<lvk::ShaderModuleHandle> smWindComp = createShader(codeWindCompute, lvk::Stage_Comp, "Shader Module: wind compute");
  lvk::Holder<lvk::ShaderModuleHandle> smGroundVert = createShader(codeGroundVS, lvk::Stage_Vert, "Shader Module: ground (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smGroundFrag = createShader(codeGroundFS, lvk::Stage_Frag, "Shader Module: ground (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassVert = createShader(codeGrassVS, lvk::Stage_Vert, "Shader Module: grass (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassFrag = createShader(codeGrassFS, lvk::Stage_Frag, "Shader Module: grass (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smShadowGroundVert =
      createShader(codeShadowGroundVS, lvk::Stage_Vert, "Shader Module: shadow ground (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smShadowGrassVert =
      createShader(codeShadowGrassVS, lvk::Stage_Vert, "Shader Module: shadow grass (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smShadowFrag = createShader(codeShadowFS, lvk::Stage_Frag, "Shader Module: shadow (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smSSAOComp = createShader(codeSSAOCompute, lvk::Stage_Comp, "Shader Module: SSAO compute");
  lvk::Holder<lvk::ShaderModuleHandle> smSSAOBlurComp =
      createShader(codeSSAOBlurCompute, lvk::Stage_Comp, "Shader Module: SSAO blur compute");

  // Tree shader modules
  lvk::Holder<lvk::ShaderModuleHandle> smTreeAnimComp =
      createShader(codeTreeAnimCompute, lvk::Stage_Comp, "Shader Module: tree animation compute");
  lvk::Holder<lvk::ShaderModuleHandle> smStemVert = createShader(codeStemVS, lvk::Stage_Vert, "Shader Module: stem (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smStemFrag = createShader(codeStemFS, lvk::Stage_Frag, "Shader Module: stem (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafVert = createShader(codeLeafVS, lvk::Stage_Vert, "Shader Module: leaf (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafFrag = createShader(codeLeafFS, lvk::Stage_Frag, "Shader Module: leaf (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafShadowFrag =
      createShader(codeLeafShadowFS, lvk::Stage_Frag, "Shader Module: leaf shadow (frag)");

  // Pipelines
  lvk::Holder<lvk::ComputePipelineHandle> pipelineWind = ctx->createComputePipeline({
      .smComp = smWindComp,
      .debugName = "Pipeline: wind compute",
  });

  lvk::Holder<lvk::ComputePipelineHandle> pipelineTreeAnim = ctx->createComputePipeline({
      .smComp = smTreeAnimComp,
      .debugName = "Pipeline: tree animation compute",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineGround = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smGroundVert,
      .smFrag = smGroundFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: ground",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineGrass = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smGrassVert,
      .smFrag = smGrassFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: grass",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowGround = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smShadowGroundVert,
      .smFrag = smShadowFrag,
      .depthFormat = lvk::Format_Z_UN16,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow ground",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowGrass = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smShadowGrassVert,
      .smFrag = smShadowFrag,
      .depthFormat = lvk::Format_Z_UN16,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow grass",
  });

  // Depth prepass pipelines (1x, for SSAO depth input — reuse shadow shader modules)
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthGround = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smShadowGroundVert,
      .smFrag = smShadowFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: depth prepass ground",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthGrass = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smShadowGrassVert,
      .smFrag = smShadowFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: depth prepass grass",
  });

  // Tree pipelines: the same vertex shaders are used for the main, shadow and depth passes
  lvk::Holder<lvk::RenderPipelineHandle> pipelineStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smStemVert,
      .smFrag = smStemFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_Back,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: stem",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smLeafVert,
      .smFrag = smLeafFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .alphaToCoverage = true,
      .debugName = "Pipeline: leaf",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smStemVert,
      .smFrag = smShadowFrag,
      .depthFormat = lvk::Format_Z_UN16,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow stem",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smLeafVert,
      .smFrag = smLeafShadowFrag,
      .depthFormat = lvk::Format_Z_UN16,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow leaf",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smStemVert,
      .smFrag = smShadowFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_Back,
      .debugName = "Pipeline: depth prepass stem",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smLeafVert,
      .smFrag = smLeafShadowFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: depth prepass leaf",
  });

  // SSAO compute pipelines
  lvk::Holder<lvk::ComputePipelineHandle> pipelineSSAO = ctx->createComputePipeline({
      .smComp = smSSAOComp,
      .debugName = "Pipeline: SSAO",
  });

  lvk::Holder<lvk::ComputePipelineHandle> pipelineSSAOBlur = ctx->createComputePipeline({
      .smComp = smSSAOBlurComp,
      .debugName = "Pipeline: SSAO blur",
  });

  // Light/shadow constants
  const mat4 scaleBias = mat4(0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0.5, 0.5, 0, 1);

  // ImGui parameters
  float windStrength = 0.5f;
  float windFrequency = 2.0f;
  float windSpeed = 1.5f;
  float gustStrength = 0.3f;
  float gustFrequency = 0.5f;
  float windAngle = 45.0f; // degrees
  float treeWind = 1.0f;
  float depthBias = -0.0001f;
  float sunElevation = 63.0f; // degrees from horizontal
  float sunAzimuth = 53.0f;   // degrees around Y axis
  bool showShadowMap = false;
  float ssaoRadius = 0.5f;
  float ssaoBias = 0.025f;
  float ssaoIntensity = 1.2f;
  bool ssaoEnabled = true;
  float season = 2.0f; // summer
  bool animateSeasons = false;
  float seasonSpeed = 0.1f; // seasons per second
  float leafLodDist = 22.0f;

  // MSAA textures (recreated on resize)
  lvk::Holder<lvk::TextureHandle> msaaColor;
  lvk::Holder<lvk::TextureHandle> msaaDepth;
  // SSAO textures (recreated on resize)
  lvk::Holder<lvk::TextureHandle> ssaoDepthPrepass;
  lvk::Holder<lvk::TextureHandle> ssaoRaw;
  lvk::Holder<lvk::TextureHandle> ssaoBlurred;
  uint32_t msaaWidth = 0, msaaHeight = 0;

  // Draws all stems (one instanced draw per stem level) and leaves with the given per-frame buffer
  auto drawTrees = [&](lvk::ICommandBuffer& buffer,
                       lvk::BufferHandle perFrameBuffer,
                       lvk::RenderPipelineHandle stemPipeline,
                       lvk::RenderPipelineHandle leafPipeline) {
    buffer.cmdBindRenderPipeline(stemPipeline);
    for (uint32_t l = 0; l != kMaxStemLevels; l++) {
      if (!levelCount[l])
        continue;
      const struct {
        uint64_t perFrame;
        uint64_t segs;
        uint64_t anims;
        uint64_t trees;
        uint32_t sides;
        uint32_t rings;
      } pc = {
          .perFrame = ctx->gpuAddress(perFrameBuffer),
          .segs = ctx->gpuAddress(bufTreeSegments),
          .anims = ctx->gpuAddress(bufSegmentAnims),
          .trees = ctx->gpuAddress(bufTreeInfos),
          .sides = kStemTessellation[l][0],
          .rings = kStemTessellation[l][1],
      };
      buffer.cmdPushConstants(pc);
      buffer.cmdDraw(pc.sides * pc.rings * 6, levelCount[l], 0, levelOffset[l]);
    }

    buffer.cmdBindRenderPipeline(leafPipeline);
    const struct {
      uint64_t perFrame;
      uint64_t segs;
      uint64_t anims;
      uint64_t trees;
      uint64_t leaves;
      uint64_t shapes;
    } pc = {
        .perFrame = ctx->gpuAddress(perFrameBuffer),
        .segs = ctx->gpuAddress(bufTreeSegments),
        .anims = ctx->gpuAddress(bufSegmentAnims),
        .trees = ctx->gpuAddress(bufTreeInfos),
        .leaves = ctx->gpuAddress(bufLeaves),
        .shapes = ctx->gpuAddress(bufLeafShapes),
    };
    buffer.cmdPushConstants(pc);
    buffer.cmdDraw(kLeafVerts, totalLeaves);
  };

  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    LVK_PROFILER_FUNCTION();

    const float aspectRatio = views[0].aspectRatio;
    const uint32_t width = views[0].scissorRect.width;
    const uint32_t height = views[0].scissorRect.height;

    // Recreate MSAA textures on resize
    if (msaaWidth != width || msaaHeight != height) {
      msaaWidth = width;
      msaaHeight = height;
      msaaColor = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = ctx->getSwapchainFormat(),
          .dimensions = {width, height},
          .numSamples = kMSAASamples,
          .usage = lvk::TextureUsageBits_Attachment,
          .numMipLevels = 1,
          .debugName = "Texture: MSAA color",
      });
      msaaDepth = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_Z_F32,
          .dimensions = {width, height},
          .numSamples = kMSAASamples,
          .usage = lvk::TextureUsageBits_Attachment,
          .numMipLevels = 1,
          .debugName = "Texture: MSAA depth",
      });
      // SSAO textures (1x resolution)
      ssaoDepthPrepass = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_Z_F32,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .numMipLevels = 1,
          .debugName = "Texture: SSAO depth prepass",
      });
      ssaoRaw = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_F16,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = "Texture: SSAO raw",
      });
      ssaoBlurred = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_F16,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = "Texture: SSAO blurred",
      });
    }

    const float fov = float(45.0f * (M_PI / 180.0f));
    const float currentTime = (float)glfwGetTime();

    if (animateSeasons)
      season = fmodf(season + deltaSeconds * seasonSpeed, 4.0f);
    const float snow = snowFromSeason(season);

    // Compute light direction from sun angles
    const float elevRad = glm::radians(sunElevation);
    const float aziRad = glm::radians(sunAzimuth);
    const vec3 lightDir = normalize(vec3(
        cosf(elevRad) * sinf(aziRad),
        sinf(elevRad),
        cosf(elevRad) * cosf(aziRad)));
    const mat4 lightView = glm::lookAt(lightDir * 40.0f, vec3(0), vec3(0, 1, 0));

    // Compute tight ortho frustum from scene AABB in light-view space
    const vec3 sceneMin(-kFieldSize, -1.0f, -kFieldSize);
    const vec3 sceneMax( kFieldSize,  9.0f,  kFieldSize);
    vec3 lMin(FLT_MAX), lMax(-FLT_MAX);
    for (int i = 0; i < 8; i++) {
      const vec3 corner(
          (i & 1) ? sceneMax.x : sceneMin.x,
          (i & 2) ? sceneMax.y : sceneMin.y,
          (i & 4) ? sceneMax.z : sceneMin.z);
      const vec3 lc = vec3(lightView * vec4(corner, 1.0f));
      lMin = glm::min(lMin, lc);
      lMax = glm::max(lMax, lc);
    }
    const float nearPlane = -lMax.z - 1.0f;
    const float farPlane = -lMin.z + 1.0f;
    mat4 lightProj = glm::ortho(lMin.x, lMax.x, lMin.y, lMax.y, nearPlane, farPlane);
    // Fix for Vulkan [0,1] depth range (GLM defaults to OpenGL [-1,1] which clips the near half of ortho frustums)
    lightProj[2][2] = -1.0f / (farPlane - nearPlane);
    lightProj[3][2] = -nearPlane / (farPlane - nearPlane);

    const mat4 projMatrix = glm::perspective(fov, aspectRatio, 0.1f, 200.0f);
    const vec3 cameraPos = app.camera_.getPosition();

    const PerFrame perFrame = {
        .proj = projMatrix,
        .view = app.camera_.getViewMatrix(),
        .light = scaleBias * lightProj * lightView,
        .cameraPos = vec4(cameraPos, float(height)),
        .lightDir = vec4(lightDir, depthBias),
        .time = currentTime,
        .windTex = windTexture.index(),
        .windSamp = windSampler.index(),
        .fieldSize = kFieldSize,
        .gridSize = kGridSize,
        .texShadow = shadowMap.index(),
        .sampShadow = shadowSampler.index(),
        .texSSAO = ssaoEnabled ? ssaoBlurred.index() : whiteTex.index(),
        .sampSSAO = ssaoSampler.index(),
        .season = season,
        .snow = snow,
        .leafLodDist = leafLodDist,
    };

    PerFrame perFrameShadow = perFrame;
    perFrameShadow.proj = lightProj;
    perFrameShadow.view = lightView;
    perFrameShadow.light = mat4(1.0f);
    perFrameShadow.cameraPos.w = float(kShadowMapSize);

    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();

    buffer.cmdUpdateBuffer(bufPerFrame, perFrame);
    buffer.cmdUpdateBuffer(bufPerFrameShadow, perFrameShadow);

    // 1. Compute pass: generate wind texture
    {
      const float windRad = glm::radians(windAngle);
      const WindParams windParams = {
          .time = currentTime,
          .windStrength = windStrength,
          .windFreq = windFrequency,
          .windSpeed = windSpeed,
          .gustStrength = gustStrength,
          .gustFreq = gustFrequency,
          .windDirX = cosf(windRad),
          .windDirY = sinf(windRad),
          .texOut = windTexture.index(),
          .texSize = kWindTexSize,
      };
      buffer.cmdBindComputePipeline(pipelineWind);
      buffer.cmdPushConstants(windParams);
      buffer.cmdDispatch({(kWindTexSize + 15) / 16, (kWindTexSize + 15) / 16, 1}, {.storageImages = {lvk::TextureHandle(windTexture)}});
    }

    // 2. Compute pass: hierarchical tree animation (pass 0: per-segment bends, pass 1: accumulate the ancestors)
    {
      buffer.cmdBindComputePipeline(pipelineTreeAnim);
      for (uint32_t pass = 0; pass != 2; pass++) {
        const struct {
          uint64_t perFrame;
          uint64_t segs;
          uint64_t anims;
          uint32_t numSegments;
          uint32_t pass;
          float treeWind;
        } pc = {
            .perFrame = ctx->gpuAddress(bufPerFrame),
            .segs = ctx->gpuAddress(bufTreeSegments),
            .anims = ctx->gpuAddress(bufSegmentAnims),
            .numSegments = totalSegments,
            .pass = pass,
            .treeWind = treeWind,
        };
        buffer.cmdPushConstants(pc);
        buffer.cmdDispatch({(totalSegments + 63) / 64, 1, 1},
                           {.sampledImages = {lvk::TextureHandle(windTexture)}, .buffers = {lvk::BufferHandle(bufSegmentAnims)}});
      }
    }

    // 3. Shadow pass: render depth from light perspective
    {
      lvk::Framebuffer shadowFramebuffer = {
          .depthStencil = {shadowMap},
      };
      buffer.cmdBeginRendering(
          lvk::RenderPass{
              .color = {},
              .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}},
          shadowFramebuffer,
          {.sampledImages = {lvk::TextureHandle(windTexture)}, .buffers = {lvk::BufferHandle(bufSegmentAnims)}});
      {
        buffer.cmdBindViewport({0.0f, 0.0f, (float)kShadowMapSize, (float)kShadowMapSize, 0.0f, +1.0f});
        buffer.cmdBindScissorRect({0, 0, kShadowMapSize, kShadowMapSize});
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});

        // Shadow ground
        {
          buffer.cmdBindRenderPipeline(pipelineShadowGround);
          const struct {
            uint64_t perFrame;
          } shadowGroundPC = {
              .perFrame = ctx->gpuAddress(bufPerFrameShadow),
          };
          buffer.cmdPushConstants(shadowGroundPC);
          buffer.cmdDraw(2 * (kGridSize + 1), kGridSize);
        }

        // Shadow grass
        {
          buffer.cmdBindRenderPipeline(pipelineShadowGrass);
          const struct {
            uint64_t perFrame;
            uint64_t bladeData;
          } shadowGrassPC = {
              .perFrame = ctx->gpuAddress(bufPerFrameShadow),
              .bladeData = ctx->gpuAddress(bufBlades),
          };
          buffer.cmdPushConstants(shadowGrassPC);
          buffer.cmdDraw(kBladesPerStrip, kNumBlades);
        }

        // Shadow trees
        drawTrees(buffer, bufPerFrameShadow, pipelineShadowStem, pipelineShadowLeaf);
      }
      buffer.cmdEndRendering();
      buffer.cmdTransitionToShaderReadOnly({ shadowMap }, {});
    }

    // 4. Depth prepass (1x, camera perspective — for SSAO)
    if (ssaoEnabled) {
      lvk::Framebuffer depthFB = {
          .depthStencil = {ssaoDepthPrepass},
      };
      buffer.cmdBeginRendering(
          lvk::RenderPass{
              .color = {},
              .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}},
          depthFB,
          {.sampledImages = {lvk::TextureHandle(windTexture)}});
      {
        buffer.cmdBindViewport({0.0f, 0.0f, (float)width, (float)height, 0.0f, +1.0f});
        buffer.cmdBindScissorRect({0, 0, width, height});
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});

        // Depth ground (reuses shadow shaders with camera matrices)
        {
          buffer.cmdBindRenderPipeline(pipelineDepthGround);
          const struct {
            uint64_t perFrame;
          } depthGroundPC = {
              .perFrame = ctx->gpuAddress(bufPerFrame),
          };
          buffer.cmdPushConstants(depthGroundPC);
          buffer.cmdDraw(2 * (kGridSize + 1), kGridSize);
        }

        // Depth grass
        {
          buffer.cmdBindRenderPipeline(pipelineDepthGrass);
          const struct {
            uint64_t perFrame;
            uint64_t bladeData;
          } depthGrassPC = {
              .perFrame = ctx->gpuAddress(bufPerFrame),
              .bladeData = ctx->gpuAddress(bufBlades),
          };
          buffer.cmdPushConstants(depthGrassPC);
          buffer.cmdDraw(kBladesPerStrip, kNumBlades);
        }

        // Depth trees
        drawTrees(buffer, bufPerFrame, pipelineDepthStem, pipelineDepthLeaf);
      }
      buffer.cmdEndRendering();
      buffer.cmdTransitionToShaderReadOnly({ ssaoDepthPrepass }, {});

      // 5. SSAO compute
      {
        const struct {
          uint32_t texDepth;
          uint32_t sampDepth;
          uint32_t texOut;
          uint32_t width;
          uint32_t height;
          float proj00;
          float proj11;
          float proj22;
          float proj32;
          float radius;
          float bias;
          float intensity;
        } ssaoPC = {
            .texDepth = ssaoDepthPrepass.index(),
            .sampDepth = ssaoSampler.index(),
            .texOut = ssaoRaw.index(),
            .width = width,
            .height = height,
            .proj00 = projMatrix[0][0],
            .proj11 = projMatrix[1][1],
            .proj22 = projMatrix[2][2],
            .proj32 = projMatrix[3][2],
            .radius = ssaoRadius,
            .bias = ssaoBias,
            .intensity = ssaoIntensity,
        };
        buffer.cmdBindComputePipeline(pipelineSSAO);
        buffer.cmdPushConstants(ssaoPC);
        buffer.cmdDispatch({(width + 15) / 16, (height + 15) / 16, 1});
      }

      // 6. SSAO blur (reads ssaoRaw as sampled texture, writes ssaoBlurred as storage)
      buffer.cmdTransitionToShaderReadOnly({ ssaoRaw }, {});
      {
        const struct {
          uint32_t texIn;
          uint32_t sampIn;
          uint32_t texOut;
          uint32_t width;
          uint32_t height;
        } blurPC = {
            .texIn = ssaoRaw.index(),
            .sampIn = ssaoSampler.index(),
            .texOut = ssaoBlurred.index(),
            .width = width,
            .height = height,
        };
        buffer.cmdBindComputePipeline(pipelineSSAOBlur);
        buffer.cmdPushConstants(blurPC);
        buffer.cmdDispatch({(width + 15) / 16, (height + 15) / 16, 1});
      }
    }

    // Main render pass (4x MSAA → resolve to swapchain)
    {
      lvk::Framebuffer framebuffer = {
          .color = {{.texture = msaaColor, .resolveTexture = ctx->getCurrentSwapchainTexture()}},
          .depthStencil = {msaaDepth},
      };
      const vec3 skyColor = glm::mix(vec3(0.53f, 0.81f, 0.92f), vec3(0.72f, 0.79f, 0.86f), snow);
      buffer.cmdBeginRendering(
          lvk::RenderPass{
              .color = {{.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearColor = {skyColor.r, skyColor.g, skyColor.b, 1.0f}}},
              .depth = {.loadOp = lvk::LoadOp_Clear, .clearDepth = 1.0}},
          framebuffer,
          {.sampledImages = {lvk::TextureHandle(windTexture), ssaoEnabled ? lvk::TextureHandle(ssaoBlurred) : lvk::TextureHandle(whiteTex)}});
      {
        buffer.cmdBindViewport({0.0f, 0.0f, (float)width, (float)height, 0.0f, +1.0f});
        buffer.cmdBindScissorRect({0, 0, width, height});
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});

        // Draw ground plane
        {
          buffer.cmdBindRenderPipeline(pipelineGround);
          const struct {
            uint64_t perFrame;
          } groundPC = {
              .perFrame = ctx->gpuAddress(bufPerFrame),
          };
          buffer.cmdPushConstants(groundPC);
          buffer.cmdDraw(2 * (kGridSize + 1), kGridSize);
        }

        // Draw grass blades
        {
          buffer.cmdBindRenderPipeline(pipelineGrass);
          const struct {
            uint64_t perFrame;
            uint64_t bladeData;
          } grassPC = {
              .perFrame = ctx->gpuAddress(bufPerFrame),
              .bladeData = ctx->gpuAddress(bufBlades),
          };
          buffer.cmdPushConstants(grassPC);
          buffer.cmdDraw(kBladesPerStrip, kNumBlades);
        }

        // Draw trees
        drawTrees(buffer, bufPerFrame, pipelineStem, pipelineLeaf);
      }
      buffer.cmdEndRendering();
    }

    // ImGui pass (1x, draws over resolved swapchain)
    {
      lvk::Framebuffer framebuffer = {
          .color = {{.texture = ctx->getCurrentSwapchainTexture()}},
      };
      buffer.cmdBeginRendering(
          lvk::RenderPass{
              .color = {{.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}}},
          framebuffer);
      {
        app.imgui_->beginFrame(framebuffer);
        ImGui::SetNextWindowPos({10, 10}, ImGuiCond_Once);
        ImGui::SetNextWindowCollapsed(true, ImGuiCond_Once);
        ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Text("Wind");
        ImGui::SliderFloat("Wind Strength", &windStrength, 0.0f, 2.0f);
        ImGui::SliderFloat("Wind Direction", &windAngle, 0.0f, 360.0f, "%.0f deg");
        ImGui::SliderFloat("Wind Frequency", &windFrequency, 0.5f, 5.0f);
        ImGui::SliderFloat("Wind Speed", &windSpeed, 0.5f, 5.0f);
        ImGui::SliderFloat("Gust Strength", &gustStrength, 0.0f, 1.0f);
        ImGui::SliderFloat("Gust Frequency", &gustFrequency, 0.1f, 2.0f);
        ImGui::Separator();
        ImGui::Text("Trees");
        char seasonFormat[32];
        snprintf(seasonFormat, sizeof(seasonFormat), "%%.2f (%s)", seasonName(season));
        ImGui::SliderFloat("Season", &season, 0.0f, 3.999f, seasonFormat);
        ImGui::Checkbox("Cycle Seasons", &animateSeasons);
        if (animateSeasons)
          ImGui::SliderFloat("Season Speed", &seasonSpeed, 0.01f, 0.5f);
        ImGui::SliderFloat("Tree Wind Response", &treeWind, 0.0f, 3.0f);
        ImGui::SliderFloat("Leaf LOD Distance", &leafLodDist, 5.0f, 60.0f);
        ImGui::Text("%u trees: %u oak, %u maple, %u birch, %u spruce, %u apple",
                    (uint32_t)treeInfos.size(),
                    speciesCount[Species_Oak],
                    speciesCount[Species_Maple],
                    speciesCount[Species_Birch],
                    speciesCount[Species_Spruce],
                    speciesCount[Species_Apple]);
        ImGui::Text("%u stem segments, %u leaves", totalSegments, totalLeaves);
        ImGui::Separator();
        ImGui::Text("Sun / Shadow");
        ImGui::SliderFloat("Sun Elevation", &sunElevation, 5.0f, 89.0f, "%.0f deg");
        ImGui::SliderFloat("Sun Azimuth", &sunAzimuth, 0.0f, 360.0f, "%.0f deg");
        ImGui::SliderFloat("Depth Bias", &depthBias, -0.001f, 0.001f, "%.5f");
        ImGui::Checkbox("Show Shadow Map", &showShadowMap);
        if (showShadowMap) {
          ImGui::Image(shadowMap.index(), ImVec2(256, 256));
        }
        ImGui::Separator();
        ImGui::Text("SSAO");
        ImGui::Checkbox("Enable SSAO", &ssaoEnabled);
        if (ssaoEnabled) {
          ImGui::SliderFloat("SSAO Radius", &ssaoRadius, 0.1f, 2.0f);
          ImGui::SliderFloat("SSAO Bias", &ssaoBias, 0.001f, 0.1f, "%.3f");
          ImGui::SliderFloat("SSAO Intensity", &ssaoIntensity, 0.5f, 3.0f);
        }
        ImGui::End();
        app.drawFPS();
        app.imgui_->endFrame(buffer);
      }
      buffer.cmdEndRendering();
    }

    ctx->submit(buffer, ctx->getCurrentSwapchainTexture());
  });

  VULKAN_APP_EXIT();
}
