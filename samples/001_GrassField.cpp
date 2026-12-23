/*
 * LightweightVK
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Vegetation demo: a 16 km landscape covered with GPU-driven grass + procedural trees.
//
// Tree generation and rendering follow "Real-Time GPU Tree Generation" (Kuth et al., HPG 2025):
//  - Weber-Penn stem levels with curvature, clones (splits), phyllotaxis, crown shapes and upward attraction
//  - stems are rendered as smooth cubic Hermite spline tubes, thin stems are culled by projected size
//  - procedural bark (clamped Worley + fractal Perlin) evaluated as a normal map
//  - leaves are quadratic Bezier lobes evaluated per pixel (Loop-Blinn), with multiple lobes, strands (veins) and needles
//  - seasons: budding, autumn colors, shedding, blossoms, fruits and snow
//  - hierarchical wind animation: every segment bends away from the wind and its children inherit the bent transform
//  - continuous leaf LOD: distant leaves are thinned out while the remaining ones grow to preserve coverage
//
// Landscape:
//  - 16x16 km heightfield (4 m/texel) generated in a compute shader, surrounded by a 64x64 km far heightfield (32 m/texel)
//  - CDLOD terrain (Strugar 2009): CPU quadtree selection with min/max bounds, continuous vertex morphing between levels
//  - procedural materials from slope, altitude, curvature, wetness and canopy cover; seasonal snow line
//
// Ecosystem (computed once from the terrain, drives the terrain materials, grass and forest):
//  - hydrology: multiple-flow-direction accumulation and the topographic wetness index on the CPU
//  - climate from altitude and aspect (sunny slopes are warmer, the tree line climbs on them): lowland broadleaves,
//    montane mixed forest, subalpine conifers, a tree line belt of scattered stunted trees, alpine meadows, rock
//  - the forest is the default cover wherever climate and soil allow; meadows are cut out of it by land use (flat
//    valley floors), fens on waterlogged flats and glades, with crisp ragged edges; cliffs and outcrops break it up
//  - species: conifer share from altitude, shade and wetness; broadleaves by site (birch pioneers on edges and wet
//    ground, oak on dry lowlands, maple on moist ones) with one species dominating each stand
//  - physically based sky and aerial perspective (Hillaire 2020): transmittance, multiple scattering, sky-view and
//    aerial perspective LUTs
//  - camera-relative rendering and reversed-Z with an infinite far plane
//
// Grass (GPU-driven, mesh shaders; Ghost of Tsushima-style distance thinning):
//  - a grid of 4x4 m tiles around the camera; a task shader thread culls a tile against the frustum and picks its blade LOD
//  - mesh shaders generate blades from per-tile hashes, so no blade data is stored and blades are stable under motion
//  - density follows the ground area covered by a pixel (about one blade per pixel, more when seen from above);
//    thinned out blades grow wider to keep coverage, and distant blades lean away from a camera looking down
//  - density and height follow the terrain: slope, altitude, forest mask, snow line and seasonal snow
//
// Lighting (physically based, linear HDR; the units of the atmosphere model: the sun's illuminance is 1):
//  - sunlight through the atmosphere's transmittance at every point, skylight and the ground bounce from the sky-view LUT
//    projected onto spherical harmonics every frame, GGX specular; leaves and grass transmit light from behind
//  - the shadows of the mountains (the height above which the sun is visible, marched over the heightmaps when the sun
//    moves, with penumbrae from the sun's disk) and the sky hidden by the terrain's horizon; a shadow map up close
//  - aerial perspective froxels with per-channel transmittance, the in-scattering shadowed by the terrain (light shafts),
//    an adjustable amount of haze (aerosols)
//  - auto exposure, bloom (Jimenez 2014) and AgX tone mapping; 4x MSAA resolved on compressed radiance
//  - the sun's disk with limb darkening per wavelength (Neckel and Labs 1994)
//
// Clouds (a volumetric layer over the curved planet, 3.3 to 6 km; ideas from lovisdotio/cloud-lab and the real-time
// cloudscape literature):
//  - density: a weather map of coverage and cloud height, rounded height profiles, tiling Perlin-Worley noise eroded by
//    Worley noise (Schneider 2015); the noise volumes are generated on the GPU at startup
//  - ray marched at half resolution with temporal accumulation: long steps through clear air, short ones in the clouds
//  - sunlight through an exponentially widening cone of steps, a three-lobe phase function (silver linings); multiple
//    scattering of the sunlight and the sky light from a diffusion model calibrated against a Monte Carlo reference
//    (a slab of cloud, the same phase function), using the optical depth of the cloud towards the sun, above and below
//  - a high cirrus layer at 8 km: one 2D lookup, the same lighting (Bauer 2019, Red Dead Redemption 2)
//  - the clouds shadow the landscape and the haze (light shafts), and they dim and tint the sky light (a panorama of the
//    clouds goes into its spherical harmonics); aerial perspective at their distance
//
// Forest (GPU-driven: a compute shader scatters the trees around the camera every frame, indirect draws):
//  - 9 tree prototypes (spruce, birch, maple, oak) with 4 wind animation variants, placed by the ecosystem out to 4 km
//  - the geometry of the prototypes out to 150 m, drawn by mesh shaders: the stem segments and clusters of leaves culled
//    one at a time; distance buckets: the far ones skip the twigs and tessellate the branches coarser
//  - further away octahedral impostors (12x12 views of the upper hemisphere, 3 views blended per pixel) baked from the
//    tree shaders with the leaf LOD of the cross-fade, rebaked as the seasons change; prefiltered coverage, depth,
//    normals, translucency and AO
//  - no pops: geometry and impostors cross-fade through complementary MSAA sample masks, the shadow casters through
//    leaves dropping out while the impostor shadow grows; distant impostors fade out
//  - no flicker: soft prefiltered coverage instead of an alpha test, so distant trees stay stable under motion
//
// Fly-by: cinematic shots after the terrain trailer of Ghost Recon Wildlands; in the sunset an old bush plane (a glTF
// model with metallic-roughness materials, loaded with cgltf) comes out of the haze towards the camera, banking into
// its turn, its propeller a translucent disk of motion-blurred blades

#include "VulkanApp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>

#define CGLTF_IMPLEMENTATION
#include <cgltf/cgltf.h>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/type_ptr.hpp>
#if defined(LVK_WITH_IMPLOT)
#include <implot.h>
#endif // LVK_WITH_IMPLOT

constexpr float kFieldSize = 20.0f;
constexpr uint32_t kWindTexSize = 256;
// the grass's motion (see codeGrassFieldCompute): a field of kGrassField^2 cells of kGrassFieldCell meters around the camera
constexpr uint32_t kGrassField = 256;
constexpr float kGrassFieldCell = 0.25f;
constexpr uint32_t kMSAASamples = 4;
constexpr lvk::Format kHDRFormat = lvk::Format_RGBA_F16; // the main pass: exposed scene radiance, compressed for the resolve
constexpr uint32_t kBloomLevels = 6; // half resolution and below
constexpr float kNearPlane = 0.1f;

// terrain: the near heightmap covers the 16x16 km world, the far heightmap covers 64x64 km around it
constexpr float kWorldHalf = 8192.0f;
constexpr uint32_t kHeightmapSize = 4096; // 4 m per texel
constexpr float kFarHalf = 32768.0f;
constexpr uint32_t kFarHeightmapSize = 2048; // 32 m per texel
// the macro relief, eroded over the far extent (64 m per texel): both heightmaps add their detail to it
constexpr uint32_t kMacroSize = 1024;
constexpr uint32_t kErosionSteps = 3000;
constexpr float kTerrainBlendWidth = 512.0f; // the near heightmap fades into the far one inside the world border
constexpr uint32_t kPatchQuads = 32; // CDLOD patch: kPatchQuads x kPatchQuads quads
constexpr float kLeafNodeSize = 32.0f; // the finest quadtree node (1 m vertex spacing)
constexpr uint32_t kTerrainLevels = 12; // kLeafNodeSize << 11 = 65536 m = the far heightmap
constexpr uint32_t kMaxTerrainNodes = 4096;
static_assert((kLeafNodeSize * float(1u << (kTerrainLevels - 1))) == 2.0f * kFarHalf);

// atmosphere LUTs (Hillaire 2020)
constexpr uint32_t kTransmittanceLutW = 256, kTransmittanceLutH = 64;
constexpr uint32_t kMultiScatLutSize = 32;
constexpr uint32_t kSkyViewLutW = 192, kSkyViewLutH = 108;
constexpr uint32_t kAerialLutW = 128, kAerialLutH = 72; // aerial perspective froxels across the screen
constexpr uint32_t kAerialLutSize = 48; // depth slices
constexpr float kAerialMaxKm = 64.0f; // aerial perspective slices are spread quadratically up to this distance
constexpr uint32_t kShadowMapSize = 4096;
constexpr uint32_t kShadowMapFarSize = 4096; // the far cascade: the trees out to 1.5 km
constexpr uint32_t kNumTrees = 52;
constexpr uint32_t kMaxStemLevels = 4;
constexpr uint32_t kNoParent = 0xFFFFFFFFu;
constexpr float kMinStemRadius = 0.0012f;

// tube tessellation per stem level: {sides, rings}; a (sides + 1) x (rings + 1) grid of vertices per segment
constexpr uint32_t kStemTessellation[kMaxStemLevels][2] = {{32, 4}, {10, 3}, {6, 2}, {4, 1}};
constexpr uint32_t kStemTessellationFar[kMaxStemLevels][2] = {{8, 2}, {5, 2}, {3, 1}, {3, 1}}; // last distance bucket
// the tree draws: mesh tasks (stems, leaves) and not (impostors)
constexpr uint32_t kIndirectStride = sizeof(uint32_t) * 4;
constexpr uint32_t kTreeTaskSize = 32; // segments or leaf clusters per task workgroup, leaves per mesh workgroup
// leaf clusters: up to kTreeTaskSize leaves on a few consecutive segments of a tree, close together
constexpr uint32_t kMaxClusterSegments = 8;
constexpr float kMaxClusterExtent = 1.5f; // the diagonal of the box around the leaf bases (m)

// forest: prototype trees instanced over the canopy cover; full geometry up close, impostors further away
constexpr uint32_t kNumForestProtos = 15; // 3 spruces, 2 birches, 2 maples, 2 oaks; 6 open-grown giants
constexpr uint32_t kNumGiants = 6;
constexpr uint32_t kAnimVariants = 2; // wind animations of every tree with different phases: neighbours do not sway in sync
constexpr uint32_t kAnimSlots = 2 * kAnimVariants; // each in a wind along x and in one along z (see codeTreeWind)
// distance buckets of the geometry trees: bucket b starts where the leaf LOD keeps 2^-b of the leaves (see leafKeep());
// from kFarBucket on, the stems are coarser and lose their twigs
constexpr uint32_t kLodBuckets = 6;
constexpr uint32_t kFarBucket = 3;
constexpr float kLeafKeepMin = 0.03f; // the leaf LOD keeps at least this much (scaled up): the last bucket (1/32)
constexpr float kLeafLodPower = 2.0f; // the leaf LOD keeps (leafLodDist / distance)^kLeafLodPower
// the leaf outlines (see codeLeafAtlasCompute): a tile per leaf shape (the fruits are discs), its bounding box inside a
// border of kLeafAtlasPad texels: the mip levels do not blend the tiles
constexpr uint32_t kLeafAtlasTile = 256;
constexpr uint32_t kLeafAtlasPad = 8;
constexpr uint32_t kLeafAtlasMips = 5; // down to a 16x16 tile (a border of 1 texel)
constexpr uint32_t kLeafAtlasShapes = 6;
constexpr uint32_t kTreeLists = 2; // geometry trees seen by the camera, geometry trees casting shadows
constexpr uint32_t kTreeDrawLevels = kMaxStemLevels + 1; // stem levels + leaves
constexpr uint32_t kMaxNearTrees = 4096; // per list, prototype and bucket (a 400 m shadow box needs ~1300)
constexpr uint32_t kNearSlots = kTreeLists * kNumForestProtos * kLodBuckets;
constexpr uint32_t kIdentityInstance = kNearSlots * kMaxNearTrees; // the field trees
constexpr uint32_t kBakeInstance = kIdentityInstance + 1; // the impostor bake: the rest pose (an animation slot of zeros)
constexpr uint32_t kImpostorBase = kBakeInstance + 1;
constexpr uint32_t kMaxImpostors = 1u << 20;
// the camera's impostors are drawn nearest first, in buckets of distance (1.5 per octave from 100 m): the crowns in
// front fill the depth first, the cards behind them are rejected before they are shaded. A bucket covers a ring 2.5 times
// the area of the one before it: each holds twice as many as the one before, the last one half of them all
constexpr uint32_t kImpostorBuckets = 8;
// coarse shading (2x2 fragments, where the device has them): the camera's impostors from this bucket on (635 m), the
// grass and the terrain beyond these distances; the depth and the coverage stay per sample
constexpr uint32_t kCoarseImpostorBucket = 4;
constexpr float kCoarseGrassDist = 10.0f;
constexpr float kCoarseTerrainDist = 100.0f;
constexpr uint32_t kShadowImpostorBase = kImpostorBase + kMaxImpostors;
constexpr uint32_t kMaxShadowImpostors = 1u << 16;
constexpr uint32_t kFarShadowImpostorBase = kShadowImpostorBase + kMaxShadowImpostors;
// every tree in the far cascade: ~430k at its full size (1500 m) and the default density, ~500k at full density
constexpr uint32_t kMaxFarShadowImpostors = 1u << 20;
constexpr uint32_t kNumTreeInstances = kFarShadowImpostorBase + kMaxFarShadowImpostors;
// near slots, impostors, shadow impostors, far shadow impostors; then the geometry trees and the impostors occlusion culled
constexpr uint32_t kForestCounters = kNearSlots + 5 + kImpostorBuckets;
// indirect draws: per list, draw level, prototype and bucket; then the impostors, the shadow and the far shadow impostors
constexpr uint32_t kForestDraws = kNearSlots * kTreeDrawLevels;
constexpr uint32_t kFieldDraws = kForestDraws; // tree draw ranges: forest, field trees, impostor bakes
constexpr uint32_t kBakeDraws = kFieldDraws + kTreeDrawLevels;
constexpr float kForestCell = 6.0f; // one candidate tree per cell
constexpr uint32_t kForestBlock = 16; // cells per side of a block: a workgroup of the forest scattering (its local size)
constexpr uint32_t kForestBoundsLevel = 2; // the terrain quadtree level of the blocks' height ranges (128 m nodes)
constexpr float kMaxTreeScale = 2.0f; // no tree is scaled more (see codeForestCompute)
constexpr uint32_t kImpostorFrames = 12; // kImpostorFrames x kImpostorFrames views of the upper hemisphere
constexpr uint32_t kImpostorFrameRes = 128;
constexpr uint32_t kImpostorAtlasSize = kImpostorFrames * kImpostorFrameRes;

// clang-format off

// Shared GLSL: irradiance from the sky and the ground bounce (injected as %SKY_LIGHT%): second order spherical harmonics,
// already convolved with the cosine
const char* codeSkyLight = R"(
#ifndef SKY_LIGHT_GLSL
#define SKY_LIGHT_GLSL
layout(std430, buffer_reference) buffer SkyLight {
  vec4 sh[9];
  vec4 exposure; // x = the camera's exposure (auto exposure), y = average scene luminance
};

// irradiance on a surface facing n
vec3 evalSkyLight(SkyLight s, vec3 n) {
  vec3 e = s.sh[0].rgb * 0.282095 + s.sh[1].rgb * (0.488603 * n.y) + s.sh[2].rgb * (0.488603 * n.z) +
           s.sh[3].rgb * (0.488603 * n.x) + s.sh[4].rgb * (1.092548 * n.x * n.y) + s.sh[5].rgb * (1.092548 * n.y * n.z) +
           s.sh[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) + s.sh[7].rgb * (1.092548 * n.x * n.z) +
           s.sh[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
  return max(e, vec3(0.0));
}

// the sky's radiance towards -n, blurred by the roughness: the irradiance coefficients deconvolved band by band, from the
// cosine lobe (roughness 1) towards the radiance itself (L2 is the sharpest the sky light holds)
vec3 evalSkyRadiance(SkyLight s, vec3 n, float roughness) {
  float k = 1.0 - roughness * roughness;
  float b1 = mix(1.0, 1.5, k) / 3.14159265; // band 1: 1 / (2 pi / 3) for the radiance
  float b2 = mix(1.0, 4.0, k) / 3.14159265; // band 2: 1 / (pi / 4)
  vec3 e = s.sh[0].rgb * (0.282095 / 3.14159265) +
           (s.sh[1].rgb * n.y + s.sh[2].rgb * n.z + s.sh[3].rgb * n.x) * (0.488603 * b1) +
           (s.sh[4].rgb * (1.092548 * n.x * n.y) + s.sh[5].rgb * (1.092548 * n.y * n.z) +
            s.sh[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) + s.sh[7].rgb * (1.092548 * n.x * n.z) +
            s.sh[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y))) * b2;
  return max(e, vec3(0.0));
}

// the mean radiance all around (the sky and the ground): what the air scatters under a rain's cloud deck, which the
// sunlight only crosses diffused
vec3 meanSkyRadiance(SkyLight s) {
  return (evalSkyLight(s, vec3(0.0, 1.0, 0.0)) + evalSkyLight(s, vec3(0.0, -1.0, 0.0))) / (2.0 * 3.14159265);
}
#endif
)";

// Shared GLSL: cloud parameters (injected as %CLOUD_PARAMS%), mirrored by CloudParams
const char* codeCloudParams = R"(
#ifndef CLOUD_PARAMS_GLSL
#define CLOUD_PARAMS_GLSL
layout(std430, buffer_reference) buffer Clouds {
  vec4 layer;  // x = cloud base (m), y = cloud tops (m), z = coverage [0..1], w = extinction of the densest cloud (1/m)
  vec4 wind;   // xy = drift of the cloud field (m), z = vertical drift (the clouds evolve), w = 1 if the clouds are on
  vec4 shadow; // xy = world xz of the center of the cloud shadow map, z = its half extent (m)
  vec4 cirrus; // x = altitude (m), y = coverage [0..1], z = vertical optical depth of the densest cirrus, w = wind angle
  uint texShape;      // 3D tiling noise: r = Perlin-Worley, gba = Worley fbm of rising frequencies
  uint texDetail;     // 3D tiling noise: rgb = Worley fbm of rising frequencies
  uint sampRepeat;
  uint texShadow;     // the optical depth of the clouds from the cloud base towards the sun
  uint texCloud;      // the clouds seen by the camera (half resolution): rgb = scattered light, a = transmittance
  uint texCloudDepth; // r = distance to the clouds (km)
  uint sampClamp;
  uint texPanorama;   // the clouds all around (equirectangular, see the sky light), or ~0u: rgb = scattered light, a = transmittance
  float overcast;     // [0..1] the rain's cloud deck: the light beneath it is dimmer and greyer
  uint pad[3];
  vec4 flash;         // lightning: xyz = where in the clouds (m), w = its brightness now (0: none)
  vec4 strike;        // its ground flash: xyz = where the bolt meets the ground (m), w = the channel's brightness (0: none)
};
#endif
)";

// Shared GLSL: per-frame data (injected as %PER_FRAME%)
const char* codePerFrame = R"(
%SKY_LIGHT%
%CLOUD_PARAMS%

// All positions are world-space, but every transform is camera-relative: gl_Position = proj * view * (pos - cameraPos)
layout(std430, buffer_reference) readonly buffer PerFrame {
  mat4 proj;         // main pass: reversed-Z, infinite far plane
  mat4 view;         // rotation only (camera-relative)
  mat4 light;        // camera-relative world -> shadow map
  mat4 invViewProj;  // main camera: clip -> camera-relative world
  vec4 cameraPos;    // xyz = main camera position (also in the shadow pass), w = viewport height in pixels
  vec4 lightDir;     // xyz = direction towards the sun, w = shadow depth bias
  vec4 viewport;     // xy = main viewport size in pixels, zw = 1 / xy
  vec4 shadowFarScale;  // shadow map coordinates -> far cascade: xyz * scale + offset; w = depth per meter
  vec4 shadowFarOffset;
  vec4 shadowFarFade;   // xy: the far cascade's fade box relative to its map (it follows the camera, the map is cached)
  mat4 casterView;      // the near shadow map: the camera's clip matrix, the casters' shadows fall into its view; else 0
  float time;
  uint windTex;
  uint windSamp;
  uint texShadow;
  uint sampShadow;
  uint texSSAO;
  uint sampSSAO;
  float season;      // [0..4): 0 = winter, 1 = spring, 2 = summer, 3 = fall
  float snow;        // [0..1] snow cover
  float leafLodDist; // distance where leaf thinning starts
  // terrain
  uint texHeight;    // near heightmap (R32F, mipmapped)
  uint texAttrib;    // near attributes: r = curvature, g = canopy cover, b = rock breakup, a = tan(slope) / 4
  uint texHeightFar;
  uint texAttribFar;
  uint texEco;       // near ecology: r = wetness, g = conifer share, b = tree vigour, a = stand noise
  uint texEcoFar;
  uint sampTerrain;
  float terrainLodBase; // CDLOD range of the finest level
  float snowLine;       // altitude of the seasonal snow line
  // atmosphere
  uint texTransmittance;
  uint texSkyView;
  uint texAerial;
  uint sampAtmosphere;
  float aerialScale;    // aerial perspective strength (1 = physically based)
  uint texTerrainShadow;    // near and far: r = height above which the sun is visible, g = distance to the occluder
  uint texTerrainShadowFar;
  uint texSkyVisibility;    // near and far: the share of the sky above the terrain's horizon
  uint texSkyVisibilityFar;
  uint texAerialTransmittance;
  uint texSkyShadow;        // the share of the sky's in-scattering the shadows leave (> 1: the deck's patches add grey)
  SkyLight skyLight;
  Clouds clouds;
  uvec2 forestProtos;       // ForestProtos: the impostor atlases (the crowns' self-shadowing, see crownSunlight())
  uint sampImpostor;
  uint texShadowFar;        // the far shadow cascade: the trees only (the terrain shadows itself through texTerrainShadow)
  float shadowFloor;        // the lowest ground around the near shadow box (camera-relative): the shadows end there
  uint texLeafAtlas;        // the leaf outlines (see codeLeafAtlasCompute)
  // rain (see the weather): the surfaces lag behind it, wet within a minute, dry in a few
  float rain;               // [0..1] how hard it rains
  float wetness;            // [0..1] how wet the surfaces are
  float puddles;            // [0..1] how much water stands in the hollows
  float soaked;             // [puddles..1] the level the puddles reached: the mud where they stood dries last
  // the puddles' mirror from the screen (see screenReflection()): texSceneColor = 0 if there is none
  mat4 prevViewProj;        // camera-relative world -> the previous frame's clip
  uint texSceneDepth;       // the depth prepass (sample 0)
  uint texSceneColor;       // the previous frame's image at half resolution (the first level of the bloom)
  uint sampScene;
  uint texShafts;           // the light shafts in the mist (see codeShaftsCompute), or 0: none
};
)";

// Shared GLSL: coverage masks for 4x MSAA (injected as %COVERAGE_FUNC%). A 4x4 ordered dither fills the samples one at a
// time over all pixels, so the coverage of a pixel changes in quarter steps however the opacity varies, and the pattern
// is fixed on the screen. A coverage range [from, to) picks a subset: complementary ranges never share a sample, so the
// geometry of a tree and its impostor cross-fade without holes; the rotation of the samples decorrelates overlapping trees.
const char* codeCoverageFunc = R"(
int coverageMask(vec2 fragCoord, float from, float to, uint rotation) {
  const float kBayer[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
  ivec2 p = ivec2(fragCoord) & 3;
  float b = (kBayer[p.y * 4 + p.x] + 0.5) / 16.0;
  int mask = 0;
  for (uint s = 0u; s != 4u; s++) {
    float v = (float(s) + b) * 0.25;
    if (v >= from && v < to)
      mask |= 1 << int((s + rotation) & 3u);
  }
  return mask;
}
)";

// Shared GLSL: PCF shadow lookup (fragment shaders only, injected as %SHADOW_FUNC%). Two cascades around the camera: the
// near one with everything (terrain, grass, trees: the leaves shade each other), the far one with the trees and the airplane
// only, out to several hundred meters (the terrain shadows itself through its horizon map, the grass is too small there)
const char* codeShadowFunc = R"(
// dzduv: the receiver's depth gradient over the map (see shadowDepthGradient()): each tap compares with the receiver's
// plane at the tap, not with its depth at the center
float PCF3(uint tex, vec3 uvw, vec2 dzduv) {
  float size = 1.0 / textureBindlessSize2D(tex).x;
  // the plane is not followed exactly within a texel (the bilinear comparison): half a texel's depth more of a bias
  uvw.z -= 0.5 * size * (abs(dzduv.x) + abs(dzduv.y));
  float shadow = 0.0;
  for (int v=-1; v<=+1; v++)
    for (int u=-1; u<=+1; u++)
      shadow += textureBindless2DShadow(tex, pc.perFrame.sampShadow, uvw + size * vec3(u, v, dot(vec2(u, v), dzduv)));
  return shadow / 9;
}

float PCF3(uint tex, vec3 uvw) {
  return PCF3(tex, uvw, vec2(0.0));
}

// the near map's shadows soften with the distance to what casts them (PCSS, Fernando 2005): the sun's disk is 0.53 deg
// wide, so a gap in a crown 15 m up lights a round, blurred image of the sun 14 cm across (a sunfleck), not its own shape.
// A blocker search (gathers over the reach of the widest penumbra), then a rotated disk of comparisons that wide
const float kSunAngularRadius = 0.00465;
const float kSoftShadowReach = 30.0; // (m) the farthest blocker the search finds: penumbrae up to 14 cm wide

float softShadow(uint tex, vec3 uvw, vec2 dzduv) {
  float size = 1.0 / textureBindlessSize2D(tex).x;
  vec3 row = vec3(pc.perFrame.light[0][0], pc.perFrame.light[1][0], pc.perFrame.light[2][0]);
  float texelsPerMeter = length(row) / size;
  float metersPerDepth = 1.0 / pc.perFrame.shadowFarScale.w;
  float spin = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float searchTexels = max(kSoftShadowReach * kSunAngularRadius * texelsPerMeter, 1.0);
  // the blockers: their mean distance above the receiver (8 gathers of 4 texels, a spiral)
  float blockers = 0.0, depthSum = 0.0;
  for (int i = 0; i < 8; i++) {
    float r = sqrt((float(i) + 0.5) / 8.0) * searchTexels;
    float a = spin + float(i) * 2.3999632;
    vec2 o = r * vec2(cos(a), sin(a));
    vec4 d = textureGather(nonuniformEXT(sampler2D(kTextures2D[tex], kSamplers[pc.perFrame.sampScene])), uvw.xy + o * size, 0);
    vec4 below = vec4(lessThan(d, vec4(uvw.z + size * (dot(o, dzduv) - 2.0 * (abs(dzduv.x) + abs(dzduv.y))))));
    blockers += dot(below, vec4(1.0));
    depthSum += dot(below, d);
  }
  // the whole search region lit, or in the shadow (under a crown): no penumbra to filter
  if (blockers == 0.0)
    return 1.0;
  if (blockers == 32.0)
    return 0.0;
  float above = max(uvw.z - depthSum / blockers, 0.0) * metersPerDepth;
  float radius = clamp(above * kSunAngularRadius * texelsPerMeter, 1.0, searchTexels);
  // the filter: 16 comparisons over a disk as wide as the penumbra
  uvw.z -= 0.5 * size * (abs(dzduv.x) + abs(dzduv.y));
  float lit = 0.0;
  for (int i = 0; i < 16; i++) {
    float r = sqrt((float(i) + 0.5) / 16.0) * radius;
    float a = spin + float(i) * 2.3999632;
    vec2 o = r * vec2(cos(a), sin(a));
    lit += textureBindless2DShadow(tex, pc.perFrame.sampShadow, uvw + size * vec3(o, dot(o, dzduv)));
  }
  return lit / 16.0;
}

// receiver plane depth bias: the depth gradient of a surface over the near shadow map (in its texture coordinates,
// v flipped), from the screen space derivatives of its shadow coordinates; the ground lit at a grazing angle no longer
// shadows itself (its depth changes by ~4 texels' size across a texel with the sun 15 deg high). Call it in uniform
// control flow (derivatives). The slope is limited to 0.5 m of depth per texel: steeper, the plane is no plane anymore.
vec2 shadowDepthGradient(vec4 s) {
  vec3 dx = dFdx(s.xyz / s.w);
  vec3 dy = dFdy(s.xyz / s.w);
  float det = dx.x * dy.y - dx.y * dy.x;
  if (abs(det) < 1e-20)
    return vec2(0.0);
  vec2 g = vec2(dy.y * dx.z - dx.y * dy.z, dx.x * dy.z - dy.x * dx.z) / det;
  float maxSlope = 0.5 * pc.perFrame.shadowFarScale.w * textureBindlessSize2D(pc.perFrame.texShadow).x;
  return clamp(g * vec2(1.0, -1.0), -maxSlope, maxSlope);
}

// the weight of a cascade at s (post-divide coordinates in [0..1]): 1 inside, fading out towards its border
float shadowCascadeWeight(vec3 s, float fadeStart) {
  float edge = max(abs(s.x - 0.5), abs(s.y - 0.5)) * 2.0;
  return s.z > 0.0 && s.z < 1.0 ? 1.0 - smoothstep(fadeStart, 1.0, edge) : 0.0;
}

vec3 shadowFarCoords(vec3 s) {
  return s * pc.perFrame.shadowFarScale.xyz + pc.perFrame.shadowFarOffset.xyz;
}

// the weight of the far cascade at f (its coordinates): it fades out towards the border of the box around the camera
// now, not of its map (cached, it moves in steps), so the shadows' reach slides smoothly; the box keeps 4% inside the map
float shadowFarWeight(vec3 f) {
  float edge = max(abs(f.x - 0.5 - pc.perFrame.shadowFarFade.x), abs(f.y - 0.5 - pc.perFrame.shadowFarFade.y)) * 2.0;
  return f.z > 0.0 && f.z < 1.0 ? 1.0 - smoothstep(0.85 * 0.96, 0.96, edge) : 0.0;
}

// farBias (m): the far lookup starts this far towards the sun (a crown skips its own leaves: crownSunlight() has them);
// dzduv: the receiver's depth gradient over the near map (shadowDepthGradient()), or zero
// wNear: the weight of the near cascade (shadowMapWeightNear())
float shadow(vec4 s, float farBias, vec2 dzduv, float wNear) {
  s = s / s.w;
  float near = wNear > 0.0 ? softShadow(pc.perFrame.texShadow, vec3(s.x, 1.0 - s.y, s.z + pc.perFrame.lightDir.w), dzduv) : 1.0;
  if (wNear >= 1.0)
    return near;
  vec3 f = shadowFarCoords(s.xyz);
  float wFar = shadowFarWeight(f);
  float far = 1.0;
  if (wFar > 0.0) {
    // its texels are ~13x larger: a larger bias
    float bias = pc.perFrame.lightDir.w - (0.4 + farBias) * pc.perFrame.shadowFarScale.w;
    far = mix(1.0, PCF3(pc.perFrame.texShadowFar, vec3(f.x, 1.0 - f.y, f.z + bias)), wFar);
  }
  return mix(far, near, wNear);
}

float shadow(vec4 s, float farBias, vec2 dzduv) {
  return shadow(s, farBias, dzduv, shadowCascadeWeight(s.xyz / s.w, 0.8));
}

float shadow(vec4 s, float farBias) {
  return shadow(s, farBias, vec2(0.0));
}

float shadow(vec4 s) {
  return shadow(s, 0.0, vec2(0.0));
}

// how much the near cascade knows at a point (everything up close, the leaves of a crown included)
float shadowMapWeightNear(vec4 s) {
  return shadowCascadeWeight(s.xyz / s.w, 0.8);
}

// how much the shadow maps know at a point: the trees around out to the far cascade
float shadowMapWeight(vec4 s) {
  s = s / s.w;
  return max(shadowCascadeWeight(s.xyz, 0.8), shadowFarWeight(shadowFarCoords(s.xyz)));
}

float sampleSSAO() {
  vec2 ssaoUV = gl_FragCoord.xy / vec2(textureBindlessSize2D(pc.perFrame.texSSAO));
  return textureBindless2D(pc.perFrame.texSSAO, pc.perFrame.sampSSAO, ssaoUV).r;
}
)";

// Shared GLSL: the main pass resolves exposed radiance compressed to [0..1) (Reinhard on the max channel), so the MSAA
// resolve averages perceptually; the passes after it decode it (injected as %RESOLVE_FUNC%)
const char* codeResolveFunc = R"(
#ifndef RESOLVE_FUNC_GLSL
#define RESOLVE_FUNC_GLSL
vec3 encodeResolved(vec3 x) {
  return x / (1.0 + max(x.r, max(x.g, x.b)));
}

vec3 decodeResolved(vec3 y) {
  return y / max(1.0 - max(y.r, max(y.g, y.b)), 1e-3);
}
#endif
)";

// Shared GLSL: the bindless textures and samplers, with LightweightVK's helpers, for the stages other than fragment
// shaders (LightweightVK declares them in fragment shaders itself; injected as %BINDLESS%)
const char* codeBindless = R"(
#ifndef BINDLESS_GLSL
#define BINDLESS_GLSL
layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 1) uniform sampler   kSamplers[];

vec4 textureBindless2DLod(uint textureid, uint samplerid, vec2 uv, float lod) {
  return textureLod(nonuniformEXT(sampler2D(kTextures2D[textureid], kSamplers[samplerid])), uv, lod);
}

ivec2 textureBindlessSize2D(uint textureid) {
  return textureSize(nonuniformEXT(kTextures2D[textureid]), 0);
}
#endif
)";

// Shared GLSL: wind texture lookup for vertex/compute shaders (injected as %WIND_FUNC%)
const char* codeWindFunc = R"(
%BINDLESS%

vec2 sampleWind(PerFrame pf, vec2 xz) {
  vec2 uv = xz / 128.0; // the wind texture is periodic and tiles the world every 128 m
  return textureBindless2DLod(pf.windTex, pf.windSamp, uv, 0.0).xy;
}
)";

// Shared GLSL: the trees in the wind (injected as %TREE_WIND%, after %WIND_FUNC% and %TREE_COMMON%). The animations of
// a prototype are in a wind along x and in one along z of its space: a tree blends the two by the wind at its base, so
// it bends downwind whichever way it is turned and the gusts of the wind texture (the ones of the grass) sweep through
// the forest. A sway of small angles: linear in them. The animation compute packs the two of a variant into its poses
const char* codeTreeWind = R"(
// the weights of the two animations of a tree with its base at 'base' (in the space of its prototype)
vec2 treeWindWeights(PerFrame pf, TreeInstance inst, vec3 base) {
  vec2 w = sampleWind(pf, instTransform(inst, base).xz);
  return instInverseRotate(inst, vec3(w.x, 0.0, w.y)).xz / kTreeWindRef;
}

SegmentAnim treeAnim(SegmentPoses poses, uint stride, TreeInstance inst, vec2 weights, uint segIndex) {
  SegmentPose p = poses.poses[instVariant(inst) * stride + segIndex];
  vec2 h0 = unpackHalf2x16(p.halves.x), h1 = unpackHalf2x16(p.halves.y), h2 = unpackHalf2x16(p.halves.z);
  vec2 h3 = unpackHalf2x16(p.halves.w), h4 = unpackHalf2x16(p.bendsX), h5 = unpackHalf2x16(p.bendsZ);
  vec3 q = weights.x * vec3(h0, h1.x) + weights.y * vec3(h1.y, h2);
  vec3 bend = weights.x * vec3(h3, h4.x) + weights.y * vec3(h4.y, h5);
  float angle = length(bend);
  return SegmentAnim(vec4(q, sqrt(max(1.0 - dot(q, q), 0.0))), vec4(weights.x * p.transX + weights.y * p.transZ, 0.0),
                     angle > 1e-6 ? vec4(bend / angle, angle) : vec4(1.0, 0.0, 0.0, 0.0));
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

// pnoise() and its gradient: x = the value, yz = the derivatives (Quilez, "gradient noise derivatives")
vec3 pnoiseD(vec2 p, float period) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  float x0 = mod(i.x, period);
  float x1 = mod(i.x + 1.0, period);
  vec2 g00 = hash22(vec2(x0, i.y)) * 2.0 - 1.0;
  vec2 g10 = hash22(vec2(x1, i.y)) * 2.0 - 1.0;
  vec2 g01 = hash22(vec2(x0, i.y + 1.0)) * 2.0 - 1.0;
  vec2 g11 = hash22(vec2(x1, i.y + 1.0)) * 2.0 - 1.0;
  float v00 = dot(g00, f);
  float v10 = dot(g10, f - vec2(1.0, 0.0));
  float v01 = dot(g01, f - vec2(0.0, 1.0));
  float v11 = dot(g11, f - vec2(1.0, 1.0));
  float k = v00 - v10 - v01 + v11;
  vec2 grad = g00 + u.x * (g10 - g00) + u.y * (g01 - g00) + u.x * u.y * (g00 - g10 - g01 + g11) +
              du * (u.yx * k + vec2(v10, v01) - v00);
  return vec3(v00 + u.x * (v10 - v00) + u.y * (v01 - v00) + u.x * u.y * k, grad);
}

// three octaves of pnoiseD()
vec3 pfbmD(vec2 p, float period) {
  return 0.5 * pnoiseD(p, period) + 0.25 * vec3(1.0, 2.0, 2.0) * pnoiseD(p * 2.0, period * 2.0) +
         0.125 * vec3(1.0, 4.0, 4.0) * pnoiseD(p * 4.0, period * 4.0);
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

// pworley() and the gradients of F1 and F2 (away from the nearest feature points)
vec2 pworleyD(vec2 p, float period, out vec2 dF1, out vec2 dF2) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  float F1 = 8.0, F2 = 8.0;
  vec2 d1 = vec2(0.0), d2 = vec2(0.0);
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 c = i + vec2(x, y);
      vec2 d = vec2(x, y) + hash22(vec2(mod(c.x, period), c.y)) - f;
      float dd = dot(d, d);
      if (dd < F1) {
        F2 = F1;
        d2 = d1;
        F1 = dd;
        d1 = d;
      } else if (dd < F2) {
        F2 = dd;
        d2 = d;
      }
    }
  }
  vec2 F = sqrt(vec2(F1, F2));
  dF1 = -d1 / max(F.x, 1e-6);
  dF2 = -d2 / max(F.y, 1e-6);
  return F;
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
  float seed;
  float collar;               // where a branch leaves the bark of its parent (from its base), 0 for the other segments
};

const float kCollarSwell = 0.3; // how much thicker a branch is where it leaves its parent (its collar)
const float kTreeWindRef = 0.5; // the wind of the trees' animations (a typical one; see codeTreeWind)

// animated transform of a segment: parent chain (quaternion + translation) and its own bend (axis, angle) around p0
struct SegmentAnim {
  vec4 rot;
  vec4 trans;
  vec4 bend;
};

// what the trees draw a segment with (see treeAnim()): its animations in a wind along x and in one along z, the
// rotations (xyz of the quaternions) and bends (axis * angle) as halves
struct SegmentPose {
  vec3 transX;
  uint bendsX; // bend x .z, bend z .x
  vec3 transZ;
  uint bendsZ; // bend z .yz
  uvec4 halves; // rot x .xy, rot x .z and rot z .x, rot z .yz, bend x .xy
};

struct TreeInfo {
  vec4 base;   // xyz = base position, w = species
  vec4 params; // x = season offset, y = evergreen, z = trunk lobes, w = lobe depth
  vec4 extra;  // x = tree height, y = how gnarled its trunk is (the giants), z = its trunk's random seed
};

struct TreeLeaf {
  vec3 pos; float size;      // rest position of the leaf base, size (leaf length)
  vec3 dir; uint segment;    // growth direction, segment the leaf is attached to
  vec3 normal; float segT;   // blade normal, attachment parameter on the segment
  float rnd; uint shape; float ao; uint kind; // kind: 0 = leaf, 1 = blossom, 2 = fruit
};

// a placed copy of a tree: the field trees use the identity instance, the forest instances prototypes
struct TreeInstance {
  vec4 posScale; // xyz = base position, w = scale
  vec2 rot;      // cos, sin of the rotation around Y
  float fade;    // geometry: opacity while cross-fading to the impostor; impostor: opacity of the geometry (the rest)
  uint bits;     // 0..7 = prototype, 8..15 = animation variant, 16..17 = rotation of the coverage samples
};

// a range of segments (or leaf clusters) drawn for each of a range of instances
struct TreeDraw {
  uint first;
  uint count;
  uint instFirst;
  uint pad;
};

// forest prototype: bounding sphere in its local space and its impostor atlases
struct ForestProto {
  vec4 sphere;
  uvec4 tex; // x = albedo + coverage, y = normal + AO, z = depth + translucency + specular weight (all premultiplied by
             // the coverage),
             // w = the mean extinction of the crown (float bits, 1/m)
};

layout(std430, buffer_reference) readonly buffer Segments { TreeSegment segments[]; };
layout(std430, buffer_reference) readonly buffer SegmentPoses { SegmentPose poses[]; };
layout(std430, buffer_reference) readonly buffer Trees { TreeInfo trees[]; };
layout(std430, buffer_reference) readonly buffer Leaves { TreeLeaf leaves[]; };
layout(std430, buffer_reference) readonly buffer TreeInstances { TreeInstance instances[]; };
layout(std430, buffer_reference) readonly buffer TreeDraws { TreeDraw draws[]; };
layout(std430, buffer_reference) readonly buffer ForestProtos { ForestProto protos[]; };
// the forest's indirect draws (see codeForestIndirect): the trees of a mesh draw are its last word
layout(std430, buffer_reference) readonly buffer TreeCmds { uvec4 cmds[]; };

// the trees of a draw: from its indirect command, or one (cmds = 0)
uint treesInDraw(uvec2 cmds, uint drawID) {
  return cmds == uvec2(0u) ? 1u : TreeCmds(cmds).cmds[drawID].w;
}

vec3 instRotate(TreeInstance inst, vec3 v) {
  return vec3(inst.rot.x * v.x + inst.rot.y * v.z, v.y, -inst.rot.y * v.x + inst.rot.x * v.z);
}

vec3 instInverseRotate(TreeInstance inst, vec3 v) {
  return vec3(inst.rot.x * v.x - inst.rot.y * v.z, v.y, inst.rot.y * v.x + inst.rot.x * v.z);
}

vec3 instTransform(TreeInstance inst, vec3 p) {
  return inst.posScale.xyz + instRotate(inst, p * inst.posScale.w);
}

uint instProto(TreeInstance inst) {
  return inst.bits & 0xFFu;
}

uint instVariant(TreeInstance inst) {
  return (inst.bits >> 8u) & 0xFFu;
}

uint instSampleRotation(TreeInstance inst) {
  return (inst.bits >> 16u) & 3u;
}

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

vec2 hash2(vec2 p) {
  p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return -1.0 + 2.0 * fract(sin(p) * 43758.5453123);
}

// periodic: the lattice wraps every 'period' cells, so the wind texture tiles
float gradientNoise(vec2 p, float period) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 i1 = mod(i + 1.0, period);
  i = mod(i, period);
  // quintic Hermite for C2 continuity (no jerky derivative discontinuities)
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  return mix(mix(dot(hash2(vec2(i.x, i.y)), f - vec2(0.0, 0.0)),
                 dot(hash2(vec2(i1.x, i.y)), f - vec2(1.0, 0.0)), u.x),
             mix(dot(hash2(vec2(i.x, i1.y)), f - vec2(0.0, 1.0)),
                 dot(hash2(vec2(i1.x, i1.y)), f - vec2(1.0, 1.0)), u.x), u.y);
}

float fbm(vec2 p, float period) {
  float value = 0.0;
  float amplitude = 0.5;
  float frequency = 1.0;
  for (int i = 0; i < 5; i++) {
    value += amplitude * gradientNoise(p * frequency, period * frequency);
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

  // integer frequencies keep the texture periodic
  float windFreq = max(round(pc.windFreq), 1.0);
  float gustFreq = max(round(pc.gustFreq), 1.0);

  // wind direction vector
  vec2 windDir = vec2(pc.windDirX, pc.windDirY);
  vec2 windPerp = vec2(-windDir.y, windDir.x); // perpendicular for cross-flow

  // scroll noise along wind direction
  float scrollT = pc.time * pc.windSpeed * 0.15;
  vec2 windUV = uv * windFreq + windDir * scrollT + windPerp * scrollT * 0.3;

  // domain warp: distort sampling coords with high-freq noise scaled by wind strength
  // produces turbulent eddies at strong wind (Ghost of Tsushima technique)
  float warpScale = 0.4 * pc.windStrength;
  vec2 warpUV = uv * windFreq * 3.0 + windDir * pc.time * 0.2;
  vec2 warp = vec2(gradientNoise(warpUV, 3.0 * windFreq), gradientNoise(warpUV + vec2(7.3, 2.9), 3.0 * windFreq));
  windUV += warp * warpScale;

  float noiseX = fbm(windUV, windFreq);
  float noiseZ = fbm(windUV + vec2(5.2, 1.3), windFreq);

  // broad rolling gusts (low frequency, slow movement)
  vec2 gustUV = uv * gustFreq + windDir * pc.time * 0.07;
  float gust = fbm(gustUV + vec2(17.0, 31.0), gustFreq);
  gust = smoothstep(-0.3, 0.6, gust); // soft gust envelope

  // directional base wind + noise variation + gusts along wind direction
  vec2 wind = windDir * pc.windStrength * 0.5
            + vec2(noiseX, noiseZ) * pc.windStrength
            + windDir * gust * pc.gustStrength;

  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(wind, 0.0, 1.0));
}
)";

// Shared GLSL: integer hash and value noise with analytic derivatives; reproduced bit-exactly on the CPU (injected as %HASH_FUNC%)
const char* codeHashFunc = R"(
#ifndef HASH_FUNC_GLSL
#define HASH_FUNC_GLSL
uvec2 pcg2d(uvec2 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v ^= v >> 16u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v ^= v >> 16u;
  return v;
}

// [0..1), exact in fp32
float hashCell(ivec2 p) {
  return float(pcg2d(uvec2(p)).x >> 8u) * (1.0 / 16777216.0);
}

// value noise in [-1..1] with its analytic derivatives in yz (Quilez)
vec3 noised(vec2 p) {
  vec2 fl = floor(p);
  ivec2 i = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  float a = hashCell(i);
  float b = hashCell(i + ivec2(1, 0));
  float c = hashCell(i + ivec2(0, 1));
  float d = hashCell(i + ivec2(1, 1));
  float k1 = b - a;
  float k2 = c - a;
  float k4 = a - b - c + d;
  return vec3(2.0 * (a + k1 * u.x + k2 * u.y + k4 * u.x * u.y) - 1.0, 2.0 * du * vec2(k1 + k4 * u.y, k2 + k4 * u.x));
}

const mat2 kOctaveRot = mat2(0.8, -0.6, 0.6, 0.8);

float fbmValue(vec2 p, int octaves) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < octaves; i++) {
    s += a * noised(p).x;
    a *= 0.5;
    p = kOctaveRot * p * 2.0 + vec2(1.7, 9.2);
  }
  return s;
}

// the water standing on the ground after rain [0..1]: in the hollows (curvature > 0) of flat, wet ground (the topographic
// wetness index) and in the dips of its microrelief, three scales of it: where the water gathers (~30 m), the puddles
// (~9 m), the small ones and the ragged shores (~2.5 m, faded out below the pixel footprint); a few large puddles among
// many small ones. level [0..1] rises with the rain: they grow from their deepest parts out and shrink back into them;
// mud = their shores and the ground still soaked where they stood (the level they reached, soaked >= level). The shore
// widens with the footprint: far away, the puddles smaller than a pixel blend into the ground instead of flickering
float puddleShare(vec2 p, float wetIndex, float slope, float curvature, float level, float soaked, float footprint, out float depth,
                  out float mud) {
  depth = -1.0;
  mud = 0.0;
  if (soaked <= 0.0)
    return 0.0;
  float flatGround = 1.0 - smoothstep(0.02, 0.06, slope);
  if (flatGround <= 0.0)
    return 0.0;
  float dips = 0.45 * noised(p * 0.035 + vec2(-4.7, 2.3)).x + 0.35 * noised(p * 0.11).x +
               0.2 * noised(p * 0.4 + vec2(3.1, 7.7)).x * (1.0 - smoothstep(0.5, 2.0, footprint));
  float gather = 0.25 * wetIndex + max(curvature, 0.0);
  float base = 0.4 * dips - 0.27;
  depth = level * gather + base;
  mud = flatGround * smoothstep(-0.06, 0.0, soaked * gather + base);
  return level > 0.0 ? flatGround * smoothstep(0.0, 0.06 + 0.08 * footprint, depth) : 0.0;
}

float puddleShare(vec2 p, float wetIndex, float slope, float curvature, float level, float footprint) {
  float depth, mud;
  return puddleShare(p, wetIndex, slope, curvature, level, level, footprint, depth, mud);
}
#endif
)";

// Shared GLSL: the maps of the terrain, near and far (injected as %TERRAIN_MAP%); needs %CONSTS% and kTextures2D[],
// kSamplers[] (fragment shaders) or %BINDLESS%
const char* codeTerrainMap = R"(
#ifndef TERRAIN_MAP_GLSL
#define TERRAIN_MAP_GLSL
// 0 = near map, 1 = far map
float terrainFarBlend(vec2 p) {
  return smoothstep(kWorldHalf - kTerrainBlendWidth, kWorldHalf - 16.0 * kNearTexel, max(abs(p.x), abs(p.y)));
}

// the mip levels of the near and far maps for a footprint (m)
vec2 terrainLod(float footprint) {
  return max(log2(footprint / vec2(kNearTexel, kFarTexel)), 0.0);
}

// the near map covers the world, the far map the far heightfield around it
vec4 terrainMap(uint texNear, uint texFar, uint samp, vec2 p, vec2 lod) {
  float t = terrainFarBlend(p);
  vec4 a = vec4(0.0);
  if (t < 1.0)
    a = textureBindless2DLod(texNear, samp, p / (2.0 * kWorldHalf) + 0.5, lod.x);
  if (t > 0.0)
    a = mix(a, textureBindless2DLod(texFar, samp, p / (2.0 * kFarHalf) + 0.5, lod.y), t);
  return a;
}
#endif
)";

// Shared GLSL: terrain sampling (injected as %TERRAIN_FUNC%); needs %CONSTS%, %HASH_FUNC%, kTextures2D[], kSamplers[] and pc.perFrame
const char* codeTerrainFunc = R"(
%TERRAIN_MAP%
// procedural detail below the heightmap resolution (wavelengths 16, 8 and 4 m), faded out where the mesh is too coarse
float terrainDetail(vec2 p, float spacing) {
  float h = 0.0;
  float lambda = 16.0;
  float amp = 0.25;
  for (int i = 0; i != 3; i++) {
    float w = 1.0 - smoothstep(0.25 * lambda, 0.5 * lambda, spacing);
    h += amp * w * noised(p / lambda + vec2(float(i) * 17.31, float(i) * 7.17)).x;
    lambda *= 0.5;
    amp *= 0.5;
  }
  return h;
}

float heightTexel(uint tex, vec2 uv, float mip) {
  return textureBindless2DLod(tex, pc.perFrame.sampTerrain, uv, mip).r;
}

// cubic B-spline filtering from 4 bilinear taps at an integer mip level
float heightBicubic(uint tex, vec2 uv, float mip, float size) {
  float sz = size * exp2(-mip);
  vec2 st = uv * sz - 0.5;
  vec2 i = floor(st);
  vec2 f = st - i;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;
  vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
  vec2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
  vec2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
  vec2 w3 = f3 / 6.0;
  vec2 s0 = w0 + w1;
  vec2 s1 = w2 + w3;
  vec2 c0 = (i - 0.5 + w1 / s0) / sz;
  vec2 c1 = (i + 1.5 + w3 / s1) / sz;
  return s0.y * (s0.x * heightTexel(tex, c0, mip) + s1.x * heightTexel(tex, vec2(c1.x, c0.y), mip)) +
         s1.y * (s0.x * heightTexel(tex, vec2(c0.x, c1.y), mip) + s1.x * heightTexel(tex, c1, mip));
}

float heightMap(uint tex, vec2 uv, float mip, float size) {
  float m0 = floor(mip);
  float h = heightBicubic(tex, uv, m0, size);
  if (mip > m0)
    h = mix(h, heightBicubic(tex, uv, m0 + 1.0, size), mip - m0);
  return h;
}

// terrain height for a mesh with the given vertex spacing: coarser meshes see smoother (prefiltered) heights
float terrainHeight(vec2 p, float spacing) {
  float t = terrainFarBlend(p);
  float h = 0.0;
  if (t < 1.0)
    h = heightMap(pc.perFrame.texHeight, p / (2.0 * kWorldHalf) + 0.5, max(log2(spacing / kNearTexel), 0.0), float(kHeightmapSize));
  if (t > 0.0)
    h = mix(h, heightMap(pc.perFrame.texHeightFar, p / (2.0 * kFarHalf) + 0.5, max(log2(spacing / kFarTexel), 0.0), float(kFarHeightmapSize)), t);
  return h + terrainDetail(p, spacing);
}

vec4 terrainSample(uint texNear, uint texFar, vec2 p, float footprint) {
  return terrainMap(texNear, texFar, pc.perFrame.sampTerrain, p, terrainLod(footprint));
}

// r = curvature (0.5 = flat, > 0.5 = concave), g = canopy cover, b = rock breakup, a = tan(slope) / 4
vec4 terrainAttrib(vec2 p, float footprint) {
  return terrainSample(pc.perFrame.texAttrib, pc.perFrame.texAttribFar, p, footprint);
}

// r = wetness, g = conifer share, b = tree vigour, a = stand noise
vec4 terrainEco(vec2 p, float footprint) {
  return terrainSample(pc.perFrame.texEco, pc.perFrame.texEcoFar, p, footprint);
}
)";

// Terrain generation follows the production pipelines of Ubisoft's open worlds ("Ghost Recon Wildlands: Terrain Tools and
// Technology", Werle and Martinez, GDC 2017; "Procedural World Generation of Far Cry 5", Carrier, GDC 2018): a large
// landmass is eroded at a coarse resolution, then the detail is added on top of it. Noise alone makes no mountains: their
// shape comes from the rivers cutting into rock as it rises. The macro relief here is grown by the stream power law
// (Cordonnier et al. 2016, "Large Scale Terrain Generation from Tectonic Uplift and Fluvial Erosion"; Schott et al. 2023,
// "Large-scale Terrain Authoring Through Interactive Erosion Simulation"): the ground rises with a painted uplift, the
// water carves it at a rate of K * A^0.5 * S (A = the drained area, S = the slope), and the hillslopes between the
// channels collapse to their angle of repose (talus, thermal erosion). The result has the statistics of real mountains:
// dendritic valleys graded to the plains, sharp crests, slopes of 30-40 degrees that rarely go beyond 45.

// Shared GLSL: the large-scale layout of the landscape (injected as %TERRAIN_LAYOUT%; needs %HASH_FUNC%)
const char* codeTerrainLayout = R"(
#ifndef TERRAIN_LAYOUT_GLSL
#define TERRAIN_LAYOUT_GLSL
// the domain warp of the layout (in km)
vec2 terrainWarp(vec2 q) {
  return q + 1.2 * vec2(fbmValue(q * 0.3 + vec2(3.1, 7.7), 4), fbmValue(q * 0.3 + vec2(9.4, 1.3), 4));
}

// the tectonic uplift (0..1): mountain ranges separated by wide valleys, the central valley around the origin stays low
float terrainUplift(vec2 p) {
  vec2 q = p * 0.001; // km
  vec2 qw = terrainWarp(q);
  float ranges = smoothstep(-0.2, 0.35, fbmValue(qw * 0.12 + vec2(5.0, 2.0), 3));
  float massif = 0.55 + 0.45 * smoothstep(-0.3, 0.4, fbmValue(qw * 0.5 + vec2(1.0, 4.0), 4)); // higher and lower massifs
  return smoothstep(1.2, 4.5, length(q)) * smoothstep(-0.1, 0.5, ranges) * massif;
}
#endif
)";

// Macro erosion, one step (Jacobi, ping-pong): x = height, y = drained area (m^2), z = the area passed on per unit slope
// (y / the sum of the downhill slopes: multiple flow directions, Quinn et al. 1991), w = uplift
const char* codeTerrainErodeCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout (set = 0, binding = 2, rgba32f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  vec2 origin;
  float texel;
  uint size;
  uint texIn;
  uint texOut;
  uint init;
} pc;

%HASH_FUNC%
%TERRAIN_LAYOUT%

const float kUpliftRate = 3.9e-3; // m / year
const float kErodibility = 2.5e-6; // 1 / year (with A in m^2)
const float kTimeStep = 2500.0;    // years

vec4 cell(ivec2 c) {
  return imageLoad(kTextures2DInOut[pc.texIn], clamp(c, ivec2(0), ivec2(int(pc.size) - 1)));
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.size) || xy.y >= int(pc.size))
    return;
  vec2 p = pc.origin + (vec2(xy) + 0.5) * pc.texel;
  float area = pc.texel * pc.texel;
  if (pc.init != 0u) {
    float u = terrainUplift(p);
    float h = 200.0 * u + 30.0 * fbmValue(p * 0.002, 4) * smoothstep(0.0, 0.3, u);
    imageStore(kTextures2DInOut[pc.texOut], xy, vec4(max(h, 0.0), area, 0.0, u));
    return;
  }
  vec4 c = cell(xy);
  // the base level: the rivers leave the domain at sea level
  if (any(equal(xy, ivec2(0))) || any(equal(xy, ivec2(int(pc.size) - 1)))) {
    imageStore(kTextures2DInOut[pc.texOut], xy, vec4(0.0, area, 0.0, c.w));
    return;
  }
  // the angle of repose varies with the strength of the rock: cliffs where it is hard
  float talus = 0.55 + 0.35 * smoothstep(-0.3, 0.5, fbmValue(p * 0.0017 + vec2(7.0, 3.0), 4));
  const ivec2 kOffsets[8] =
      ivec2[8](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1), ivec2(1, 1), ivec2(1, -1), ivec2(-1, 1), ivec2(-1, -1));
  vec4 n[8];
  float d[8];
  float h = c.x;
  for (int k = 0; k != 8; k++) {
    n[k] = cell(xy + kOffsets[k]);
    d[k] = (k < 4 ? 1.0 : 1.41421356) * pc.texel;
    h = min(h, n[k].x + talus * d[k]); // hillslopes steeper than the talus collapse
  }
  // the drained area: this cell's own plus the shares of the uphill neighbors
  float A = area;
  float slopes = 0.0, w = 0.0, wInvD = 0.0, wH = 0.0;
  for (int k = 0; k != 8; k++) {
    float s = (h - n[k].x) / d[k];
    A += n[k].z * max(-s, 0.0);
    if (s > 0.0) {
      float ws = pow(s, 1.5);
      slopes += s;
      w += ws;
      wInvD += ws / d[k];
      wH += ws * n[k].x;
    }
  }
  // stream power, implicit towards the downhill neighbors (stable at any step)
  float rise = kTimeStep * kUpliftRate * c.w;
  if (w > 0.0) {
    float f = kTimeStep * kErodibility * sqrt(A) * wInvD / w;
    h = (h + rise + f * wH / w) / (1.0 + f);
  } else {
    h += rise; // a pit: it fills until it overflows
  }
  imageStore(kTextures2DInOut[pc.texOut], xy, vec4(max(h, 0.0), A, slopes > 0.0 ? A / slopes : 0.0, c.w));
}
)";

// Terrain generator: the eroded macro relief (B-spline filtered) plus the detail below its resolution, written into a R32F
// heightmap
const char* codeTerrainGenCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, r32f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  vec2 origin; // world position of texel (0, 0)'s corner
  float texel; // meters per texel
  uint size;
  uint texOut;
  int octaves; // detail octaves: fewer for the coarser far heightmap
  uint texMacro;
  float macroHalf;
  uint macroSize;
} pc;

%HASH_FUNC%
%TERRAIN_LAYOUT%

// gradient noise in about [-1..1] with analytic derivatives (Quilez)
vec3 gnoised(vec2 p) {
  vec2 fl = floor(p);
  ivec2 i = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  float aa = hashCell(i) * 6.2831853;
  float ab = hashCell(i + ivec2(1, 0)) * 6.2831853;
  float ac = hashCell(i + ivec2(0, 1)) * 6.2831853;
  float ad = hashCell(i + ivec2(1, 1)) * 6.2831853;
  vec2 ga = vec2(cos(aa), sin(aa));
  vec2 gb = vec2(cos(ab), sin(ab));
  vec2 gc = vec2(cos(ac), sin(ac));
  vec2 gd = vec2(cos(ad), sin(ad));
  float va = dot(ga, f);
  float vb = dot(gb, f - vec2(1.0, 0.0));
  float vc = dot(gc, f - vec2(0.0, 1.0));
  float vd = dot(gd, f - vec2(1.0, 1.0));
  float k = va - vb - vc + vd;
  return 1.4 * vec3(va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * k,
                    ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd) + du * (u.yx * k + vec2(vb, vc) - va));
}

// derivative-damped fBm (Quilez): the detail fades where it is already steep, sharp crests and smoother hollows
float erodedFbm(vec2 p, int octaves) {
  float s = 0.0;
  float a = 0.5;
  vec2 d = vec2(0.0);
  for (int i = 0; i < octaves; i++) {
    vec3 n = gnoised(p);
    d += n.yz;
    s += a * n.x / (1.0 + dot(d, d));
    a *= 0.5;
    p = kOctaveRot * p * 2.0 + vec2(7.1, 2.9);
  }
  return s;
}

// the eroded relief, cubic B-spline filtered (C2: no creases along the texels of the coarse grid); x = height, y = uplift
vec2 macroRelief(vec2 p) {
  vec2 t = (p + pc.macroHalf) / (2.0 * pc.macroHalf) * float(pc.macroSize) - 0.5;
  vec2 i = floor(t);
  vec2 f = t - i;
  vec2 f2 = f * f, f3 = f2 * f;
  vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
  vec2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
  vec2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
  vec2 w3 = f3 / 6.0;
  vec4 wx = vec4(w0.x, w1.x, w2.x, w3.x), wy = vec4(w0.y, w1.y, w2.y, w3.y);
  vec2 r = vec2(0.0);
  for (int y = 0; y != 4; y++)
    for (int x = 0; x != 4; x++) {
      ivec2 c = clamp(ivec2(i) + ivec2(x - 1, y - 1), ivec2(0), ivec2(int(pc.macroSize) - 1));
      r += wx[x] * wy[y] * texelFetch(kTextures2D[pc.texMacro], c, 0).xw;
    }
  return r;
}

float terrainShape(vec2 p, int octaves) {
  vec2 q = p * 0.001; // km
  vec2 qw = terrainWarp(q);
  float dist = length(q);
  vec2 macro = macroRelief(p);
  // the rock detail below the macro grid: gullies, spurs and outcrops on the slopes of the ranges
  float rock = smoothstep(0.05, 0.4, macro.y) * smoothstep(30.0, 300.0, macro.x);
  float detail = rock * 30.0 * erodedFbm(qw * 2.5 + vec2(2.3, 8.1), octaves);
  // hills: stronger where no mountain range rises, plus rolling relief of a few hundred meters; both fade out towards
  // the central meadow
  float ranges = smoothstep(-0.2, 0.35, fbmValue(qw * 0.12 + vec2(5.0, 2.0), 3));
  float hills = fbmValue(qw * 0.8, 5);
  float hillAmp = mix(3.0, mix(80.0, 140.0, 1.0 - ranges), smoothstep(0.1, 1.5, dist));
  float rolling = fbmValue(qw * 2.6 + vec2(4.1, 0.3), 4);
  float rollAmp = 38.0 * smoothstep(0.25, 1.5, dist);
  return hillAmp * hills + rollAmp * rolling + macro.x + detail;
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.size) || xy.y >= int(pc.size))
    return;
  vec2 p = pc.origin + (vec2(xy) + 0.5) * pc.texel;
  imageStore(kTextures2DInOut[pc.texOut], xy, vec4(terrainShape(p, pc.octaves)));
}
)";

// Terrain attributes and ecology from the heightmap and its wetness (RGBA8 each):
//  attributes: r = curvature, g = canopy cover, b = rock breakup, a = tan(slope) / 4
//  ecology:    r = wetness, g = conifer share, b = tree vigour (size), a = stand noise (dominant species patches)
const char* codeTerrainAttribCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba8) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  vec2 origin;
  float texel;
  uint size;
  uint texHeight;
  uint texOut;
  uint texWetness;
  uint texEcoOut;
  uint samp;
} pc;

%HASH_FUNC%

float H(ivec2 c) {
  return texelFetch(kTextures2D[pc.texHeight], clamp(c, ivec2(0), ivec2(int(pc.size) - 1)), 0).r;
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.size) || xy.y >= int(pc.size))
    return;
  vec2 p = pc.origin + (vec2(xy) + 0.5) * pc.texel;
  float h = H(xy);
  vec2 grad = vec2(H(xy + ivec2(1, 0)) - H(xy - ivec2(1, 0)), H(xy + ivec2(0, 1)) - H(xy - ivec2(0, 1))) / (2.0 * pc.texel);
  float slope = length(grad); // tangent of the slope angle

  // curvature over a few scales (in meters of height per 8 m): positive in gullies and valleys, negative on ridges
  float curv = 0.0;
  for (int r = 1; r <= 4; r *= 2) {
    float lap = H(xy + ivec2(r, 0)) + H(xy - ivec2(r, 0)) + H(xy + ivec2(0, r)) + H(xy - ivec2(0, r)) - 4.0 * h;
    curv += lap / (float(r) * pc.texel);
  }
  curv = clamp(0.5 + curv * 0.15, 0.0, 1.0);

  float breakup = fbmValue(p * 0.02, 4) * 0.5 + 0.5;
  float curvature = curv * 2.0 - 1.0;
  float wet = textureLod(sampler2D(kTextures2D[pc.texWetness], kSamplers[pc.samp]), (vec2(xy) + 0.5) / float(pc.size), 0.0).r;

  // slope over ~32 m for land use: flat valley floors versus hillsides
  int r = max(1, int(32.0 / pc.texel + 0.5));
  vec2 gradL = vec2(H(xy + ivec2(r, 0)) - H(xy - ivec2(r, 0)), H(xy + ivec2(0, r)) - H(xy - ivec2(0, r))) / (2.0 * float(r) * pc.texel);
  float slopeL = length(gradL);
  int r2 = 2 * r;
  vec2 gradXL = vec2(H(xy + ivec2(r2, 0)) - H(xy - ivec2(r2, 0)), H(xy + ivec2(0, r2)) - H(xy - ivec2(0, r2))) / (2.0 * float(r2) * pc.texel);

  // ragged natural boundaries: the large-scale masks look up a domain-warped position
  vec2 q = p + 150.0 * vec2(fbmValue(p * 0.004 + vec2(1.3, 7.1), 3), fbmValue(p * 0.004 + vec2(8.2, 3.4), 3));

  // aspect: slopes facing the sun are warmer and drier, shaded slopes cooler and moister
  float warmth = dot(-grad / max(slope, 1e-4), vec2(0.8, 0.6)) * smoothstep(0.05, 0.4, slope);
  // temperature as an altitude: the tree line climbs on sunny slopes
  float hEff = h - 180.0 * warmth + 120.0 * fbmValue(q * 0.003 + vec2(5.2, 0.4), 3);

  // altitudinal zones: lowland broadleaves -> montane mixed forest -> subalpine conifers -> tree line -> alpine meadows
  float climate = 1.0 - smoothstep(1550.0, 1950.0, hEff);
  // soil: forests hold on to slopes up to ~40 degrees (the terrain shades the ground under them as forest floor, not
  // rock); cliffs and outcrops break them up, and the soil is thinner on convex ridges
  float slope1 = 1.0 - inversesqrt(1.0 + slope * slope);
  float outcrop = smoothstep(0.16, 0.36, slope1 + 0.12 * (breakup - 0.5) - 0.25 * curvature);
  float cliff = smoothstep(1.0, 1.5, 0.5 * (slopeL + length(gradXL)) + 0.4 * (breakup - 0.5));
  float soil = (1.0 - cliff) * (1.0 - 0.5 * outcrop) * (1.0 - 0.3 * smoothstep(0.2, 0.8, -curvature));
  // waterlogged flats: fens and wet meadows instead of forest
  float fen = smoothstep(0.8, 0.95, wet) * (1.0 - smoothstep(0.03, 0.08, slopeL));
  // land use: about half of the flat, low valley floors are kept open as hay meadows and pastures; the central meadow
  float pasture = (1.0 - smoothstep(0.05, 0.14, slopeL)) * (1.0 - smoothstep(700.0, 1000.0, h)) *
                  smoothstep(-0.1, 0.1, fbmValue(q * 0.0006 + vec2(2.7, 5.5), 3));
  pasture = max(pasture, 1.0 - smoothstep(350.0, 750.0, length(q)));
  // disturbance: glades of a few hundred meters (windthrow, old burns) and small gaps where old trees fell
  float glade = smoothstep(0.30, 0.45, fbmValue(q * 0.0022 + vec2(6.1, 0.7), 4));
  glade = max(glade, 0.85 * smoothstep(0.35, 0.5, fbmValue(q * 0.011 + vec2(3.3, 9.9), 3)));
  // climate and soil thin the forest out gradually (the tree line is a wide belt of scattered, stunted trees); land use
  // and disturbance cut it with crisp, ragged edges a few tens of meters wide
  float open = (1.0 - fen) * (1.0 - pasture) * (1.0 - glade);
  open = smoothstep(0.42, 0.58, open + 0.12 * fbmValue(p * 0.03 + vec2(2.2, 6.6), 3));
  float canopy = smoothstep(0.05, 0.75, climate * soil) * open;

  // tree size: stunted towards the tree line, on dry ridges and thin soil
  float vigour = mix(1.0, 0.45, smoothstep(1250.0, 1950.0, hEff)) * mix(0.75, 1.0, soil) * mix(0.85, 1.1, wet);

  // conifer share: rises with altitude and on shaded slopes; broadleaves line the streams; mixed stands vary
  float conifer = 0.15 + 0.8 * smoothstep(250.0, 900.0, hEff) - 0.3 * warmth - 0.45 * smoothstep(0.6, 0.9, wet) +
                  0.5 * fbmValue(q * 0.0015 + vec2(4.4, 2.2), 3);
  conifer = mix(clamp(conifer, 0.0, 1.0), 0.85, smoothstep(1450.0, 1850.0, hEff));
  // species patches of about a hundred meters: one species dominates a stand
  float stand = clamp(fbmValue(q * 0.008 + vec2(7.7, 1.9), 3) * 0.8 + 0.5, 0.0, 1.0);

  imageStore(kTextures2DInOut[pc.texOut], xy, vec4(curv, canopy, breakup, clamp(slope * 0.25, 0.0, 1.0)));
  imageStore(kTextures2DInOut[pc.texEcoOut], xy, vec4(wet, conifer, clamp(vigour, 0.0, 1.0), stand));
}
)";

// Terrain vertex shader: CDLOD patches (Strugar 2009), one instance per selected quadtree node, indexed grid
const char* codeTerrainVS = R"(
invariant gl_Position; // the depth prepass and the main pass get the same depth (an equal depth test)
layout (location=0) out vec3 v_WorldPos;
layout (location=1) out vec4 v_ShadowCoords;

%BINDLESS%

%PER_FRAME%

struct TerrainNode {
  vec2 origin;
  uint lod;
  uint pad;
};

layout(std430, buffer_reference) readonly buffer TerrainNodes {
  TerrainNode nodes[];
};

layout(push_constant) uniform constants {
  PerFrame perFrame;
  TerrainNodes nodes;
} pc;

%CONSTS%
%HASH_FUNC%
%TERRAIN_FUNC%

void main() {
  TerrainNode node = pc.nodes.nodes[gl_InstanceIndex];
  ivec2 g = ivec2(gl_VertexIndex % (kPatchQuads + 1), gl_VertexIndex / (kPatchQuads + 1));
  float spacing = kLeafNodeSize * exp2(float(node.lod)) / float(kPatchQuads);
  vec2 xz = node.origin + vec2(g) * spacing;
  vec3 cam = pc.perFrame.cameraPos.xyz;

  // morph: approaching the outer range of its level, every odd vertex collapses onto its even neighbor,
  // so the patch turns into the grid of the next coarser level and meets the neighboring coarser patches exactly
  float range = pc.perFrame.terrainLodBase * exp2(float(node.lod));
  float morphStart = mix(node.lod == 0u ? 0.0 : 0.5 * range, range, 0.65);
  float morphEnd = 0.98 * range;
  float dist = distance(vec3(xz.x, terrainHeight(xz, spacing), xz.y), cam);
  float k = clamp((dist - morphStart) / (morphEnd - morphStart), 0.0, 1.0);
  xz -= vec2(g & 1) * (k * spacing);
  // the effective spacing makes the prefiltered height match the coarser level at full morph
  vec3 pos = vec3(xz.x, terrainHeight(xz, spacing * (1.0 + k)), xz.y);

  v_WorldPos = pos;
  v_ShadowCoords = pc.perFrame.light * vec4(pos - cam, 1.0);
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(pos - cam, 1.0);
#ifdef COARSE_RATES
  gl_PrimitiveShadingRateEXT = dist > kCoarseTerrainDist ? 5 : 0; // 2x2 or 1x1 (see the main pass)
#endif
}
)";

// Terrain fragment shader: per-pixel normals from the heightmap, procedural materials, snow line, aerial perspective
const char* codeTerrainFS = R"(
layout (location=0) in vec3 v_WorldPos;
layout (location=1) in vec4 v_ShadowCoords;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  uvec2 nodes;
} pc;

%CONSTS%
%HASH_FUNC%
%TERRAIN_FUNC%
%SHADOW_FUNC%
%AERIAL_FUNC%

// triplanar gradient of a few value noise octaves: rugged rock detail far below the heightmap resolution
vec3 rockBump(vec3 p, vec3 N, float footprint) {
  vec3 w = pow(abs(N), vec3(4.0));
  w /= w.x + w.y + w.z;
  vec3 g = vec3(0.0);
  float freq = 0.08;
  float amp = 1.0;
  for (int i = 0; i != 4; i++) {
    float fade = 1.0 - smoothstep(0.15, 0.5, footprint * freq); // noise cells smaller than a few pixels alias
    if (fade <= 0.0)
      break;
    vec3 nx = noised(p.zy * freq);
    vec3 ny = noised(p.xz * freq);
    vec3 nz = noised(p.xy * freq);
    g += amp * fade * (w.x * vec3(0.0, nx.z, nx.y) + w.y * vec3(ny.y, 0.0, ny.z) + w.z * vec3(nz.y, nz.z, 0.0));
    freq *= 2.7;
    amp *= 0.55;
  }
  return g - N * dot(g, N);
}

// Distant vegetation: where the grass blades end, the terrain has to look like the canopy they form. A grass canopy seen
// from afar is not a flat color: its patches show at every scale (species, moisture, flowering, grazing), its slopes are
// lit as slopes, it changes with the view (the tips at grazing angles, the darker bases from above) and the wind runs over
// it in waves (the blades bend and show their lighter, glossier sides: the gusts of Ghost of Tsushima's fields).

// cheap value noise in [-1..1] (a short integer hash: the patches need no statistical quality)
float cheapHash(ivec2 c) {
  uint h = uint(c.x) * 0x27d4eb2du ^ uint(c.y) * 0x165667b1u;
  h ^= h >> 15u;
  h *= 0x2c1b3c6du;
  h ^= h >> 12u;
  return float(h >> 8u) * (2.0 / 16777216.0) - 1.0;
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = p - i;
  vec2 u = f * f * (3.0 - 2.0 * f);
  ivec2 c = ivec2(i);
  return mix(mix(cheapHash(c), cheapHash(c + ivec2(1, 0)), u.x), mix(cheapHash(c + ivec2(0, 1)), cheapHash(c + ivec2(1, 1)), u.x), u.y);
}

// fBm whose octaves fade out one by one as they shrink below a few pixels (no aliasing, but no scale ever goes missing:
// some octave is always close to the pixel size); in about [-1..1]
float patchNoise(vec2 p, float freq, int octaves, float footprint) {
  float s = 0.0, norm = 0.0, amp = 1.0;
  for (int i = 0; i != octaves; i++) {
    float fade = 1.0 - smoothstep(0.12, 0.45, footprint * freq);
    s += amp * fade * valueNoise(p * freq + vec2(float(i) * 7.13, float(i) * 3.71));
    norm += amp;
    amp *= 0.6;
    freq *= 2.3;
  }
  return s / norm * 1.6;
}

// tussocks and hummocks: the gentle relief of a meadow below the heightmap (its gradient, filtered by the footprint)
vec3 meadowBump(vec2 p, vec3 N, float footprint) {
  vec2 g = vec2(0.0);
  float freq = 0.15;
  float amp = 1.0;
  for (int i = 0; i != 3; i++) {
    float fade = 1.0 - smoothstep(0.12, 0.45, footprint * freq);
    if (fade <= 0.0)
      break;
    g += amp * fade * noised(p * freq + vec2(11.0, 5.0)).yz;
    freq *= 2.4;
    amp *= 0.5;
  }
  vec3 b = vec3(g.x, 0.0, g.y);
  return b - N * dot(b, N);
}

// the wind over the fields: the gusts the blades bend in (the wind texture) under slower, larger gust fronts traveling
// downwind (they break the wind texture's 128 m period); 0 = calm, 1 = a strong gust
float windGust(vec2 p) {
  vec2 w = textureBindless2DLod(pc.perFrame.windTex, pc.perFrame.windSamp, p / 128.0, 0.0).xy;
  float strength = length(w);
  vec2 dir = strength > 1e-3 ? w / strength : vec2(1.0, 0.0);
  float t = pc.perFrame.time;
  float fronts = valueNoise((p - dir * (7.0 * t)) * 0.006 + vec2(3.0, 1.0)) +
                 0.5 * valueNoise((p - dir * (9.0 * t)) * 0.017 + vec2(1.0, 8.0));
  return clamp(strength * 1.2 * (0.6 + 0.8 * fronts), 0.0, 1.0);
}

// the rain on a puddle: the slope of its surface (a bump map). The rings of the drops: four offset grids of 33 cm cells,
// a drop in a cell every ~0.8 s (fewer in lighter rain), its ring spreading out to ~30 cm across, slowing down, a short
// train of ~5 cm waves that fades. Between them the chop of the smaller drops (two layers of noise drifting apart, ~17
// and ~8 cm), reaching further. Each gone once its waves are shorter than ~6 pixels (the water's roughness instead)
vec2 rainRipples(vec2 p, float t, float rain, float footprint) {
  vec2 slope = vec2(0.0);
  float rings = (1.0 - smoothstep(0.009, 0.018, footprint)) * rain;
  if (rings > 0.0) {
    for (int layer = 0; layer != 4; layer++) {
      vec2 q = p * 3.0 + float(layer) * vec2(0.37, 0.71);
      vec2 corner = floor(q);
      ivec2 cell = ivec2(corner) + ivec2(layer * 7919, layer * 3571);
      float h0 = hashCell(cell);
      float h1 = hashCell(cell + ivec2(0, 104729));
      float phase = t * 1.25 + 7.0 * h0 + 3.0 * h1;
      if (fract(h1 * 17.3 + floor(phase) * 0.618) > rain)
        continue; // no drop in this cell this time
      float age = fract(phase); // since the drop fell
      vec2 d = q - (corner + 0.3 + 0.4 * vec2(h0, h1)); // in cells
      float r = length(d);
      float x = r - 0.45 * sqrt(age); // behind the front
      slope += d / max(r, 1e-4) * (sin(x * 40.0) * exp(-x * x * 60.0) * (1.0 - age) * (1.0 - age));
    }
    slope *= 0.6 * rings;
  }
  float chop = (1.0 - smoothstep(0.015, 0.03, footprint)) * rain;
  if (chop > 0.0)
    slope += (0.03 * noised(p * 6.0 + vec2(0.6, 0.3) * t).yz +
              0.02 * noised(p * 13.0 + vec2(-0.8, 0.4) * t).yz * (1.0 - smoothstep(0.007, 0.014, footprint))) * chop;
  return slope;
}

// the wind on a puddle: the slope of its surface. Ripples of 8..32 cm run downwind, stronger in the gusts and in the
// patches of rougher water that drift across (cat's paws); some even in a calm. They need room to grow: fetch [0..1] is
// large in the middle of the larger puddles. windy = how rough the water is (beyond the ripples' reach)
vec2 windRipples(vec2 p, float t, float fetch, float footprint, out float windy) {
  vec2 w = textureBindless2DLod(pc.perFrame.windTex, pc.perFrame.windSamp, p / 128.0, 0.0).xy;
  vec2 dir = length(w) > 1e-3 ? normalize(w) : vec2(1.0, 0.0);
  float paws = smoothstep(0.35, 0.75, valueNoise((p - dir * (2.5 * t)) * 0.3 + vec2(5.0, 2.0)));
  windy = fetch * (0.15 + 0.85 * windGust(p)) * (0.4 + 0.6 * paws);
  if (windy <= 0.0 || footprint > 0.1)
    return vec2(0.0);
  vec2 side = vec2(-dir.y, dir.x);
  float warp = 2.5 * noised(p * 1.7 + vec2(0.3, 4.1)).x; // (no regular wave trains)
  vec2 slope = vec2(0.0);
  for (int i = 0; i != 4; i++) {
    float lambda = 0.32 * pow(0.62, float(i)); // 32..7.6 cm
    float band = smoothstep(3.0 * footprint, 6.0 * footprint, lambda); // under ~6 pixels a wave: the roughness instead
    if (band <= 0.0)
      break;
    float angle = 0.45 * sin(2.4 * float(i) + 0.7);
    vec2 k = (dir * cos(angle) + side * sin(angle)) * (2.0 * PI / lambda);
    float speed = max(sqrt(9.81 * lambda / (2.0 * PI)), 0.23); // gravity waves, capillary ones no slower than 0.23 m/s
    slope += normalize(k) * cos(dot(k, p) - length(k) * speed * t + warp * (1.0 + float(i))) * (pow(0.75, float(i)) * band);
  }
  return slope * 0.08 * windy;
}

// the sky's radiance in a direction from p: the sky-view LUT behind the clouds of the panorama
vec3 skyRadiance(vec3 p, vec3 dir) {
  float r = cameraRadius(p);
  bool hitsGround = raySphere(vec3(0.0, r, 0.0), dir, kRb) > 0.0;
  vec3 sunDir = normalize(pc.perFrame.lightDir.xyz);
  vec2 dirH = dir.xz / max(length(dir.xz), 1e-5);
  vec2 sunH = sunDir.xz / max(length(sunDir.xz), 1e-5);
  vec3 L = sampleLut(pc.perFrame.texSkyView, pc.perFrame.sampAtmosphere, skyViewUv(hitsGround, dir.y, dot(dirH, sunH), r));
  Clouds c = pc.perFrame.clouds;
  if (c.texPanorama != ~0u) {
    vec2 uv = vec2(atan(dir.z, dir.x) / (2.0 * PI) + 0.5, acos(clamp(dir.y, -1.0, 1.0)) / PI);
    vec4 cloud = textureBindless2DLod(c.texPanorama, c.sampClamp, uv, 0.0);
    L = L * cloud.a + cloud.rgb;
  }
  return L;
}

// the mirror image in a puddle along R: the grass on its banks, the forest canopy and the hills (the heightfield, marched
// out to ~7 km, fading into the haze) in front of the sky. site = the puddle's wetness index, slope, curvature and pixel
// footprint: the banks nearby are where the water ends (see puddleShare())
// how far the reflected ray at distance t is below the banks' top (> 0: it hit them); cover = the forest cover there
float underBanks(vec3 p, vec3 R, float t, float ground0, vec4 site, out float cover) {
  vec3 q = p + R * t;
  vec2 lod = terrainLod(0.05 * t);
  float ground = terrainMap(pc.perFrame.texHeight, pc.perFrame.texHeightFar, pc.perFrame.sampTerrain, q.xz, lod).r;
  cover = terrainMap(pc.perFrame.texAttrib, pc.perFrame.texAttribFar, pc.perFrame.sampTerrain, q.xz, lod).g;
  float blades = t < 6.0 ? 0.2 * (1.0 - cover) * (1.0 - puddleShare(q.xz, site.x, site.y, site.z, pc.perFrame.puddles, site.w)) : 0.0;
  // the water is level: the hollow it fills does not rise around it, the hills further away do
  return (ground - ground0) * smoothstep(10.0, 30.0, t) + max(18.0 * cover, blades) - 0.002 * t - (q.y - p.y);
}

// the mirror image from the screen: the previous frame's image where the reflected ray meets what the depth prepass drew
// (marched to 50 m), else what the camera sees far along it (the hills, the far forest, the sky with its clouds and rain
// shafts); a = its share (none off the screen or where something near the camera hides it). The still water's ray R0
// decides (the same from pixel to pixel), the ripples' R only bends where the image is read: rippled rays deciding
// would hit a blade here and miss it next door (a speckled mirror)
vec2 ndcToUv(vec2 ndc) {
  return vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

bool onScreen(vec2 uv) {
  return all(greaterThan(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0)));
}

vec3 sceneColor(vec4 clip) {
  vec2 uv = ndcToUv(clip.xy / clip.w);
  return textureBindless2DLod(pc.perFrame.texSceneColor, pc.perFrame.sampScene, uv, 0.0).rgb / pc.perFrame.skyLight.exposure.x;
}

// the nearest of the 2x2 texels around uv (reversed-Z): the dithered coverage of the blades and leaves leaves holes in
// the depth, which would speckle the mirror (some rays hit, their neighbours pass)
float sceneDepth(vec2 uv) {
  vec4 d = textureGather(nonuniformEXT(sampler2D(kTextures2D[pc.perFrame.texSceneDepth], kSamplers[pc.perFrame.sampScene])), uv, 0);
  return max(max(d.x, d.y), max(d.z, d.w));
}

float edgeFade(vec2 uv) {
  vec2 e = min(uv, 1.0 - uv);
  return smoothstep(0.0, 0.05, min(e.x, e.y));
}

vec4 screenReflection(vec3 p, vec3 R0, vec3 R) {
  if (pc.perFrame.texSceneColor == 0u)
    return vec4(0.0);
  mat4 viewProj = pc.perFrame.proj * pc.perFrame.view;
  vec3 p0 = p - pc.perFrame.cameraPos.xyz;
  vec4 c0 = viewProj * vec4(p0, 1.0);
  float tMax = 50.0;
  vec4 c1 = viewProj * vec4(p0 + R0 * tMax, 1.0);
  if (c1.w < 0.1) { // (it ends at the near plane)
    tMax *= (c0.w - 0.1) / (c0.w - c1.w);
    c1 = viewProj * vec4(p0 + R0 * tMax, 1.0);
  }
  // linear in the screen: xy/w, depth z/w and 1/w
  vec4 q0 = vec4(c0.xyz, 1.0) / c0.w, q1 = vec4(c1.xyz, 1.0) / c1.w;
  const int kSteps = 24;
  float u0 = 0.0;
  for (int i = 1; i <= kSteps; i++) {
    float u = pow(float(i) / float(kSteps), 1.5); // finer near the water
    vec4 q = mix(q0, q1, u);
    vec2 uv = ndcToUv(q.xy);
    if (!onScreen(uv))
      return vec4(0.0);
    float d = sceneDepth(uv);
    // behind it (reversed-Z), less than ~15% of its distance: a hit; the ray passes behind the thinner ones
    if (q.z < d && d < 1.15 * q.z) {
      for (int k = 0; k != 4; k++) {
        float mid = 0.5 * (u0 + u);
        vec4 m = mix(q0, q1, mid);
        float dm = sceneDepth(ndcToUv(m.xy));
        if (m.z < dm)
          u = mid;
        else
          u0 = mid;
      }
      float s = u * q1.w / mix(q0.w, q1.w, u); // the distance along the ray (perspective-correct)
      vec4 prev = pc.perFrame.prevViewProj * vec4(p0 + R * (tMax * s), 1.0);
      if (prev.w <= 0.0 || !onScreen(ndcToUv(prev.xy / prev.w)))
        return vec4(0.0);
      return vec4(sceneColor(prev), edgeFade(ndcToUv(prev.xy / prev.w)) * edgeFade(uv));
    }
    u0 = u;
  }
  // far along it: what the camera sees in that direction, unless something near hides it
  vec4 cDir = viewProj * vec4(R0, 0.0);
  vec4 prev = pc.perFrame.prevViewProj * vec4(R, 0.0);
  if (cDir.w <= 0.0 || prev.w <= 0.0)
    return vec4(0.0);
  vec2 uv = ndcToUv(cDir.xy / cDir.w), uvPrev = ndcToUv(prev.xy / prev.w);
  if (!onScreen(uv) || !onScreen(uvPrev))
    return vec4(0.0);
  float d = sceneDepth(uv);
  float dist = d > 0.0 ? pc.perFrame.proj[3][2] / d : 1e9; // (reversed-Z, infinite)
  return vec4(sceneColor(prev), smoothstep(100.0, 300.0, dist) * edgeFade(uv) * edgeFade(uvPrev));
}

vec3 puddleReflection(vec3 p, vec3 R, vec4 site) {
  R = normalize(vec3(R.x, max(R.y, 0.01), R.z));
  vec3 sky = skyRadiance(p, R);
  float ground0 = terrainMap(pc.perFrame.texHeight, pc.perFrame.texHeightFar, pc.perFrame.sampTerrain, p.xz, vec2(0.0)).r;
  float t = 1.0;
  float cover;
  for (int i = 0; i != 24; i++) {
    float t0 = t;
    t *= 1.45;
    if (underBanks(p, R, t, ground0, site, cover) > 0.0) {
      // where the ray meets them: a few halvings of the step (no staircase along their edges)
      for (int k = 0; k != 3; k++) {
        float mid = 0.5 * (t0 + t);
        if (underBanks(p, R, mid, ground0, site, cover) > 0.0)
          t = mid;
        else
          t0 = mid;
      }
      vec3 q = p + R * t;
      // a dark wet meadow or the darker crowns, lit from above
      vec3 albedo = mix(vec3(0.045, 0.065, 0.02), vec3(0.02, 0.03, 0.012), smoothstep(0.1, 0.5, cover));
      vec3 L = normalize(pc.perFrame.lightDir.xyz);
      vec3 bank = albedo / PI * (skyIrradiance(vec3(0.0, 1.0, 0.0)) + sunIrradiance(q) * max(L.y, 0.0));
      return mix(bank, sky, 1.0 - exp(-t / 5000.0));
    }
  }
  return sky;
}

void main() {
  vec2 xz = v_WorldPos.xz;
  float footprint = max(length(dFdx(v_WorldPos)), length(dFdy(v_WorldPos))); // world-space size of a pixel
  vec2 dzduv = shadowDepthGradient(v_ShadowCoords);
  float e = max(footprint, 0.5);
  float hL = terrainHeight(xz - vec2(e, 0.0), e);
  float hR = terrainHeight(xz + vec2(e, 0.0), e);
  float hD = terrainHeight(xz - vec2(0.0, e), e);
  float hU = terrainHeight(xz + vec2(0.0, e), e);
  vec3 N = normalize(vec3(hL - hR, 2.0 * e, hD - hU));

  vec4 attr = terrainAttrib(xz, footprint);
  vec4 eco = terrainEco(xz, footprint);
  float curvature = attr.r * 2.0 - 1.0;
  float forest = attr.g;
  float wet = eco.r;
  float breakup = attr.b - 0.5;
  float h = v_WorldPos.y;
  float slope = 1.0 - N.y;

  // close-range noise, faded out once it would alias
  float fineFade = 1.0 - smoothstep(0.3, 1.5, footprint);
  float n0 = noised(xz * 0.03).x;
  float n1 = noised(xz * 0.4).x * fineFade;
  float n2 = noised(xz * 3.1).x * (1.0 - smoothstep(0.05, 0.25, footprint));

  // seasons: grass dries out in late fall and winter
  float S = pc.perFrame.season;
  float dry = max(smoothstep(2.9, 3.7, S), 1.0 - smoothstep(0.6, 1.4, S));

  float nMid = noised(xz * 0.07).x * (1.0 - smoothstep(4.0, 12.0, footprint));
  // the grass blades' measured colors (see the grass), mixed towards their darker bases as a canopy does
  vec3 meadow = mix(vec3(0.23, 0.30, 0.05), vec3(0.27, 0.34, 0.06), clamp(0.5 + 0.4 * n0 + 0.25 * nMid + 0.15 * n1, 0.0, 1.0));
  meadow = mix(meadow, vec3(0.32, 0.32, 0.14), 0.35 * smoothstep(0.3, 0.8, nMid * n0 + 0.3 * breakup)); // drier patches
  // lush in the wet hollows and along the streams, parched on dry sunny ground
  meadow = mix(meadow, vec3(0.21, 0.30, 0.05), 0.55 * smoothstep(0.55, 0.9, wet));
  meadow = mix(meadow, vec3(0.33, 0.33, 0.16), 0.4 * (1.0 - smoothstep(0.05, 0.35, wet)));
  meadow = mix(meadow, vec3(0.30, 0.26, 0.13), dry * 0.7);
  // patches at every scale: denser and greener, sparser and paler, from ~400 m down to a few meters
  float pLarge = patchNoise(xz, 0.0025, 3, footprint);
  float pSmall = patchNoise(xz, 0.04, 4, footprint);
  meadow *= 1.0 + 0.2 * pLarge + 0.15 * pSmall;
  meadow = mix(meadow, vec3(0.31, 0.32, 0.12), 0.3 * smoothstep(0.2, 0.9, pLarge * 0.7 + pSmall * 0.5));
  // flowering patches in spring and early summer: buttercups in the moist meadows, daisies, clover; at a distance a tint
  float bloom = smoothstep(0.8, 1.2, S) * (1.0 - smoothstep(1.9, 2.4, S));
  float flowers = bloom > 0.0 ? bloom * smoothstep(0.25, 0.8, patchNoise(xz + vec2(310.0, 77.0), 0.012, 3, footprint)) : 0.0;
  vec3 flowerTint = mix(vec3(0.55, 0.50, 0.12), vec3(0.62, 0.60, 0.55), smoothstep(-0.3, 0.3, noised(xz * 0.004).x));
  flowerTint = mix(flowerTint, vec3(0.45, 0.33, 0.45), 0.4 * smoothstep(0.2, 0.7, noised(xz * 0.003 + vec2(5.0)).x));
  meadow = mix(meadow, flowerTint, 0.22 * flowers * smoothstep(0.3, 0.7, wet + 0.2));
  // shrubs and young trees scattered along the forest edges and over the high pastures
  float edge = smoothstep(0.02, 0.15, forest) * (1.0 - smoothstep(0.4, 0.8, forest)) + 0.35 * smoothstep(80.0, 400.0, h);
  float shrubs = edge > 0.0 ? edge * smoothstep(0.35, 0.75, patchNoise(xz + vec2(41.0, 9.0), 0.08, 3, footprint)) : 0.0;
  meadow = mix(meadow, vec3(0.13, 0.17, 0.05), 0.8 * shrubs);
  // under the trees: litter and shade
  float crowns = noised(xz * 0.22).x * (1.0 - smoothstep(1.0, 4.0, footprint));
  vec3 forestFloor = mix(vec3(0.07, 0.10, 0.04), vec3(0.11, 0.12, 0.06), 0.5 + 0.3 * n0 + 0.3 * crowns);
  vec3 alpine = mix(vec3(0.24, 0.25, 0.15), vec3(0.34, 0.31, 0.25), 0.5 + 0.5 * n0);
  float strata = noised(vec2(h * 0.05 + 3.0 * n0, xz.x * 0.002)).x * (1.0 - smoothstep(0.5, 2.0, footprint));
  vec3 rock = mix(vec3(0.30, 0.29, 0.27), vec3(0.48, 0.45, 0.41), 0.5 + 0.12 * strata + 0.25 * n1 + 0.15 * n2 + 0.3 * breakup);

  vec3 albedo = meadow;
  // the alpine pastures are patchy too: thinner turf, scree, dwarf shrubs
  alpine *= 1.0 + 0.2 * pLarge + 0.15 * pSmall;
  if (h > 1200.0)
    alpine = mix(alpine, vec3(0.15, 0.17, 0.08), 0.6 * smoothstep(0.4, 0.8, patchNoise(xz + vec2(91.0, 13.0), 0.03, 3, footprint)));
  albedo = mix(albedo, alpine, smoothstep(1450.0, 1900.0, h + 150.0 * n0 + 300.0 * breakup));
  albedo = mix(albedo, forestFloor, forest);
  float meadowShare = (1.0 - forest);
  // rock on steep slopes and exposed ridges, vegetation holds on in the gullies
  float rockAmount = smoothstep(0.18, 0.42, slope + 0.12 * breakup + 0.04 * n1 - 0.25 * curvature) * (1.0 - 0.85 * forest);
  rockAmount = max(rockAmount, smoothstep(2100.0, 2500.0, h + 200.0 * breakup) * smoothstep(0.03, 0.15, slope));
  albedo = mix(albedo, rock, rockAmount);
  float bumpAmount = 0.12 * (1.0 - rockAmount) * meadowShare;
  N = normalize(N + 0.45 * rockAmount * rockBump(v_WorldPos, N, footprint) +
                (bumpAmount > 0.0 ? bumpAmount * meadowBump(xz, N, footprint) : vec3(0.0)));

  // snow: seasonal cover everywhere plus the snow line on the mountains; it slides off steep rock
  float snowLine = smoothstep(-150.0, 150.0, h - pc.perFrame.snowLine + 250.0 * breakup + 120.0 * n0 + 400.0 * max(curvature, 0.0));
  float snowCover = max(pc.perFrame.snow, snowLine) * (1.0 - smoothstep(0.42, 0.62, slope - 0.08 * n1));
  albedo = mix(albedo, vec3(0.86, 0.89, 0.94), snowCover);

  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);
  vec3 E = sunIrradiance(v_WorldPos) * shadow(v_ShadowCoords, 0.0, dzduv) *
           canopySunlight(v_WorldPos, 4.0, shadowMapWeight(v_ShadowCoords));
  // the sky is partly hidden in the hollows and mostly under the canopy
  float ao = sampleSSAO() * mix(1.0, 0.7, clamp(curvature * 2.0, 0.0, 1.0)) * mix(1.0, 0.45, forest) * skyVisibility(v_WorldPos);
  float roughness = mix(mix(0.85, 0.65, rockAmount), 0.4, snowCover);
  vec3 a = linearAlbedo(albedo);
  // vegetation (the grass beyond its range, the forest floor) is lit like the grass: blades facing all directions, light
  // transmitted through the ones lit from behind; it is no mirror either
  float vegetation = (1.0 - rockAmount) * (1.0 - snowCover);
  // rain: water stands in the hollows (the grass thins out in it, see grassCover()), a smooth mirror of the sky
  float waterDepth, mud; // ~[0..0.3]: below 0 the shore, above it the water deepens
  float puddle = puddleShare(xz, wet, slope, curvature, pc.perFrame.puddles, pc.perFrame.soaked, footprint, waterDepth, mud) *
                 (1.0 - snowCover);
  vegetation *= 1.0 - puddle;
  // a canopy of blades: from above, the darker bases and the ground between them; at grazing angles, the tips. The wind
  // bends them over in waves, showing their paler sides (and a sheen)
  float grass = vegetation * meadowShare;
  float grazing = 1.0 - clamp(dot(N, V), 0.0, 1.0);
  float gust = grass > 0.0 ? grass * windGust(xz) : 0.0;
  a *= mix(1.0, mix(0.8, 1.12, smoothstep(0.3, 0.95, grazing)) * (1.0 + 0.3 * gust), grass);
  a = mix(a, a * vec3(1.05, 1.03, 0.85) + vec3(0.004, 0.004, 0.0), grass * smoothstep(0.5, 0.95, grazing)); // yellower tips
  // the wet ground (less of the rain gets through the canopy): soil soaks it up, the blades and the rock get a film. It
  // dries in patches: the slopes, the knolls and the dry ground first, the wet hollows last
  float dries = clamp(0.2 + 0.4 * (1.0 - wet) + 4.0 * slope - 0.5 * curvature + 0.3 * n1 + 0.3 * breakup, 0.0, 1.0);
  float wetGround = smoothstep(0.6 * dries, 0.6 * dries + 0.4, pc.perFrame.wetness) * (1.0 - 0.6 * forest) * (1.0 - snowCover);
  // soaked mud along the shores and where the puddles stood
  float shore = mud * (1.0 - puddle) * (1.0 - snowCover);
  wetGround = max(wetGround, shore);
  a *= 1.0 - 0.45 * shore;
  a = wetAlbedo(a, wetGround, mix(mix(0.9, 0.3, grass), 0.4, rockAmount));
  roughness = wetRoughness(roughness, wetGround);
  float windy = 0.0; // the wind's roughness of the water (see windRipples())
  if (puddle > 0.0) {
    vec2 ripple = rainRipples(xz, pc.perFrame.time, pc.perFrame.rain, footprint) +
                  windRipples(xz, pc.perFrame.time, smoothstep(0.02, 0.12, waterDepth), footprint, windy);
    N = normalize(mix(N, normalize(vec3(-ripple.x, 1.0, -ripple.y)), puddle));
    // muddy water: its bottom shows in the shallows, deeper in it fades into the dark brown of the silt in the water
    // (dark under the water, the faint mirror of the sky stands out)
    float murk = 1.0 - exp(-max(waterDepth, 0.0) * 15.0);
    a = mix(a, mix(a * 0.6, vec3(0.018, 0.015, 0.01), murk), puddle);
  }
  // (the blades stand upright on a slope: its shading is softened, though less than a flat leaf layer's would be)
  float diffuse = mix(max(dot(N, L), 0.0), max(0.0, (dot(N, L) + 0.15) / 1.15), vegetation);
  float trans = vegetation * (0.25 - 0.25 * dot(L, V)) * (0.45 + 0.35 * pow(max(dot(-L, V), 0.0), 4.0));
  float specular = specularGGX(N, V, L, roughness, 0.03) * mix(1.0, 0.25 + 0.5 * gust, vegetation);
  vec3 color = (E * (a * diffuse + a * kLeafTransmission * trans) + a * (skyIrradiance(N) * multiBounceAO(ao, a) +
                                                                         strikeIrradiance(v_WorldPos, N))) / PI +
               E * specular + skySpecular(N, V, roughness, 0.03, ao) * mix(1.0, 0.25, vegetation);
  if (puddle > 0.0) {
    // the water's surface (n = 1.33): a sharp mirror, more so at grazing angles, over the ground seen through it
    // beyond the rings' reach the rain still roughens it: a dimmer mirror at grazing angles (Schlick with the roughness)
    float agitated = 0.5 * max(pc.perFrame.rain, 0.5 * windy) * smoothstep(0.003, 0.03, footprint);
    float F = 0.02 + (1.0 - agitated - 0.02) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    // far away the rain-roughened water shows the sky alone, not worth the march
    vec3 R = reflect(-V, N);
    R = normalize(vec3(R.x, max(R.y, 0.01), R.z));
    // from the screen where it can, else from the heightfield and the sky
    vec4 screen = screenReflection(v_WorldPos, reflect(-V, vec3(0.0, 1.0, 0.0)), R);
    vec3 mirror = screen.rgb;
    if (screen.a < 1.0) {
      float far = smoothstep(0.03, 0.06, footprint);
      vec3 world = far > 0.0 ? skyRadiance(v_WorldPos, R) : vec3(0.0);
      if (far < 1.0)
        world = mix(puddleReflection(v_WorldPos, R, vec4(wet, slope, curvature, footprint)), world, far);
      mirror = mix(world, screen.rgb, screen.a);
    }
    vec3 water = color * (1.0 - F) + F * mirror + E * specularGGX(N, V, L, 0.05, 0.02);
    color = mix(color, water, puddle);
  }
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), 1.0);
}
)";

// Shared GLSL: atmosphere model (Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique")
// Distances in km, the planet center is at (0, 0, 0), the camera above (0, kRb, 0). Needs kTextures2D[], kSamplers[].
const char* codeAtmosphereFunc = R"(
#ifndef ATMOSPHERE_FUNC_GLSL
#define ATMOSPHERE_FUNC_GLSL
#ifndef ATMOSPHERE_HAZE
#define ATMOSPHERE_HAZE 1.0 // aerosol density relative to a clear atmosphere
#endif
const float PI = 3.14159265359;
const float kRb = 6360.0; // ground radius
const float kRt = 6460.0; // top of the atmosphere
const vec3 kRayleighScattering = vec3(5.802, 13.558, 33.1) * 1e-3;
const float kRayleighScaleHeight = 8.0;
const float kMieScattering = 3.996e-3;
const float kMieExtinction = 4.40e-3;
const float kMieScaleHeight = 1.2;
const float kMieG = 0.8;
const vec3 kOzoneAbsorption = vec3(0.650, 1.881, 0.085) * 1e-3;
const vec3 kGroundAlbedo = vec3(0.3);

struct Medium {
  vec3 scatR;
  float scatM;
  vec3 ext;
};

Medium sampleMedium(float h) {
  float dR = exp(-h / kRayleighScaleHeight);
  float dM = exp(-h / kMieScaleHeight) * ATMOSPHERE_HAZE;
  float dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  Medium m;
  m.scatR = kRayleighScattering * dR;
  m.scatM = kMieScattering * dM;
  m.ext = m.scatR + kMieExtinction * dM + kOzoneAbsorption * dO;
  return m;
}

// distance to the nearest intersection in front of 'ro', or -1
float raySphere(vec3 ro, vec3 rd, float radius) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - radius * radius;
  float d = b * b - c;
  if (d < 0.0)
    return -1.0;
  float s = sqrt(d);
  if (-b - s > 0.0)
    return -b - s;
  if (-b + s > 0.0)
    return -b + s;
  return -1.0;
}

float rayleighPhase(float c) {
  return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

float miePhase(float c) {
  float g2 = kMieG * kMieG;
  return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * pow(1.0 + g2 - 2.0 * kMieG * c, 1.5));
}

vec3 sampleLut(uint tex, uint samp, vec2 uv) {
  return textureBindless2DLod(tex, samp, uv, 0.0).rgb;
}

// transmittance LUT parameterization (Bruneton 2017)
vec2 transmittanceUv(float r, float mu) {
  float H = sqrt(kRt * kRt - kRb * kRb);
  float rho = sqrt(max(r * r - kRb * kRb, 0.0));
  float disc = r * r * (mu * mu - 1.0) + kRt * kRt;
  float d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  float dMin = kRt - r;
  float dMax = rho + H;
  return vec2((d - dMin) / (dMax - dMin), rho / H);
}

void transmittanceRMu(vec2 uv, out float r, out float mu) {
  float H = sqrt(kRt * kRt - kRb * kRb);
  float rho = H * uv.y;
  r = sqrt(rho * rho + kRb * kRb);
  float dMin = kRt - r;
  float dMax = rho + H;
  float d = dMin + uv.x * (dMax - dMin);
  mu = d == 0.0 ? 1.0 : clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
}

vec2 multiScatUv(float r, float mu) {
  return vec2(mu * 0.5 + 0.5, clamp((r - kRb) / (kRt - kRb), 0.0, 1.0));
}

// sky-view LUT: latitude is compressed towards the horizon, longitude is relative to the sun
vec2 skyViewUv(bool hitsGround, float viewZenithCos, float lightViewCos, float r) {
  float vHorizon = sqrt(max(r * r - kRb * kRb, 0.0));
  float beta = acos(clamp(vHorizon / r, -1.0, 1.0));
  float zenithHorizonAngle = PI - beta;
  float v;
  if (!hitsGround) {
    float c = acos(clamp(viewZenithCos, -1.0, 1.0)) / zenithHorizonAngle;
    v = (1.0 - sqrt(max(1.0 - c, 0.0))) * 0.5;
  } else {
    float c = (acos(clamp(viewZenithCos, -1.0, 1.0)) - zenithHorizonAngle) / beta;
    v = sqrt(max(c, 0.0)) * 0.5 + 0.5;
  }
  return vec2(sqrt(clamp(-lightViewCos * 0.5 + 0.5, 0.0, 1.0)), v);
}

// single scattering plus the multiple scattering LUT contribution along [t0, t1], accumulated into L and T
void integrateSegment(vec3 ro, vec3 rd, float t0, float t1, int numSteps, vec3 sunDir, uint texT, uint texMS, uint samp,
                      inout vec3 L, inout vec3 T) {
  float cosTheta = dot(rd, sunDir);
  float pR = rayleighPhase(cosTheta);
  float pM = miePhase(cosTheta);
  float dt = (t1 - t0) / float(numSteps);
  for (int i = 0; i < numSteps; i++) {
    vec3 p = ro + rd * (t0 + (float(i) + 0.3) * dt);
    float r = length(p);
    float sunCos = dot(sunDir, p / r);
    Medium m = sampleMedium(r - kRb);
    vec3 sunT = sampleLut(texT, samp, transmittanceUv(r, sunCos));
    float earthShadow = raySphere(p, sunDir, kRb) > 0.0 ? 0.0 : 1.0;
    vec3 ms = sampleLut(texMS, samp, multiScatUv(r, sunCos));
    vec3 S = earthShadow * sunT * (m.scatR * pR + m.scatM * pM) + ms * (m.scatR + m.scatM);
    vec3 sampleT = exp(-m.ext * dt);
    L += T * (S - S * sampleT) / m.ext;
    T *= sampleT;
  }
}

// the ray's extent inside the atmosphere, stopping at the ground
float atmosphereRayLength(vec3 ro, vec3 rd) {
  float tGround = raySphere(ro, rd, kRb);
  float tTop = raySphere(ro, rd, kRt);
  return tGround > 0.0 ? tGround : max(tTop, 0.0);
}

float cameraRadius(vec3 cameraPos) {
  return kRb + max(cameraPos.y * 0.001, 0.002);
}
#endif // ATMOSPHERE_FUNC_GLSL
)";

// Atmosphere: transmittance LUT (computed once)
const char* codeTransmittanceLutCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  uint texOut;
  uint width;
  uint height;
  float haze;
} pc;

#define ATMOSPHERE_HAZE pc.haze

%ATMOSPHERE_FUNC%

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.width) || xy.y >= int(pc.height))
    return;
  float r, mu;
  transmittanceRMu((vec2(xy) + 0.5) / vec2(pc.width, pc.height), r, mu);
  vec3 ro = vec3(0.0, r, 0.0);
  vec3 rd = vec3(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  float tMax = raySphere(ro, rd, kRt);
  const int kSteps = 40;
  float dt = tMax / float(kSteps);
  vec3 opticalDepth = vec3(0.0);
  for (int i = 0; i < kSteps; i++) {
    vec3 p = ro + rd * ((float(i) + 0.5) * dt);
    opticalDepth += sampleMedium(length(p) - kRb).ext * dt;
  }
  imageStore(kTextures2DInOut[pc.texOut], xy, vec4(exp(-opticalDepth), 1.0));
}
)";

// Atmosphere: multiple scattering LUT (Hillaire 2020, Sec. 5.5), computed once
const char* codeMultiScatLutCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  uint texOut;
  uint size;
  uint texTransmittance;
  uint samp;
  float haze;
} pc;

#define ATMOSPHERE_HAZE pc.haze

%ATMOSPHERE_FUNC%

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.size) || xy.y >= int(pc.size))
    return;
  vec2 uv = (vec2(xy) + 0.5) / float(pc.size);
  float sunCos = uv.x * 2.0 - 1.0;
  float r = kRb + max(uv.y * (kRt - kRb), 0.01);
  vec3 ro = vec3(0.0, r, 0.0);
  vec3 sunDir = vec3(sqrt(max(1.0 - sunCos * sunCos, 0.0)), sunCos, 0.0);

  // second order scattering and the transfer function f_ms, both for an isotropic phase function
  vec3 L2 = vec3(0.0);
  vec3 fms = vec3(0.0);
  const int kDirs = 8;
  const int kSteps = 20;
  for (int j = 0; j < kDirs; j++) {
    for (int i = 0; i < kDirs; i++) {
      float cosT = 1.0 - 2.0 * (float(j) + 0.5) / float(kDirs);
      float phi = 2.0 * PI * (float(i) + 0.5) / float(kDirs);
      float sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
      vec3 rd = vec3(sinT * cos(phi), cosT, sinT * sin(phi));
      float tGround = raySphere(ro, rd, kRb);
      float tMax = atmosphereRayLength(ro, rd);
      float dt = tMax / float(kSteps);
      vec3 L = vec3(0.0);
      vec3 f = vec3(0.0);
      vec3 T = vec3(1.0);
      for (int s = 0; s < kSteps; s++) {
        vec3 p = ro + rd * ((float(s) + 0.3) * dt);
        float pr = length(p);
        float mu = dot(sunDir, p / pr);
        Medium m = sampleMedium(pr - kRb);
        vec3 scat = m.scatR + m.scatM;
        vec3 sunT = sampleLut(pc.texTransmittance, pc.samp, transmittanceUv(pr, mu));
        float earthShadow = raySphere(p, sunDir, kRb) > 0.0 ? 0.0 : 1.0;
        vec3 sampleT = exp(-m.ext * dt);
        vec3 S = earthShadow * sunT * scat / (4.0 * PI);
        L += T * (S - S * sampleT) / m.ext;
        f += T * (scat - scat * sampleT) / m.ext;
        T *= sampleT;
      }
      if (tGround > 0.0) {
        // light bounced off the ground
        vec3 p = ro + rd * tGround;
        vec3 up = normalize(p);
        float mu = dot(sunDir, up);
        L += T * sampleLut(pc.texTransmittance, pc.samp, transmittanceUv(kRb, mu)) * max(mu, 0.0) * kGroundAlbedo / PI;
      }
      L2 += L;
      fms += f;
    }
  }
  L2 /= float(kDirs * kDirs);
  fms /= float(kDirs * kDirs);
  imageStore(kTextures2DInOut[pc.texOut], xy, vec4(L2 / (1.0 - fms), 1.0));
}
)";

// Atmosphere: sky-view LUT, per frame (depends on the camera altitude and the sun)
const char* codeSkyViewLutCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
%SKY_LIGHT%
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  vec4 sunDir; // xyz = world direction towards the sun, w = camera radius (km)
  uint texOut;
  uint width;
  uint height;
  uint texTransmittance;
  uint texMultiScat;
  uint samp;
  float haze;
  float overcast; // see Clouds
  SkyLight skyLight;
} pc;

#define ATMOSPHERE_HAZE pc.haze

%ATMOSPHERE_FUNC%

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.width) || xy.y >= int(pc.height))
    return;
  vec2 uv = (vec2(xy) + 0.5) / vec2(pc.width, pc.height);
  float r = pc.sunDir.w;

  // inverse of skyViewUv()
  float vHorizon = sqrt(max(r * r - kRb * kRb, 0.0));
  float beta = acos(clamp(vHorizon / r, -1.0, 1.0));
  float zenithHorizonAngle = PI - beta;
  float viewZenith;
  if (uv.y < 0.5) {
    float c = 1.0 - 2.0 * uv.y;
    viewZenith = zenithHorizonAngle * (1.0 - c * c);
  } else {
    float c = 2.0 * uv.y - 1.0;
    viewZenith = zenithHorizonAngle + beta * c * c;
  }
  float lightViewCos = -(2.0 * uv.x * uv.x - 1.0);

  float sunCos = pc.sunDir.y;
  vec3 sunDir = vec3(sqrt(max(1.0 - sunCos * sunCos, 0.0)), sunCos, 0.0);
  float sinV = sin(viewZenith);
  vec3 rd = vec3(sinV * lightViewCos, cos(viewZenith), sinV * sqrt(max(1.0 - lightViewCos * lightViewCos, 0.0)));
  vec3 ro = vec3(0.0, r, 0.0);

  vec3 L = vec3(0.0);
  vec3 T = vec3(1.0);
  integrateSegment(ro, rd, 0.0, atmosphereRayLength(ro, rd), 32, sunDir, pc.texTransmittance, pc.texMultiScat, pc.samp, L, T);
  // under the deck: its light (about its share of the sky), brighter towards the zenith (the CIE overcast sky)
  float overcastLimb = 3.0 * (1.0 + 2.0 * max(rd.y, 0.0)) / 7.0;
  L = mix(L, meanSkyRadiance(pc.skyLight) * (1.0 - T) * overcastLimb, pc.overcast * pc.overcast * sqrt(pc.overcast));
  imageStore(kTextures2DInOut[pc.texOut], xy, vec4(L, 1.0));
}
)";

// Atmosphere: aerial perspective froxels, per frame; one thread marches one screen column through all depth slices.
// The sunlight scattered in the air is shadowed by the terrain (light shafts, mountains casting their shadows into the haze),
// the transmittance is kept per channel, and the in-scattering lost to the shadows is kept for the sky.
const char* codeAerialLutCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform image3D kTextures3DInOut[];
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

%SKY_LIGHT%
%CLOUD_PARAMS%

layout(push_constant) uniform constants {
  mat4 invViewProj; // clip -> camera-relative world
  vec4 sunDir;      // xyz = world direction towards the sun, w = camera radius (km)
  vec4 cameraPos;   // xyz = world position of the camera (m)
  uint texOut;      // rgb = in-scattering
  uint texOutT;     // rgb = transmittance
  uint texSkyShadow;
  uint width;
  uint height;
  uint texTransmittance;
  uint texMultiScat;
  uint samp;
  uint texTerrainShadow;
  uint texTerrainShadowFar;
  uint sampTerrain;
  float haze;
  Clouds clouds;
  SkyLight skyLight;
} pc;

#define ATMOSPHERE_HAZE pc.haze
%CONSTS%
%ATMOSPHERE_FUNC%
%CLOUD_FUNC%
%TERRAIN_MAP%

// see terrainShadow(): softer, the froxels are large
float sunVisibility(vec3 p) {
  float d = max(abs(p.x), abs(p.z));
  if (d > kFarHalf)
    return 1.0;
  vec2 s = terrainMap(pc.texTerrainShadow, pc.texTerrainShadowFar, pc.sampTerrain, p.xz, vec2(0.0)).rg;
  float w = 5.0 + 0.0047 * s.y;
  return smoothstep(-w, w, p.y - s.x);
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.width) || xy.y >= int(pc.height))
    return;
  vec2 uv = (vec2(xy) + 0.5) / vec2(pc.width, pc.height);
  vec4 q = pc.invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
  vec3 rd = normalize(q.xyz / q.w);
  vec3 ro = vec3(0.0, pc.sunDir.w, 0.0);
  vec3 sunDir = pc.sunDir.xyz;
  float tLimit = atmosphereRayLength(ro, rd);
  float cosTheta = dot(rd, sunDir);
  float pR = rayleighPhase(cosTheta);
  float pM = miePhase(cosTheta);

  vec3 L = vec3(0.0);   // shadowed
  vec3 Lun = vec3(0.0); // without the terrain shadows
  vec3 T = vec3(1.0);
  vec3 overcastLight = meanSkyRadiance(pc.skyLight);
  float t0 = 0.0;
  for (uint z = 0u; z < kAerialLutSize; z++) {
    float s = (float(z) + 0.5) / float(kAerialLutSize);
    float t1 = min(s * s * kAerialMaxKm, tLimit);
    if (t1 > t0) {
      const int kSteps = 3;
      float dt = (t1 - t0) / float(kSteps);
      for (int i = 0; i < kSteps; i++) {
        float t = t0 + (float(i) + 0.5) * dt;
        vec3 p = ro + rd * t;
        float r = length(p);
        float sunCos = dot(sunDir, p / r);
        Medium m = sampleMedium(r - kRb);
        vec3 sunT = sampleLut(pc.texTransmittance, pc.samp, transmittanceUv(r, sunCos));
        float earthShadow = raySphere(p, sunDir, kRb) > 0.0 ? 0.0 : 1.0;
        vec3 ms = sampleLut(pc.texMultiScat, pc.samp, multiScatUv(r, sunCos));
        Clouds clouds = pc.clouds;
        // no sunlight under a rain's deck, also beyond the cloud shadow map (the deck covers about deckShare() of the sky)
        float deck = deckShare(clouds.overcast);
        vec3 sun = earthShadow * sunT * (m.scatR * pR + m.scatM * pM) * (1.0 - deck);
        vec3 ambient = mix(ms, overcastLight, deck) * (m.scatR + m.scatM);
        vec3 sampleT = exp(-m.ext * dt);
        vec3 w = T * (1.0 - sampleT) / m.ext;
        vec3 pw = pc.cameraPos.xyz + rd * (t * 1000.0);
        // under a patch of the deck the air takes its grey light (the sky-view knows only the deck's share of the sky)
        float above = clouds.overcast > 0.0 && pw.y < clouds.layer.y ? cloudDeck(clouds, pw.xz) : 0.0;
        vec3 ambientHere = above > deck ? mix(ms, overcastLight, above) * (m.scatR + m.scatM) : ambient;
        L += w * (sun * sunVisibility(pw) * cloudShadow(clouds, pw, sunDir) + ambientHere);
        Lun += w * (sun + ambient);
        T *= sampleT;
        // rain shafts: grey veils of drops (~0.6/km: a few km of heavy rain dim what is behind), lit by the deck above
        // and by the sun through its gaps (forward scattering). Seen from afar: close by, the falling drops are drawn
        float rain = 0.6 * smoothstep(1.0, 4.0, t) * rainShaft(clouds, pw);
        if (rain > 0.0) {
          float rainT = exp(-rain * dt);
          // (the light from above: the deck's; from below: the dark ground)
          vec3 sky = overcastLight * mix(1.0, 0.7, deck);
          vec3 sunlit = earthShadow * sunT * (1.0 - deck) * (0.3 * miePhase(cosTheta));
          L += T * (1.0 - rainT) * (sky + sunlit * sunVisibility(pw) * cloudShadow(clouds, pw, sunDir));
          Lun += T * (1.0 - rainT) * (sky + sunlit);
          T *= rainT;
        }
      }
      t0 = t1;
    }
    imageStore(kTextures3DInOut[pc.texOut], ivec3(xy, z), vec4(L, 1.0));
    imageStore(kTextures3DInOut[pc.texOutT], ivec3(xy, z), vec4(T, 1.0));
  }
  // a ratio, not the light taken: smooth near the sun, where the light itself changes fast (interpolated, the taken
  // light would overshoot the sky-view's and clip its red to black, a blue blot)
  imageStore(kTextures2DInOut[pc.texSkyShadow], xy, vec4(min(L / max(Lun, vec3(1e-6)), vec3(8.0)), 0.0));
}
)";

// Shared GLSL: the cloud layer (injected as %CLOUD_FUNC%). A shell of the atmosphere between the cloud base and the
// cloud tops; the density follows the established recipe of real-time cloudscapes (Schneider 2015, Hillaire 2016):
// a weather map sets the coverage and how tall the clouds grow, a height profile rounds their bases and tops, tiling
// Perlin-Worley noise gives the billows, Worley noise erodes their edges (wispy at the base, billowy above).
const char* codeCloudFunc = R"(
#ifndef CLOUD_FUNC_GLSL
#define CLOUD_FUNC_GLSL
%CLOUD_PARAMS%

const float kCloudShapePeriod = 10000.0;   // m: the shape noise repeats
const float kCloudDetailPeriod = 800.0;
const float kCloudBillowPeriod = 3000.0;
const float kCloudWeatherPeriod = 110000.0;

float cloudRemap(float v, float a, float b, float c, float d) {
  return c + (v - a) / (b - a) * (d - c);
}

vec4 cloudNoise(uint tex, uint samp, vec3 p) {
  return textureLod(nonuniformEXT(sampler3D(kTextures3D[tex], kSamplers[samp])), p, 0.0);
}

// x = local coverage, y = how tall the clouds grow [0..1]
vec2 cloudWeather(Clouds c, vec2 xz) {
  vec2 q = (xz + c.wind.xy * 0.3) / kCloudWeatherPeriod;
  vec4 n = cloudNoise(c.texShape, c.sampRepeat, vec3(q.x, 0.37, q.y));
  vec4 m = cloudNoise(c.texShape, c.sampRepeat, vec3(q.y * 3.1 + 0.21, 0.71, q.x * 3.1 + 0.53));
  float field = n.g * 0.55 + m.g * 0.45;
  float cov = clamp(c.layer.z + (field - 0.5) * 1.1, 0.0, 1.0);
  return vec2(cov, clamp(m.r * 1.6 - 0.35 + c.layer.z * 0.4, 0.0, 1.0));
}

// the share of the sky a rain's deck covers (see deckReach())
float deckShare(float overcast) {
  return overcast * overcast * sqrt(overcast);
}

// how far inside a patch of a rain's deck xz is (< 0: outside): patches of tens of km that grow with the overcast and
// join up (one smooth noise decides where first), so the sky clouds over front by front. They cover about overcast^2.5
// of the sky: showers at 0.5, half the sky at 0.75, closed only at 1 (gaps and glimpses of the sun until then)
float deckReach(Clouds c, vec2 xz) {
  if (c.overcast <= 0.0)
    return -1.0;
  vec2 q = (xz + c.wind.xy * 0.3) / kCloudWeatherPeriod;
  float field = cloudNoise(c.texShape, c.sampRepeat, vec3(q.y * 1.3 + 0.4, 0.21, q.x * 1.3 + 0.7)).g;
  field = clamp(field * 2.0 - 0.5, 0.0, 1.0); // (the noise spans ~[0.3..0.7])
  return 1.2 * deckShare(c.overcast) - 0.05 - field;
}

// where a rain's deck has spread [0..1]
float cloudDeck(Clouds c, vec2 xz) {
  return smoothstep(0.0, 0.15, deckReach(c, xz));
}

// a rain's deck (nimbostratus) seen from below is no flat slab: its depth varies over kilometers (darker cores of heavy
// rain, lighter thin parts), its diffuse base sags under the cores, and ragged shreds (pannus, scud) drift faster below it.
// x = the density [0..1] (where cloudDeck() spreads it); y = how deep the deck is above p [0..1], negative in the scud.
// reach: see deckReach()
const float kDeckBase = 450.0; // m: the deck's mean base above the layer's base under a full overcast: room for the scud

// where the deck is deep, its rain heavy [0..1]: kilometers wide
float deckCore(Clouds c, vec2 xz) {
  vec2 w = xz + c.wind.xy;
  return smoothstep(0.2, 0.8, cloudNoise(c.texShape, c.sampRepeat, vec3(w.x / 9000.0, 0.63, w.y / 9000.0)).r);
}

// rain shafts: the rain below the deck's patches and heavy cores [0..1] at p (p.y = the altitude). The drops drift with the wind as they
// fall (the shafts slant), in streaks
float rainShaft(Clouds c, vec3 p) {
  float base = c.layer.x + kDeckBase * c.overcast;
  if (c.overcast <= 0.0 || p.y > base)
    return 0.0;
  vec2 xz = p.xz - vec2(cos(c.cirrus.w), sin(c.cirrus.w)) * (0.5 * (base - p.y));
  float deck = cloudDeck(c, xz);
  if (deck <= 0.0)
    return 0.0;
  vec2 w = xz + c.wind.xy;
  float streaks = cloudNoise(c.texShape, c.sampRepeat, vec3(w.x / 1500.0 + 0.6, p.y / 20000.0, w.y / 1500.0 + 0.2)).r;
  // a passing shower falls from the whole patch of deck; under a full deck, the heavy cores stand out
  float showers = (1.0 - deckShare(c.overcast)) * smoothstep(0.5, 1.0, deck);
  return max(deck * smoothstep(0.5, 0.95, deckCore(c, xz)), showers) * smoothstep(0.2, 0.6, streaks);
}

vec2 deckDensity(Clouds c, vec3 p, float reach) {
  float deck = smoothstep(0.0, 0.15, reach);
  float z = p.y - c.layer.x;
  vec2 w = p.xz + c.wind.xy;
  float core = deckCore(c, p.xz);
  float bump = cloudNoise(c.texShape, c.sampRepeat, vec3(w.x / 2300.0 + 0.3, 0.17, w.y / 2300.0 + 0.8)).r;
  // the base undulates, in lumps, lowest under the heavy cores, curling up at the edges of the patches (no straight line)
  float lump = cloudNoise(c.texShape, c.sampRepeat, vec3(w.x / 700.0 + 0.7, 0.41, w.y / 700.0 + 0.1)).r;
  float baseZ = kDeckBase * c.overcast + 500.0 * (0.5 - bump) + 150.0 * (0.5 - lump) - 200.0 * core +
                500.0 * (1.0 - smoothstep(0.0, 0.8, deck));
  // the top swells over kilometers
  float swell = cloudNoise(c.texShape, c.sampRepeat, vec3(w.x / 3500.0 + 0.5, 0.57, w.y / 3500.0 + 0.9)).r;
  float topZ = (c.layer.y - c.layer.x) * mix(0.5, 1.0, core) + 350.0 * (swell - 0.5);
  baseZ = min(baseZ, topZ - 300.0); // (a thin layer)
  float depth = mix(0.6, 1.0, core) * mix(0.85, 1.0, bump) * clamp((topZ - z) / (topZ - baseZ), 0.0, 1.0);
  if (z >= baseZ) {
    // no lid with walls around it: the upper deck in lumps of kilometers (3D: bulging sides, overhangs), reaching up the
    // less the nearer the patch's edge, in shoulders (eroded into billows there, see cloudDetail()). (The density does
    // not vary: a thinner deck would fall below the erosion of the light's marches)
    float t = (z - baseZ) / (topZ - baseZ);
    float reachUp = mix(0.25, 1.0, smoothstep(-0.05, 0.5, reach));
    float room = 0.6 * reachUp; // (the noise only where the lumps decide: the lights' marches sample this a lot)
    if (t > room - 0.1) {
      vec4 n = cloudNoise(c.texShape, c.sampRepeat, vec3(w.x, z * 1.5, w.y) / 3000.0 + vec3(0.23, 0.0, 0.61));
      room = reachUp * (0.6 + 0.8 * (n.r * 0.6 + n.g * 0.25 + n.b * 0.15));
    }
    float body = smoothstep(baseZ, baseZ + 300.0, z) * (1.0 - smoothstep(room - 0.1, room, t)) * (1.0 - smoothstep(0.85, 1.0, t));
    return vec2(0.6 * deck * body, depth);
  }
  float scud = 0.0;
  if (z > baseZ - 450.0) {
    vec3 q = vec3(p.x + 2.0 * c.wind.x, z * 1.8, p.z + 2.0 * c.wind.y);
    vec4 n = cloudNoise(c.texShape, c.sampRepeat, q / 2600.0 + vec3(0.41, 0.0, 0.13));
    float band = smoothstep(baseZ - 450.0, baseZ - 250.0, z) * (1.0 - smoothstep(baseZ - 120.0, baseZ, z));
    float shred = cloudNoise(c.texDetail, c.sampRepeat, q / kCloudDetailPeriod).r; // ragged
    scud = smoothstep(0.66, 0.85, (n.r * 0.6 + n.b * 0.25 + n.a * 0.15) * band - 0.3 * (shred - 0.5));
  }
  return vec2(0.08 * deck * scud, -depth); // wisps: thin
}

// a dome: the stronger the updraft (the shape noise), the higher it climbs, so every cloud grows as tall as it is strong,
// its tops rounded, up to a height set by the weather (the base: see cloudShape())
float cloudProfile(float h, float tall) {
  float top = mix(0.5, 1.0, tall);
  return 1.0 - pow(clamp(h / top, 0.0, 1.0), 2.5);
}

// the coarse shape (no detail); h = height in the layer [0..1]
float cloudShape(Clouds c, vec3 p, float h, vec2 weather) {
  if (h < 0.0 || h > 1.0)
    return 0.0;
  float profile = cloudProfile(h, weather.y);
  float shape = 0.0;
  if (weather.x > 0.0 && profile > 0.0) { // (no coverage: no cumulus, but maybe a deck)
    vec4 n = cloudNoise(c.texShape, c.sampRepeat, vec3(p.x + c.wind.x, p.y + c.wind.z, p.z + c.wind.y) / kCloudShapePeriod);
    float fbm = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    float base = cloudRemap(n.r, fbm - 1.0, 1.0, 0.0, 1.0);
    shape = clamp(cloudRemap(base * profile, 1.0 - weather.x, 1.0, 0.0, 1.0), 0.0, 1.0) * weather.x;
    // flat bases near the condensation level, not one plane: some 100 m higher or lower from cloud to cloud (moister or
    // drier thermals), curling up some 300 m at the margins, where the updraft is weak
    float bottom = max(0.11 * (1.0 - smoothstep(0.0, 0.6, shape)) + 0.07 * (n.b - 0.5), 0.0);
    shape *= smoothstep(bottom, bottom + 0.025, h);
  }
  // a rain's deck: no gaps (and detail only at its edges, see cloudDetail()); the cumulus merge into it
  if (c.overcast > 0.0) {
    float reach = deckReach(c, p.xz);
    if (reach > 0.0)
      shape = max(shape * (1.0 - smoothstep(0.0, 0.15, reach)), deckDensity(c, p, reach).x);
  }
  return shape;
}

// the mean erosion of cloudDetail(): the density without the detail, density() and verticalDepth()
const float kCloudErosion = 0.2;

// the shape after the erosion, without the detail noise: the coarse density [0..1]
float erodedShape(float shape) {
  return clamp((shape - kCloudErosion) * 6.0 / (1.0 - kCloudErosion), 0.0, 1.0);
}

// the shape eroded by the billows and the detail noise: the density [0..1]. Rising thermals pile up as puffs (cauliflower):
// round billows of 150-500 m on the tops and the flanks (cellular noise: 1 at the puffs' centers), with finer puffs on
// them; the base is flat and ragged instead (the inverted noise: wisps)
float cloudDetail(Clouds c, vec3 p, float h, float shape) {
  vec3 qb = vec3(p.x + c.wind.x * 1.1, p.y + c.wind.z * 2.0, p.z + c.wind.y * 1.1) / kCloudBillowPeriod;
  vec4 b = cloudNoise(c.texShape, c.sampRepeat, qb);
  float billow = b.g * 0.6 + b.b * 0.3 + b.a * 0.1;
  vec3 q = vec3(p.x + c.wind.x * 1.3, p.y + c.wind.z * 3.0, p.z + c.wind.y * 1.3) / kCloudDetailPeriod;
  vec3 n = cloudNoise(c.texDetail, c.sampRepeat, q).rgb;
  float fbm = n.r * 0.625 + n.g * 0.25 + n.b * 0.125;
  float puffs = clamp(h * 6.0, 0.0, 1.0);
  // the billows push the boundary out and in about the same mean (the clouds keep their size)
  float erosion = mix(fbm * 0.4, 0.2 + (0.5 - billow) * 0.5 + (0.5 - fbm) * 0.1, puffs);
  // a rain's deck is smooth but at its billowing edges: the small noise repeats every 800 m, eroded evenly over a whole
  // sky it shows a pattern
  if (c.overcast > 0.0)
    erosion *= 1.0 - smoothstep(0.15, 0.45, deckReach(c, p.xz));
  // droplets fill a cloud evenly: the density rises steeply at the edges
  return clamp(cloudRemap(shape, erosion, 1.0, 0.0, 1.0) * 6.0, 0.0, 1.0);
}

// the direct sunlight through the clouds at a point below the cloud tops (Beer-Lambert): the optical depth from the cloud
// base along the sun. The light the clouds scatter reaches the ground as sky light (the cloud panorama in the sky light)
float cloudShadow(Clouds c, vec3 p, vec3 sunDir) {
  if (c.wind.w == 0.0 || p.y >= c.layer.y)
    return 1.0;
  vec3 q = p + sunDir * (max(c.layer.x - p.y, 0.0) / max(sunDir.y, 0.02));
  vec2 uv = (q.xz - c.shadow.xy) / (2.0 * c.shadow.z) + 0.5;
  float tau = textureBindless2DLod(c.texShadow, c.sampClamp, uv, 0.0).r;
  tau *= clamp((c.layer.y - p.y) / (c.layer.y - c.layer.x), 0.0, 1.0);
  tau *= 1.0 - smoothstep(0.45, 0.5, max(abs(uv.x - 0.5), abs(uv.y - 0.5)));
  return exp(-tau);
}
#endif // CLOUD_FUNC_GLSL
)";

// Shared GLSL: maps of the landscape (injected as %LANDSCAPE_FUNC%); needs %CONSTS%, kTextures2D[], kSamplers[], pc.perFrame
const char* codeLandscapeFunc = R"(
#ifndef LANDSCAPE_FUNC_GLSL
#define LANDSCAPE_FUNC_GLSL
%TERRAIN_MAP%
// a map of the landscape, full resolution
vec4 landscapeMap(uint texNear, uint texFar, vec2 p) {
  return terrainMap(texNear, texFar, pc.perFrame.sampTerrain, p, vec2(0.0));
}
#endif
)";

// Shared GLSL: physically based lighting and aerial perspective for opaque surfaces (fragment shaders, injected as
// %AERIAL_FUNC%). Everything is linear scene radiance in the units of the atmosphere model (the sun's illuminance outside
// the atmosphere is 1): sunlight through the atmosphere's transmittance, skylight from the same atmosphere. The output is
// exposed and compressed (Reinhard on the max channel) so that the MSAA resolve averages perceptually; the post pass
// expands it again and tone maps.
const char* codeAerialFunc = R"(
#ifndef AERIAL_FUNC_GLSL
#define AERIAL_FUNC_GLSL
%CONSTS%
%ATMOSPHERE_FUNC%
%CLOUD_FUNC%
%RESOLVE_FUNC%

// the diffuse transmittance of a leaf relative to its diffuse reflectance (the albedo): PROSPECT / LOPEX spectra in
// linear sRGB give a transmittance of (0.079, 0.119, 0.000) for a diffuse reflectance of ~(0.06, 0.1, 0.015) (the
// total minus the cuticle's surface reflection): more light comes through than is reflected, nearly none of it blue
// (chlorophyll and carotenoids absorb it on the way through): light through a leaf is yellower
const vec3 kLeafTransmission = vec3(1.3, 1.2, 0.05);

// material colors are authored display-referred: linearized and a little desaturated, closer to measured albedos
vec3 linearAlbedo(vec3 c) {
  vec3 lin = pow(clamp(c, 0.0, 1.0), vec3(2.2));
  return max(mix(vec3(dot(lin, vec3(0.2126, 0.7152, 0.0722))), lin, 0.8), vec3(0.0));
}

%LANDSCAPE_FUNC%

// the shadows of the mountains: the sun is visible above a height stored for every spot; the penumbra widens with the
// distance to the occluder (the sun's disk is 0.53 deg wide), plus some slack for the coarser meshes far away
float terrainShadow(vec3 p) {
  vec2 s = landscapeMap(pc.perFrame.texTerrainShadow, pc.perFrame.texTerrainShadowFar, p.xz).rg;
  float w = 0.4 + 0.0047 * s.y + 0.0015 * length(p - pc.perFrame.cameraPos.xyz);
  return smoothstep(-w, w, p.y - s.x);
}

// the share of the sky above the terrain's horizon; the hidden part is replaced by the (dimmer) slopes around
float skyVisibility(vec3 p) {
  return mix(0.3, 1.0, landscapeMap(pc.perFrame.texSkyVisibility, pc.perFrame.texSkyVisibilityFar, p.xz).r);
}

// ... and under the crowns of the forest around: the canopy cover map, a turbid medium of leaves (diffuse extinction ~0.8
// per unit of leaf area index) with lai = the leaf area index of a closed forest seen from p (lower for the leaves of a
// tree, whose own crown is ray cast); the crowns reach from ~4 m to ~20 m above the ground
float canopyAbove(float lai, float cover, float heightAboveGround) {
  return lai * cover * (1.0 - smoothstep(4.0, 20.0, heightAboveGround));
}

// the leaf area index of the forest above p (the maps looked up once, for both the sky and the sun)
float canopyLaiAbove(vec3 p, float lai) {
  float ground = landscapeMap(pc.perFrame.texHeight, pc.perFrame.texHeightFar, p.xz).r;
  float cover = landscapeMap(pc.perFrame.texAttrib, pc.perFrame.texAttribFar, p.xz).g;
  return canopyAbove(lai, cover, p.y - ground);
}

float skyVisibility(vec3 p, float lai) {
  return skyVisibility(p) * exp(-0.8 * canopyLaiAbove(p, lai));
}

// the sunlight through the crowns of the forest around, the same turbid medium (G = 0.5) along the sun's slanted path: the
// mean irradiance at that depth of the canopy (what its leaves scatter around)
float canopySunlightMean(float laiAbove) {
  return exp(-0.5 * laiAbove / max(normalize(pc.perFrame.lightDir.xyz).y, 0.05));
}

// ... and the share of sunflecks, on average: the shadow map draws these shadows up close (its weight w), this takes over
// beyond. The leaves are clumped into crowns with gaps between them, the sun gets through far more often than through
// leaves spread evenly (the clumping index; 0.3 matches the shadow maps of the forest, else their edge is a bright band)
float canopySunlight(float laiAbove, float w) {
  const float kClumping = 0.3;
  return mix(exp(-0.5 * kClumping * laiAbove / max(normalize(pc.perFrame.lightDir.xyz).y, 0.05)), 1.0, w);
}

// ... seen from a point of a forest tree's crown (rel = its height in the crown: 0 at the base, 1 at the top): the
// neighbors' crowns reach about as high, so they shade the lower part of the crown and leave its top in the sun (what the
// shadow maps draw explicitly up close). In a closed stand the whole canopy (lai = the forest floor's) is above the base
// of a crown, spread through its height; the crown's own sky visibility is ray cast for a tree standing alone, so its
// lower leaves would see the sky sideways through the neighbors' crowns
float crownLaiAbove(float lai, float cover, float rel) {
  float below = 1.0 - clamp(rel, 0.0, 1.0);
  return lai * cover * below;
}

float crownLaiAbove(vec3 p, float lai, float rel) {
  return crownLaiAbove(lai, landscapeMap(pc.perFrame.texAttrib, pc.perFrame.texAttribFar, p.xz).g, rel);
}

// leaf reflectance + transmittance (the single-scattering albedo of foliage), linear sRGB: PROSPECT / LOPEX green leaves
const vec3 kFoliageAlbedo = vec3(0.16, 0.235, 0.04);

// the sunlight the leaves of a crown scatter onto each other: the diffuse source of canopy radiative transfer (Ross 1981;
// the SAIL models). Around a point, the crown intercepts the sunlight in proportion to how much of the sky it hides
// (crownAO = the sky visibility through the crown; randomly oriented leaves, G = 0.5) and re-emits the share its leaves do
// not absorb, green, from all sides; on its way in, the scattered light is attenuated like the sky light (the diffuse
// extinction, ~sqrt of the sky visibility per unit of the sun's): it peaks part way into the crown and fades deeper.
// eOpen = the sunlight reaching the crown (no shadow map: the crown's own leaves are what scatters it). The irradiance on
// either side of a leaf.
vec3 crownBounce(vec3 eOpen, float crownAO) {
  crownAO = clamp(crownAO, 0.0, 1.0); // multisampled interpolants extrapolate
  return eOpen * (0.5 * (1.0 - crownAO) * sqrt(crownAO)) * kFoliageAlbedo;
}

// the sunlight inside a crown, on average, from its ray-cast sky visibility alone (no direction): the leaf area above
// from the diffuse extinction (~0.8 per unit), crossed along the sun (0.5 per unit, over the sun's slant)
float crownSunStatistics(float crownAO) {
  return pow(clamp(crownAO, 1e-3, 1.0), 0.625 / max(normalize(pc.perFrame.lightDir.xyz).y, 0.2));
}

float canopySunlight(vec3 p, float lai, float w) {
  if (w >= 1.0)
    return 1.0;
  return canopySunlight(canopyLaiAbove(p, lai), w);
}

// sunlight reaching a point (irradiance on a surface facing the sun): gone once the sun sets behind the planet or the
// mountains
vec3 sunIrradiance(vec3 worldPos) {
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  float r = cameraRadius(worldPos);
  float horizon = -sqrt(max(1.0 - kRb * kRb / (r * r), 0.0));
  vec3 T = sampleLut(pc.perFrame.texTransmittance, pc.perFrame.sampAtmosphere, transmittanceUv(r, L.y));
  Clouds clouds = pc.perFrame.clouds;
  return T * smoothstep(horizon - 0.004, horizon + 0.004, L.y) * terrainShadow(worldPos) * cloudShadow(clouds, worldPos, L);
}

// irradiance from the sky and the ground bounce on a surface facing n
vec3 skyIrradiance(vec3 n) {
  SkyLight s = pc.perFrame.skyLight;
  return evalSkyLight(s, n);
}

// lightning's ground flash: the channel lights the land around its foot (a point ~300 m up the channel: the light falls
// off with the distance squared, past ~1 km faster: the rain takes it). Relative to the daylight, as the flash in the
// clouds (the exposure follows it)
vec3 strikeIrradiance(vec3 p, vec3 n) {
  Clouds c = pc.perFrame.clouds;
  if (c.strike.w <= 0.0)
    return vec3(0.0);
  vec3 toChannel = c.strike.xyz + vec3(0.0, 300.0, 0.0) - p;
  float d2 = dot(toChannel, toChannel);
  if (d2 > 9e6) // (3 km)
    return vec3(0.0);
  float day = dot(skyIrradiance(vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722));
  float falloff = 9e4 / (9e4 + d2) * exp(-sqrt(d2) / 1500.0);
  return vec3(0.85, 0.9, 1.0) * (day * c.strike.w * 12.0 * max(dot(n, toChannel), 0.0) * inversesqrt(d2) * falloff);
}

// GGX specular BRDF times the cosine: height-correlated Smith visibility, Schlick Fresnel
float specularGGX(vec3 N, vec3 V, vec3 L, float roughness, float F0) {
  vec3 H = normalize(L + V);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 1e-4);
  float NdotH = max(dot(N, H), 0.0);
  float a = roughness * roughness;
  float a2 = a * a;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * d * d);
  float vis = 0.5 / (NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2) + NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2) + 1e-5);
  float F = F0 + (1.0 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  return D * vis * F * NdotL;
}

// the sky reflected by a surface (image-based specular): the split-sum approximation with the analytic fit of the
// environment BRDF (Karis 2014), the sky light standing in for the prefiltered environment; occluded by the ambient
// occlusion's cone (Lagarde and de Rousiers 2014)
vec3 skySpecular(vec3 N, vec3 V, float roughness, float F0, float ao) {
  float NdotV = max(dot(N, V), 1e-4);
  const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
  vec4 r = roughness * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
  vec2 AB = vec2(-1.04, 1.04) * a004 + r.zw;
  float so = clamp(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
  SkyLight s = pc.perFrame.skyLight;
  return evalSkyRadiance(s, reflect(-V, N), roughness) * ((F0 * AB.x + AB.y) * so);
}

// the sky reflected from inside a crown: the foliage is a turbid medium; its vertical optical depth follows from the
// cosine-weighted sky visibility (exp(-1.5 tau) is close to the hemispherical average), the reflected ray crosses it along
// its own direction (grazing and downward rays meet leaves)
float canopySpecularOcclusion(float skyVis, vec3 R) {
  float tau = -log(max(skyVis, 1e-3)) / 1.5;
  return exp(-tau / clamp(R.y, 0.1, 1.0)) * (R.y > 0.0 ? 1.0 : 0.3);
}

// the light the occluders reflect back: ambient occlusion with multiple bounces between surfaces of this albedo (Jimenez
// et al. 2016, fitted to Monte Carlo references)
vec3 multiBounceAO(float ao, vec3 albedo) {
  vec3 a = 2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c = 2.7552 * albedo + 0.6903;
  return max(vec3(ao), ((ao * a + b) * ao + c) * ao);
}

// thin leaves and blades: the diffuse transmission (BTDF) of a leaf, per unit transmittance: mostly diffuse, partly
// forward-scattered along the light (a normalized cosine lobe around the refracted direction), times the cosine
vec3 leafTransmission(vec3 aT, float NdotL, vec3 L, vec3 V) {
  float lobe = pow(max(dot(-L, V), 0.0), 4.0) * (5.0 / 2.0); // (n + 1) / 2 relative to the Lambertian 1 / pi
  return aT * max(-NdotL, 0.0) * (0.7 + 0.3 * lobe);
}

// rain (Lagarde 2013, "Water drop 3b: physically based wet surfaces"): water fills the pores of a surface (soil, bark:
// porosity ~1) and darkens it, a film of water over it makes it glossier
vec3 wetAlbedo(vec3 a, float wet, float porosity) {
  return a * mix(1.0, 0.35, wet * porosity);
}

float wetRoughness(float roughness, float wet) {
  return mix(roughness, 0.12, 0.8 * wet);
}

// the air between the camera and a distance along the pixel's ray: the light it scatters towards the camera and its
// transmittance; extrapolated beyond the last slice
void airInFront(vec2 uv, float distKm, out vec3 inscatter, out vec3 T) {
  float d = distKm * pc.perFrame.aerialScale;
  float z = sqrt(min(d, kAerialMaxKm) / kAerialMaxKm);
  inscatter = textureBindless3DLod(pc.perFrame.texAerial, pc.perFrame.sampAtmosphere, vec3(uv, z), 0.0).rgb;
  T = textureBindless3DLod(pc.perFrame.texAerialTransmittance, pc.perFrame.sampAtmosphere, vec3(uv, z), 0.0).rgb;
  if (d > kAerialMaxKm) {
    vec3 T1 = T;
    T = pow(max(T1, vec3(1e-4)), vec3(d / kAerialMaxKm));
    inscatter *= (1.0 - T) / max(1.0 - T1, vec3(1e-4));
  }
  // in front of the first slice: fade in from no scattering
  float f = clamp(z * float(kAerialLutSize) * 2.0, 0.0, 1.0);
  inscatter *= f;
  T = mix(vec3(1.0), T, f);
}

// the clouds in front of what is behind them (radiance x, its aerial perspective included): the air in front of the
// clouds hazes them, the clouds hide the haze behind them
vec3 cloudsInFront(vec3 x, vec2 uv) {
  Clouds c = pc.perFrame.clouds;
  if (c.wind.w == 0.0)
    return x;
  vec4 cloud = textureBindless2DLod(c.texCloud, c.sampClamp, uv, 0.0);
  if (cloud.a > 0.9999)
    return x;
  vec3 inscatter, T;
  airInFront(uv, textureBindless2DLod(c.texCloudDepth, c.sampClamp, uv, 0.0).r, inscatter, T);
  return x * cloud.a + inscatter * (1.0 - cloud.a) + T * cloud.rgb;
}

// lightning's ground flash in the air: the rain and the haze around the channel's foot scatter its light towards the
// camera, a glow ~1 km across (a point light ~300 m up the channel in a uniform medium, in closed form along the view
// ray: the integral of 1 / (h^2 + s^2) up to dist), dimmed as the air in front of it dims its distance
vec3 strikeAirlight(vec3 dir, float dist) {
  Clouds c = pc.perFrame.clouds;
  if (c.strike.w <= 0.0)
    return vec3(0.0);
  vec3 toLight = c.strike.xyz + vec3(0.0, 300.0, 0.0) - pc.perFrame.cameraPos.xyz;
  float b = dot(toLight, dir); // along the ray, the point nearest the light
  float h = max(sqrt(max(dot(toLight, toLight) - b * b, 0.0)), 50.0);
  // (the rain around takes the light it carries further out: ~0.5 km of it)
  float glow = (atan((dist - b) / h) + atan(b / h)) / h * exp(-h / 500.0);
  SkyLight s = pc.perFrame.skyLight;
  float day = dot(evalSkyLight(s, vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722));
  // (scattered by the rain and the haze, ~1/km; the air between takes its share: ~0.15/km in a downpour)
  float sigma = 1e-3 * (0.3 + pc.perFrame.rain);
  return vec3(0.85, 0.9, 1.0) * (day * c.strike.w * 4e4 * sigma * glow * exp(-0.15e-3 * max(b, 0.0)));
}

// aerial perspective: the surface radiance attenuated by the air in front of it, plus the light scattered towards the
// camera; seen from above, the clouds in front; then exposed and compressed for the resolve
// the mist near the camera (see codeShaftsCompute) adds the sunlight it scatters forwards (the light shafts); its
// extinction and its sky light are left to the aerial perspective (the haze): they would only veil the view evenly
vec3 throughMist(vec3 x, vec2 uv) {
  if (pc.perFrame.texShafts == 0u)
    return x;
  return x + sunIrradiance(pc.perFrame.cameraPos.xyz) * textureBindless2DLod(pc.perFrame.texShafts, pc.perFrame.sampScene, uv, 0.0).x;
}

vec3 outputRadiance(vec3 radiance, vec3 worldPos) {
  vec2 uv = gl_FragCoord.xy * pc.perFrame.viewport.zw;
  vec3 inscatter, T;
  vec3 toSurface = worldPos - pc.perFrame.cameraPos.xyz;
  float dist = length(toSurface);
  airInFront(uv, dist * 0.001, inscatter, T);
  vec3 x = radiance * T + inscatter + strikeAirlight(toSurface / max(dist, 1e-3), dist);
  x = throughMist(x, uv);
  // the landscape stays below the cloud base: the clouds are between the camera and the surface only from above
  if (pc.perFrame.cameraPos.y > pc.perFrame.clouds.layer.x)
    x = cloudsInFront(x, uv);
  return encodeResolved(x * pc.perFrame.skyLight.exposure.x);
}
#endif // AERIAL_FUNC_GLSL
)";

// Sky light: projects the sky-view LUT (with the clouds in front of it) and the light bounced off the ground onto second
// order spherical harmonics, convolved with the cosine lobe (Ramamoorthi and Hanrahan 2001): surfaces get the irradiance for their normal
const char* codeSkyLightCompute = R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

%BINDLESS%

layout(std430, buffer_reference) writeonly buffer SkyLightOut {
  vec4 sh[9];
};

layout(push_constant) uniform constants {
  vec4 sunDir;       // xyz = world direction towards the sun, w = camera radius (km)
  vec4 groundAlbedo; // rgb = average albedo of the landscape, w = the share of the sunlight reaching it through the clouds
  SkyLightOut result;
  uint texSkyView;
  uint texTransmittance;
  uint samp;
  uint texClouds; // the cloud panorama (rgb = scattered light, a = transmittance), or ~0u without clouds
} pc;

%ATMOSPHERE_FUNC%

const uint kThetaSteps = 64u;
const uint kPhiSteps = 128u;
const uint kDirs = kThetaSteps * kPhiSteps;

shared vec3 sSum[9][256];
shared vec3 sUp[256];

// uniform over the sphere
vec3 direction(uint i) {
  float cosT = 1.0 - 2.0 * (float(i / kPhiSteps) + 0.5) / float(kThetaSteps);
  float phi = 2.0 * PI * (float(i % kPhiSteps) + 0.5) / float(kPhiSteps);
  float sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
  return vec3(sinT * cos(phi), cosT, sinT * sin(phi));
}

void basis(vec3 n, out float y[9]) {
  y[0] = 0.282095;
  y[1] = 0.488603 * n.y;
  y[2] = 0.488603 * n.z;
  y[3] = 0.488603 * n.x;
  y[4] = 1.092548 * n.x * n.y;
  y[5] = 1.092548 * n.y * n.z;
  y[6] = 0.315392 * (3.0 * n.z * n.z - 1.0);
  y[7] = 1.092548 * n.x * n.z;
  y[8] = 0.546274 * (n.x * n.x - n.y * n.y);
}

void main() {
  uint t = gl_LocalInvocationID.x;
  float r = pc.sunDir.w;
  vec3 sunDir = pc.sunDir.xyz;
  vec2 sunH = sunDir.xz / max(length(sunDir.xz), 1e-5);
  vec3 ro = vec3(0.0, r, 0.0);

  vec3 sum[9];
  for (int k = 0; k != 9; k++)
    sum[k] = vec3(0.0);
  vec3 up = vec3(0.0);
  // the sky (and the air in front of the ground)
  for (uint i = t; i < kDirs; i += 256u) {
    vec3 d = direction(i);
    bool ground = raySphere(ro, d, kRb) > 0.0;
    vec2 dH = d.xz / max(length(d.xz), 1e-5);
    vec3 L = sampleLut(pc.texSkyView, pc.samp, skyViewUv(ground, d.y, dot(dH, sunH), r));
    if (pc.texClouds != ~0u && !ground) {
      vec2 uv = vec2(atan(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
      vec4 cloud = textureBindless2DLod(pc.texClouds, pc.samp, uv, 0.0);
      L = L * cloud.a + cloud.rgb;
    }
    float y[9];
    basis(d, y);
    for (int k = 0; k != 9; k++)
      sum[k] += L * y[k];
    if (!ground)
      up += L * max(d.y, 0.0);
  }
  const float dw = 4.0 * PI / float(kDirs);
  sUp[t] = up * dw;
  barrier();
  for (uint n = 128u; n != 0u; n >>= 1u) {
    if (t < n)
      sUp[t] += sUp[t + n];
    barrier();
  }
  // the ground: lit by the sun and the sky, a Lambertian reflector
  vec3 sunT = sampleLut(pc.texTransmittance, pc.samp, transmittanceUv(r, sunDir.y));
  vec3 Lg = pc.groundAlbedo.rgb / PI * (sunT * (max(sunDir.y, 0.0) * pc.groundAlbedo.w) + sUp[0]);
  for (uint i = t; i < kDirs; i += 256u) {
    vec3 d = direction(i);
    if (raySphere(ro, d, kRb) > 0.0) {
      float y[9];
      basis(d, y);
      for (int k = 0; k != 9; k++)
        sum[k] += Lg * y[k];
    }
  }
  for (int k = 0; k != 9; k++)
    sSum[k][t] = sum[k] * dw;
  barrier();
  for (uint n = 128u; n != 0u; n >>= 1u) {
    if (t < n)
      for (int k = 0; k != 9; k++)
        sSum[k][t] += sSum[k][t + n];
    barrier();
  }
  if (t < 9u) {
    const float kBand[9] = float[9](PI, 2.0 * PI / 3.0, 2.0 * PI / 3.0, 2.0 * PI / 3.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0);
    pc.result.sh[t] = vec4(sSum[t][0] * kBand[t], 0.0);
  }
}
)";

// Light on the landscape from the heightmaps, on the near (world) and the far map:
//  - sun shadows: marching towards the sun, the height above which the sun is visible and the distance to the occluder
//    (recomputed when the sun moves)
//  - sky visibility (SKY_VISIBILITY): the share of the cosine-weighted sky above the horizon of 12 directions (once)
const char* codeTerrainLightCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
#ifdef SKY_VISIBILITY
layout (set = 0, binding = 2, r8) uniform writeonly image2D kTextures2DOut[];
#else
layout (set = 0, binding = 2, rg32f) uniform writeonly image2D kTextures2DOut[];
#endif

layout(push_constant) uniform constants {
  vec4 sun;     // xy = horizontal direction towards the sun, z = tan(elevation), w = the highest terrain
  uint texHeight;
  uint texHeightFar;
  uint samp;
  uint texOut;
  uint size;
  float extent; // the map covers [-extent, extent]^2
} pc;

%CONSTS%
%TERRAIN_MAP%

// bilinear heights, prefiltered to the footprint
float coarseHeight(vec2 p, float footprint) {
  return terrainMap(pc.texHeight, pc.texHeightFar, pc.samp, p, terrainLod(footprint)).r;
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.size) || xy.y >= int(pc.size))
    return;
  float texel = 2.0 * pc.extent / float(pc.size);
  vec2 p = ((vec2(xy) + 0.5) / float(pc.size) * 2.0 - 1.0) * pc.extent;
#ifdef SKY_VISIBILITY
  float h0 = coarseHeight(p, texel) + 2.0;
  const int kDirs = 12;
  float vis = 0.0;
  for (int i = 0; i != kDirs; i++) {
    float a = (float(i) + 0.5) * 6.2831853 / float(kDirs);
    vec2 d = vec2(cos(a), sin(a));
    float tanH = 0.0;
    float t = texel;
    for (int k = 0; k != 48 && max(abs(p.x + d.x * t), abs(p.y + d.y * t)) < kFarHalf; k++) {
      tanH = max(tanH, (coarseHeight(p + d * t, 0.15 * t) - h0) / t);
      t *= 1.15;
    }
    vis += 1.0 / (1.0 + tanH * tanH); // cos^2 of the horizon's elevation
  }
  imageStore(kTextures2DOut[pc.texOut], xy, vec4(vis / float(kDirs)));
#else
  float yMin = -1e6;
  float tOcc = 0.0;
  float t = texel;
  // the heights are not prefiltered and the steps are fine (2%): a blurred ridge is lower, and with the sun low every meter
  // it loses moves the edge of its shadow by many (x14 at 4 deg); the shadow map draws the terrain up close, beyond it these
  // shadows were too short (a seam along its border)
  for (int k = 0; k != 480 && max(abs(p.x + pc.sun.x * t), abs(p.y + pc.sun.y * t)) < kFarHalf; k++) {
    float y = coarseHeight(p + pc.sun.xy * t, 0.0) - t * pc.sun.z;
    if (y > yMin) {
      yMin = y;
      tOcc = t;
    }
    if (pc.sun.w - t * pc.sun.z < yMin)
      break; // nothing further away can rise above
    t *= 1.02;
  }
  imageStore(kTextures2DOut[pc.texOut], xy, vec4(yMin, tOcc, 0.0, 0.0));
#endif
}
)";

// Clouds: tiling noise volumes, generated once. Cellular (Worley) noise from jittered points on a periodic grid,
// gradient (Perlin) noise with periodic gradients; the shape noise is Perlin noise dilated by Worley noise
const char* codeCloudNoiseCompute = R"(
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout (set = 0, binding = 2, rgba8) uniform writeonly image3D kTextures3DOut[];

layout(push_constant) uniform constants {
  uint texOut;
  uint size;
  uint detail; // 0 = the shape noise, 1 = the detail noise
} pc;

uvec3 pcg3d(uvec3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  return v;
}

vec3 hash3(ivec3 c, int period, uint seed) {
  uvec3 u = uvec3((c + period) % period);
  return vec3(pcg3d(u + seed * uvec3(1301u, 7919u, 4271u))) * (1.0 / 4294967295.0);
}

// 1 at the feature points, falling off towards the cell borders
float worley(vec3 p, int period, uint seed) {
  vec3 cell = floor(p);
  vec3 f = p - cell;
  ivec3 i = ivec3(cell);
  float d = 1.0;
  for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        ivec3 o = ivec3(x, y, z);
        vec3 r = vec3(o) + hash3(i + o, period, seed) - f;
        d = min(d, dot(r, r));
      }
  return 1.0 - sqrt(d);
}

float worleyFbm(vec3 uvw, int freq, uint seed) {
  return worley(uvw * float(freq), freq, seed) * 0.625 + worley(uvw * float(2 * freq), 2 * freq, seed + 1u) * 0.25 +
         worley(uvw * float(4 * freq), 4 * freq, seed + 2u) * 0.125;
}

// [-1..1]
float gradientNoise(vec3 p, int period) {
  vec3 cell = floor(p);
  vec3 f = p - cell;
  ivec3 i = ivec3(cell);
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float n[8];
  for (int k = 0; k != 8; k++) {
    ivec3 o = ivec3(k & 1, (k >> 1) & 1, k >> 2);
    vec3 g = normalize(hash3(i + o, period, 97u) * 2.0 - 1.0 + vec3(1e-4));
    n[k] = dot(g, f - vec3(o));
  }
  return mix(mix(mix(n[0], n[1], u.x), mix(n[2], n[3], u.x), u.y), mix(mix(n[4], n[5], u.x), mix(n[6], n[7], u.x), u.y), u.z);
}

float perlinFbm(vec3 uvw, int freq, int octaves) {
  float sum = 0.0;
  float amp = 1.0;
  float norm = 0.0;
  for (int o = 0; o != octaves; o++) {
    sum += amp * gradientNoise(uvw * float(freq), freq);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return sum / norm;
}

void main() {
  ivec3 xyz = ivec3(gl_GlobalInvocationID);
  if (any(greaterThanEqual(xyz, ivec3(pc.size))))
    return;
  vec3 uvw = (vec3(xyz) + 0.5) / float(pc.size);
  vec4 v;
  if (pc.detail == 0u) {
    float perlin = clamp(perlinFbm(uvw, 4, 6) * 1.4 + 0.5, 0.0, 1.0);
    float w = worleyFbm(uvw, 4, 1u);
    v.r = clamp(w + perlin * (1.0 - w) - 0.5 * (1.0 - perlin), 0.0, 1.0); // Perlin-Worley
    v.g = worleyFbm(uvw, 6, 11u);
    v.b = worleyFbm(uvw, 12, 21u);
    v.a = worleyFbm(uvw, 24, 31u);
  } else {
    v = vec4(worleyFbm(uvw, 4, 41u), worleyFbm(uvw, 8, 51u), worleyFbm(uvw, 16, 61u), 1.0);
  }
  imageStore(kTextures3DOut[pc.texOut], xyz, clamp(v, 0.0, 1.0));
}
)";

// Clouds: the shadow map of the clouds, per frame (the clouds drift). Around the camera, on the plane of the cloud base:
// the optical depth of the clouds along the sun
const char* codeCloudShadowCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, r16f) uniform writeonly image2D kTextures2DOut[];

%CLOUD_PARAMS%

layout(push_constant) uniform constants {
  vec4 sunDir;
  Clouds clouds;
  uint texOut;
  uint size;
  uint rowStep; // the rows updated: every rowStep-th from rowPhase
  uint rowPhase;
} pc;

%CLOUD_FUNC%

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.x, gl_GlobalInvocationID.y * pc.rowStep + pc.rowPhase);
  if (xy.x >= int(pc.size) || xy.y >= int(pc.size))
    return;
  Clouds c = pc.clouds;
  vec2 xz = c.shadow.xy + ((vec2(xy) + 0.5) / float(pc.size) * 2.0 - 1.0) * c.shadow.z;
  vec3 L = pc.sunDir.xyz;
  float thickness = c.layer.y - c.layer.x;
  // steps of ~150 m along the sun at most: with the sun low the path across the layer is long (14 km through 1.5 km at 6 deg),
  // and fewer steps alias into blotches
  float path = min(thickness / max(L.y, 0.02), 60000.0);
  int steps = clamp(int(ceil(path / 150.0)), 32, 128);
  float dt = path / float(steps);
  float tau = 0.0;
  for (int i = 0; i != steps; i++) {
    vec3 p = vec3(xz.x, c.layer.x, xz.y) + L * ((float(i) + 0.5) * dt);
    float h = (p.y - c.layer.x) / thickness;
    float shape = cloudShape(c, p, h, cloudWeather(c, p.xz));
    if (shape > 0.0)
      tau += cloudDetail(c, p, h, shape) * dt;
    if (tau * c.layer.w > 12.0)
      break; // no sunlight left (a rain's deck)
  }
  imageStore(kTextures2DOut[pc.texOut], xy, vec4(tau * c.layer.w));
}
)";

// Clouds: ray marched at half resolution through the cloud layer, a shell of the planet's atmosphere. Every sample is lit
// by the sun and the sky:
//  - the sunlight's optical depth over a few steps towards the sun, each step longer than the one before (a widening
//    cone: details up close, the bulk of the cloud further away; as in lovisdotio/cloud-lab)
//  - single scattering exactly, with a phase function of three Henyey-Greenstein lobes: the strong forward peak of water
//    droplets (silver linings), a broad forward lobe and a weak backward lobe
//  - multiple scattering, of the sunlight and of the sky light (the sky and the ground bounce from the sky light's
//    spherical harmonics): fitted to a Monte Carlo path tracer of a slab of cloud (droplet albedo 0.9999, the same phase
//    function, the sun at 10-60 deg, optical depths 0.5-64; within x1.2 rms of the reference). It depends on the optical
//    depth towards the sun and the vertical optical depths of the cloud above and below: diffusion inside a deck falls
//    off linearly towards its base, light leaks out near its surfaces
//  - energy-conserving integration of each step (Hillaire 2016)
//  - the cirrus layer: a thin sheet, single scattering plus the sky light
// The result: the scattered light, the transmittance and the distance to the clouds (for the aerial perspective and the
// reprojection). CLOUD_PANORAMA: the clouds in all directions at a low resolution, for the sky light (no distance)
const char* codeCloudCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform writeonly image2D kTextures2DOut[];
layout (set = 0, binding = 2, r16f) uniform writeonly image2D kTextures2DOutR[];

%SKY_LIGHT%
%CLOUD_PARAMS%

layout(push_constant) uniform constants {
  mat4 invViewProj; // clip -> camera-relative world
  vec4 cameraPos;   // xyz = world position, w = frame number
  vec4 sunDir;
  Clouds clouds;
  SkyLight skyLight;
  uint texOut;
  uint texOutDepth;
  uint width;
  uint height;
  uint texTransmittance;
  uint sampAtmosphere;
  uint texDepth; // the depth prepass (full resolution, reversed-Z): the clouds end at the scene; ~0u = none
  int phaseX;    // the pixel of every 2x2 marched this frame (not in the panorama)
  int phaseY;
} pc;

%ATMOSPHERE_FUNC%
%CLOUD_FUNC%

float henyeyGreenstein(float mu, float g) {
  float d = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}

float cloudPhase(float mu) {
  return 0.5 * henyeyGreenstein(mu, 0.8) + 0.4 * henyeyGreenstein(mu, -0.25) + 0.1 * henyeyGreenstein(mu, 0.97);
}

// both intersections with a sphere around the planet's center (-1 if none)
vec2 sphereHits(vec3 ro, vec3 rd, float radius) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - radius * radius;
  float d = b * b - c;
  if (d < 0.0)
    return vec2(-1.0);
  float s = sqrt(d);
  return vec2(-b - s, -b + s);
}

// the density [0..1]; without detail, the shape sharpened as cloudDetail() does on average
float density(Clouds c, vec3 p, float thickness, bool detail) {
  float h = (p.y - c.layer.x) / thickness;
  float shape = cloudShape(c, p, h, cloudWeather(c, p.xz));
  if (shape <= 0.0)
    return 0.0;
  return detail ? cloudDetail(c, p, h, shape) : erodedShape(shape);
}

// the optical depth of the cloud straight up (dir = 1) or down (dir = -1) from p, out to 880 m (coarse; finer close by:
// the camera mostly sees the first few tens of meters of a cloud)
float verticalDepth(Clouds c, vec3 p, float thickness, float dir) {
  vec2 weather = cloudWeather(c, p.xz);
  const vec4 kOffset = vec4(10.0, 50.0, 200.0, 600.0);
  const vec4 kLength = vec4(20.0, 60.0, 240.0, 560.0);
  float d = 0.0;
  for (int i = 0; i != 4; i++) {
    vec3 q = p + vec3(0.0, kOffset[i] * dir, 0.0);
    float shape = cloudShape(c, q, (q.y - c.layer.x) / thickness, weather);
    d += erodedShape(shape) * kLength[i];
  }
  return d * c.layer.w;
}

// the sky light scattered by the cloud (isotropic): the share of the radiance of one hemisphere, a = the optical depth of
// the cloud on its side, b = on the other side (fitted)
float skyShare(float a, float b) {
  return 0.52 * exp(-0.43 * a) + 1.2 * (b + 1.0) / (a + b + 2.0) * (1.0 - exp(-1.49 * a)) * (1.0 - exp(-0.28 * (a + b)));
}

// the sunlight scattered by the cloud more than once (isotropic), per unit irradiance: tauSun = optical depth towards the
// sun, tauUp/tauDown = vertical optical depths of the cloud above and below, mu0 = sine of the sun's elevation (fitted to
// a slab). A cumulus is no slab: the light diffusing in through its top has to cross the cloud sideways to reach the flank
// turned away from the sun. There the path towards the sun is longer than through a slab (tauSun * mu0 > tauUp), and the
// diffused light falls off with that excess (diffusion: about inversely with the distance, the transport mean free path
// is ~7 optical depths: 1 / (1 - g))
float sunMultiple(float tauSun, float tauUp, float tauDown, float mu0) {
  float lowOrders = 0.96 * exp(-0.39 * tauSun) * (1.0 - exp(-0.72 * (tauUp + tauDown)));
  float diffusion = 7.9 * pow(mu0, 1.38) * (tauDown + 0.5) / (tauUp + tauDown + 1.0) * (1.0 - exp(-0.56 * tauUp));
  float lateral = max(tauSun * mu0 - tauUp, 0.0);
  return (lowOrders + diffusion / (1.0 + lateral / 7.0)) / (4.0 * PI);
}

// the sun at a point of the atmosphere (planet-centered, m): through the air's transmittance, gone below the horizon
vec3 sunAt(vec3 pp, vec3 sunDir) {
  float r = length(pp) * 0.001;
  float sunCos = dot(sunDir, pp) / length(pp);
  float horizon = -sqrt(max(1.0 - kRb * kRb / (r * r), 0.0));
  return sampleLut(pc.texTransmittance, pc.sampAtmosphere, transmittanceUv(r, sunCos)) *
         smoothstep(horizon - 0.004, horizon + 0.004, sunCos);
}

// the cirrus layer along a ray (planet-centered origin ro): rgb = scattered light, a = transmittance; dist = distance
vec4 cirrus(Clouds c, vec3 ro, vec3 rd, vec3 sunDir, vec3 skyAbove, vec3 skyBelow, out float dist) {
  dist = -1.0;
  if (c.cirrus.y <= 0.0 || c.cirrus.z <= 0.0)
    return vec4(0.0, 0.0, 0.0, 1.0);
  const float kPlanet = kRb * 1000.0;
  vec2 hit = sphereHits(ro, rd, kPlanet + c.cirrus.x);
  float t = hit.x > 0.0 ? hit.x : hit.y;
  if (t <= 0.0 || (length(ro) < kPlanet + c.cirrus.x && sphereHits(ro, rd, kPlanet).x > 0.0))
    return vec4(0.0, 0.0, 0.0, 1.0);
  vec3 pp = ro + rd * t;
  vec2 xz = vec2(pc.cameraPos.x, pc.cameraPos.z) + rd.xz * t;
  // streaks along the wind: stretched noise, drifting faster than the clouds below
  float a = c.cirrus.w;
  vec2 q = mat2(cos(a), -sin(a), sin(a), cos(a)) * (xz + c.wind.xy * 2.5);
  vec4 n = cloudNoise(c.texShape, c.sampRepeat, vec3(q.x / 60000.0, 0.53, q.y / 9000.0));
  vec4 m = cloudNoise(c.texShape, c.sampRepeat, vec3(q.x / 14000.0, 0.81, q.y / 2500.0));
  float field = n.r * 0.45 + n.g * 0.35 + m.g * 0.2;
  float d = smoothstep(1.0 - c.cirrus.y, 1.0, field) * smoothstep(0.25, 0.6, m.b + 0.3 * n.b);
  float fade = 1.0 - smoothstep(80000.0, 150000.0, t);
  float cosZ = abs(dot(rd, pp) / length(pp));
  float tau = d * c.cirrus.z * fade / max(cosZ, 0.03);
  if (tau <= 1e-5)
    return vec4(0.0, 0.0, 0.0, 1.0);
  dist = t;
  float T = exp(-tau);
  vec3 S = sunAt(pp, sunDir) * cloudPhase(dot(rd, sunDir)) + 0.52 * (skyAbove + skyBelow);
  return vec4(S * (1.0 - T), T);
}

void main() {
#ifdef CLOUD_PANORAMA
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  ivec2 outXY = xy;
  if (xy.x >= int(pc.width) || xy.y >= int(pc.height))
    return;
#else
  // a quarter of the pixels each frame, one of every 2x2 (the temporal pass fills in the others from the history)
  ivec2 outXY = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(outXY, imageSize(kTextures2DOut[pc.texOut]))))
    return;
  ivec2 xy = min(outXY * 2 + ivec2(pc.phaseX, pc.phaseY), ivec2(pc.width, pc.height) - 1);
#endif
  Clouds c = pc.clouds;
  vec2 uv = (vec2(xy) + 0.5) / vec2(pc.width, pc.height);
#ifdef CLOUD_PANORAMA
  // all directions (equirectangular), for the sky light
  float phi = (uv.x - 0.5) * 2.0 * PI;
  float theta = uv.y * PI;
  vec3 rd = vec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
#else
  vec4 q = pc.invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
  vec3 rd = normalize(q.xyz / q.w);
#endif
  vec3 sunDir = pc.sunDir.xyz;

  // the planet's center is below the camera; the layer is a shell
  const float kPlanet = kRb * 1000.0;
  const float kMaxDist = 100000.0;
  vec3 ro = vec3(0.0, kPlanet + max(pc.cameraPos.y, 1.0), 0.0);
  vec2 hitBase = sphereHits(ro, rd, kPlanet + c.layer.x);
  vec2 hitTop = sphereHits(ro, rd, kPlanet + c.layer.y);
  float t0 = -1.0, t1 = -1.0;
  if (pc.cameraPos.y < c.layer.x) {
    if (sphereHits(ro, rd, kPlanet).x <= 0.0) { // not into the ground
      t0 = hitBase.y;
      t1 = hitTop.y;
    }
  } else if (pc.cameraPos.y < c.layer.y) {
    t0 = 0.0;
    t1 = hitBase.x > 0.0 ? min(hitTop.y, hitBase.x) : hitTop.y;
  } else if (hitTop.x > 0.0) {
    t0 = hitTop.x;
    t1 = hitBase.x > 0.0 ? min(hitTop.y, hitBase.x) : hitTop.y;
  }
  t1 = min(t1, kMaxDist);
#ifndef CLOUD_PANORAMA
  // nothing behind the scene: the march ends at the farthest depth of the pixels this one covers (and their neighbors:
  // the clouds are upsampled bilinearly); trees and terrain covering a pixel skip the march (under the canopy, the
  // terrain below the cloud layer)
  if (pc.texDepth != ~0u) {
    ivec2 size = textureBindlessSize2D(pc.texDepth);
    float farthest = 1.0;
    for (int y = -1; y <= 2; y++)
      for (int x = -1; x <= 2; x++)
        farthest = min(farthest, texelFetch(nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampAtmosphere])),
                                            clamp(xy * 2 + ivec2(x, y), ivec2(0), size - 1), 0).r);
    if (farthest > 0.0) {
      vec4 w = pc.invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, farthest, 1.0);
      t1 = min(t1, length(w.xyz / w.w) * 1.05 + 20.0);
    }
  }
#endif

  vec3 L = vec3(0.0);
  float T = 1.0;
  float tSum = 0.0;
  // the mean radiance of the sky above and of the ground below (cosine-weighted)
  SkyLight skyLight = pc.skyLight;
  vec3 skyAbove = evalSkyLight(skyLight, vec3(0.0, 1.0, 0.0)) / PI;
  vec3 skyBelow = evalSkyLight(skyLight, vec3(0.0, -1.0, 0.0)) / PI;
  if (c.wind.w != 0.0 && t1 > t0) {
    float thickness = c.layer.y - c.layer.x;
    float mu = dot(rd, sunDir);
    float phase0 = cloudPhase(mu);
    // the deck's diffuse light is brightest straight up (or down), ~3x the horizon's (the CIE overcast sky); the same
    // irradiance as a uniform one
    float overcastLimb = 3.0 * (1.0 + 2.0 * abs(rd.y)) / 7.0;
    float jitter = fract(52.9829189 * fract(dot(vec2(xy) + 5.588238 * float(uint(pc.cameraPos.w) % 64u), vec2(0.06711056, 0.00583715))));
    // long steps through clear air; at a cloud, one step back and short steps (about a pixel or two) through it
    float t = t0;
    bool fine = false;
    int empty = 0;
    float found = 0.0; // the long step's sample that found the cloud: the short steps go at least past it
    float thin = 1.0; // the short steps grow through faint cloud (the diffuse base of a deck): the march must get through it
    for (int i = 0; i != 400 && t < t1; i++) {
#ifdef CLOUD_PANORAMA
      float dt = max(max(100.0, 0.02 * t), (t1 - t0) / 64.0);
#else
      float dt = fine ? max(12.0, 0.0025 * t) * thin : max(max(60.0, 0.012 * t), (t1 - t0) / 150.0);
#endif
      float ts = t + dt * jitter;
      vec3 pp = ro + rd * ts;
      float alt = length(pp) - kPlanet;
      vec3 p = vec3(pc.cameraPos.x + rd.x * ts, alt, pc.cameraPos.z + rd.z * ts);
      float h = (alt - c.layer.x) / thickness;
      float shape = cloudShape(c, p, h, cloudWeather(c, p.xz));
#ifdef CLOUD_PANORAMA
      // coarse: the sky light only needs the large-scale clouds
      fine = true;
#endif
      if (shape > 0.0 && !fine) {
        fine = true;
        empty = 0;
        found = ts;
        t = max(t - dt, t0);
        continue;
      }
      if (fine && shape <= 0.0 && ++empty > 6 && ts > found)
        fine = false;
      if (shape > 0.0) {
        empty = 0;
        float fade = (1.0 - smoothstep(0.6 * kMaxDist, kMaxDist, ts)) * smoothstep(0.0, 60.0, ts);
        float sigma = cloudDetail(c, p, h, shape) * c.layer.w * fade;
        thin = clamp(0.1 * c.layer.w / max(sigma, 1e-6), 1.0, 4.0);
        if (sigma * dt > 1e-4) {
          // the sun at this altitude, through the atmosphere
          vec3 E = sunAt(pp, sunDir);
          float mu0 = max(dot(sunDir, pp) / length(pp), 0.0);
          // a rain's deck is deeper than the marches below reach: the sunlight comes through it diffused (two-stream,
          // g = 0.85: the diffuse transmission of the cloud above), white (the sunlight above the haze); the scud below
          // its base is lit from the bright base above and the dark ground below: darker. The sky's light under the deck
          // is the deck's: in this term
          float reach = deckReach(c, p.xz);
          float deck = smoothstep(0.0, 0.45, reach); // (sunlit, marched, out to the billowing edges)
          vec3 sun = vec3(0.0);
          vec3 ambient = vec3(0.0);
          if (deck < 1.0) {
            // the sunlight's optical depth
            float tau = 0.0;
            float s = 30.0;
            float d = 0.0;
#ifdef CLOUD_PANORAMA
            const int kDetailSteps = 0;
#else
            const int kDetailSteps = 3;
#endif
            for (int j = 0; j != 6; j++) {
              tau += density(c, p + sunDir * (d + 0.5 * s), thickness, j < kDetailSteps) * s;
              d += s;
              s *= 1.9;
            }
            // beyond the march (~1.5 km), out of the layer: a rain's deck towards the sun shades the thin edges of its
            // patches (lit as if in the clear, they were bright cracks in the overcast)
            if (reach > -0.3) {
              float seg = max(min((c.layer.y - p.y) / max(sunDir.y, 0.05), 20000.0) - d, 0.0) / 3.0;
              for (int j = 0; j != 3 && seg > 0.0; j++) {
                vec3 q = p + sunDir * (d + (float(j) + 0.5) * seg);
                float r = deckReach(c, q.xz);
                if (r > 0.0)
                  tau += deckDensity(c, q, r).x * seg;
              }
            }
            tau *= c.layer.w;
            // the vertical optical depths of the cloud above and below (coarse, out to 900 m, finer close by)
            float tauUp = verticalDepth(c, p, thickness, 1.0);
            float tauDown = verticalDepth(c, p, thickness, -1.0);
            sun = E * (phase0 * exp(-tau) + sunMultiple(tau, tauUp, tauDown, mu0)) * (1.0 - deck);
            ambient = (skyAbove * skyShare(tauUp, tauDown) + skyBelow * skyShare(tauDown, tauUp)) * (1.0 - deck);
          }
          if (deck > 0.0) {
            float depth = deckDensity(c, p, reach).y;
            float white = dot(E, vec3(0.2126, 0.7152, 0.0722)) * (depth < 0.0 ? 0.75 : 1.0);
            sun += vec3(white * (mu0 / PI) / (1.0 + 0.11 * (20.0 + 65.0 * abs(depth)))) * (deck * overcastLimb);
          }
          // lightning: the cloud diffuses the flash, glowing from within over a kilometer or two around it (bluish
          // white, relative to the daylight: the exposure follows it; a few times the daylight at most: no white sky)
          if (c.flash.w > 0.0) {
            float d = length(p - c.flash.xyz) * 0.001; // km
            float day = dot(skyAbove, vec3(0.2126, 0.7152, 0.0722));
            sun += vec3(0.85, 0.9, 1.0) * (day * min(c.flash.w * exp(-1.2 * d) / (1.0 + 2.0 * d * d), 3.0));
          }
          vec3 S = sigma * (sun + ambient); // the albedo of the droplets is ~1
          float Ts = exp(-sigma * dt);
          L += T * (S - S * Ts) / sigma;
          tSum += T * (1.0 - Ts) * ts;
          T *= Ts;
          if (T < 0.004) {
            T = 0.0; // opaque: the sun's disk must not shine through what is left
            break;
          }
        }
      }
      t += dt;
    }
  }
  // the cirrus: in front of the cumulus seen from above it, behind them otherwise
  if (c.wind.w != 0.0) {
    float tc;
    vec4 ci = cirrus(c, ro, rd, sunDir, skyAbove, skyBelow, tc);
    if (tc > 0.0) {
      if (pc.cameraPos.y > c.cirrus.x) {
        L = ci.rgb + ci.a * L;
        tSum = tSum * ci.a + (1.0 - ci.a) * tc;
      } else {
        L += T * ci.rgb;
        tSum += T * (1.0 - ci.a) * tc;
      }
      T *= ci.a;
    }
  }
  imageStore(kTextures2DOut[pc.texOut], outXY, vec4(L, T));
#ifndef CLOUD_PANORAMA
  float depth = T < 0.999 ? tSum / (1.0 - T) : (t1 > t0 ? 0.5 * (t0 + t1) : 50000.0);
  imageStore(kTextures2DOutR[pc.texOutDepth], outXY, vec4(depth * 0.001));
#endif
}
)";

// Clouds: temporal accumulation. The new samples (jittered every frame, one for every 2x2 pixels, each pixel in turn) blend
// with the history reprojected at the clouds' distance, clamped to the neighborhood of the new samples; the pixels without a
// new sample keep the clamped history (or, without one, the new samples upsampled)
const char* codeCloudTemporalCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform writeonly image2D kTextures2DOut[];
layout (set = 0, binding = 2, r16f) uniform writeonly image2D kTextures2DOutR[];

layout(push_constant) uniform constants {
  mat4 prevViewProj; // the previous frame: camera-relative world -> clip
  mat4 invViewProj;  // this frame: clip -> camera-relative world
  vec4 cameraDelta;  // xyz = camera position - the previous one, w = weight of the history (0 = none)
  uint texNew;       // a quarter of the pixels: the new sample of every 2x2
  uint texNewDepth;
  uint texHistory;
  uint texHistoryDepth;
  uint texOut;
  uint texOutDepth;
  uint width;
  uint height;
  uint samp;
  int phaseX; // the pixel of every 2x2 marched this frame
  int phaseY;
} pc;

vec4 fetchNew(uint tex, ivec2 q) {
  return texelFetch(nonuniformEXT(sampler2D(kTextures2D[tex], kSamplers[pc.samp])), q, 0);
}

// the history resampled with a Catmull-Rom filter in 5 bilinear taps (a bilinear one blurs the clouds a little more every frame
// a pixel keeps its history)
vec4 sampleHistory(vec2 uv) {
  vec2 size = vec2(textureBindlessSize2D(pc.texHistory));
  vec2 pos = uv * size;
  vec2 center = floor(pos - 0.5) + 0.5;
  vec2 f = pos - center;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 uv0 = (center - 1.0) / size;
  vec2 uv12 = (center + w2 / w12) / size;
  vec2 uv3 = (center + 2.0) / size;
  vec4 sum = textureBindless2DLod(pc.texHistory, pc.samp, vec2(uv12.x, uv0.y), 0.0) * (w12.x * w0.y) +
             textureBindless2DLod(pc.texHistory, pc.samp, vec2(uv0.x, uv12.y), 0.0) * (w0.x * w12.y) +
             textureBindless2DLod(pc.texHistory, pc.samp, uv12, 0.0) * (w12.x * w12.y) +
             textureBindless2DLod(pc.texHistory, pc.samp, vec2(uv3.x, uv12.y), 0.0) * (w3.x * w12.y) +
             textureBindless2DLod(pc.texHistory, pc.samp, vec2(uv12.x, uv3.y), 0.0) * (w12.x * w3.y);
  return sum / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.width) || xy.y >= int(pc.height))
    return;
  ivec2 phase = ivec2(pc.phaseX, pc.phaseY);
  ivec2 newSize = textureBindlessSize2D(pc.texNew);
  // the new sample nearest to this pixel (the samples are at 2 * q + phase)
  ivec2 q = clamp((xy - phase + 1) >> 1, ivec2(0), newSize - 1);
  bool isFresh = all(equal(q * 2 + phase, xy));
  // the history is clamped to the new samples around the pixel: the 3x3 around a new one, the 2x2 between them elsewhere
  vec2 newUv = (vec2(xy - phase) * 0.5 + 0.5) / vec2(newSize);
  ivec2 first = isFresh ? q - 1 : ivec2(floor(newUv * vec2(newSize) - 0.5));
  int span = isFresh ? 3 : 2;
  vec4 lo = vec4(1e9), hi = vec4(-1e9);
  for (int y = 0; y != span; y++)
    for (int x = 0; x != span; x++) {
      vec4 n = fetchNew(pc.texNew, clamp(first + ivec2(x, y), ivec2(0), newSize - 1));
      lo = min(lo, n);
      hi = max(hi, n);
    }
  vec4 cur = isFresh ? fetchNew(pc.texNew, q) : textureBindless2DLod(pc.texNew, pc.samp, newUv, 0.0);
  float depth = isFresh ? fetchNew(pc.texNewDepth, q).r : textureBindless2DLod(pc.texNewDepth, pc.samp, newUv, 0.0).r;
  vec4 result = cur;
  float resultDepth = depth;
  if (pc.cameraDelta.w > 0.0) {
    vec2 uv = (vec2(xy) + 0.5) / vec2(pc.width, pc.height);
    vec4 dir = pc.invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    vec3 pos = normalize(dir.xyz / dir.w) * (depth * 1000.0) + pc.cameraDelta.xyz;
    vec4 clip = pc.prevViewProj * vec4(pos, 1.0);
    if (clip.w > 0.0) {
      vec2 prev = vec2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
      if (all(greaterThanEqual(prev, vec2(0.0))) && all(lessThanEqual(prev, vec2(1.0)))) {
        vec4 h = clamp(sampleHistory(prev), lo, hi);
        float hd = textureBindless2DLod(pc.texHistoryDepth, pc.samp, prev, 0.0).r;
        result = isFresh ? mix(cur, h, pc.cameraDelta.w) : h;
        resultDepth = isFresh ? mix(depth, hd, pc.cameraDelta.w) : hd;
      }
    }
  }
  imageStore(kTextures2DOut[pc.texOut], xy, result);
  imageStore(kTextures2DOutR[pc.texOutDepth], xy, vec4(resultDepth));
}
)";

// Auto exposure: the center-weighted log average of the scene luminance (decoded from the resolved image of this frame)
// sets the exposure of the next frames, adapting like an eye or a camera; it only partly compensates dark scenes
const char* codeExposureCompute = R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

%BINDLESS%
%SKY_LIGHT%
%RESOLVE_FUNC%

layout(push_constant) uniform constants {
  SkyLight state;
  uint texHDR;
  uint samp;
  float dt;
  float compensation; // EV
  float manual;       // > 0: a fixed exposure
  uint reset;         // jump to the target
} pc;

shared float sLog[256];
shared float sWeight[256];

void main() {
  uint t = gl_LocalInvocationID.x;
  ivec2 size = textureBindlessSize2D(pc.texHDR);
  float current = pc.state.exposure.x;
  float sumLog = 0.0;
  float sumWeight = 0.0;
  const uint kW = 64u, kH = 36u;
  for (uint i = t; i < kW * kH; i += 256u) {
    vec2 uv = (vec2(i % kW, i / kW) + 0.5) / vec2(kW, kH);
    vec3 y = texelFetch(nonuniformEXT(sampler2D(kTextures2D[pc.texHDR], kSamplers[pc.samp])), ivec2(uv * vec2(size)), 0).rgb;
    vec3 x = decodeResolved(y);
    float lum = dot(x, vec3(0.2126, 0.7152, 0.0722)) / current;
    float w = 1.0 - 0.6 * smoothstep(0.1, 0.7, length((uv - 0.5) * vec2(1.6, 1.0)));
    sumLog += w * log2(clamp(lum, 1e-5, 10.0));
    sumWeight += w;
  }
  sLog[t] = sumLog;
  sWeight[t] = sumWeight;
  barrier();
  for (uint n = 128u; n != 0u; n >>= 1u) {
    if (t < n) {
      sLog[t] += sLog[t + n];
      sWeight[t] += sWeight[t + n];
    }
    barrier();
  }
  if (t == 0u) {
    float average = exp2(sLog[0] / sWeight[0]);
    // 6 for a sunny landscape (average 0.03); darker scenes get only partly brighter, like a photograph of them
    float target = 6.0 * exp2(pc.compensation) * pow(0.03 / clamp(average, 1e-4, 1.0), 0.75);
    float e = pc.reset != 0u ? target : exp(mix(log(current), log(target), 1.0 - exp(-1.5 * pc.dt)));
    pc.state.exposure = vec4(pc.manual > 0.0 ? pc.manual : e, average, 0.0, 0.0);
  }
}
)";

// Bloom: the glow of a camera lens around bright light (Jimenez 2014). The resolved image is decoded and downsampled into
// a chain of half resolutions (13 taps, a Karis average on the first level against fireflies), then upsampled back with a
// tent filter, adding up the levels.
const char* codeBloomCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
%RESOLVE_FUNC%
layout (set = 0, binding = 2, rgba16f) uniform writeonly image2D kTextures2DOut[];

layout(push_constant) uniform constants {
  uint texIn;
  uint texAdd;  // upsampling: the level of the downsampling chain to add
  uint texOut;
  uint samp;
  uint width;   // of the output
  uint height;
  uint mode;    // 0 = first downsample (decodes the resolved image), 1 = downsample, 2 = upsample
} pc;

vec3 tap(vec2 uv) {
  vec3 c = textureBindless2DLod(pc.texIn, pc.samp, uv, 0.0).rgb;
  if (pc.mode == 0u)
    c = decodeResolved(c);
  return c;
}

float karis(vec3 a, vec3 b, vec3 c, vec3 d) {
  return 1.0 / (1.0 + dot(a + b + c + d, vec3(0.25 * 0.2126, 0.25 * 0.7152, 0.25 * 0.0722)));
}

void main() {
  ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
  if (xy.x >= int(pc.width) || xy.y >= int(pc.height))
    return;
  vec2 uv = (vec2(xy) + 0.5) / vec2(pc.width, pc.height);
  vec3 c;
  if (pc.mode == 2u) {
    vec2 d = 1.0 / vec2(textureBindlessSize2D(pc.texIn));
    c = (tap(uv + vec2(-d.x, -d.y)) + 2.0 * tap(uv + vec2(0.0, -d.y)) + tap(uv + vec2(d.x, -d.y)) +
         2.0 * tap(uv + vec2(-d.x, 0.0)) + 4.0 * tap(uv) + 2.0 * tap(uv + vec2(d.x, 0.0)) +
         tap(uv + vec2(-d.x, d.y)) + 2.0 * tap(uv + vec2(0.0, d.y)) + tap(uv + vec2(d.x, d.y))) / 16.0;
    c += texelFetch(nonuniformEXT(sampler2D(kTextures2D[pc.texAdd], kSamplers[pc.samp])), xy, 0).rgb;
  } else {
    vec2 d = 1.0 / vec2(textureBindlessSize2D(pc.texIn));
    vec3 a = tap(uv + d * vec2(-2.0, -2.0)), b = tap(uv + d * vec2(0.0, -2.0)), e = tap(uv + d * vec2(2.0, -2.0));
    vec3 f = tap(uv + d * vec2(-2.0, 0.0)), g = tap(uv), h = tap(uv + d * vec2(2.0, 0.0));
    vec3 i = tap(uv + d * vec2(-2.0, 2.0)), j = tap(uv + d * vec2(0.0, 2.0)), k = tap(uv + d * vec2(2.0, 2.0));
    vec3 l = tap(uv + d * vec2(-1.0, -1.0)), m = tap(uv + d * vec2(1.0, -1.0));
    vec3 n = tap(uv + d * vec2(-1.0, 1.0)), o = tap(uv + d * vec2(1.0, 1.0));
    if (pc.mode == 0u) {
      // weighted by brightness: single bright pixels do not flicker in the glow
      float wc = karis(l, m, n, o), w0 = karis(a, b, f, g), w1 = karis(b, e, g, h), w2 = karis(f, g, i, j), w3 = karis(g, h, j, k);
      c = (wc * 0.5 * (l + m + n + o) +
           0.125 * (w0 * (a + b + f + g) + w1 * (b + e + g + h) + w2 * (f + g + i + j) + w3 * (g + h + j + k))) /
          (4.0 * (wc * 0.5 + 0.125 * (w0 + w1 + w2 + w3)));
    } else {
      c = (l + m + n + o) * 0.125 + (a + e + i + k) * 0.03125 + (b + f + h + j) * 0.0625 + g * 0.125;
    }
  }
  imageStore(kTextures2DOut[pc.texOut], xy, vec4(c, 1.0));
}
)";

// Post: expands the resolved image (see outputRadiance()), adds the bloom, tone maps it with AgX (Sobotka; polynomial fit by Wrensch) and
// encodes it for the display, with a little dither against banding in the sky
const char* codePostFS = R"(
layout (location=0) out vec4 out_FragColor;

%CONSTS%
%RESOLVE_FUNC%

layout(push_constant) uniform constants {
  uint texHDR;
  uint samp;
  uint texBloom;
  float bloom; // strength
  float fade; // 0 = black
  float letterbox; // the height of the bars, a fraction of the screen
} pc;

vec3 agxContrast(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

vec3 agx(vec3 c) {
  const mat3 kInset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                           0.0784335999999992, 0.878468636469772, 0.0784336,
                           0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  const mat3 kOutset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                            -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                            -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  const float kMinEv = -12.47393;
  const float kMaxEv = 4.026069;
  c = clamp(log2(max(kInset * c, vec3(1e-10))), kMinEv, kMaxEv);
  c = agxContrast((c - kMinEv) / (kMaxEv - kMinEv));
  // a slightly punchier look: more contrast and saturation in the midtones
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = pow(max(c, vec3(0.0)), vec3(1.15));
  c = luma + 1.15 * (c - luma);
  return pow(max(kOutset * c, vec3(0.0)), vec3(2.2)); // linear again
}

vec3 encodeSRGB(vec3 c) {
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

void main() {
  vec3 y = texelFetch(nonuniformEXT(sampler2D(kTextures2D[pc.texHDR], kSamplers[pc.samp])), ivec2(gl_FragCoord.xy), 0).rgb;
  vec3 x = decodeResolved(y);
  vec2 uv = gl_FragCoord.xy / vec2(textureBindlessSize2D(pc.texHDR));
  vec3 glow = textureBindless2DLod(pc.texBloom, pc.samp, uv, 0.0).rgb / float(kBloomLevels);
  x = mix(x, glow, pc.bloom);
  vec3 c = encodeSRGB(clamp(agx(x), 0.0, 1.0) * pc.fade);
  float bar = abs(uv.y - 0.5) > 0.5 - pc.letterbox ? 0.0 : 1.0;
  c *= bar;
  float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
  out_FragColor = vec4(c + bar * dither / 255.0, 1.0);
}
)";

// A fullscreen triangle at the far plane (depth 0 with reversed-Z): the sky (drawn where nothing else was) and post
const char* codeFullscreenVS = R"(
void main() {
  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

const char* codeSkyFS = R"(
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%ATMOSPHERE_FUNC%
%AERIAL_FUNC%

void main() {
  vec2 ndc = vec2(gl_FragCoord.x * pc.perFrame.viewport.z * 2.0 - 1.0, 1.0 - gl_FragCoord.y * pc.perFrame.viewport.w * 2.0);
  vec4 p = pc.perFrame.invViewProj * vec4(ndc, 1.0, 1.0);
  vec3 dir = normalize(p.xyz / p.w);
  vec3 sunDir = normalize(pc.perFrame.lightDir.xyz);

  float r = cameraRadius(pc.perFrame.cameraPos.xyz);
  vec3 ro = vec3(0.0, r, 0.0);
  bool hitsGround = raySphere(ro, dir, kRb) > 0.0;
  vec2 dirH = dir.xz / max(length(dir.xz), 1e-5);
  vec2 sunH = sunDir.xz / max(length(sunDir.xz), 1e-5);
  vec2 uv = skyViewUv(hitsGround, dir.y, dot(dirH, sunH), r);
  vec3 L = sampleLut(pc.perFrame.texSkyView, pc.perFrame.sampAtmosphere, uv);
  // less the light the terrain's and the clouds' shadows keep from being scattered (light shafts); under a patch of
  // the deck, its grey light instead of the clear sky's
  L *= textureBindless2D(pc.perFrame.texSkyShadow, pc.perFrame.sampAtmosphere, gl_FragCoord.xy * pc.perFrame.viewport.zw).rgb;

  // sun disk: its radiance is the illuminance over the solid angle (angular radius 0.2666 deg); limb darkening per
  // wavelength (Neckel and Labs 1994, fitted as mu^alpha): the edge of the disk is darker and redder
  if (!hitsGround) {
    const float kSunRadius = 0.004653;
    float a = acos(clamp(dot(dir, sunDir), -1.0, 1.0)) / kSunRadius;
    if (a < 1.2) {
      const vec3 kAlpha = vec3(0.397, 0.503, 0.652);
      float mu = sqrt(max(1.0 - a * a, 0.0));
      vec3 limb = pow(vec3(max(mu, 1e-4)), kAlpha) * (kAlpha + 2.0) * 0.5; // normalized: the disk's mean is 1
      float edge = 1.0 - smoothstep(1.0 - 0.15, 1.0, a);
      vec3 sunT = sampleLut(pc.perFrame.texTransmittance, pc.perFrame.sampAtmosphere, transmittanceUv(r, sunDir.y));
      L += sunT * edge * limb / (PI * kSunRadius * kSunRadius);
    }
  }
  L += strikeAirlight(dir, 3e4); // (up to the cloud base, about)
  L = throughMist(L, gl_FragCoord.xy * pc.perFrame.viewport.zw);
  L = cloudsInFront(L, gl_FragCoord.xy * pc.perFrame.viewport.zw);
  out_FragColor = vec4(encodeResolved(L * pc.perFrame.skyLight.exposure.x), 1.0);
}
)";

// Shared GLSL: grass push constants (injected as %GRASS_PC%), mirrored by GrassPushConstants
const char* codeGrassPC = R"(
layout(push_constant) uniform constants {
  PerFrame perFrame;
  uvec2 counters;        // GrassCounters: drawn blades per pass
  ivec2 tileOrigin;      // the tile grid around the camera
  uint gridSize;
  uint counterSlot;
  float tileSize;        // meters
  float density;         // blades per square meter up close (see grassKeep())
  float bladesPerPixel;  // target blade density on screen, the world density follows the pixel footprint
  float range;           // no grass beyond
  vec2 lodDist;          // 3 -> 2 -> 1 blade segments
  float maxWidening;     // thinned out blades get wider to keep the coverage, up to this factor
  float pixelAngle;      // main camera: angle covered by a pixel (radians)
  uvec2 camera;          // PerFrame of the main camera in the shadow pass (the shadows that fall into its view), or 0
  uvec2 occlusion;       // Occlusion: the previous frame's depth hides the tiles behind it (the camera's passes), or 0
  ivec2 fieldOrigin;     // the grass's motion: the cell of its texel (0, 0) (see codeGrassFieldCompute)
  uint texField;
  float baseDensity;     // blades per square meter beyond the near grass
} pc;
)";

// Shared GLSL: GPU-driven grass on a grid of tiles around the camera (injected as %GRASS_FUNC%)
// Every tile hashes its own blade candidates; candidate i survives while i < density * area * keep(distance) * cover,
// so blades are stable under camera motion and thin out smoothly (Ghost of Tsushima: fewer, wider blades far away).
// Needs %CONSTS%, %HASH_FUNC%, %TERRAIN_FUNC%, kTextures2D[], kSamplers[] and %GRASS_PC% (the grass push constants).
const char* codeGrassFunc = R"(
const uint kTilesPerTask = 32u;
// the mesh shader is bound by the number of workgroups it runs: a workgroup takes as many blades of its tile as fit into its
// GRASS_MESH_VERTICES vertices (255: 85, 51 or 36 blades of 1, 2 or 3 segments). The main pass, whose vertices carry
// attributes, is faster with smaller workgroups (see kGrassMeshMain)
const uint kMaxMeshVertices = GRASS_MESH_VERTICES;
const uint kMaxMeshPrimitives = GRASS_MESH_PRIMITIVES;

// segments: the blade LOD, kGrassFolded set: folded along its midrib (3 vertices across instead of 2; up close only)
const uint kGrassFolded = 16u;

uint bladeVertices(uint segments) {
  uint S = segments & 15u;
  return (segments & kGrassFolded) != 0u ? 3u * S + 1u : 2u * S + 1u;
}

uint bladeTriangles(uint segments) {
  uint S = segments & 15u;
  return (segments & kGrassFolded) != 0u ? 4u * S - 2u : 2u * S - 1u;
}

uint bladesPerGroup(uint segments) {
  return min(kMaxMeshVertices / bladeVertices(segments), kMaxMeshPrimitives / bladeTriangles(segments));
}

struct GrassTile {
  ivec2 tile;
  uint numBlades;  // candidates processed in this tile
  uint segments;   // blade LOD: 3, 2 or 1 segments (7, 5 or 3 vertices), kGrassFolded
  uint firstGroup; // first mesh workgroup of this tile
};

struct GrassPayload {
  GrassTile tiles[kTilesPerTask];
  uint numTiles;
};

// x = how much grass grows here [0..1], y = blade height multiplier
vec2 grassCover(vec2 p, float h) {
  vec4 a = textureBindless2DLod(pc.perFrame.texAttrib, pc.perFrame.sampTerrain, p / (2.0 * kWorldHalf) + 0.5, 0.0);
  float curvature = a.r * 2.0 - 1.0;
  float forest = a.g;
  float breakup = a.b - 0.5;
  float tanSlope = a.a * 4.0;
  float slope = 1.0 - inversesqrt(1.0 + tanSlope * tanSlope);
  float wet = textureBindless2DLod(pc.perFrame.texEco, pc.perFrame.sampTerrain, p / (2.0 * kWorldHalf) + 0.5, 0.0).r;
  // no grass on rock (same rule as the terrain material, slightly earlier), above the alpine zone and the snow line
  float cover = 1.0 - smoothstep(0.12, 0.34, slope + 0.12 * breakup - 0.25 * curvature);
  float alpine = smoothstep(1450.0, 1900.0, h + 300.0 * breakup);
  cover *= 1.0 - smoothstep(2000.0, 2300.0, h + 200.0 * breakup);
  cover *= 1.0 - smoothstep(-150.0, 150.0, h - pc.perFrame.snowLine + 250.0 * breakup);
  cover *= (1.0 - 0.7 * forest) * (1.0 - 0.4 * alpine);
  cover *= clamp(0.8 + 0.5 * noised(p * 0.06).x, 0.0, 1.0);
  cover *= 1.0 - terrainFarBlend(p);
  cover *= 1.0 - 0.5 * pc.perFrame.snow; // seasonal snow buries the short grass
  cover *= 1.0 - puddleShare(p, wet, slope, curvature, pc.perFrame.puddles, 0.0); // the water of the puddles
  // sparse and short under a dense canopy, tall and lush where it is wet, shorter on dry ground
  float heightScale = (1.0 - 0.6 * alpine) * (1.0 - 0.35 * forest) * (0.85 + 0.35 * noised(p * 0.035 + 5.3).x) * mix(0.8, 1.25, wet);
  heightScale *= 1.0 - 0.4 * pc.perFrame.snow;
  return vec2(cover, heightScale);
}

// Fraction of the candidates kept at distance d, where cosView = cosine between the view ray and the vertical.
// The density follows the ground area covered by a pixel, (d * pixelAngle)^2 / cosView: about the same number of blades
// per pixel at any distance, and many more when the ground is seen from above. At grazing angles every blade covers more
// pixels with its height, so the footprint stretch is limited. The dense grass up close thins out to the base density from
// 4 to 12 m (only there are the blades seen one by one)
float grassNearCap(float d) {
  return mix(1.0, pc.baseDensity / pc.density, smoothstep(4.0, 12.0, d));
}

float grassKeep(float d, float cosView) {
  float pixel = d * pc.pixelAngle;
  float footprint = pixel * pixel / max(cosView, 0.15);
  return min(pc.bladesPerPixel / (pc.density * footprint + 1e-9), grassNearCap(d));
}

)";

// Grass task shader: one thread per tile; culls tiles, picks the blade LOD and launches one mesh workgroup per 32 blades
const char* codeGrassTask = R"(
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

%BINDLESS%

%PER_FRAME%
%GRASS_PC%
%CONSTS%
%HASH_FUNC%
%TERRAIN_FUNC%
%GRASS_FUNC%
%OCCLUSION_FUNC%

taskPayloadSharedEXT GrassPayload payload;

shared uint sNumTiles;
shared uint sGroups[kTilesPerTask];

// conservative frustum test of a camera-relative box, swept by sweep, against a camera or light frustum
bool boxVisible(mat4 vp, vec3 bmin, vec3 bmax, vec3 sweep) {
  uint outside = 63u;
  for (int i = 0; i != 16; i++) {
    vec3 c = vec3((i & 1) != 0 ? bmax.x : bmin.x, (i & 2) != 0 ? bmax.y : bmin.y, (i & 4) != 0 ? bmax.z : bmin.z);
    vec4 p = vp * vec4(c + ((i & 8) != 0 ? sweep : vec3(0.0)), 1.0);
    uint o = 0u;
    if (p.x < -p.w) o |= 1u;
    if (p.x > p.w) o |= 2u;
    if (p.y < -p.w) o |= 4u;
    if (p.y > p.w) o |= 8u;
    if (p.z < 0.0) o |= 16u;
    if (p.z > p.w) o |= 32u;
    outside &= o;
  }
  return outside == 0u;
}

void main() {
  if (gl_LocalInvocationIndex == 0u)
    sNumTiles = 0u;
  barrier();

  uint i = gl_GlobalInvocationID.x;
  uint groups = 0u;
  GrassTile tile;
  if (i < pc.gridSize * pc.gridSize) {
    tile.tile = pc.tileOrigin + ivec2(i % pc.gridSize, i / pc.gridSize);
    float T = pc.tileSize;
    vec2 o = vec2(tile.tile) * T;
    vec3 cam = pc.perFrame.cameraPos.xyz;
    float hmin = 1e9;
    float hmax = -1e9;
    float coverMax = 0.0;
    for (int k = 0; k != 5; k++) {
      vec2 p = o + (k == 4 ? vec2(0.5 * T) : vec2(k & 1, k >> 1) * T);
      float h = terrainHeight(p, 1.0);
      hmin = min(hmin, h);
      hmax = max(hmax, h);
      coverMax = max(coverMax, grassCover(p, h).x);
    }
    vec3 bmin = vec3(o.x, hmin - 0.3, o.y) - cam;
    vec3 bmax = vec3(o.x + T, hmax + 1.3, o.y + T) - cam;
    float dMin = length(max(max(bmin, -bmax), vec3(0.0)));
    bool visible = coverMax > 0.0 && dMin < pc.range && boxVisible(pc.perFrame.proj * pc.perFrame.view, bmin, bmax, vec3(0.0));
    // (the trees and the hills hide whole tiles: no mesh workgroups for them)
    visible = visible && (pc.occlusion == uvec2(0u) || !boxOccluded(Occlusion(pc.occlusion), bmin, bmax));
    if (visible && pc.camera != uvec2(0u)) {
      // a shadow pass: only the tiles whose shadows can fall into the main camera's view, the tile swept away from the
      // sun down to below its lowest point (on a slope the ground falls away further)
      PerFrame camera = PerFrame(pc.camera);
      vec3 L = normalize(pc.perFrame.lightDir.xyz);
      vec3 sweep = -L * min((bmax.y - bmin.y + 2.0) / max(L.y, 0.05), 40.0);
      visible = boxVisible(camera.proj * camera.view, bmin, bmax, sweep);
    }
    if (visible) {
      float maxBlades = pc.density * T * T;
      // conservative: the nearest point of the tile and the steepest view
      float cosViewMax = min(max(abs(bmin.y), abs(bmax.y)) / max(dMin, 1e-3), 1.0);
      tile.numBlades = uint(ceil(maxBlades * grassKeep(dMin, cosViewMax) * min(1.25 * coverMax, 1.0)));
      float dCenter = length(0.5 * (bmin + bmax));
      tile.segments = dCenter < pc.lodDist.x ? (dCenter < 6.0 ? 3u | kGrassFolded : 3u) : dCenter < pc.lodDist.y ? 2u : 1u;
      groups = (tile.numBlades + bladesPerGroup(tile.segments) - 1u) / bladesPerGroup(tile.segments);
    }
  }

  // compact the visible tiles into the payload
  uint slot = 0u;
  if (groups > 0u) {
    slot = atomicAdd(sNumTiles, 1u);
    sGroups[slot] = groups;
  }
  barrier();
  uint numTiles = sNumTiles;
  uint total = 0u;
  for (uint k = 0u; k != numTiles; k++) {
    if (k == slot && groups > 0u)
      tile.firstGroup = total;
    total += sGroups[k];
  }
  if (groups > 0u)
    payload.tiles[slot] = tile;
  if (gl_LocalInvocationIndex == 0u)
    payload.numTiles = numTiles;
  barrier(); // the payload written by all invocations must be complete
  EmitMeshTasksEXT(total, 1, 1);
}
)";

// Grass mesh shader: one thread per blade, the surviving blades are packed into the output
const char* codeGrassMesh = R"(
layout(local_size_x = GRASS_MESH_THREADS, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = GRASS_MESH_VERTICES, max_primitives = GRASS_MESH_PRIMITIVES) out;
out gl_MeshPerVertexEXT {
  invariant vec4 gl_Position; // the depth prepass and the main pass get the same depth (an equal depth test)
} gl_MeshVerticesEXT[];

layout (location=0) out vec3 v_Color[];
layout (location=1) out float v_Height[];
layout (location=2) out vec3 v_Normal[];
layout (location=3) out float v_BendAmount[];
layout (location=4) out vec3 v_WorldPos[];

%PER_FRAME%
%WIND_FUNC%
%GRASS_PC%
%CONSTS%
%HASH_FUNC%
%TERRAIN_FUNC%
%GRASS_FUNC%

layout(std430, buffer_reference) buffer GrassCounters {
  uint count[];
};

taskPayloadSharedEXT GrassPayload payload;

shared uint sVisible;

layout (set = 0, binding = 0) uniform utexture2D kTextures2DU[];

// the grass's motion at xz (see codeGrassFieldCompute): x = the displacement of the blade tips in the wind, y = the push
// of the walker times its collision strength; bilinear (the cells are packed half floats). Out of the field: the wind
mat2 grassMotion(vec2 xz) {
  vec2 f = xz / kGrassFieldCell - 0.5 - vec2(pc.fieldOrigin);
  vec2 i0 = floor(f);
  vec2 fr = f - i0;
  mat2 m = mat2(0.0);
  for (int k = 0; k != 4; k++) {
    ivec2 c = clamp(ivec2(i0) + ivec2(k & 1, k >> 1), ivec2(0), ivec2(kGrassField - 1u));
    uvec4 s = texelFetch(nonuniformEXT(kTextures2DU[pc.texField]), c, 0);
    float wk = ((k & 1) != 0 ? fr.x : 1.0 - fr.x) * ((k >> 1) != 0 ? fr.y : 1.0 - fr.y);
    m[0] += wk * unpackHalf2x16(s.x);
    m[1] += wk * unpackHalf2x16(s.z) * smoothstep(0.0, 0.3, uintBitsToFloat(s.w));
  }
  // the field ends at 32 m: the wind takes over before
  vec2 fromCenter = abs(f + 0.5 - 0.5 * float(kGrassField)) * kGrassFieldCell;
  float inField = 1.0 - smoothstep(24.0, 30.0, max(fromCenter.x, fromCenter.y));
  return mat2(mix(sampleWind(pc.perFrame, xz), m[0], inField), m[1] * inField);
}

vec2 rand2(inout uvec2 state) {
  state = pcg2d(state ^ uvec2(0x9e3779b9u, 0x85ebca6bu));
  return vec2(state >> 8u) * (1.0 / 16777216.0);
}

void main() {
  if (gl_LocalInvocationIndex == 0u)
    sVisible = 0u;
  barrier();

  uint g = gl_WorkGroupID.x;
  uint t = 0u;
  for (uint k = 1u; k < payload.numTiles; k++)
    if (payload.tiles[k].firstGroup <= g)
      t = k;
  GrassTile tile = payload.tiles[t];
  uint lane = gl_LocalInvocationIndex;
  uint idx = (g - tile.firstGroup) * bladesPerGroup(tile.segments) + lane;

  // blade attributes: short, medium and tall grass, mixed by the patch the blade grows in
  uvec2 state = pcg2d(uvec2(tile.tile) * uvec2(1597334677u, 3812015801u) + uvec2(idx, idx ^ 0x5bd1e995u));
  vec2 u0 = rand2(state);
  vec2 u1 = rand2(state);
  vec2 u2 = rand2(state);
  vec2 u3 = rand2(state);
  vec2 u4 = rand2(state);
  vec2 u5 = rand2(state);
  vec2 xz = (vec2(tile.tile) + u0) * pc.tileSize;
  // a meadow is no lawn: its height varies at every scale. Patches a few meters across of short (grazed, dry) turf and of
  // tall grass, tussocks under a meter, and flowering stalks rising above the leaves in the tall patches
  float patchNoise = 0.65 * noised(xz * 0.09 + vec2(17.0, 3.0)).x + 0.35 * noised(xz * 0.31 + vec2(5.0, 11.0)).x;
  float tallness = smoothstep(-0.55, 0.55, patchNoise); // 0 = short turf, 1 = tall grass
  float tussock = noised(xz * 1.7 + vec2(2.0, 9.0)).x;
  // tufts (Jahrmann and Wimmer 2017, tuft seeding): most blades grow in clumps, one in a cell of a jittered grid (larger in
  // tall grass), drawn in to its center and fanning out of it; the rest grow alone between them. Up close only: further
  // away the blades spread out evenly to cover the ground
  float tuftCell = mix(0.22, 0.45, tallness);
  vec2 cellId = floor(xz / tuftCell);
  vec2 cellRnd = vec2(pcg2d(uvec2(ivec2(cellId)) * uvec2(2654435761u, 2246822519u) + uvec2(0x68e31da4u, 0xb5297a4du)) >> 8u) *
                 (1.0 / 16777216.0);
  vec2 tuftCenter = (cellId + 0.5 + 0.6 * (cellRnd - 0.5)) * tuftCell;
  float tuftWeight = (u5.x < 0.85 ? 1.0 : 0.0) * (1.0 - smoothstep(10.0, 30.0, distance(xz, pc.perFrame.cameraPos.xz)));
  vec2 fromTuft = (xz - tuftCenter) * mix(1.0, 0.2 + 0.2 * cellRnd.y, tuftWeight);
  xz = tuftCenter + fromTuft;
  float tuftSpread = tuftWeight * clamp(length(fromTuft) / (0.25 * tuftCell), 0.0, 1.0); // the outer blades fan out the most
  vec2 tuftOut = length(fromTuft) > 1e-4 ? normalize(fromTuft) : vec2(1.0, 0.0);
  float pShort = mix(0.55, 0.25, tallness);
  float pMedium = pShort + mix(0.35, 0.4, tallness);
  float seasonNow = pc.perFrame.season;
  bool stalk = fract(u2.x * 13.7 + u0.y * 5.1) < 0.06 * smoothstep(0.3, 0.8, tallness) * smoothstep(1.2, 1.6, seasonNow) *
                                                    (1.0 - smoothstep(3.3, 3.7, seasonNow));
  float hr = u1.y * u1.y; // most blades short, a few long ones
  float h, w, stiffness, curvature;
  if (stalk) {
    h = mix(0.8, 1.35, u1.y); w = 0.004; stiffness = mix(1.5, 2.5, u2.y); curvature = mix(0.03, 0.1, u3.x);
  } else if (u1.x < pShort) {
    h = mix(0.16, 0.34, hr); w = mix(0.010, 0.022, u2.x); stiffness = mix(1.5, 3.0, u2.y); curvature = mix(0.03, 0.12, u3.x);
  } else if (u1.x < pMedium) {
    h = mix(0.28, 0.65, hr); w = mix(0.008, 0.018, u2.x); stiffness = mix(0.8, 1.8, u2.y); curvature = mix(0.08, 0.22, u3.x);
  } else {
    h = mix(0.55, 1.10, hr); w = mix(0.006, 0.014, u2.x); stiffness = mix(0.4, 1.0, u2.y); curvature = mix(0.15, 0.40, u3.x);
  }
  if (!stalk)
    h *= mix(0.8, 1.3, tallness) * (0.85 + 0.25 * tussock);
  // shape variants (Jahrmann and Wimmer 2017): the width along the height is linear (narrow grasses), quadratic (broader
  // leaves, rounded towards the tip) or parallel up to a short point (straps); up close only (see shaped)
  float shapeRnd = fract(u5.x * 7.0); // (u5.x < 0.85 picks the tufts)
  uint shape = stalk ? 0u : (shapeRnd < 0.25 ? 1u : shapeRnd < 0.5 ? 2u : 0u);
  float lean = u3.y * 2.0 - 1.0;
  float phase = u4.x * 6.2831853;
  float cv = u4.y;

  // density and size from the terrain and the distance
  vec3 cam = pc.perFrame.cameraPos.xyz;
  float ground = terrainHeight(xz, 1.0);
  vec2 cover = grassCover(xz, ground);
  float d = distance(vec3(xz.x, ground, xz.y), cam);
  float cosView = abs(cam.y - ground) / max(d, 1e-3);
  float keep = grassKeep(d, cosView);
  float kept = pc.density * pc.tileSize * pc.tileSize * keep * cover.x;
  float fade = clamp((kept - float(idx)) / max(0.25 * kept, 1.0), 0.0, 1.0);
  h *= cover.y * fade * (1.0 - smoothstep(0.75 * pc.range, pc.range, d));
  // the shapes fade out from 6 to 12 m: further away they would only cover more of the ground
  float shaped = shape == 0u ? 0.0 : 1.0 - smoothstep(6.0, 12.0, d);
  w *= 1.0 + (shape == 1u ? 0.3 * shaped : 0.0);
  w *= min(inversesqrt(max(keep / grassNearCap(d), 1e-4)), pc.maxWidening); // (thinned out from the base density)
  w = max(w, 0.75 * d * pc.pixelAngle); // no blades thinner than a pixel (they would alias)
  bool visible = lane < bladesPerGroup(tile.segments) && idx < tile.numBlades && h > 0.01;

  uint slot = visible ? atomicAdd(sVisible, 1u) : 0u;
  barrier();
  uint S = tile.segments & 15u;
  bool fold = (tile.segments & kGrassFolded) != 0u;
  uint vpb = bladeVertices(tile.segments);
  uint tpb = bladeTriangles(tile.segments);
  uint count = sVisible;
  SetMeshOutputsEXT(count * vpb, count * tpb);
  if (gl_LocalInvocationIndex == 0u && pc.counters != uvec2(0u))
    atomicAdd(GrassCounters(pc.counters).count[pc.counterSlot], count);
  if (!visible)
    return;

  // per-blade terms
  mat2 motion = grassMotion(xz);
  vec2 windDisplacement = motion[0];
  vec2 trodden = motion[1];
  // wind-alignment attenuation: blades facing into/away from wind bend less than blades perpendicular to it (Jahrmann-Wimmer)
  vec2 bladeDir = normalize(mix(vec2(cos(phase), sin(phase)), tuftOut, 0.75 * tuftWeight));
  float windLen = length(windDisplacement);
  float alignment = windLen > 0.001 ? 1.0 - 0.6 * abs(dot(bladeDir, windDisplacement / windLen)) : 1.0;
  float taperRate = mix(0.5, 0.9, clamp(h / 0.8, 0.0, 1.0));
  // the width along the height: 1 - taper * t^taperPower (linear, quadratic or quartic)
  float taper = mix(taperRate, 1.0, shaped);
  float taperPower = mix(1.0, shape == 1u ? 2.0 : 4.0, shaped);
  float objPhase = xz.x * 0.7 + xz.y * 1.3 + phase;
  float time = pc.perFrame.time;
  // billboard: orient the blade width to face the camera (XZ plane only)
  mat4 view = pc.perFrame.view;
  vec2 camRightXZ = normalize(vec2(view[0][0], view[2][0]));
  vec3 faceNormal = vec3(-camRightXZ.y, 0.0, camRightXZ.x);
  // seen from above, upright blades show only their tips: distant blades lean away from the camera to show their sides
  vec2 away = xz - cam.xz;
  away = length(away) > 1e-3 ? normalize(away) : bladeDir;
  vec2 viewBend = away * (h * 1.2 * cosView * smoothstep(3.0, 20.0, d));
  // up close a blade keeps its own orientation (Jahrmann and Wimmer 2017): its width across the way it bends, twisting a
  // little along its height; edge-on it keeps a third of its width facing the camera (thinner, it would alias). Further
  // away it faces the camera: the blades cover the ground
  vec2 side = vec2(-bladeDir.y, bladeDir.x);
  side = dot(side, camRightXZ) < 0.0 ? -side : side;
  float ownOrientation = 1.0 - smoothstep(6.0, 15.0, d);
  float twist = (u5.y - 0.5) * 1.2;
  mat4 viewProj = pc.perFrame.proj * view;

  // meadow palette: measured blades, like the leaves (the diffuse albedo, the cuticle's sheen is the specular lobe: linear
  // sRGB ~(0.06, 0.10, 0.015) at the tip, darker and older towards the base), authored display-referred (inverted through
  // linearAlbedo()); a few dry, straw-colored blades
  vec3 baseColor, tipColor;
  if (cv < 0.3) {
    float f = cv / 0.3; // dark green
    baseColor = mix(vec3(0.16, 0.23, 0.10), vec3(0.18, 0.26, 0.09), f);
    tipColor  = mix(vec3(0.24, 0.33, 0.04), vec3(0.28, 0.37, 0.04), f);
  } else if (cv < 0.6) {
    float f = (cv - 0.3) / 0.3; // fresh green
    baseColor = mix(vec3(0.18, 0.26, 0.09), vec3(0.20, 0.26, 0.09), f);
    tipColor  = mix(vec3(0.28, 0.37, 0.04), vec3(0.30, 0.37, 0.07), f);
  } else if (cv < 0.85) {
    float f = (cv - 0.6) / 0.25; // olive
    baseColor = mix(vec3(0.20, 0.26, 0.09), vec3(0.21, 0.26, 0.08), f);
    tipColor  = mix(vec3(0.30, 0.37, 0.07), vec3(0.32, 0.37, 0.10), f);
  } else {
    float f = (cv - 0.85) / 0.15; // drying: straw
    baseColor = mix(vec3(0.21, 0.26, 0.08), vec3(0.26, 0.25, 0.10), f);
    tipColor  = mix(vec3(0.32, 0.37, 0.10), vec3(0.47, 0.42, 0.24), f);
  }
  if (stalk) { // the flowering heads: straw and purplish
    baseColor = vec3(0.22, 0.27, 0.10);
    tipColor = mix(vec3(0.46, 0.41, 0.24), vec3(0.40, 0.31, 0.30), fract(u3.y * 9.7));
  }
  // seasons: grass dries out in late fall and winter and gets dusted with snow
  float season = pc.perFrame.season;
  float dry = max(smoothstep(2.9, 3.7, season), 1.0 - smoothstep(0.6, 1.4, season)) * (0.4 + 0.4 * cv);

  // a row of 2 vertices across (3: the midrib between them) per segment, then the tip: all but the offset across the blade
  // is computed once per row
  uint baseVertex = slot * vpb;
  uint across = fold ? 3u : 2u;
  for (uint r = 0u; r <= S; r++) {
    bool tip = r == S;
    float t = float(r) / float(S); // 0 at the base, 1 at the tip
    float bladeWidth = w * (1.0 - taper * pow(t, taperPower));

    // main bending: smooth cubic arc from the wind
    float bendFactor = t * t * t * alignment / stiffness;
    // detail flutter: 4 smooth triangle waves at different frequencies (Crysis)
    float vtxPhase = float(r) * 0.37 * 3.0 / float(S) + objPhase;
    vec4 waves = abs(fract((vec4(vtxPhase, objPhase, vtxPhase, objPhase) + time) * vec4(1.975, 0.793, 0.375, 0.193)) * 2.0 - 1.0);
    waves = waves * waves * (3.0 - 2.0 * waves) * 2.0 - 1.0;
    float detailLateral = (waves.x + waves.y) * 0.015;
    float detailVertical = (waves.z + waves.w) * 0.008;
    float detailAtten = t * t / stiffness;

    // arc-based bending: rest curvature + wind + lean + flutter, converted to an arc angle around the root
    vec2 totalBendXZ = bladeDir * curvature + tuftOut * (0.6 * h * tuftSpread) + windDisplacement * bendFactor + trodden * (1.4 * h) +
                       vec2(lean * 0.3) * alignment +
                       vec2(detailLateral, detailLateral * 0.7) * detailAtten + viewBend;
    float bendMag = length(totalBendXZ);
    float arcAngle = clamp(bendMag / max(h, 0.01), 0.0, 1.3) * t;
    vec2 bendDir = bendMag > 0.001 ? totalBendXZ / bendMag : vec2(1.0, 0.0);
    float arcH = sin(arcAngle) * t * h;
    float ct = cos(twist * t), st = sin(twist * t);
    vec2 ownSide = vec2(ct * side.x - st * side.y, st * side.x + ct * side.y);
    vec2 widthDir = normalize(mix(camRightXZ, normalize(mix(ownSide, camRightXZ, 0.35)), ownOrientation));

    vec3 center = vec3(xz.x - cam.x + bendDir.x * arcH,
                       ground - cam.y + cos(arcAngle) * t * h + detailVertical * detailAtten,
                       xz.y - cam.z + bendDir.y * arcH);
    vec3 tangent = vec3(bendDir.x * sin(arcAngle), cos(arcAngle), bendDir.y * sin(arcAngle));
    // the fold (Jahrmann and Wimmer 2017): the midrib sinks behind the blade's upper side, less towards the tip, so that its
    // two halves meet at about 110 degrees
    vec3 foldN = normalize(cross(vec3(widthDir.x, 0.0, widthDir.y), tangent));
    foldN = foldN.y < 0.0 ? -foldN : foldN;

    vec3 color = mix(baseColor, tipColor, t);
    color = mix(color, vec3(0.42, 0.36, 0.18) * (0.35 + 0.65 * t), dry);
    color = mix(color, vec3(0.80, 0.84, 0.90), pc.perFrame.snow * smoothstep(0.2, 1.0, t) * 0.75);
    // the blade's own surface (its random orientation, not the camera-facing quad): the normal of the bent blade,
    // rounded across its width (Wohllaib 2021); far away it tends to the average of the blades, the ground's normal
    vec3 bladeSide = vec3(mix(vec2(-bladeDir.y, bladeDir.x), ownSide, ownOrientation), 0.0).xzy;
    vec3 sideN = cross(bladeSide, tangent);
    float toGround = smoothstep(8.0, 40.0, d);

    uint n = tip ? 1u : across;
    for (uint j = 0u; j != n; j++) {
      float widthScale = tip ? 0.0 : (fold ? float(j) - 1.0 : (j == 0u ? -1.0 : 1.0));
      float halfW = widthScale * bladeWidth * 0.5;
      vec3 rel = center + vec3(halfW * widthDir.x, 0.0, halfW * widthDir.y);
      if (fold && !tip && j == 1u)
        rel -= foldN * (0.35 * bladeWidth * (1.0 - t));
      vec3 bladeN = normalize(sideN + bladeSide * (widthScale * (fold ? 0.9 : 0.5)));
      bladeN = bladeN.y < 0.0 ? -bladeN : bladeN; // two-sided: the upper side, so that it blends towards the ground's normal

      uint o = baseVertex + r * across + j;
      v_Color[o] = color;
      v_Height[o] = t; // the height in the canopy
      v_BendAmount[o] = windLen * bendFactor;
      v_Normal[o] = normalize(mix(bladeN, vec3(0.0, 1.0, 0.0), toGround));
      v_WorldPos[o] = cam + rel;
      gl_MeshVerticesEXT[o].gl_Position = viewProj * vec4(rel, 1.0);
    }
  }
  uint baseTri = slot * tpb;
  for (uint k = 0u; k != tpb; k++) {
    uint a = baseVertex + k;
    uvec3 tri = (k & 1u) == 0u ? uvec3(a, a + 1u, a + 2u) : uvec3(a + 1u, a, a + 2u);
    if (fold) {
      // the two halves of a segment: 2 triangles each; the last segment: a triangle per half up to the tip
      uint row = baseVertex + 3u * (k / 4u);
      uint halfIndex = (k / 2u) & 1u;
      bool last = k >= 4u * (S - 1u);
      uint l = row + halfIndex;
      tri = last ? uvec3(row + (k & 1u), row + (k & 1u) + 1u, baseVertex + 3u * S)
                 : ((k & 1u) == 0u ? uvec3(l, l + 1u, l + 3u) : uvec3(l + 1u, l + 4u, l + 3u));
    }
    gl_PrimitiveTriangleIndicesEXT[baseTri + k] = tri;
#ifdef COARSE_RATES
    gl_MeshPrimitivesEXT[baseTri + k].gl_PrimitiveShadingRateEXT = d > kCoarseGrassDist ? 5 : 0; // 2x2 or 1x1 (see the main pass)
#endif
  }
}
)";

// Grass fragment shader
const char* codeGrassFS = R"(
layout (location=0) in vec3 v_Color;
layout (location=1) in float v_Height;
layout (location=2) in vec3 v_Normal;
layout (location=3) in float v_BendAmount;
layout (location=4) in vec3 v_WorldPos;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%SHADOW_FUNC%
%AERIAL_FUNC%

void main() {
  vec3 N = normalize(v_Normal + vec3(0.0, 1e-4, 0.0));
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);

  float dist = length(pc.perFrame.cameraPos.xyz - v_WorldPos);
  // a blade is two-sided: the side facing the camera reflects, the light from the other side comes through
  if (dot(N, V) < 0.0 && dist < 40.0)
    N = -N;
  float NdotL = dot(N, L);
  vec3 a = wetAlbedo(linearAlbedo(v_Color), pc.perFrame.wetness, 0.2);
  vec3 aT = a * kLeafTransmission;

  // the canopy: the blades above shade the ones below (Beer-Lambert in a turbid medium of randomly oriented blades,
  // G = 0.5; a meadow's leaf area index ~2): the sunlight along the sun, the sky light over the hemisphere (~0.8 per unit);
  // bent blades crowd closer to the ground. The shadow map holds the blades' shadows at a coarser scale: half of it here
  // (the multisampled interpolants extrapolate outside the blade: clamped)
  float above = 2.0 * (1.0 - clamp(v_Height, 0.0, 1.0)) * (1.0 + clamp(v_BendAmount * 0.8, 0.0, 0.5));
  // the hotspot: with the sun behind the camera, the gaps a blade is seen through are the gaps the sun shines through
  // (correlated gaps, Kuusk 1985: over the angular width of a blade across the canopy's depth)
  float hotspot = 1.0 - exp(-acos(clamp(dot(L, V), -1.0, 1.0)) / 0.1);
  float sunGap = exp(-0.25 * above / max(L.y, 0.1) * hotspot);
  float skyGap = exp(-0.8 * above);
  vec4 shadowCoords = pc.perFrame.light * vec4(v_WorldPos - pc.perFrame.cameraPos.xyz, 1.0);
  vec3 E0 = sunIrradiance(v_WorldPos) * shadow(shadowCoords) * canopySunlight(v_WorldPos, 4.0, shadowMapWeight(shadowCoords));
  vec3 E = E0 * sunGap;
  float ao = sampleSSAO() * skyGap * skyVisibility(v_WorldPos, 4.0);
  // the sunlight the blades around reflect and transmit (one bounce, arriving from all sides): what the canopy
  // intercepted above this height, spread over its leaf area
  vec3 bounce = E0 * L.y * (1.0 - sunGap) * 0.5 * (a + aT);
  vec3 sky = (skyIrradiance(N) * a + skyIrradiance(-N) * aT) * multiBounceAO(ao, a) + bounce * a;

  // the waxy cuticle reflects the sun and the sky; the sun's highlights fade once the blades get thinner than a pixel. The
  // sky seen in reflection is behind the blades around: the canopy's gap fraction along the reflected direction
  vec3 R = reflect(-V, N);
  float specGap = exp(-0.5 * above / clamp(R.y, 0.05, 1.0)) * sampleSSAO() * skyVisibility(v_WorldPos, 4.0);
  float roughness = wetRoughness(mix(0.4, 0.7, smoothstep(8.0, 40.0, dist)), pc.perFrame.wetness);
  float sheen = 1.0 - smoothstep(8.0, 30.0, dist);
  vec3 color = (E * (a * max(NdotL, 0.0) + leafTransmission(aT, NdotL, L, V)) + sky) / PI +
               E * specularGGX(N, V, L, roughness, 0.04) * sheen + skySpecular(N, V, roughness, 0.04, 1.0) * specGap;
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), 1.0);
}
)";

// Depth only (the shadow maps, the depth prepass): an empty fragment shader
const char* codeDepthOnlyFS = R"(
void main() {}
)";

// Light shafts: a mist near the ground (densest at the ground under the camera, thinning with height) scatters the
// sunlight that comes through the gaps of the crowns towards the camera: crepuscular rays through the forest. At half
// resolution, a jittered march along each view ray through the shadow maps, out to the surface or 150 m. Out: x = the
// sunlight scattered towards the camera (per unit of the sun's irradiance at the camera), y = the mist's optical depth,
// z = its transmittance, w = the distance (m)
const char* codeShaftsCompute = R"(
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  uint texDepth;
  uint sampDepth;
  uint texOut;
  uint width;
  uint height;
  float density;      // the mist's extinction at the ground (1/m)
  float groundHeight; // under the camera (m)
  uint frame;
} pc;

const float kShaftReach = 150.0;    // (m)
const float kMistHeight = 25.0;     // (m) its scale height above the ground under the camera
const int kShaftSteps = 24;

layout (set = 0, binding = 0) uniform texture2D kShadowMaps[];
layout (set = 0, binding = 1) uniform samplerShadow kShadowSamplers[];

float shadowCompare(uint tex, uint samp, vec3 uvw) {
  return texture(nonuniformEXT(sampler2DShadow(kShadowMaps[tex], kShadowSamplers[samp])), uvw);
}

// the sun seen from p (camera-relative): the near map, then the far one (its trees), one bilinear comparison each
float shaftSunlight(vec3 p) {
  PerFrame f = pc.perFrame;
  vec4 s = f.light * vec4(p, 1.0);
  s /= s.w;
  float edge = max(abs(s.x - 0.5), abs(s.y - 0.5)) * 2.0;
  float wNear = s.z > 0.0 && s.z < 1.0 ? 1.0 - smoothstep(0.8, 1.0, edge) : 0.0;
  float near = wNear > 0.0 ? shadowCompare(f.texShadow, f.sampShadow, vec3(s.x, 1.0 - s.y, s.z + f.lightDir.w)) : 1.0;
  float far = 1.0;
  if (wNear < 1.0) {
    vec3 q = s.xyz * f.shadowFarScale.xyz + f.shadowFarOffset.xyz;
    float e = max(abs(q.x - 0.5 - f.shadowFarFade.x), abs(q.y - 0.5 - f.shadowFarFade.y)) * 2.0;
    float wFar = q.z > 0.0 && q.z < 1.0 ? 1.0 - smoothstep(0.85 * 0.96, 0.96, e) : 0.0;
    if (wFar > 0.0) {
      vec3 uvw = vec3(q.x, 1.0 - q.y, q.z + f.lightDir.w - 0.4 * f.shadowFarScale.w);
      far = mix(1.0, shadowCompare(f.texShadowFar, f.sampShadow, uvw), wFar);
    }
  }
  return mix(far, near, wNear);
}

void main() {
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  if (2 * pos.x >= int(pc.width) || 2 * pos.y >= int(pc.height))
    return;
  PerFrame f = pc.perFrame;
  vec2 uv = (vec2(2 * pos) + 1.0) / vec2(pc.width, pc.height);
  float depth = textureBindless2DLod(pc.texDepth, pc.sampDepth, uv, 0.0).r;
  vec4 w = f.invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(depth, 1e-7), 1.0);
  vec3 toSurface = w.xyz / w.w;
  float dist = depth > 0.0 ? length(toSurface) : 1e9;
  vec3 dir = normalize(toSurface);
  float reach = min(dist, kShaftReach);
  float dt = reach / float(kShaftSteps);
  // jitter: interleaved gradient noise, a new offset every frame
  float jitter = fract(52.9829189 * fract(dot(vec2(pos) + 5.588238 * float(pc.frame & 63u), vec2(0.06711056, 0.00583715))));
  float camHeight = f.cameraPos.y - pc.groundHeight;
  float sun = 0.0, sky = 0.0, opticalDepth = 0.0;
  for (int i = 0; i < kShaftSteps; i++) {
    float t = (float(i) + jitter) * dt;
    vec3 p = dir * t;
    // the mist thins with height, and fades out towards the reach (no edge where the march ends)
    float sigma = pc.density * exp(-max(camHeight + p.y, 0.0) / kMistHeight) * (1.0 - smoothstep(0.6, 1.0, t / kShaftReach));
    float T = exp(-opticalDepth - 0.5 * sigma * dt);
    sun += sigma * shaftSunlight(p) * T * dt;
    sky += sigma * T * dt;
    opticalDepth += sigma * dt;
  }
  // forward scattering (Henyey-Greenstein, g = 0.75: droplets and pollen), a little isotropic: shafts from the side too
  float mu = dot(dir, normalize(f.lightDir.xyz));
  float g = 0.75;
  float hg = (1.0 - g * g) / (4.0 * 3.14159265 * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
  float phase = 0.9 * hg + 0.1 / (4.0 * 3.14159265);
  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(sun * phase, sky, exp(-opticalDepth), min(dist, 6e4)));
}
)";

// SSAO compute shader: hemisphere sampling from depth buffer, at half resolution (see codeSSAOBlurCompute): a texel per
// 2x2 pixels, at its first pixel; x = the ambient occlusion, y = the distance along the view axis
const char* codeSSAOCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  uint texDepth;
  uint sampDepth;
  uint texOut;
  uint width;
  uint height;
  float proj00;
  float proj11;
  float zNear;
  float radius;
  float bias;
  float intensity;
} pc;

// reversed-Z with an infinite far plane: d = zNear / -z_eye
vec3 viewPosFromDepth(vec2 uv, float d) {
  float z_eye = -pc.zNear / max(d, 1e-9);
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
  if (2 * pos.x >= int(pc.width) || 2 * pos.y >= int(pc.height)) return;

  vec2 texelSize = 1.0 / vec2(pc.width, pc.height);
  vec2 uv = (vec2(2 * pos) + 0.5) * texelSize;

  float depth = texture(
    nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampDepth])), uv).r;
  if (depth <= 0.0) {
    imageStore(kTextures2DInOut[pc.texOut], pos, vec4(1.0, 6e4, 0.0, 1.0)); // the sky: far beyond everything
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
  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(ao, -P.z, 0.0, 1.0));
}
)";

// SSAO blur compute shader: the half-resolution SSAO blurred up to the full resolution, 3x3 texels (6x6 pixels) weighted by
// how close their depths are to the pixel's: the occlusion does not bleed across silhouettes
const char* codeSSAOBlurCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
layout (set = 0, binding = 2, rgba16f) uniform image2D kTextures2DInOut[];

layout(push_constant) uniform constants {
  uint texIn;
  uint sampIn;
  uint texOut;
  uint width;
  uint height;
  uint texDepth;
  float zNear;
} pc;

void main() {
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  if (pos.x >= int(pc.width) || pos.y >= int(pc.height)) return;

  float depth = texture(nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.sampIn])),
                        (vec2(pos) + 0.5) / vec2(pc.width, pc.height)).r;
  if (depth <= 0.0) {
    imageStore(kTextures2DInOut[pc.texOut], pos, vec4(1.0));
    return;
  }
  float z = pc.zNear / depth; // reversed-Z: the distance along the view axis
  vec2 halfSize = vec2((pc.width + 1u) / 2u, (pc.height + 1u) / 2u);
  // the texel holding this pixel and its neighbors; the depths within 5% count fully, past 20% not at all
  vec2 base = floor(vec2(pos) / 2.0) + 0.5;
  float sum = 0.0, weights = 0.0, plain = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 uv = clamp((base + vec2(x, y)) / halfSize, vec2(0.0), vec2(1.0));
      vec2 s = texture(nonuniformEXT(sampler2D(kTextures2D[pc.texIn], kSamplers[pc.sampIn])), uv).rg;
      float w = 1.0 - smoothstep(0.05, 0.2, abs(s.y - z) / z);
      sum += s.x * w;
      weights += w;
      plain += s.x;
    }
  }
  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(weights > 1e-3 ? sum / weights : plain / 9.0, 0, 0, 1));
}
)";

// Tree animation compute shader (Kuth et al. 2025, Sec. 3.5): every segment rotates away from the wind with a chaotic
// Perlin oscillation; the amplitude scales with the inverse radius and the frequency with the inverse square root of
// the stem length. Pass 0 computes the bend of every segment, pass 1 accumulates the bends of all ancestors so that
// children follow the animated transformation of their parents (an implicit skeleton with one bone per segment). The
// segments are sorted by level (a parent before its children): pass 1 is a dispatch per range of levels, each walking
// up to the first ancestor of an earlier range and taking its transformation from there.
// Compute shader: the grass's motion (Jahrmann and Wimmer 2017, Sec. 5), kept from frame to frame in a field of cells
// around the camera (the blades themselves are not stored: they follow the cell they grow in). A cell's tip displacement
// x is a damped spring pulled towards the wind (the recovery force): the gusts arrive late and overshoot. A walker at the
// camera pushes the blades it steps on away from it (eq. 15): they lie down and their recovery is suppressed (eq. 3) by the
// collision strength, which fades over a few seconds (eq. 2). The field scrolls with the camera: a cell is read from where
// it was in the previous frame, a new one starts in the wind. RGBA32UI: x, its velocity and the push (half floats), the
// collision strength (the bits of a float; integers: the packed halves are not flushed as denormals)
const char* codeGrassFieldCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%PER_FRAME%
%WIND_FUNC%
%CONSTS%
layout (set = 0, binding = 0) uniform utexture2D kTextures2DU[];
layout (set = 0, binding = 2, rgba32ui) uniform uimage2D kTextures2DInOutU[];

layout(push_constant) uniform constants {
  PerFrame perFrame;
  ivec2 origin;   // the cell of the texel (0, 0)
  vec4 walker;    // xz, radius (meters), 1 or 0 (no walker)
  ivec2 shift;    // origin - the previous origin: a texel's cell was at texel + shift
  uint texPrev;
  uint texOut;
  float dt;
  uint valid;     // 0: the previous field is not there
} pc;

void main() {
  ivec2 i = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(i, ivec2(kGrassField))))
    return;
  vec2 p = (vec2(pc.origin + i) + 0.5) * kGrassFieldCell;
  vec2 w = sampleWind(pc.perFrame, p);
  vec2 x = w, v = vec2(0.0), push = vec2(0.0);
  float eta = 0.0;
  ivec2 j = i + pc.shift;
  if (pc.valid != 0u && all(greaterThanEqual(j, ivec2(0))) && all(lessThan(j, ivec2(kGrassField)))) {
    uvec4 s = texelFetch(nonuniformEXT(kTextures2DU[pc.texPrev]), j, 0);
    x = unpackHalf2x16(s.x);
    v = unpackHalf2x16(s.y);
    push = unpackHalf2x16(s.z);
    eta = uintBitsToFloat(s.w);
  }
  // the walker: the blades under its feet are pushed away from it
  vec2 d = p - pc.walker.xy;
  if (pc.walker.w > 0.0 && dot(d, d) < pc.walker.z * pc.walker.z) {
    push = length(d) > 1e-3 ? normalize(d) : vec2(1.0, 0.0);
    eta = 1.0;
  }
  // the recovery: about 1.2 Hz, a third of the critical damping; a trodden blade barely recovers until its collision
  // strength has faded (5 seconds)
  const float omega = 2.0 * 3.14159265 * 1.2;
  float k = omega * omega * max(1.0 - eta, 0.1);
  float c = 2.0 * 0.3 * sqrt(k);
  uint steps = uint(ceil(pc.dt * 240.0));
  float h = pc.dt / float(max(steps, 1u));
  for (uint n = 0u; n != steps; n++) {
    v += (k * (w - x) - c * v) * h;
    x += v * h;
  }
  eta = max(eta - pc.dt / 5.0, 0.0);
  imageStore(kTextures2DInOutU[pc.texOut], i, uvec4(packHalf2x16(x), packHalf2x16(v), packHalf2x16(push), floatBitsToUint(eta)));
}
)";

// Rain: streaks of falling drops in a box around the camera, drawn over the scene (depth tested, blended). Each drop falls
// through the box forever, wrapping around it: the drops stay put in the world as the camera moves. A drop is blurred
// along its path relative to the camera over a frame (a streak), drawn at least a pixel wide, fainter as it is widened.
// The streaks of consecutive frames join up, so the eye cannot pair a drop with another one above it (and see it rise).
// The rain stays put in the world up to a running pace; a faster camera carries it along (no drops rushing at the lens)
const char* codeRainPC = R"(
layout(push_constant) uniform constants {
  vec4 fall;   // xyz = velocity of the drops (m/s), w = exposure (s): a frame
  vec4 box;    // xyz = size of the box (m), w = opacity of a streak
  vec4 motion; // xyz = the camera's velocity relative to the rain (m/s)
  vec4 drift;  // xyz = how far the camera has carried the rain along (m)
  PerFrame perFrame;
} pc;
)";

const char* codeRainVS = R"(
layout (location=0) out vec3 v_WorldPos;
layout (location=1) out float v_Across;
layout (location=2) flat out float v_Alpha;
layout (location=3) out float v_Along;

%PER_FRAME%
%RAIN_PC%
%HASH_FUNC%

void main() {
  uint drop = uint(gl_VertexIndex) / 6u;
  // two triangles: corner 0 = the drop now, 1 = a shutter time ago, both on either side
  const uint kCorners[6] = uint[6](0u, 1u, 2u, 0u, 2u, 3u);
  uint corner = kCorners[uint(gl_VertexIndex) % 6u];
  uvec2 h0 = pcg2d(uvec2(drop, 0x52a1u));
  uvec2 h1 = pcg2d(h0 ^ uvec2(0x9e3779b9u, drop));
  vec3 r = vec3(h0, h1.x) * (1.0 / 4294967296.0);
  float size = float(h1.y) * (1.0 / 4294967296.0); // the bigger drops fall faster
  vec3 vel = pc.fall.xyz * vec3(1.0, 0.75 + 0.5 * size, 1.0);
  vec3 box = pc.box.xyz;
  vec3 q = r + fract(pc.perFrame.time * vel / box) - (pc.perFrame.cameraPos.xyz - pc.drift.xyz) / box;
  vec3 head = (fract(q + 0.5) - 0.5) * box; // camera-relative
  vec3 tail = head - (vel - pc.motion.xyz) * pc.fall.w;
  vec3 center = 0.5 * (head + tail);
  float d = length(center);
  vec3 side = normalize(cross(head - tail, center) + vec3(1e-6, 0.0, 0.0));
  float pixel = d * 2.0 / (pc.perFrame.proj[1][1] * pc.perFrame.viewport.y);
  float diameter = 0.0015 * (1.0 + size);
  float width = max(diameter, 1.5 * pixel);
  // fade in at the box's border and right in front of the camera
  vec3 edge = abs(head) / box;
  float fade = (1.0 - smoothstep(0.35, 0.5, max(edge.x, edge.z))) * (1.0 - smoothstep(0.35, 0.5, edge.y)) * smoothstep(0.3, 1.0, d);
  v_Across = (corner == 2u || corner == 3u) ? 1.0 : -1.0;
  v_Along = (corner == 1u || corner == 2u) ? 0.0 : 1.0;
  vec3 rel = (corner == 1u || corner == 2u ? tail : head) + side * (0.5 * width * v_Across);
  v_Alpha = pc.box.w * fade * diameter / width;
  v_WorldPos = rel + pc.perFrame.cameraPos.xyz;
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(rel, 1.0);
}
)";

const char* codeRainFS = R"(
layout (location=0) in vec3 v_WorldPos;
layout (location=1) in float v_Across;
layout (location=2) flat in float v_Alpha;
layout (location=3) in float v_Along;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%
%RAIN_PC%
%SHADOW_FUNC%
%AERIAL_FUNC%

void main() {
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  // a drop is a tiny lens: it shows a wide view of the sky (about its mean radiance), and it scatters the sunlight
  // forward, a glint against the sun
  vec3 color = skyIrradiance(vec3(0.0, 1.0, 0.0)) / PI + sunIrradiance(v_WorldPos) * (0.3 * pow(max(dot(-V, L), 0.0), 16.0));
  // fainter towards the tail: the eye reads which way the drop moves
  float profile = (1.0 - v_Across * v_Across) * mix(0.3, 1.0, v_Along);
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), v_Alpha * profile);
}
)";

// Lightning's bolt: the channel from the cloud base down to the ground (see makeBolt()), camera-facing strips at least
// ~2 pixels wide; behind nearer clouds, hidden. Drawn twice: first its glow, the light the rain and the haze scatter out
// of the channel (an atmospheric point spread function: Narasimhan and Nayar, "Shedding Light on the Weather", 2003, as
// Kim and Lin 2004 use it; the thicker the air in front, the wider and stronger, the channel itself the fainter), then
// the channel
const char* codeBoltPC = R"(
layout(std430, buffer_reference) readonly buffer BoltSegments {
  vec4 p[]; // two per segment: xyz = world, w = 1 on the main channel, less on a fork (the shorter, the fainter)
};
layout(push_constant) uniform constants {
  PerFrame perFrame;
  BoltSegments segs;
  float brightness; // the main channel now
  float branches;   // the forks now (only the first stroke lights them)
  float extinction; // of the air in front (1/km): the rain and the haze
  uint glow;        // 1 = the glow pass
  float cloudBase;  // m: the channel fades out inside the cloud above it
} pc;
)";

const char* codeBoltVS = R"(
layout (location=0) out vec3 v_WorldPos;
layout (location=1) out float v_Across;
layout (location=2) out float v_Weight;
layout (location=3) out float v_Tau;
layout (location=4) out float v_Spread; // the glow's width over the channel's
layout (location=5) out vec2 v_Local;   // the glow: along the segment from its middle, across, in its radii
layout (location=6) flat out float v_HalfLength; // the glow: half the segment, in its radii

%PER_FRAME%
%BOLT_PC%

void main() {
  uint seg = uint(gl_VertexIndex) / 6u;
  const uint kCorners[6] = uint[6](0u, 1u, 2u, 0u, 2u, 3u);
  uint corner = kCorners[uint(gl_VertexIndex) % 6u];
  bool end = corner == 1u || corner == 2u;
  vec4 a = pc.segs.p[2u * seg], b = pc.segs.p[2u * seg + 1u];
  vec3 rel = (end ? b.xyz : a.xyz) - pc.perFrame.cameraPos.xyz;
  float dist = length(rel);
  float pixel = dist * 2.0 / (pc.perFrame.proj[1][1] * pc.perFrame.viewport.y);
  float core = pixel * mix(1.5, 3.0, end ? b.w : a.w);
  v_Tau = dist * 0.001 * pc.extinction;
  // the glow: ~3 degrees across in thick air, a few pixels at least
  float width = pc.glow != 0u ? max(dist * 0.05 * v_Tau / (1.0 + v_Tau), 8.0 * pixel) : core;
  v_Spread = width / core;
  vec3 dir = normalize(b.xyz - a.xyz);
  vec3 side = normalize(cross(dir, rel));
  v_Across = (corner == 2u || corner == 3u) ? 1.0 : -1.0;
  v_Weight = end ? b.w : a.w;
  // the glow: a capsule around the segment (strips would fan out at every kink)
  float radius = 0.5 * width;
  v_HalfLength = 0.5 * length(b.xyz - a.xyz) / radius;
  v_Local = vec2((end ? v_HalfLength + 1.0 : -v_HalfLength - 1.0), v_Across);
  if (pc.glow != 0u)
    rel += dir * (end ? radius : -radius);
  rel += side * (radius * v_Across);
  v_WorldPos = rel + pc.perFrame.cameraPos.xyz;
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(rel, 1.0);
}
)";

const char* codeBoltFS = R"(
layout (location=0) in vec3 v_WorldPos;
layout (location=1) in float v_Across;
layout (location=2) in float v_Weight;
layout (location=3) in float v_Tau;
layout (location=4) in float v_Spread;
layout (location=5) in vec2 v_Local;
layout (location=6) flat in float v_HalfLength;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%
%BOLT_PC%
%SHADOW_FUNC%
%AERIAL_FUNC%

void main() {
  float now = v_Weight > 0.99 ? pc.brightness : pc.branches * v_Weight;
  // blinding: many times the daylight (bluish white), the exposure follows the day
  float day = dot(skyIrradiance(vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722)) / PI;
  vec3 color = vec3(0.85, 0.9, 1.0) * (day * 80.0 * now);
  float scattered = 1.0 - exp(-v_Tau);
  now *= 1.0 - smoothstep(pc.cloudBase, pc.cloudBase + 350.0, v_WorldPos.y); // (full brightness right up to the base)
  float alpha;
  if (pc.glow != 0u) {
    // (spread over the glow's width: its light is the channel's that the air scattered; the neighbours' capsules overlap)
    float d = length(vec2(max(abs(v_Local.x) - v_HalfLength, 0.0), v_Local.y));
    alpha = exp(-5.0 * d * d) * scattered * min(2.0 * now, 1.0) * 0.5 * v_HalfLength / (v_HalfLength + 0.5);
    color *= vec3(0.8, 0.8, 1.15) * (4.0 / v_Spread); // (violet-blue: the channel's nitrogen lines)
  } else {
    alpha = (1.0 - v_Across * v_Across) * min(2.0 * now, 1.0);
    color *= mix(1.0, 0.4, scattered);
  }
  // behind a nearer cloud: through it
  Clouds c = pc.perFrame.clouds;
  vec2 uv = gl_FragCoord.xy * pc.perFrame.viewport.zw;
  if (c.wind.w != 0.0 &&
      textureBindless2DLod(c.texCloudDepth, c.sampClamp, uv, 0.0).r * 1000.0 < length(v_WorldPos - pc.perFrame.cameraPos.xyz))
    alpha *= textureBindless2DLod(c.texCloud, c.sampClamp, uv, 0.0).a;
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), alpha);
}
)";

const char* codeTreeAnimCompute = R"(
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

%PER_FRAME%
%WIND_FUNC%
%TREE_COMMON%
%NOISE_FUNC%
%CONSTS%

layout(std430, buffer_reference) buffer SegmentAnimsRW { SegmentAnim anims[]; };
layout(std430, buffer_reference) writeonly buffer SegmentPosesW { SegmentPose poses[]; };

layout(push_constant) uniform constants {
  PerFrame perFrame;
  Segments segs;
  SegmentAnimsRW anims;
  SegmentPosesW poses;
  uint numSegments;
  uint pass;
  float treeWind;
  uint first; // the range of segments of this dispatch (a thread per segment, all of its variants)
  uint count;
} pc;

vec4 quatAxisAngle(vec3 axis, float angle) {
  return vec4(axis * sin(0.5 * angle), cos(0.5 * angle));
}

vec4 quatMul(vec4 a, vec4 b) {
  return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// slots: the variants (another time) in a wind along x and in one along z (see codeTreeWind)
vec4 segmentBend(TreeSegment s, uint slot) {
  uint variant = slot >> 1u;
  vec2 w = ((slot & 1u) == 0u ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) * kTreeWindRef * pc.treeWind;
  float windMag = length(w);
  vec3 dir = normalize(s.p1 - s.p0);
  vec3 windDir = windMag > 1e-4 ? vec3(w.x, 0.0, w.y) / windMag : vec3(1.0, 0.0, 0.0);
  // rotating around cross(dir, wind) pushes the segment downwind
  vec3 axis = cross(dir, windDir);
  float sinAngle = length(axis);
  axis = sinAngle > 1e-3 ? axis / sinAngle : normalize(cross(dir, abs(dir.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
  vec3 sideAxis = cross(dir, axis);
  float freq = 1.1 / sqrt(max(s.stemLength, 0.05));
  float phase = s.seed * 97.0 + 3.7 * float(variant) + 5.3 * float(slot & 1u);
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
  if (gl_GlobalInvocationID.x >= pc.count)
    return;
  uint i = pc.first + gl_GlobalInvocationID.x;
  TreeSegment s = pc.segs.segments[i];

  if (pc.pass == 0u) {
    for (uint v = 0u; v != kAnimSlots; v++)
      pc.anims.anims[v * pc.numSegments + i].bend = segmentBend(s, v);
    return;
  }

  // walk up the hierarchy: M = R_root * ... * R_parent, where R_k rotates around the rest position of p0; all the
  // variants at once (one walk over the segments)
  vec4 q[kAnimSlots];
  vec3 t[kAnimSlots];
  for (uint v = 0u; v != kAnimSlots; v++) {
    q[v] = vec4(0.0, 0.0, 0.0, 1.0);
    t[v] = vec3(0.0);
  }
  float attach = s.attachT;
  uint k = s.parent;
  for (int guard = 0; guard < 128 && k != 0xFFFFFFFFu; guard++) {
    TreeSegment ps = pc.segs.segments[k];
    // of an earlier dispatch: its transformation holds all of its ancestors'
    bool isDone = k < pc.first;
    for (uint v = 0u; v != kAnimSlots; v++) {
      SegmentAnim pa = pc.anims.anims[v * pc.numSegments + k];
      vec4 r = quatAxisAngle(pa.bend.xyz, pa.bend.w * attach);
      q[v] = quatMul(r, q[v]);
      t[v] = quatRotate(r, t[v] - ps.p0) + ps.p0;
      if (isDone) {
        q[v] = quatMul(pa.rot, q[v]);
        t[v] = quatRotate(pa.rot, t[v]) + pa.trans.xyz;
      }
    }
    if (isDone)
      break;
    attach = ps.attachT;
    k = ps.parent;
  }
  for (uint v = 0u; v != kAnimSlots; v++) {
    pc.anims.anims[v * pc.numSegments + i].rot = q[v];
    pc.anims.anims[v * pc.numSegments + i].trans = vec4(t[v], 0.0);
  }
  for (uint v = 0u; v != kAnimVariants; v++) {
    vec4 bx = pc.anims.anims[2u * v * pc.numSegments + i].bend;
    vec4 bz = pc.anims.anims[(2u * v + 1u) * pc.numSegments + i].bend;
    vec3 x = bx.xyz * bx.w, z = bz.xyz * bz.w;
    vec4 qx = q[2u * v], qz = q[2u * v + 1u];
    pc.poses.poses[v * pc.numSegments + i] =
        SegmentPose(t[2u * v], packHalf2x16(vec2(x.z, z.x)), t[2u * v + 1u], packHalf2x16(z.yz),
                    uvec4(packHalf2x16(qx.xy), packHalf2x16(vec2(qx.z, qz.x)), packHalf2x16(qz.yz), packHalf2x16(x.xy)));
  }
}
)";

// Stems: GPU-driven, with mesh shaders. A task shader thread per segment of a tree culls it (see segmentVisible()), and
// mesh workgroups draw the tubes of the segments left. Shared by both (injected as %STEM_PC%)
const char* codeStemPC = R"(
layout(push_constant) uniform constants {
  PerFrame perFrame;
  Segments segs;
  SegmentPoses poses;
  Trees trees;
  uint sides;      // 1: a shadow caster, drawn as a strip across the sunlight (see stemVertex())
  uint rings;
  TreeInstances inst;
  TreeDraws draws; // indexed by gl_DrawID
  uint poseStride; // segments per animation variant
  uvec2 cmds;      // TreeCmds: the indirect commands of the draws, their trees (see treesInDraw()); or 0: one tree
  uvec2 occlusion; // Occlusion: the previous frame's depth hides the segments behind it (the camera's passes), or 0
} pc;

// a mesh workgroup: the (sides + 1) x (rings + 1) grids of vertices of as many segments as fit
#define STEM_MESH_OUTPUTS 256
const uint kStemMeshThreads = 32u;

uint stemGridVerts() {
  return (pc.sides + 1u) * (pc.rings + 1u);
}

uint segmentsPerGroup() {
  uint perSegment = max(stemGridVerts(), 2u * pc.sides * pc.rings);
  return clamp(uint(STEM_MESH_OUTPUTS) / perSegment, 1u, kTreeTaskSize);
}

struct StemPayload {
  uint inst[kTreeTaskSize];
  uint seg[kTreeTaskSize];
  SegmentAnim anim[kTreeTaskSize]; // the segment's, in the wind at its tree (see treeAnim())
  uint count;
};
)";

// Stem task shader: thread i of a draw is segment i % count of its tree i / count
const char* codeStemTask = R"(
%PER_FRAME%
%WIND_FUNC%
%TREE_COMMON%
%TREE_WIND%
%CONSTS%
%STEM_PC%
%OCCLUSION_FUNC%

layout(local_size_x = kTreeTaskSize, local_size_y = 1, local_size_z = 1) in;

taskPayloadSharedEXT StemPayload payload;

shared uint sVisible[kTreeTaskSize];

bool segmentVisible(uint instIndex, uint segIndex, out SegmentAnim a) {
  TreeInstance inst = pc.inst.instances[instIndex];
  TreeSegment s = pc.segs.segments[segIndex];
  float scale = inst.posScale.w;
  // a shadow caster cross-fading into its impostor (negative fade): segments drop out one by one
  if (inst.fade < 0.0 && fract(float(segIndex) * 0.6180339 + 0.31) >= -inst.fade)
    return false;
  // thinner than a fraction of a pixel (also in the shadow map)
  vec3 mid = 0.5 * (s.p0 + s.p1);
  vec4 clipMid = pc.perFrame.proj * pc.perFrame.view * vec4(instTransform(inst, mid) - pc.perFrame.cameraPos.xyz, 1.0);
  float pixelRadius = max(s.r0, s.r1) * scale * pc.perFrame.proj[1][1] * 0.5 * pc.perFrame.cameraPos.w / max(clipMid.w, 1e-3);
  if (pixelRadius < 0.2)
    return false;
  // the bounding sphere: the spline piece lies within the hull of its Bezier control points; the tube around it (the
  // trunk's lobes) and the sway (the bend turns the far end by up to its angle)
  float r = max(length(s.p0 - mid), max(length(s.p0 + s.t0 / 3.0 - mid), length(s.p1 - s.t1 / 3.0 - mid)));
  TreeInfo tree = pc.trees.trees[s.tree];
  r += max(s.r0, s.r1) * (s.level < 0.5 ? 1.0 + abs(tree.params.w) + 1.5 * tree.extra.y : 1.0 + kCollarSwell) + 0.3 * tree.extra.y;
  a = treeAnim(pc.poses, pc.poseStride, inst, treeWindWeights(pc.perFrame, inst, tree.base.xyz), segIndex);
  r += abs(a.bend.w) * distance(s.p0, s.p1);
  vec3 center = instTransform(inst, animatePoint(a, s.p0, 0.5, mid)) - pc.perFrame.cameraPos.xyz;
  float radius = r * scale;
  if (!sphereVisible(pc.perFrame.proj * pc.perFrame.view, center, radius))
    return false;
  if (!shadowVisible(pc.perFrame, pc.perFrame.casterView, center, radius))
    return false;
  return pc.occlusion == uvec2(0u) || !boxOccluded(Occlusion(pc.occlusion), center - radius, center + radius);
}

void main() {
  TreeDraw d = pc.draws.draws[gl_DrawID];
  uint numTrees = treesInDraw(pc.cmds, gl_DrawID);
  uint i = gl_GlobalInvocationID.x;
  uint lane = gl_LocalInvocationIndex;
  uint instIndex = 0u;
  uint segIndex = 0u;
  SegmentAnim anim;
  bool visible = i < d.count * numTrees;
  if (visible) {
    instIndex = d.instFirst + i / d.count;
    segIndex = d.first + i % d.count;
    visible = segmentVisible(instIndex, segIndex, anim);
  }

  // the segments left, in their order (the depth prepass and the main pass draw the same triangles in the same order)
  sVisible[lane] = visible ? 1u : 0u;
  barrier();
  uint slot = 0u;
  uint count = 0u;
  for (uint k = 0u; k != kTreeTaskSize; k++) {
    slot += k < lane ? sVisible[k] : 0u;
    count += sVisible[k];
  }
  if (visible) {
    payload.inst[slot] = instIndex;
    payload.seg[slot] = segIndex;
    payload.anim[slot] = anim;
  }
  if (lane == 0u)
    payload.count = count;
  barrier(); // the payload written by all invocations must be complete
  uint perGroup = segmentsPerGroup();
  EmitMeshTasksEXT((count + perGroup - 1u) / perGroup, 1u, 1u);
}
)";

// Stem mesh shader: the grids of a few segments; their quads, two triangles each, counter-clockwise seen from outside
// (around the stem, then along it): the back faces culled are the far side
const char* codeStemMesh = R"(
out gl_MeshPerVertexEXT {
  invariant vec4 gl_Position; // the depth prepass and the main pass get the same depth (an equal depth test)
} gl_MeshVerticesEXT[];

layout (location=0) out vec3 v_Normal[];
layout (location=1) out vec3 v_Tangent[];
layout (location=2) out vec3 v_WorldPos[];
layout (location=3) out vec4 v_ShadowCoords[];
layout (location=4) out vec2 v_BarkUV[]; // x = around [0..1], y = distance along the stem
layout (location=5) out float v_AO[];
layout (location=6) out float v_HeightAboveBase[];
layout (location=7) flat out uint v_Species[];
layout (location=8) flat out float v_StemRadius[];
layout (location=9) flat out vec2 v_Fade[]; // x = opacity, y = rotation of the coverage samples
layout (location=10) flat out uvec4 v_Crown[];  // see crownSunlight()
layout (location=11) flat out vec4 v_Sphere[];
layout (location=12) flat out vec4 v_Frame[];

%PER_FRAME%
%TREE_COMMON%
%CONSTS%
%IMPOSTOR_FUNC%
%STEM_PC%
%CROWN_OUT%

layout(local_size_x = kStemMeshThreads, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = STEM_MESH_OUTPUTS, max_primitives = STEM_MESH_OUTPUTS) out;

taskPayloadSharedEXT StemPayload payload;

// an old giant's trunk (tree.extra.y: how gnarled it is): buttress roots spreading into the ground, burls, a slow twist
// and a lumpy surface; r = the radius of a plain trunk there, arc = the height along the trunk (m)
float gnarledTwist(TreeInfo tree, float arc, float theta) {
  return theta + tree.extra.y * 2.0 * arc / tree.extra.x;
}

// the buttress roots (relative to r): ridges climbing a few meters up the trunk, hollows between them; drop = how far
// the ridges have fallen back towards the trunk by here (relative to r: the extra length of the bark up their slopes)
float gnarledRoots(TreeInfo tree, float r, float arc, float th, out float drop) {
  float roots = 0.0;
  drop = 0.0;
  for (int i = 0; i < 5; i++) {
    float h = fract(sin(tree.extra.z + float(i) * 12.9898) * 43758.5453);
    float d = mod(th - (float(i) + 0.4 * h) * (6.2831853 / 5.0) + 3.1415927, 6.2831853) - 3.1415927;
    float ridge = (0.5 + 0.7 * h) * exp(-d * d * 9.0);
    float fade = exp(-arc / (r * (0.7 + 1.3 * h)));
    roots += ridge * fade;
    drop += ridge * (1.0 - fade);
  }
  return roots - 0.2 * exp(-arc / r);
}

float gnarledRadius(TreeInfo tree, float r, float arc, float theta) {
  float g = tree.extra.y;
  float seed = tree.extra.z;
  float th = gnarledTwist(tree, arc, theta);
  float drop;
  float roots = gnarledRoots(tree, r, arc, th, drop);
  // burls: domed growths, more of them low on the trunk
  float burls = 0.0;
  for (int j = 0; j < 7; j++) {
    vec3 h = fract(sin(vec3(seed + float(j) * 3.7) * vec3(12.9898, 78.233, 37.719)) * 43758.5453);
    float size = 0.5 + 0.4 * h.z; // wider than the rings are apart (a smaller one would be a spike)
    float d = mod(th - h.y * 6.2831853 + 3.1415927, 6.2831853) - 3.1415927;
    vec2 x = vec2(d * r, arc - mix(1.0, 0.5 * tree.extra.x, h.x * h.x)) / size;
    float dome = max(1.0 - dot(x, x), 0.0);
    burls += 0.55 * size * dome * sqrt(dome);
  }
  // twisted fluting and lumps
  float flutes = 0.07 * (abs(sin(4.5 * th + 0.7 * sin(0.9 * arc + seed))) - 0.64);
  float lumps = 0.08 * (sin(3.0 * th + 1.3 * arc + seed) + 0.5 * sin(7.0 * th - 2.1 * arc + 2.0 * seed));
  return r * (1.0 + g * (roots + flutes + lumps)) + g * burls;
}

// vertex o of the output: vertex gridVertex of the grid of a segment of a tree
void stemVertex(uint o, uint instIndex, uint segIndex, SegmentAnim a, uint gridVertex) {
  TreeInstance inst = pc.inst.instances[instIndex];
  TreeSegment s = pc.segs.segments[segIndex];
  float scale = inst.posScale.w;

  uint side = gridVertex % (pc.sides + 1u);
  uint ring = gridVertex / (pc.sides + 1u);
  float u = float(ring) / float(pc.rings);
  if (s.collar > 0.0 && pc.rings > 1u) {
    // the first segment of a branch: its second ring where it leaves the bark of its parent, the others closer together
    // after it (the collar)
    float exit = s.collar / (s.arc1 - s.arc0);
    u = ring == 0u ? 0.0 : exit + (1.0 - exit) * pow(float(ring - 1u) / float(pc.rings - 1u), 1.5);
  }
  TreeInfo tree = pc.trees.trees[s.tree];
  if (s.level < 0.5 && tree.extra.y > 0.0 && s.arc0 == 0.0)
    u *= u; // a gnarled trunk: its rings closer together where the roots spread
  float theta = float(side) / float(pc.sides) * 6.2831853;

  // cubic Hermite spline between the two ring transforms
  float u2 = u * u, u3 = u2 * u;
  vec3 P = (2.0 * u3 - 3.0 * u2 + 1.0) * s.p0 + (u3 - 2.0 * u2 + u) * s.t0 + (-2.0 * u3 + 3.0 * u2) * s.p1 + (u3 - u2) * s.t1;
  vec3 dP = (6.0 * u2 - 6.0 * u) * s.p0 + (3.0 * u2 - 4.0 * u + 1.0) * s.t0 + (6.0 * u - 6.0 * u2) * s.p1 + (3.0 * u2 - 2.0 * u) * s.t1;
  vec3 T = normalize(dP);
  vec3 N = mix(s.n0, s.n1, u);
  N = normalize(N - T * dot(N, T));
  vec3 B = cross(T, N);

  float r = mix(s.r0, s.r1, u);
  float arc = mix(s.arc0, s.arc1, u);
  // a branch collar (treegen): thicker where it leaves its parent, back to its own radius within a few of its radii
  float collarX = max(arc - s.collar, 0.0) / (2.5 * s.stemRadius);
  float swell = s.collar > 0.0 ? 1.0 + kCollarSwell * exp(-collarX * collarX) : 1.0;
  r *= swell;
  if (s.level < 0.5) {
    // trunk lobes (Weber & Penn 1995), fading out with height
    float lobeFade = 1.0 - smoothstep(0.0, 0.3 * tree.extra.x, arc);
    r *= 1.0 + tree.params.w * sin(tree.params.z * theta) * lobeFade;
  }
  vec3 radial = cos(theta) * N + sin(theta) * B;
  vec3 normal = radial;
  vec2 barkUV = vec2(float(side) / float(pc.sides), arc);
  float crease = 1.0;
  bool gnarled = s.level < 0.5 && tree.extra.y > 0.0;
  if (gnarled) {
    // the normal from the slopes of the radius, around and along the trunk
    float rPlain = r;
    r = gnarledRadius(tree, rPlain, arc, theta);
    float dTheta = (gnarledRadius(tree, rPlain, arc, theta + 0.02) - gnarledRadius(tree, rPlain, arc, theta - 0.02)) / 0.04;
    float dArc = (gnarledRadius(tree, rPlain, arc + 0.05, theta) - gnarledRadius(tree, rPlain, arc - 0.05, theta)) / 0.1;
    normal = normalize(radial - (dTheta / r) * (cos(theta) * B - sin(theta) * N) - dArc * T);
    // the bark laid out along the surface: around the ring by its length up to here, up the trunk by the roots' slopes
    float around = 0.0, upTo = 0.0;
    for (uint k = 0u; k < 32u; k++) {
      float rk = gnarledRadius(tree, rPlain, arc, (float(k) + 0.5) / 32.0 * 6.2831853);
      around += rk;
      upTo += k < side * 32u / pc.sides ? rk : 0.0;
    }
    float drop;
    gnarledRoots(tree, rPlain, arc, gnarledTwist(tree, arc, theta), drop);
    barkUV = vec2(upTo / around, arc + tree.extra.y * rPlain * drop);
    // the creases (around the burls, between the roots) are darker: where the surface is lower than around it
    float rAround = gnarledRadius(tree, rPlain, arc, theta + 0.15) + gnarledRadius(tree, rPlain, arc, theta - 0.15) +
                    gnarledRadius(tree, rPlain, arc + 0.3, theta) + gnarledRadius(tree, rPlain, max(arc - 0.3, 0.0), theta);
    crease = clamp(1.0 - 4.0 * max(0.25 * rAround - r, 0.0) / rPlain, 0.45, 1.0);
  }
  vec3 restPos = P + radial * r;

  vec3 pos = instTransform(inst, animatePoint(a, s.p0, u, restPos));
  if (pc.sides == 1u) {
    // a shadow caster: seen from the sun, a tube is a strip as wide as it is; one quad per ring instead of a tube of
    // them. Through its axis, so its lit side is in front of its own depth. Along the sunlight it would be a disk: it
    // keeps a strip as wide as the tube
    vec3 Tw = instRotate(inst, animateVector(a, u, T));
    vec3 across = cross(Tw, normalize(pc.perFrame.lightDir.xyz));
    across = dot(across, across) > 1e-6 ? normalize(across) : instRotate(inst, animateVector(a, u, N));
    across *= side == 0u ? -1.0 : 1.0;
    float rs = mix(s.r0, s.r1, u) * swell;
    if (s.level < 0.5) {
      // the trunk's lobes where the strip ends (the sway left out)
      vec3 ar = instInverseRotate(inst, across);
      float lobeFade = 1.0 - smoothstep(0.0, 0.3 * tree.extra.x, arc);
      float angle = atan(dot(ar, B), dot(ar, N));
      rs *= 1.0 + tree.params.w * sin(tree.params.z * angle) * lobeFade;
      if (gnarled)
        rs = gnarledRadius(tree, rs, arc, angle);
    }
    pos = instTransform(inst, animatePoint(a, s.p0, u, P)) + across * rs * scale;
  }

  v_Normal[o] = instRotate(inst, animateVector(a, u, normal));
  v_Tangent[o] = instRotate(inst, animateVector(a, u, T));
  v_WorldPos[o] = pos;
  v_ShadowCoords[o] = pc.perFrame.light * vec4(pos - pc.perFrame.cameraPos.xyz, 1.0);
  v_BarkUV[o] = barkUV;
  v_AO[o] = mix(s.ao0, s.ao1, u) * crease;
  v_HeightAboveBase[o] = restPos.y - tree.base.y;
  v_Species[o] = uint(tree.base.w + 0.5);
  v_StemRadius[o] = s.stemRadius;
  v_Fade[o] = vec2(inst.fade, float(instSampleRotation(inst)));
  uvec4 crown;
  vec4 sphere, frame;
  crownOut(instIndex, inst, crown, sphere, frame);
  v_Crown[o] = crown;
  v_Sphere[o] = sphere;
  v_Frame[o] = frame;
  gl_MeshVerticesEXT[o].gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(pos - pc.perFrame.cameraPos.xyz, 1.0);
}

void main() {
  uint perGroup = segmentsPerGroup();
  uint first = gl_WorkGroupID.x * perGroup;
  uint n = min(payload.count - first, perGroup);
  uint gridVerts = stemGridVerts();
  uint quads = pc.sides * pc.rings;
  SetMeshOutputsEXT(n * gridVerts, n * 2u * quads);
  for (uint v = gl_LocalInvocationIndex; v < n * gridVerts; v += kStemMeshThreads)
    stemVertex(v, payload.inst[first + v / gridVerts], payload.seg[first + v / gridVerts], payload.anim[first + v / gridVerts],
               v % gridVerts);
  for (uint q = gl_LocalInvocationIndex; q < n * quads; q += kStemMeshThreads) {
    uint quad = q % quads;
    uint v = q / quads * gridVerts + quad / pc.sides * (pc.sides + 1u) + quad % pc.sides;
    gl_PrimitiveTriangleIndicesEXT[2u * q] = uvec3(v, v + 1u, v + pc.sides + 1u);
    gl_PrimitiveTriangleIndicesEXT[2u * q + 1u] = uvec3(v + 1u, v + pc.sides + 2u, v + pc.sides + 1u);
  }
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
layout (location=9) flat in vec2 v_Fade;
layout (location=10) flat in uvec4 v_Crown;
layout (location=11) flat in vec4 v_Sphere;
layout (location=12) flat in vec4 v_Frame;
#ifdef DEPTH_PREPASS
vec4 out_FragColor; // the depth prepass has no color attachment
#else
layout (location=0) out vec4 out_FragColor;
#endif
#ifdef DEPTH_EQUAL
// the depth prepass has the samples covered (see DEPTH_PREPASS): the equal depth test before shading
layout (early_fragment_tests) in;
#endif
#ifdef IMPOSTOR_BAKE
layout (location=1) out vec4 out_Normal; // xyz = normal, w = AO
layout (location=2) out vec4 out_Depth;  // x = depth in the view, y = translucency, z = specular weight
#endif

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
} pc;

%SHADOW_FUNC%
%AERIAL_FUNC%
%NOISE_FUNC%
%COVERAGE_FUNC%
%CROWN_FUNC%

// The bark's height and its gradient (x = the height, yz = the derivatives per bark cell) in one evaluation, the
// derivatives through the chain rule: the bump of the normal without evaluating the height twice more

// gradient noise at frequencies f (per bark cell) around and along a stem, seamless around it (period cells)
vec3 pnoiseBark(vec2 p, float period, vec2 f) {
  float P = max(1.0, round(period * f.x));
  vec2 scale = vec2(P / period, f.y);
  vec3 n = pnoiseD(p * scale, P);
  return vec3(n.x, n.yz * scale);
}

vec3 smoothstepD(float edge0, float edge1, vec3 x) {
  float t = clamp((x.x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return vec3(t * t * (3.0 - 2.0 * t), x.yz * (6.0 * t * (1.0 - t) / (edge1 - edge0)));
}

vec3 saturateD(vec3 x) {
  bool isInside = x.x > 0.0 && x.x < 1.0;
  return vec3(clamp(x.x, 0.0, 1.0), isInside ? x.yz : vec2(0.0));
}

// species: 0 = oak, 1 = maple, 2 = birch, 3 = spruce, 4 = apple
// A healed socket of a lost branch (treegen) at t (in units of the socket's size): x = its sunken core, y = the wound
// ring around it, z = the raised rim of the callus, w = its height (a shallow, healed core). A birch keeps a dark eye
// that lies on its side
vec4 barkSocket(vec2 t, float slant, float stretch, bool eye) {
  t.x += slant * t.y;
  float e = 0.94 * abs(t.x) + 1.24 * abs(t.y + 0.57 * t.x * t.x);
  float d = 7.6 * (eye ? e : sqrt(1.44 * t.x * t.x + stretch * t.y * t.y));
  float core = 1.0 - smoothstep(0.0, 1.0, (d - 0.27) * 2.6);
  float wound = 1.0 - smoothstep(0.0, 1.0, abs(d - 0.53) * 6.0);
  float rim = 1.0 - smoothstep(0.0, 1.0, abs(d - 0.86) * 2.75);
  return vec4(core, wound, rim, 0.41 * rim - 0.22 * wound - 0.1 * core);
}

vec3 barkHeight(vec2 p, float period, uint species) {
  if (species == 2u) {
    // birch: smooth white papery bark with dark lenticels, horizontal dashes a few centimeters long, and black patches
    // where the papery layer cracked and peeled (rough, a decimeter or two across, ragged)
    vec3 dash = smoothstepD(0.28, 0.42, pnoiseBark(p, period, vec2(1.2, 6.0)));
    vec3 n = pnoiseBark(p, period, vec2(0.4, 0.3)) + 0.5 * pnoiseBark(p + vec2(0.0, 13.7), period, vec2(1.1, 0.9)) +
             0.25 * pnoiseBark(p + vec2(0.0, 5.3), period, vec2(3.0, 2.5));
    vec3 blot = smoothstepD(0.26, 0.34, n);
    float paper = 1.0 - 0.85 * dash.x, intact = 1.0 - 0.95 * blot.x;
    return vec3(paper * intact, -0.85 * dash.yz * intact - 0.95 * blot.yz * paper);
  }
  // clamped Worley (bark plates) + multiple frequencies of Perlin noise; a maple's bark is a mesh of long, narrow,
  // shallow ridges, its fissures soft and as rough as its ridges (no crisp outlines)
  vec2 stretch = species == 0u ? vec2(1.0, 0.3) : species == 3u ? vec2(1.0, 1.0) : species == 1u ? vec2(1.0, 0.3) : vec2(1.0, 0.5);
  float crack = species == 0u ? 0.25 : species == 1u ? 0.3 : 0.12;
  vec2 dF1, dF2;
  vec2 w = pworleyD(p * stretch, period, dF1, dF2);
  vec3 plates = smoothstepD(0.0, crack, vec3(w.y - w.x, (dF2 - dF1) * stretch));
  vec3 rough = pfbmD(p * vec2(4.0, 2.0), period * 4.0) * vec3(1.0, 4.0, 2.0);
  if (species == 1u)
    return saturateD(vec3(0.25, 0.0, 0.0) + 0.55 * plates + 0.35 * rough);
  float relief = 0.8 + 0.4 * rough.x;
  return saturateD(vec3(plates.x * relief + 0.1 * rough.x, plates.yz * relief + 0.4 * plates.x * rough.yz + 0.1 * rough.yz));
}

void main() {
#if !defined(IMPOSTOR_BAKE) && !defined(DEPTH_EQUAL)
  // cross-fading to the impostor: the samples not covered by it
  gl_SampleMask[0] = v_Fade.x < 1.0 ? coverageMask(gl_FragCoord.xy, 0.0, v_Fade.x, uint(v_Fade.y)) : -1;
#endif
#ifdef DEPTH_PREPASS
  return;
#endif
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

  // the healed sockets of lost branches on a trunk or a limb: one in some of the cells of a grid on its surface (m),
  // seamless around it, each within the middle of its cell; the grain bends around it
  vec4 socket = vec4(0.0); // see barkSocket()
  float healed = 0.0;      // inside the rim: the callus instead of the bark
  if (v_StemRadius > 0.03) {
    float around = 6.2831853 * v_StemRadius;
    vec2 cell = vec2(around / max(1.0, round(around / 0.5)), 0.6);
    vec2 m = vec2(v_BarkUV.x * around, v_BarkUV.y);
    vec2 id = floor(m / cell);
    vec2 key = vec2(mod(id.x, round(around / cell.x)), id.y) + fract(v_StemRadius * 731.3) * 97.0;
    vec2 h1 = hash22(key);
    vec2 h2 = hash22(key + 17.31);
    vec2 h3 = hash22(key + 41.77);
    float size = min(mix(0.025, 0.08, h2.x), min(0.17 * cell.x, 0.45 * v_StemRadius)) * 7.5; // the rim at 0.134 size
    bool isSocket = h1.x < (species == 2u ? 0.5 : 0.35);
    if (isSocket) {
      vec2 c = (id + 0.35 + 0.3 * vec2(h1.y, h2.y)) * cell;
      vec2 t = (m - c) / size;
      float slant = (h3.x - 0.5) * 0.7;
      float stretch = 0.81 + 0.34 * h3.y;
      float tx = t.x + slant * t.y;
      float d2 = 1.44 * tx * tx + stretch * t.y * t.y;
      if (d2 < 0.105) {
        float bend = 1.0 - smoothstep(0.0, 1.0, d2 / 0.105);
        p -= vec2(0.75, -0.16) * (m - c) * bend * vec2(period / around, 1.0 / cellSize);
        socket = barkSocket(t, slant, stretch, species == 2u);
        // the bump of the callus: its height is 0.05 size (m), its gradient by differences (per m)
        float fade = 1.0 - smoothstep(0.3, 1.0, fwidth(m.y) / (0.134 * size));
        float eps = 0.004;
        vec2 grad = vec2(barkSocket(t + vec2(eps, 0.0), slant, stretch, species == 2u).w - socket.w,
                         barkSocket(t + vec2(0.0, eps), slant, stretch, species == 2u).w - socket.w) * (0.05 / eps);
        N = normalize(N - fade * (grad.x * B + grad.y * T));
        healed = 1.0 - smoothstep(0.75, 1.0, sqrt(d2) / 0.134);
      }
    }
  }

  // fade out the bark detail once cells become smaller than a few pixels
  float detail = 1.0 - smoothstep(0.15, 0.6, fwidth(p.y));
  float h = 0.6;
  if (detail > 0.0) {
    vec3 bark = barkHeight(p, period, species);
    vec2 grad = bark.yz / cellSize;
    N = normalize(N - detail * bumpDepth * (1.0 - 0.8 * healed) * (grad.x * B + grad.y * T));
    h = mix(0.6, bark.x, detail);
  }
  h = clamp(mix(h, 0.55, 0.8 * healed) + 0.5 * socket.w, 0.0, 1.0);

  vec3 plate, crevice;
  if (species == 0u)      { plate = vec3(0.42, 0.36, 0.29); crevice = vec3(0.13, 0.10, 0.08); }
  else if (species == 1u) { plate = vec3(0.37, 0.34, 0.30); crevice = vec3(0.17, 0.15, 0.12); } // grey-brown
  else if (species == 2u) { plate = vec3(0.79, 0.77, 0.72); crevice = vec3(0.10, 0.09, 0.09); } // ~0.55 linear
  else if (species == 3u) { plate = vec3(0.38, 0.24, 0.16); crevice = vec3(0.14, 0.08, 0.06); }
  else                    { plate = vec3(0.40, 0.33, 0.27); crevice = vec3(0.17, 0.13, 0.10); }
  vec3 albedo = mix(crevice, plate, h);
  if (species == 2u)
    albedo = mix(albedo, vec3(0.07, 0.06, 0.06), 0.9 * max(max(socket.x, socket.y), 0.8 * socket.z));
  else
    albedo = mix(albedo, mix(crevice, plate, 0.55), 0.5 * socket.x) * (1.0 + 0.25 * socket.z - 0.12 * socket.y);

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

#ifdef IMPOSTOR_BAKE
  out_FragColor = vec4(albedo, 1.0);
  out_Normal = vec4(N * 0.5 + 0.5, v_AO * mix(0.6, 1.0, h));
  out_Depth = vec4(gl_FragCoord.z, 0.0, 1.0, 0.0);
  return;
#endif

  float crownRel = (v_WorldPos.y - pc.perFrame.cameraPos.y - v_Sphere.y + v_Sphere.w) / (2.0 * v_Sphere.w);
  float laiAbove = v_Crown.w != 0u ? crownLaiAbove(v_WorldPos, 4.0, crownRel) : canopyLaiAbove(v_WorldPos, 2.0);
  vec3 sunOpen = sunIrradiance(v_WorldPos) * canopySunlightMean(laiAbove);
  float crownAO = v_AO * mix(0.6, 1.0, h);
  // as the leaves: the shadow map up close, the crown's deep opacity map and the canopy around beyond it
  float wNear = shadowMapWeightNear(v_ShadowCoords);
  float w = shadowMapWeight(v_ShadowCoords);
  float crown = 1.0, crownPath = 0.0;
  if (wNear < 1.0)
    crown = v_Crown.w != 0u
                ? mix(crownSunlight(v_Crown, v_Sphere, v_Frame.xyz, v_WorldPos - pc.perFrame.cameraPos.xyz, crownPath), 1.0, wNear)
                            : mix(crownSunStatistics(crownAO), 1.0, w);
  vec3 E = sunIrradiance(v_WorldPos) * shadow(v_ShadowCoords, crownPath + 0.5) * crown * canopySunlight(laiAbove, w);
  float ao = sampleSSAO() * crownAO * skyVisibility(v_WorldPos) * exp(-0.8 * laiAbove);
  vec3 a = wetAlbedo(linearAlbedo(albedo), pc.perFrame.wetness * (1.0 - snowCover), 0.8); // wet bark turns dark
  float roughness = wetRoughness(mix(0.8, 0.5, snowCover), pc.perFrame.wetness * (1.0 - snowCover));
  // bark inside a crown: also the green light its leaves scatter
  vec3 color = a / PI * (E * max(dot(N, L), 0.0) + skyIrradiance(N) * multiBounceAO(ao, a) + crownBounce(sunOpen, crownAO)) +
               E * specularGGX(N, V, L, roughness, 0.04) + skySpecular(N, V, roughness, 0.04, ao);
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), 1.0);
}
)";

// Leaves: GPU-driven, with mesh shaders. A task shader thread per leaf cluster of a tree culls it (see clusterLeaves()),
// and mesh workgroups draw the leaves left, one per thread. Shared by both (injected as %LEAF_PC%)
const char* codeLeafPC = R"(
// leaves close together: their bases in the rest pose are in a sphere, they are on consecutive segments
struct LeafCluster {
  vec3 center; float radius;
  float extent; // the farthest corner of a leaf from its base (before the leaf LOD scales it up)
  uint first;   // its leaves, in the order the leaf LOD thins them out (see leafLodOrder())
  uint counts;  // leaves | segments << 8
  uint segFirst;
};

layout(std430, buffer_reference) readonly buffer LeafClusters { LeafCluster clusters[]; };

layout(push_constant) uniform constants {
  PerFrame perFrame;
  Segments segs;
  SegmentPoses poses;
  Trees trees;
  Leaves leaves;
  LeafShapes shapes;
  TreeInstances inst;
  TreeDraws draws; // indexed by gl_DrawID
  uint poseStride; // segments per animation variant
  uvec2 cmds;      // TreeCmds: the indirect commands of the draws, their trees (see treesInDraw()); or 0: one tree
  uvec2 occlusion; // Occlusion: the previous frame's depth hides the clusters behind it (the camera's passes), or 0
  LeafClusters clusters;
} pc;

// continuous leaf LOD: the share of the leaves kept at a distance (the rest thinned out, the ones left scaled up by
// inversesqrt(keep)); the impostor bake: the leaf LOD of the geometry trees where they cross-fade
float leafKeep(float dist) {
  if (pc.perFrame.leafLodDist < 0.0)
    return -pc.perFrame.leafLodDist;
  return max(pow(clamp(pc.perFrame.leafLodDist / max(dist, 1e-3), 0.0, 1.0), kLeafLodPower), kLeafKeepMin);
}

// a leaf is kept while leafLodOrder() < leafKeep()
float leafLodOrder(TreeLeaf leaf) {
  return fract(leaf.rnd * 7.31 + 0.13);
}

// the clusters left: their trees, their first leaves and where their leaves start in the mesh workgroups' leaves
struct LeafPayload {
  uint inst[kTreeTaskSize];
  vec2 weights[kTreeTaskSize]; // the wind at the tree (see treeWindWeights())
  uint first[kTreeTaskSize];
  uint start[kTreeTaskSize + 1u];
  uint clusters;
};
)";

// Leaf task shader: thread i of a draw is cluster i % count of its tree i / count
const char* codeLeafTask = R"(
%PER_FRAME%
%WIND_FUNC%
%TREE_COMMON%
%TREE_WIND%
%LEAF_SHAPE%
%CONSTS%
%LEAF_PC%
%OCCLUSION_FUNC%

layout(local_size_x = kTreeTaskSize, local_size_y = 1, local_size_z = 1) in;

taskPayloadSharedEXT LeafPayload payload;

shared uint sLeaves[kTreeTaskSize];

// the leaves of a cluster to draw: the ones the leaf LOD keeps, if it is in sight (none otherwise)
uint clusterLeaves(uint instIndex, LeafCluster c, out vec2 weights) {
  TreeInstance inst = pc.inst.instances[instIndex];
  float scale = inst.posScale.w;
  // the leaf LOD goes by the distance of a leaf's base in the rest pose: the nearest one keeps the most
  float dist = length(instTransform(inst, c.center) - pc.perFrame.cameraPos.xyz);
  float keep = leafKeep(dist - c.radius * scale);
  uint n = 0u;
  for (uint hi = c.counts & 0xFFu; n < hi;) {
    uint mid = (n + hi) / 2u;
    if (leafLodOrder(pc.leaves.leaves[c.first + mid]) < keep)
      n = mid + 1u;
    else
      hi = mid;
  }
  if (n == 0u)
    return 0u;
  // the animated sphere: a segment moves its leaves rigidly, by its bend in the middle and up to half of it either way
  // along it; the center moves with the first one
  TreeSegment first = pc.segs.segments[c.segFirst];
  weights = treeWindWeights(pc.perFrame, inst, pc.trees.trees[first.tree].base.xyz);
  vec3 center = animatePoint(treeAnim(pc.poses, pc.poseStride, inst, weights, c.segFirst), first.p0, 0.5, c.center);
  float sway = 0.0;
  for (uint k = 0u; k != c.counts >> 8u; k++) {
    SegmentAnim a = treeAnim(pc.poses, pc.poseStride, inst, weights, c.segFirst + k);
    vec3 p0 = pc.segs.segments[c.segFirst + k].p0;
    sway = max(sway, distance(animatePoint(a, p0, 0.5, c.center), center) + 0.5 * abs(a.bend.w) * distance(c.center, p0));
  }
  center = instTransform(inst, center) - pc.perFrame.cameraPos.xyz;
  // the leaf LOD scales up the leaves furthest away the most; the fruits swing in the wind
  float grown = inversesqrt(leafKeep(dist + c.radius * scale));
  float swing = 0.01 * length(sampleWind(pc.perFrame, center.xz + pc.perFrame.cameraPos.xz));
  float radius = (c.radius + sway + c.extent * grown) * scale + swing;
  if (!sphereVisible(pc.perFrame.proj * pc.perFrame.view, center, radius))
    return 0u;
  if (!shadowVisible(pc.perFrame, pc.perFrame.casterView, center, radius))
    return 0u;
  bool occluded = pc.occlusion != uvec2(0u) && boxOccluded(Occlusion(pc.occlusion), center - radius, center + radius);
  return occluded ? 0u : n;
}

void main() {
  TreeDraw d = pc.draws.draws[gl_DrawID];
  uint numTrees = treesInDraw(pc.cmds, gl_DrawID);
  uint i = gl_GlobalInvocationID.x;
  uint lane = gl_LocalInvocationIndex;
  uint instIndex = 0u;
  uint first = 0u;
  uint n = 0u;
  vec2 weights = vec2(0.0);
  if (i < d.count * numTrees) {
    instIndex = d.instFirst + i / d.count;
    LeafCluster c = pc.clusters.clusters[d.first + i % d.count];
    first = c.first;
    n = clusterLeaves(instIndex, c, weights);
  }

  // the clusters left, in their order (the depth prepass and the main pass draw the same triangles in the same order)
  sLeaves[lane] = n;
  barrier();
  uint slot = 0u;
  uint start = 0u;
  uint clusters = 0u;
  uint total = 0u;
  for (uint k = 0u; k != kTreeTaskSize; k++) {
    slot += k < lane && sLeaves[k] != 0u ? 1u : 0u;
    start += k < lane ? sLeaves[k] : 0u;
    clusters += sLeaves[k] != 0u ? 1u : 0u;
    total += sLeaves[k];
  }
  if (n != 0u) {
    payload.inst[slot] = instIndex;
    payload.weights[slot] = weights;
    payload.first[slot] = first;
    payload.start[slot] = start;
  }
  if (lane == 0u) {
    payload.start[clusters] = total;
    payload.clusters = clusters;
  }
  barrier(); // the payload written by all invocations must be complete
  EmitMeshTasksEXT((total + kTreeTaskSize - 1u) / kTreeTaskSize, 1u, 1u);
}
)";

// Leaf mesh shader: leaves, blossoms and fruits attached to animated stem segments; a quad each (two triangles)
const char* codeLeafMesh = R"(
out gl_MeshPerVertexEXT {
  invariant vec4 gl_Position; // the depth prepass and the main pass get the same depth (an equal depth test)
} gl_MeshVerticesEXT[];

// the corners of the leaves; the rest is the same over a leaf: per triangle
layout (location=0) out vec2 v_Local[];
layout (location=3) out vec3 v_WorldPos[];
layout (location=4) out vec4 v_ShadowCoords[];
layout (location=1) perprimitiveEXT out vec3 v_Color[];
layout (location=2) perprimitiveEXT out vec3 v_Normal[];
layout (location=5) perprimitiveEXT out uint v_Shape[];
layout (location=6) perprimitiveEXT out uint v_Kind[];
layout (location=7) perprimitiveEXT out float v_AO[];
layout (location=8) perprimitiveEXT out vec2 v_Fade[]; // x = opacity, y = rotation of the coverage samples
layout (location=9) perprimitiveEXT out uvec4 v_Crown[];   // see crownSunlight()
layout (location=10) perprimitiveEXT out vec4 v_Sphere[];
layout (location=11) perprimitiveEXT out vec4 v_Frame[];

%PER_FRAME%
%WIND_FUNC%
%TREE_COMMON%
%TREE_WIND%
%LEAF_SHAPE%
%CONSTS%
%IMPOSTOR_FUNC%
%LEAF_PC%
%CROWN_OUT%

// a leaf per thread: 4 vertices and 2 triangles each
layout(local_size_x = kTreeTaskSize, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = 128, max_primitives = 64) out;

taskPayloadSharedEXT LeafPayload payload;

// species: 0 = oak, 1 = maple, 2 = birch, 3 = spruce, 4 = apple. The summer colors are measured green leaves: PROSPECT /
// LOPEX spectra through the CIE observer give a linear sRGB reflectance of ~(0.08, 0.12, 0.04), of which ~0.02 at every
// wavelength is the waxy cuticle's surface reflection (Bousquet et al. 2005), rendered by the specular lobe: the diffuse
// albedo is the rest, ~(0.06, 0.1, 0.015). Authored display-referred, i.e. inverted through linearAlbedo(); oak and
// spruce darker, birch lighter
vec3 seasonalLeafColor(int species, float S, float cv) {
  vec3 summer;
  if (species == 0)      summer = mix(vec3(0.22, 0.30, 0.03), vec3(0.27, 0.34, 0.03), cv);
  else if (species == 1) summer = mix(vec3(0.23, 0.32, 0.03), vec3(0.28, 0.36, 0.03), cv);
  else if (species == 2) summer = mix(vec3(0.27, 0.36, 0.03), vec3(0.31, 0.39, 0.03), cv);
  else if (species == 3) summer = mix(vec3(0.16, 0.24, 0.14), vec3(0.21, 0.27, 0.17), cv);
  else                   summer = mix(vec3(0.24, 0.33, 0.03), vec3(0.28, 0.37, 0.03), cv);
  if (species == 3) return summer;
  vec3 spring = summer * 0.7 + vec3(0.12, 0.15, 0.0); // young leaves: lighter, yellower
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
// leaf i of the workgroup: its 4 corners and 2 triangles; false: not drawn (not grown, thinned out by the leaf LOD
// or dropped by a shadow caster cross-fading into its impostor)
bool leafVertices(uint i, uint instIndex, vec2 weights, uint leafIndex) {
  TreeLeaf leaf = pc.leaves.leaves[leafIndex];
  TreeInstance inst = pc.inst.instances[instIndex];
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
  float keep = leafKeep(length(instTransform(inst, leaf.pos) - pc.perFrame.cameraPos.xyz));
  float fade = clamp((keep - leafLodOrder(leaf)) / (0.2 * keep), 0.0, 1.0);
  float scale = grow * fade * (leaf.kind == 0u ? inversesqrt(keep) : 1.0);
  // a shadow caster cross-fading into its impostor (negative fade): leaves drop out one by one
  if (inst.fade < 0.0 && fract(leaf.rnd * 91.7 + 0.37) >= -inst.fade)
    scale = 0.0;
  if (scale < 0.01)
    return false;
  float size = leaf.size * scale;

  LeafShape sh = pc.shapes.shapes[leaf.shape];
  SegmentAnim a = treeAnim(pc.poses, pc.poseStride, inst, weights, leaf.segment);
  vec2 wind = sampleWind(pc.perFrame, instTransform(inst, leaf.pos).xz);
  float t = pc.perFrame.time;
  mat4 view = pc.perFrame.view;

  // fruit: a sphere impostor hanging below the twig; leaf: the blade flutters around its petiole
  bool fruit = leaf.kind == 2u;
  vec3 center = instTransform(inst, animatePoint(a, seg.p0, leaf.segT, leaf.pos));
  center.xz += wind * 0.01 * sin(t * 2.0 + leaf.rnd * 30.0);
  vec3 right = vec3(view[0][0], view[1][0], view[2][0]);
  vec3 up = vec3(view[0][1], view[1][1], view[2][1]);
  vec3 normal = vec3(view[0][2], view[1][2], view[2][2]);
  if (!fruit) {
    float windMag = length(wind);
    float flutter = (0.10 + 0.45 * windMag) * sin(t * (5.0 + 4.0 * leaf.rnd) + leaf.rnd * 61.0) * (0.6 + 0.4 * sin(t * 1.3 + leaf.rnd * 13.0));
    right = normalize(cross(leaf.normal, leaf.dir));
    up = axisAngleRotate(right, flutter, leaf.dir);
    normal = instRotate(inst, animateVector(a, leaf.segT, axisAngleRotate(right, flutter, leaf.normal)));
  }

  vec3 color;
  float cv = fract(leaf.rnd * 13.17);
  if (leaf.kind == 0u) {
    color = seasonalLeafColor(species, S, cv);
  } else if (leaf.kind == 1u) {
    color = mix(vec3(0.95, 0.93, 0.92), vec3(0.95, 0.62, 0.74), cv * cv);
  } else {
    color = mix(vec3(0.42, 0.58, 0.12), mix(vec3(0.72, 0.08, 0.05), vec3(0.85, 0.55, 0.10), cv * 0.7), smoothstep(1.9, 2.7, S));
  }
  uvec4 crown;
  vec4 sphere, frame;
  crownOut(instIndex, inst, crown, sphere, frame);
  frame.w = fract(leaf.rnd * 53.71 + 0.29); // the leaf's own random number (see the leaf FS)
  for (uint p = 2u * i; p != 2u * i + 2u; p++) {
    v_Color[p] = color;
    v_Normal[p] = normal;
    v_Shape[p] = leaf.shape;
    v_Kind[p] = leaf.kind;
    v_AO[p] = leaf.ao;
    v_Fade[p] = vec2(inst.fade, float(instSampleRotation(inst)));
    v_Crown[p] = crown;
    v_Sphere[p] = sphere;
    v_Frame[p] = frame;
  }

  for (uint k = 0u; k != 4u; k++) {
    vec2 local = mix(sh.bbox.xy, sh.bbox.zw, vec2(k & 1u, k >> 1u));
    vec3 pos = fruit ? center + (right * local.x + up * local.y) * size * inst.posScale.w
                     : instTransform(inst, animatePoint(a, seg.p0, leaf.segT, leaf.pos + (right * local.x + up * local.y) * size));
    uint v = 4u * i + k;
    v_Local[v] = local;
    v_WorldPos[v] = pos;
    v_ShadowCoords[v] = pc.perFrame.light * vec4(pos - pc.perFrame.cameraPos.xyz, 1.0);
    gl_MeshVerticesEXT[v].gl_Position = pc.perFrame.proj * view * vec4(pos - pc.perFrame.cameraPos.xyz, 1.0);
  }
  return true;
}

void main() {
  uint first = gl_WorkGroupID.x * kTreeTaskSize;
  uint n = min(payload.start[payload.clusters] - first, kTreeTaskSize);
  SetMeshOutputsEXT(4u * n, 2u * n);
  uint i = gl_LocalInvocationIndex;
  if (i >= n)
    return;
  // the cluster of leaf j: payload.start[lo] <= j < payload.start[hi]
  uint j = first + i;
  uint lo = 0u;
  for (uint hi = payload.clusters; hi - lo > 1u;) {
    uint mid = (lo + hi) / 2u;
    if (payload.start[mid] <= j)
      lo = mid;
    else
      hi = mid;
  }
  bool drawn = leafVertices(i, payload.inst[lo], payload.weights[lo], payload.first[lo] + j - payload.start[lo]);
  gl_PrimitiveTriangleIndicesEXT[2u * i] = 4u * i + uvec3(0u, 1u, 2u);
  gl_PrimitiveTriangleIndicesEXT[2u * i + 1u] = 4u * i + uvec3(2u, 1u, 3u);
  gl_MeshPrimitivesEXT[2u * i].gl_CullPrimitiveEXT = !drawn;
  gl_MeshPrimitivesEXT[2u * i + 1u].gl_CullPrimitiveEXT = !drawn;
}
)";

// Compute shader: the leaf atlas, a tile per leaf shape: the coverage of each texel by the outline (4x4 samples). The depth
// prepass reads it instead of evaluating the outline (see leafSD()) for every layer of leaves
const char* codeLeafAtlasCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout (set = 0, binding = 2, r16f) uniform image2D kTextures2DInOut[];

%CONSTS%
%LEAF_SHAPE%

layout(push_constant) uniform constants {
  LeafShapes shapes;
  uint texOut;
} pc;

void main() {
  ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
  uint shape = uint(pos.x) / kLeafAtlasTile;
  if (shape >= kLeafAtlasShapes || pos.y >= int(kLeafAtlasTile))
    return;
  LeafShape sh = pc.shapes.shapes[shape];
  vec2 texel = (sh.bbox.zw - sh.bbox.xy) / float(kLeafAtlasTile - 2u * kLeafAtlasPad);
  vec2 corner = sh.bbox.xy + (vec2(pos.x - int(shape * kLeafAtlasTile), pos.y) - float(kLeafAtlasPad)) * texel;
  vec2 q;
  float lobeScale;
  float covered = 0.0;
  for (int j = 0; j != 4; j++)
    for (int i = 0; i != 4; i++)
      covered += leafSD(sh, corner + (vec2(i, j) + 0.5) * 0.25 * texel, q, lobeScale) > 0.0 ? 1.0 : 0.0;
  imageStore(kTextures2DInOut[pc.texOut], pos, vec4(covered / 16.0));
}
)";

// Leaf fragment shader: per-pixel Bezier leaf outline, strands, cellular detail and two-sided foliage lighting
const char* codeLeafFS = R"(
#extension GL_EXT_mesh_shader : require
layout (location=0) in vec2 v_Local;
layout (location=3) in vec3 v_WorldPos;
layout (location=4) in vec4 v_ShadowCoords;
// the same over a leaf (see codeLeafMesh)
layout (location=1) perprimitiveEXT in vec3 v_Color;
layout (location=2) perprimitiveEXT in vec3 v_Normal;
layout (location=5) perprimitiveEXT flat in uint v_Shape;
layout (location=6) perprimitiveEXT flat in uint v_Kind;
layout (location=7) perprimitiveEXT in float v_AO;
layout (location=8) perprimitiveEXT in vec2 v_Fade;
layout (location=9) perprimitiveEXT flat in uvec4 v_Crown;
layout (location=10) perprimitiveEXT in vec4 v_Sphere;
layout (location=11) perprimitiveEXT in vec4 v_Frame;
layout (location=0) out vec4 out_FragColor;
#ifdef DEPTH_EQUAL
// the depth prepass has the samples covered (see DEPTH_PREPASS): the equal depth test before shading
layout (early_fragment_tests) in;
#endif
#ifdef IMPOSTOR_BAKE
layout (location=1) out vec4 out_Normal; // xyz = normal, w = AO
layout (location=2) out vec4 out_Depth;  // x = depth in the view, y = translucency, z = specular weight
#endif

%PER_FRAME%
%LEAF_SHAPE%
%CONSTS%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  uvec2 segs;
  uvec2 anims;
  uvec2 trees;
  uvec2 leaves;
  LeafShapes shapes;
} pc;

%SHADOW_FUNC%
%AERIAL_FUNC%
%NOISE_FUNC%
%COVERAGE_FUNC%
%CROWN_FUNC%

void main() {
#if !defined(IMPOSTOR_BAKE) && !defined(DEPTH_EQUAL)
  // cross-fading to the impostor: the samples not covered by it (alpha-to-coverage takes its part of these)
  gl_SampleMask[0] = v_Fade.x < 1.0 ? coverageMask(gl_FragCoord.xy, 0.0, v_Fade.x, uint(v_Fade.y)) : -1;
#endif
  float px = max(length(fwidth(v_Local)), 1e-5); // leaf-space size of a pixel
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);

  if (v_Kind == 2u) {
    // fruit: shaded sphere impostor
    float r = length(v_Local);
    float alpha = clamp((1.0 - r) / px + 0.5, 0.0, 1.0);
#ifndef DEPTH_EQUAL
    if (alpha <= 0.0) discard;
#endif
#ifdef DEPTH_PREPASS
    out_FragColor = vec4(0.0, 0.0, 0.0, alpha); // alpha-to-coverage
    return;
#endif
    mat4 view = pc.perFrame.view;
    vec3 camRight = vec3(view[0][0], view[1][0], view[2][0]);
    vec3 camUp = vec3(view[0][1], view[1][1], view[2][1]);
    vec3 camBack = vec3(view[0][2], view[1][2], view[2][2]);
    vec3 N = normalize(camRight * v_Local.x + camUp * v_Local.y + camBack * sqrt(max(1.0 - r * r, 0.0)));
    float streaks = pnoise(vec2(atan(v_Local.x, 1.0) * 6.0, v_Local.y * 2.0), 1e4);
    vec3 albedo = v_Color * (0.85 + 0.3 * streaks);
#ifdef IMPOSTOR_BAKE
    out_FragColor = vec4(albedo, alpha);
    out_Normal = vec4(N * 0.5 + 0.5, v_AO);
    out_Depth = vec4(gl_FragCoord.z, 0.0, 1.0, 0.0);
    return;
#endif
    vec3 E = sunIrradiance(v_WorldPos) * shadow(v_ShadowCoords) *
             canopySunlight(v_WorldPos, 2.0, shadowMapWeight(v_ShadowCoords));
    vec3 a = linearAlbedo(albedo);
    float ao = v_AO * skyVisibility(v_WorldPos, 2.0);
    vec3 color = a / PI * (E * max(dot(N, L), 0.0) + skyIrradiance(N) * multiBounceAO(ao, a)) +
                 E * specularGGX(N, V, L, 0.3, 0.04) + skySpecular(N, V, 0.3, 0.04, ao);
    out_FragColor = vec4(outputRadiance(color, v_WorldPos), alpha);
    return;
  }

  LeafShape sh = pc.shapes.shapes[v_Shape];
  bool needles = sh.lobe.w > 0.5;
#ifdef DEPTH_PREPASS
  // the depth prepass: the outline's coverage from the leaf atlas (see codeLeafAtlasCompute), its edge sharpened to a
  // pixel (the parts thinner than a pixel keep their coverage); only the needles' opacity needs the strands (one lobe:
  // in the leaf's own coordinates)
  vec2 size = sh.bbox.zw - sh.bbox.xy;
  float inner = float(kLeafAtlasTile - 2u * kLeafAtlasPad);
  vec2 uv = (vec2(float(v_Shape * kLeafAtlasTile + kLeafAtlasPad), float(kLeafAtlasPad)) + (v_Local - sh.bbox.xy) / size * inner) /
            vec2(float(kLeafAtlasTile * kLeafAtlasShapes), float(kLeafAtlasTile));
  float coverage = textureBindless2D(pc.perFrame.texLeafAtlas, pc.perFrame.sampImpostor, uv).x;
  float alpha = max(clamp((coverage - 0.5) / max(fwidth(coverage), 1e-4) + 0.5, 0.0, 1.0), coverage);
  float strand = needles ? strandSD(sh, v_Local) : 0.0;
  vec2 q = v_Local;
#else
  vec2 q;
  float lobeScale;
  float sd = leafSD(sh, v_Local, q, lobeScale);
  float alpha = clamp(sd / px + 0.5, 0.0, 1.0);
  float strand = strandSD(sh, q) * lobeScale;
#endif
  if (needles) {
    // needles: opacity mapped from the strands, prefiltered to the average coverage once a pixel spans several needles
    float sharp = clamp(-strand / px + 0.5, 0.0, 1.0);
    alpha = min(alpha, mix(sharp, 1.0, smoothstep(0.3, 1.0, px / sh.strand.y)));
  }
#ifndef DEPTH_EQUAL
  if (alpha < 0.02) discard;
#endif
#ifdef DEPTH_PREPASS
  out_FragColor = vec4(0.0, 0.0, 0.0, alpha); // alpha-to-coverage
  return;
#endif

  vec3 N = normalize(v_Normal);
  // leaves are not flat: they curl across their width (folded along the midrib), so the light and the sky's reflection
  // sweep across them; the leaf's width axis in the world from the screen-space derivatives
  if (!needles) {
    vec3 dpx = dFdx(v_WorldPos), dpy = dFdy(v_WorldPos);
    vec2 dlx = dFdx(v_Local), dly = dFdy(v_Local);
    float det = dlx.x * dly.y - dlx.y * dly.x;
    vec3 side = (dpx * dly.y - dpy * dlx.y) * (abs(det) > 1e-12 ? 1.0 / det : 0.0);
    side -= N * dot(side, N);
    float len = length(side);
    if (len > 1e-6)
      N = normalize(N + side / len * clamp(v_Local.x * 2.0, -1.0, 1.0) * 0.5);
  }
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

#ifdef IMPOSTOR_BAKE
  out_FragColor = vec4(albedo, alpha);
  out_Normal = vec4(N * 0.5 + 0.5, v_AO);
  // the specular reflection the leaf shading gives this texel: none off an underside, a quarter off a spray of needles
  out_Depth = vec4(gl_FragCoord.z, 1.0, backFace ? 0.0 : (needles ? 0.25 : 1.0), 0.0);
  return;
#endif

  // thin leaves: diffuse reflection on the lit side, diffuse transmission (yellower, partly forward scattered) from behind;
  // the sky through the gaps of the crown (v_AO); the waxy cuticle (n ~ 1.5) reflects the sun and the sky
  float NdotL = dot(N, L);
  vec3 a = wetAlbedo(linearAlbedo(albedo), pc.perFrame.wetness, 0.1);
  vec3 aT = a * kLeafTransmission;
  float crownRel = (v_WorldPos.y - pc.perFrame.cameraPos.y - v_Sphere.y + v_Sphere.w) / (2.0 * v_Sphere.w);
  float laiAbove = v_Crown.w != 0u ? crownLaiAbove(v_WorldPos, 4.0, crownRel) : canopyLaiAbove(v_WorldPos, 2.0);
  vec3 sunOpen = sunIrradiance(v_WorldPos) * canopySunlightMean(laiAbove); // reaching this crown
  // the crown's own leaves and the trees around: the shadow map up close; beyond it, the crown's deep opacity map (the
  // field trees: the statistics of their sky visibility) and the forest canopy around
  // (the far cascade has the other trees: it is read from beyond this crown, along the path through it; the field trees
  // have no atlas: the far cascade has their own leaves too)
  float wNear = shadowMapWeightNear(v_ShadowCoords);
  float w = shadowMapWeight(v_ShadowCoords);
  float sunlit = 1.0;
  if (v_Crown.w != 0u) {
    // a long cross-fade, from halfway to the border of the map: what differences remain spread out
    wNear = shadowCascadeWeight(v_ShadowCoords.xyz / v_ShadowCoords.w, 0.5);
    float near = wNear > 0.0 ? shadow(v_ShadowCoords, 0.0, vec2(0.0), 1.0) : 1.0;
    float far = 1.0;
    if (wNear < 1.0) {
      float path;
      float crown = crownSunlight(v_Crown, v_Sphere, v_Frame.xyz, v_WorldPos - pc.perFrame.cameraPos.xyz, path);
      // the share of sunlight is a mean: in the shadow map, a leaf is in a sunfleck or in the shade of the others. Each
      // leaf gets either, with that probability (its random number), so the crowns beyond the shadow map have the same
      // sunlit leaves and dark depths as those in it, not an even dimming (a brighter box would follow the camera)
      crown = clamp((crown - v_Frame.w) / 0.4 + 0.5, 0.0, 1.0);
      far = crown * shadow(v_ShadowCoords, path + 0.5, vec2(0.0), 0.0);
    }
    // the two cascades cross-fade as a whole (blended factor by factor, their product would be brighter in between: a band)
    sunlit = mix(far, near, wNear);
  } else {
    float crown = wNear < 1.0 ? mix(crownSunStatistics(v_AO), 1.0, w) : 1.0;
    sunlit = shadow(v_ShadowCoords, 0.5) * crown;
  }
  vec3 E = sunIrradiance(v_WorldPos) * sunlit * canopySunlight(laiAbove, w);
  float ao = sampleSSAO() * v_AO * skyVisibility(v_WorldPos) * exp(-0.8 * laiAbove);
  // the sky through the gaps, and the sunlight the leaves around scatter (onto both sides)
  vec3 sky = (skyIrradiance(N) * a + skyIrradiance(-N) * aT) * multiBounceAO(ao, a) + crownBounce(sunOpen, v_AO) * (a + aT);
  // rougher once a leaf is a few pixels; a spray of needles faces every way: no coherent reflection off its card
  float roughness = needles ? 0.9 : wetRoughness(mix(0.5, 0.7, clamp(px * 4.0, 0.0, 1.0)) + 0.1 * vein, pc.perFrame.wetness);
  // the needles of a shoot shade and mask each other (a shoot's silhouette is ~half its needle area): only a fraction of
  // their surfaces reflect towards the camera
  vec3 spec = backFace ? vec3(0.0)
                       : (E * specularGGX(N, V, L, roughness, 0.04) +
                          skySpecular(N, V, roughness, 0.04, 1.0) * canopySpecularOcclusion(ao, reflect(-V, N))) *
                             (needles ? 0.25 : 1.0);
  vec3 color = (E * (a * max(NdotL, 0.0) + leafTransmission(aT, NdotL, L, V)) + sky) / PI + spec;
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), alpha);
}
)";

// Leaf fragment shader for the shadow maps
const char* codeLeafShadowFS = R"(
#extension GL_EXT_mesh_shader : require
layout (location=0) in vec2 v_Local;
layout (location=5) perprimitiveEXT flat in uint v_Shape;
layout (location=6) perprimitiveEXT flat in uint v_Kind;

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
  // a few texels per leaf: an ellipse of about the same area is enough (needles as a solid shoot)
  vec2 c = 0.5 * (sh.bbox.xy + sh.bbox.zw);
  vec2 r = 0.5 * (sh.bbox.zw - sh.bbox.xy) * (sh.lobe.w > 0.5 ? 0.75 : 0.8);
  if (dot((v_Local - c) / r, (v_Local - c) / r) > 1.0)
    discard;
}
)";

// Shared GLSL: the crown of a tree instance for its vertices (injected as %CROWN_OUT%, after the push constants; needs
// %TREE_COMMON%, %IMPOSTOR_FUNC% and pc.perFrame)
const char* codeCrownOut = R"(
// the crown's self-shadowing beyond the shadow map (see crownSunlight()): the forest instances use their prototype's
// impostor atlases; the field trees and the bake have none
void crownOut(uint instIndex, TreeInstance inst, out uvec4 crown, out vec4 sphere, out vec4 frame) {
  crown = uvec4(0u);
  sphere = vec4(0.0, 0.0, 0.0, 1.0);
  frame = vec4(1.0, 0.0, 0.0, 0.0);
  if (instIndex >= kNearSlots * kMaxNearTrees)
    return;
  ForestProto proto = ForestProtos(pc.perFrame.forestProtos).protos[instProto(inst)];
  float scale = inst.posScale.w;
  crown = uvec4(proto.tex.x, proto.tex.z, impostorSunFrame(instInverseRotate(inst, normalize(pc.perFrame.lightDir.xyz))), 1u);
  sphere = vec4(instTransform(inst, proto.sphere.xyz) - pc.perFrame.cameraPos.xyz, proto.sphere.w * scale);
  frame = vec4(inst.rot, uintBitsToFloat(proto.tex.w) / scale, 0.0);
}
)";

// Shared GLSL: hemi-octahedral impostor views (injected as %IMPOSTOR_FUNC%; needs %CONSTS%); mirrored by the C++ baking
// code
const char* codeImpostorFunc = R"(
#ifndef IMPOSTOR_FUNC_GLSL
#define IMPOSTOR_FUNC_GLSL
%CONSTS%
// maps the upper hemisphere to [0..1]^2: the center is the view from above, the border the views from the horizon
vec2 hemiOctEncode(vec3 d) {
  vec2 p = d.xz / (abs(d.x) + abs(d.y) + abs(d.z));
  return vec2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

vec3 hemiOctDecode(vec2 uv) {
  vec2 e = uv * 2.0 - 1.0;
  vec2 p = vec2(e.x + e.y, e.x - e.y) * 0.5;
  return normalize(vec3(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
}

// image plane of a view looking along -d
void frameBasis(vec3 d, out vec3 right, out vec3 up) {
  right = abs(d.y) > 0.999 ? vec3(1.0, 0.0, 0.0) : normalize(cross(vec3(0.0, 1.0, 0.0), d));
  up = cross(d, right);
}

// the baked view closest to the sun (its index), sunLocal = the direction towards the sun in the frame of the tree
uint impostorSunFrame(vec3 sunLocal) {
  uvec2 f = uvec2(round(hemiOctEncode(normalize(vec3(sunLocal.x, max(sunLocal.y, 0.0), sunLocal.z) + vec3(0.0, 1e-4, 0.0))) *
                        float(kImpostorFrames - 1u)));
  return f.x + f.y * kImpostorFrames;
}
#endif
)";

// Shared GLSL: a crown's self-shadowing from its impostor atlases (injected as %CROWN_FUNC%; fragment shaders, needs
// kTextures2D[], kSamplers[], pc.perFrame). The prototype's baked view closest to the sun is a deep opacity map of the
// crown (Kim and Neumann 2001): the depth of its sunlit leaves (blurred by a coarser mip: the light also gets in sideways)
// and their coverage. The sunlight reaching a point inside has crossed the foliage between them, a turbid medium
// (Beer-Lambert with the crown's mean extinction). The shadow map draws this up close only; this takes over beyond it, for
// the geometry and the impostors alike.
const char* codeCrownFunc = R"(
#ifndef CROWN_FUNC_GLSL
#define CROWN_FUNC_GLSL
%CONSTS%
%IMPOSTOR_FUNC%
// crown: x = coverage atlas, y = depth atlas, z = the view closest to the sun, w = 1 for a prototype (else no atlases);
// sphere = camera-relative center and radius; frame: xy = rotation around Y (cos, sin), z = the crown's extinction (1/m);
// X = camera-relative position. Returns the attenuation; path = the distance through the crown towards the sun
float crownSunlight(uvec4 crown, vec4 sphere, vec3 frame, vec3 X, out float path) {
  path = 0.0;
  if (crown.w == 0u)
    return 1.0;
  vec3 x = X - sphere.xyz;
  x = vec3(frame.x * x.x - frame.y * x.z, x.y, frame.y * x.x + frame.x * x.z); // into the frame of the tree
  float R = sphere.w;
  uint n = kImpostorFrames;
  vec2 cell = vec2(crown.z % n, crown.z / n);
  vec3 d = hemiOctDecode(cell / float(n - 1u));
  vec3 fr, fu;
  frameBasis(d, fr, fu);
  vec2 uv = vec2(dot(x, fr), -dot(x, fu)) / (2.0 * R) + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    return 1.0;
  float border = 2.5 / float(kImpostorFrameRes);
  vec2 t = (cell + clamp(uv, border, 1.0 - border)) / float(n);
  uint samp = pc.perFrame.sampImpostor;
  float cov = textureBindless2DLod(crown.x, samp, t, 2.0).a;
  float dep = textureBindless2DLod(crown.y, samp, t, 2.0).x;
  float lit = (0.5 - dep / max(cov, 1.0 / 255.0)) * 2.0 * R; // the sunlit leaves along d, from the center
  path = max(lit - dot(x, d), 0.0);
  // the gaps (cov < 1) let the sun through
  // the leaves on the sunlit envelope shade each other too (the depth is blurred: the envelope is their mean, not the
  // outermost leaf): the light has crossed a shell of about a quarter of the radius before it. Calibrated against the
  // shadow map of the geometry, leaf by leaf (x1.17: the blurred opacity overestimates the shade a little)
  return min(1.17 * (1.0 - clamp(cov, 0.0, 1.0) * (1.0 - exp(-frame.z * (path + 0.25 * R)))), 1.0);
}
#endif
)";

// Impostor vertex shader: one card per tree in front of its bounding sphere, facing the camera (the sun in the shadow
// pass). The three baked views around the view direction are blended (a triangle of the view grid, so the weights change
// continuously with the view); every view is looked up where the view ray through the card crosses its image plane.
const char* codeImpostorVS = R"(
layout (location=0) out vec4 v_UV01;
layout (location=1) out vec2 v_UV2;
layout (location=2) out vec3 v_Pos;           // camera-relative position on the card
layout (location=3) flat out vec3 v_Weights;
layout (location=4) flat out uvec4 v_Frames;  // xyz = views, w = rotation of the coverage samples
layout (location=5) flat out uvec4 v_Tex;     // atlases
layout (location=6) flat out vec4 v_Inst;     // xy = rotation, z = opacity of the geometry (cross-fade), w = opacity
layout (location=7) flat out float v_Radius;  // scaled bounding sphere radius
layout (location=8) flat out vec4 v_Center;   // xyz = camera-relative center of the sphere, w = extinction of the crown
layout (location=9) flat out uint v_SunFrame; // the view closest to the sun
layout (location=10) flat out vec3 v_Ground;  // under the tree: x = height of the ground, y = canopy cover, z = sky visibility

%BINDLESS%

%PER_FRAME%
%TREE_COMMON%
%IMPOSTOR_FUNC%
%CONSTS%

layout(std430, buffer_reference) readonly buffer ImpostorBounds { vec4 bounds[]; };

layout(push_constant) uniform constants {
  PerFrame perFrame;
  TreeInstances inst;
  ForestProtos protos;
  uint samp;
  uint shadowPass;       // the cards face the sun, orthographic
  ImpostorBounds bounds; // the covered part of every view of every prototype (see codeImpostorBoundsCompute)
} pc;

%LANDSCAPE_FUNC%

void main() {
  TreeInstance inst = pc.inst.instances[gl_InstanceIndex];
  ForestProto proto = pc.protos.protos[instProto(inst)];
  float scale = inst.posScale.w;
  float R = proto.sphere.w * scale;
  vec3 center = instTransform(inst, proto.sphere.xyz) - pc.perFrame.cameraPos.xyz;
  vec3 L = normalize(pc.perFrame.lightDir.xyz);

  // everything in the rotated frame of the tree (metric scale), relative to the center of the sphere
  vec3 eye = instInverseRotate(inst, -center); // the camera
  vec3 toViewer = pc.shadowPass != 0u ? instInverseRotate(inst, L) : normalize(eye);
  vec3 cr, cu;
  frameBasis(toViewer, cr, cu);

  // the three views around the view direction, restricted to the upper hemisphere
  vec3 v = normalize(vec3(toViewer.x, max(toViewer.y, 0.0), toViewer.z) + vec3(0.0, 1e-4, 0.0));
  vec2 g = hemiOctEncode(v) * float(kImpostorFrames - 1u);
  vec2 cell = min(floor(g), vec2(float(kImpostorFrames - 2u)));
  vec2 f = g - cell;
  vec2 frames[3];
  if (f.x + f.y < 1.0) {
    frames = vec2[3](cell, cell + vec2(1.0, 0.0), cell + vec2(0.0, 1.0));
    v_Weights = vec3(1.0 - f.x - f.y, f.x, f.y);
  } else {
    frames = vec2[3](cell + vec2(1.0), cell + vec2(0.0, 1.0), cell + vec2(1.0, 0.0));
    v_Weights = vec3(f.x + f.y - 1.0, 1.0 - f.x, 1.0 - f.y);
  }
  if (pc.shadowPass != 0u) {
    // the shadow map: only the view closest to the sun (the sun does not move with the camera: no switching)
    uint k = v_Weights.x >= max(v_Weights.y, v_Weights.z) ? 0u : (v_Weights.y >= v_Weights.z ? 1u : 2u);
    frames[0] = frames[k];
    v_Weights = vec3(1.0, 0.0, 0.0);
  }
  // the card: the sphere (in radii), cut down to where the covered texels of the views can be seen (see the bounds below)
  vec2 lo = vec2(-1.0), hi = vec2(1.0);
  float e = length(eye) / R; // the distance of the camera, in radii
  if (pc.shadowPass != 0u || e > 2.0) {
    lo = vec2(1.0);
    hi = vec2(-1.0);
    for (int k = 0; k != 3; k++) {
      if (v_Weights[k] == 0.0)
        continue;
      uint frame = uint(frames[k].x) + uint(frames[k].y) * kImpostorFrames;
      vec4 b = pc.bounds.bounds[instProto(inst) * kImpostorFrames * kImpostorFrames + frame];
      vec3 d = hemiOctDecode(frames[k] / float(kImpostorFrames - 1u));
      vec3 fr, fu;
      frameBasis(d, fr, fu);
      if (pc.shadowPass != 0u) {
        // the sun: the box of the covered texels across the sphere (along the view), seen along the light
        vec3 mid = fr * (b.x + b.z - 1.0) + fu * (1.0 - b.y - b.w); // the image plane: x = 2u - 1 along fr, y = 1 - 2v along fu
        vec3 size = vec3(b.z - b.x, b.w - b.y, 1.0);                // half of the box, in radii
        vec2 extent = vec2(dot(abs(vec3(dot(fr, cr), dot(fu, cr), dot(d, cr))), size),
                           dot(abs(vec3(dot(fr, cu), dot(fu, cu), dot(d, cu))), size));
        lo = vec2(dot(mid, cr), dot(mid, cu)) - extent;
        hi = vec2(dot(mid, cr), dot(mid, cu)) + extent;
      } else {
        // the camera: the rays through the covered texels on the image plane of the view (the fragment shader looks every
        // view up there), where they cross the card; a few texels more for the coverage the mips spread out
        b = clamp(b + vec4(-4.0, -4.0, 4.0, 4.0) / float(kImpostorFrameRes), 0.0, 1.0);
        for (int j = 0; j != 4; j++) {
          vec3 q = fr * (2.0 * ((j & 1) != 0 ? b.z : b.x) - 1.0) + fu * (1.0 - 2.0 * ((j & 2) != 0 ? b.w : b.y));
          vec2 x = vec2(dot(q, cr), dot(q, cu)) * ((e - 1.0) / (e - dot(q, toViewer)));
          lo = min(lo, x);
          hi = max(hi, x);
        }
      }
    }
    lo = max(lo, -1.0);
    hi = max(min(hi, 1.0), lo);
  }
  vec2 corner = mix(lo, hi, vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1));
  vec3 card = (cr * corner.x + cu * corner.y + toViewer) * R;
  vec3 ray = pc.shadowPass != 0u ? -toViewer : normalize(card - eye);
  vec2 uv[3];
  for (int k = 0; k != 3; k++) {
    vec3 d = hemiOctDecode(frames[k] / float(kImpostorFrames - 1u));
    vec3 fr, fu;
    frameBasis(d, fr, fu);
    // where the view ray through this corner crosses the image plane of the view (through the center)
    vec3 x = card - ray * (dot(card, d) / min(dot(ray, d), -1e-3));
    uv[k] = vec2(dot(x, fr), -dot(x, fu)) / (2.0 * R) + 0.5;
  }
  v_UV01 = vec4(uv[0], uv[1]);
  v_UV2 = uv[2];
  uint n = kImpostorFrames;
  v_Frames = uvec4(uint(frames[0].x) + uint(frames[0].y) * n, uint(frames[1].x) + uint(frames[1].y) * n,
                   uint(frames[2].x) + uint(frames[2].y) * n, instSampleRotation(inst));
  v_Tex = proto.tex;
  v_Inst = vec4(inst.rot, inst.fade, float(inst.bits >> 24u) / 255.0);
  v_Radius = R;
  v_Center = vec4(center, uintBitsToFloat(proto.tex.w) / scale);
  v_SunFrame = impostorSunFrame(instInverseRotate(inst, L));
  // the maps of the landscape under the tree, once per tree instead of per pixel
  vec2 xz = inst.posScale.xz;
  v_Ground = vec3(landscapeMap(pc.perFrame.texHeight, pc.perFrame.texHeightFar, xz).r,
                  landscapeMap(pc.perFrame.texAttrib, pc.perFrame.texAttribFar, xz).g,
                  mix(0.3, 1.0, landscapeMap(pc.perFrame.texSkyVisibility, pc.perFrame.texSkyVisibilityFar, xz).r));
  v_Pos = center + instRotate(inst, card);
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(v_Pos, 1.0);
}
)";

// Impostor fragment shader: blends the premultiplied views, writes the depth of the baked surface and the coverage as a
// sample mask (the prefiltered opacity of the mips: no alpha test, so distant crowns do not flicker); lit like the leaves.
// SHADOW_PASS: an alpha test into the shadow map, with the depth of the surface seen from the sun.
const char* codeImpostorFS = R"(
layout (location=0) in vec4 v_UV01;
layout (location=1) in vec2 v_UV2;
layout (location=2) in vec3 v_Pos;
layout (location=3) flat in vec3 v_Weights;
layout (location=4) flat in uvec4 v_Frames;
layout (location=5) flat in uvec4 v_Tex;
layout (location=6) flat in vec4 v_Inst;
layout (location=7) flat in float v_Radius;
layout (location=8) flat in vec4 v_Center;
layout (location=9) flat in uint v_SunFrame;
layout (location=10) flat in vec3 v_Ground;
#ifdef SHADOW_PASS
layout (depth_greater) out float gl_FragDepth; // the card is in front of the tree (closer to the sun)
#else
layout (depth_less) out float gl_FragDepth;    // reversed-Z: the card is in front of the tree
layout (location=0) out vec4 out_FragColor;
#endif

%PER_FRAME%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  uvec2 inst;
  uvec2 protos;
  uint samp;
  uint shadowPass;
} pc;

%CONSTS%
#ifndef SHADOW_PASS
%SHADOW_FUNC%
%AERIAL_FUNC%
%COVERAGE_FUNC%
%CROWN_FUNC%
#endif

#ifdef COARSE
// a 2x2 fragment's derivatives span 2 pixels: the coverage from the texels of 1 pixel (a mip level up, the crowns would
// thin out into the dither; the other maps can take it)
const float kCoverageBias = -1.0;
#else
const float kCoverageBias = 0.0;
#endif

void main() {
  vec2 uv[3] = vec2[3](v_UV01.xy, v_UV01.zw, v_UV2);
  float border = 0.5 / float(kImpostorFrameRes);
  vec4 albedo = vec4(0.0);
  vec4 normal = vec4(0.0);
  vec3 depth = vec3(0.0);
  vec2 t0 = vec2(0.0);
#ifdef SHADOW_PASS
  {
    // one view (see the vertex shader): coverage and depth
    uint f = v_Frames.x;
    vec2 t = (vec2(f % kImpostorFrames, f / kImpostorFrames) + clamp(uv[0], border, 1.0 - border)) / float(kImpostorFrames);
    albedo.a = texture(nonuniformEXT(sampler2D(kTextures2D[v_Tex.x], kSamplers[pc.samp])), t).a;
    depth = texture(nonuniformEXT(sampler2D(kTextures2D[v_Tex.z], kSamplers[pc.samp])), t).xyz;
  }
#else
  for (int k = 0; k != 3; k++) {
    uint f = v_Frames[k];
    vec2 t = (vec2(f % kImpostorFrames, f / kImpostorFrames) + clamp(uv[k], border, 1.0 - border)) / float(kImpostorFrames);
    if (k == 0) t0 = t;
    float w = v_Weights[k] * (all(greaterThanEqual(uv[k], vec2(0.0))) && all(lessThanEqual(uv[k], vec2(1.0))) ? 1.0 : 0.0);
    albedo += w * texture(nonuniformEXT(sampler2D(kTextures2D[v_Tex.x], kSamplers[pc.samp])), t, kCoverageBias);
    normal += w * texture(nonuniformEXT(sampler2D(kTextures2D[v_Tex.y], kSamplers[pc.samp])), t);
    depth += w * texture(nonuniformEXT(sampler2D(kTextures2D[v_Tex.z], kSamplers[pc.samp])), t).xyz;
  }
#endif
  float coverage = albedo.a;
#ifndef SHADOW_PASS
  // magnified (close to the geometry range): sharp edges; minified: the prefiltered coverage
  float lod = textureQueryLod(nonuniformEXT(sampler2D(kTextures2D[v_Tex.x], kSamplers[pc.samp])), t0).y + kCoverageBias;
  float sharp = clamp((coverage - 0.5) / max(fwidth(coverage), 1e-4) + 0.5, 0.0, 1.0);
  float alpha = mix(coverage, sharp, clamp(-lod, 0.0, 1.0));
#endif

  // the surface: depth along the view ray, measured from the image plane through the center of the sphere
  float c = max(coverage, 1.0 / 255.0);
  float R = v_Radius;
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 ray = pc.shadowPass != 0u ? -L : normalize(v_Pos);
  vec3 X = v_Pos + ray * (R - (0.5 - depth.x / c) * 2.0 * R);
  vec4 clip = pc.perFrame.proj * pc.perFrame.view * vec4(X, 1.0);

#ifdef SHADOW_PASS
  // cross-fading with the geometry (v_Inst.z = its share): the shadow grows from the densest parts of the crown
  if (coverage < 0.5 + 0.5 * v_Inst.z)
    discard;
  gl_FragDepth = clip.z / clip.w;
#else
  float geometry = v_Inst.z;
  float to = geometry + (1.0 - geometry) * alpha * v_Inst.w;
#ifdef COARSE
  // a 2x2 fragment (the far buckets, see drawImpostors()): the samples of its pixels follow one another in the mask
  int mask = 0;
  for (int k = 0; k != 4; k++)
    mask |= coverageMask(gl_FragCoord.xy + vec2(k & 1, k >> 1) - 0.5, geometry, to, v_Frames.w) << (4 * k);
#else
  int mask = coverageMask(gl_FragCoord.xy, geometry, to, v_Frames.w);
#endif
  if (mask == 0)
    discard;
  gl_SampleMask[0] = mask;
  gl_FragDepth = clip.z / clip.w;

  vec3 base = clamp(albedo.rgb / c, 0.0, 1.0);
  vec3 n = normal.xyz / c * 2.0 - 1.0;
  vec3 N = normalize(vec3(v_Inst.x * n.x + v_Inst.y * n.z, n.y, -v_Inst.y * n.x + v_Inst.x * n.z) + vec3(0.0, 1e-4, 0.0));
  // a texel averages the leaves in it: the shorter their mean normal, the more ways they face (some of them lit from
  // behind while the mean faces the sun; their reflections spread out)
  float coherence = clamp(length(n), 0.0, 1.0);
  float spread = 1.0 - coherence;
  float ao = clamp(normal.w / c, 0.0, 1.0);
  float translucency = clamp(depth.y / c, 0.0, 1.0);
  float specWeight = clamp(depth.z / c, 0.0, 1.0); // as the geometry: no reflection off the undersides, little off needles
  vec3 V = -normalize(X);

  // the same lighting as the leaves (the bark does not transmit)
  float NdotL = dot(N, L);
  vec3 a = wetAlbedo(linearAlbedo(base), pc.perFrame.wetness, 0.1);
  float roughness = wetRoughness(0.65, pc.perFrame.wetness);
  vec3 aT = a * kLeafTransmission * translucency;
  // the other trees: the shadow map (tested beyond the crown's own sunlit leaves) up close, the canopy around further away
  float path;
  float self = crownSunlight(uvec4(v_Tex.x, v_Tex.z, v_SunFrame, 1u), vec4(v_Center.xyz, R), vec3(v_Inst.xy, v_Center.w), X, path);
  vec4 sc = pc.perFrame.light * vec4(X + L * (path + 0.15 * R), 1.0);
  float laiAbove = crownLaiAbove(4.0, v_Ground.y, (X.y - v_Center.y + R) / (2.0 * R));
  vec3 sunOpen = sunIrradiance(X + pc.perFrame.cameraPos.xyz) * canopySunlightMean(laiAbove);
  vec3 E = sunIrradiance(X + pc.perFrame.cameraPos.xyz) * self * shadow(sc, 0.5) * canopySunlight(laiAbove, shadowMapWeight(sc));
  float crownAO = ao;
  ao *= v_Ground.z * exp(-0.8 * laiAbove); // skyVisibility(), with the maps from the vertex shader
  vec3 sky = (skyIrradiance(N) * a + skyIrradiance(-N) * aT) * multiBounceAO(ao, a) + crownBounce(sunOpen, crownAO) * (a + aT);
  // the leaves of a texel face many ways: rougher than a single leaf, and the ones turned away from the sun transmit it
  // (as many as the spread of their normals shifts the cosine); their reflections cancel out as much as their normals do
  vec3 spec = E * specularGGX(N, V, L, roughness, 0.04) +
              skySpecular(N, V, roughness, 0.04, 1.0) * canopySpecularOcclusion(ao, reflect(-V, N));
  vec3 color = (E * (a * max(NdotL, 0.0) + leafTransmission(aT, NdotL - spread, L, V)) + sky +
                strikeIrradiance(X + pc.perFrame.cameraPos.xyz, N) * a) / PI + spec * specWeight * coherence;
  out_FragColor = vec4(outputRadiance(color, X + pc.perFrame.cameraPos.xyz), 1.0);
#endif
}
)";

// Impostor bounds: the texels of each baked view of a prototype with any coverage, one workgroup per view; the cards
// are drawn only over them (see codeImpostorVS)
const char* codeImpostorBoundsCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%
%CONSTS%

layout(std430, buffer_reference) writeonly buffer ImpostorBounds { vec4 bounds[]; };

layout(push_constant) uniform constants {
  ImpostorBounds bounds; // xy = the lowest uv, zw = the highest
  uint tex;              // the atlas of the albedo and coverage
  uint first;            // the bounds of its first view
} pc;

shared uvec4 sBounds[256];

void main() {
  uvec2 origin = gl_WorkGroupID.xy * kImpostorFrameRes;
  uvec4 b = uvec4(kImpostorFrameRes, kImpostorFrameRes, 0u, 0u); // the texels [xy, zw)
  for (uint y = gl_LocalInvocationID.y; y < kImpostorFrameRes; y += 16u)
    for (uint x = gl_LocalInvocationID.x; x < kImpostorFrameRes; x += 16u)
      if (texelFetch(kTextures2D[pc.tex], ivec2(origin + uvec2(x, y)), 0).a > 0.0)
        b = uvec4(min(b.xy, uvec2(x, y)), max(b.zw, uvec2(x, y) + 1u));
  uint i = gl_LocalInvocationIndex;
  sBounds[i] = b;
  barrier();
  for (uint n = 128u; n != 0u; n >>= 1u) {
    if (i < n)
      sBounds[i] = uvec4(min(sBounds[i].xy, sBounds[i + n].xy), max(sBounds[i].zw, sBounds[i + n].zw));
    barrier();
  }
  if (i == 0u) {
    // a texel more on every side (the bilinear filter); nothing covered: a point in the middle
    b = sBounds[0];
    vec4 uv = vec4(vec2(b.xy) - 1.0, vec2(b.zw) + 1.0) / float(kImpostorFrameRes);
    pc.bounds.bounds[pc.first + gl_WorkGroupID.x + gl_WorkGroupID.y * kImpostorFrames] =
        b.x < b.z ? clamp(uv, 0.0, 1.0) : vec4(0.5);
  }
}
)";

// Shared GLSL: occlusion culling against the previous frame's depth (see codeHiZCompute) (injected as %OCCLUSION_FUNC%)
const char* codeOcclusionFunc = R"(
layout(std430, buffer_reference) readonly buffer HiZ { float depth[]; };
layout(std430, buffer_reference) readonly buffer Occlusion {
  mat4 prevViewProj; // the previous frame: its camera-relative world -> clip
  vec4 cameraDelta;  // xyz = the camera position - the previous one
  uvec4 screen;      // xy = the previous frame's size in pixels, z = levels of the pyramid, w = 1: culling on
  HiZ hiz;
};

// occlusion culling (Hi-Z, Greene et al. 1993): a box (camera-relative) behind the farthest depth of the previous frame
// over its footprint there is hidden. Reprojected into the previous frame; anything partly off its screen or behind its
// camera is visible (the culling only ever keeps what it is not sure of)
bool boxOccluded(Occlusion occ, vec3 bmin, vec3 bmax) {
  if (occ.screen.w == 0u)
    return false;
  vec2 lo = vec2(1e9), hi = vec2(-1e9);
  float nearest = 0.0; // reversed-Z: the nearest corner has the greatest depth
  for (int i = 0; i != 8; i++) {
    vec3 corner = vec3((i & 1) != 0 ? bmax.x : bmin.x, (i & 2) != 0 ? bmax.y : bmin.y, (i & 4) != 0 ? bmax.z : bmin.z);
    vec4 clip = occ.prevViewProj * vec4(corner + occ.cameraDelta.xyz, 1.0);
    if (clip.w <= 0.0)
      return false;
    vec3 ndc = clip.xyz / clip.w;
    lo = min(lo, ndc.xy);
    hi = max(hi, ndc.xy);
    nearest = max(nearest, ndc.z);
  }
  if (any(lessThan(lo, vec2(-1.0))) || any(greaterThan(hi, vec2(1.0))))
    return false;
  // the footprint in pixels (v down), at the level where it spans at most 2x2 texels (a texel of level l covers 2^(l+1))
  vec2 size = vec2(occ.screen.xy);
  vec2 p0 = vec2(lo.x * 0.5 + 0.5, 0.5 - hi.y * 0.5) * size;
  vec2 p1 = vec2(hi.x * 0.5 + 0.5, 0.5 - lo.y * 0.5) * size;
  float extent = max(max(p1.x - p0.x, p1.y - p0.y), 1.0);
  uint level = min(uint(max(ceil(log2(extent)) - 1.0, 0.0)), occ.screen.z - 1u);
  uvec2 dim = (occ.screen.xy + 1u) / 2u;
  uint offset = 0u;
  for (uint l = 0u; l != level; l++) {
    offset += dim.x * dim.y;
    dim = (dim + 1u) / 2u;
  }
  float texel = float(2u << level);
  uvec2 t0 = min(uvec2(p0 / texel), dim - 1u);
  uvec2 t1 = min(uvec2(p1 / texel), dim - 1u);
  float farthest = 1.0;
  for (uint y = t0.y; y <= t1.y; y++)
    for (uint x = t0.x; x <= t1.x; x++)
      farthest = min(farthest, occ.hiz.depth[offset + y * dim.x + x]);
  return nearest < farthest;
}

// sphere swept along dir against the side and near planes of a camera-relative clip matrix (each plane on its own:
// conservative); a zero matrix culls nothing
bool sweptSphereVisible(mat4 m, vec3 c, float r, vec3 dir) {
  vec4 r0 = vec4(m[0][0], m[1][0], m[2][0], m[3][0]);
  vec4 r1 = vec4(m[0][1], m[1][1], m[2][1], m[3][1]);
  vec4 r2 = vec4(m[0][2], m[1][2], m[2][2], m[3][2]);
  vec4 r3 = vec4(m[0][3], m[1][3], m[2][3], m[3][3]);
  vec4 planes[5] = vec4[5](r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2);
  for (int i = 0; i != 5; i++) {
    float d = dot(planes[i].xyz, c) + planes[i].w;
    if (max(d, d + dot(planes[i].xyz, dir)) < -r * length(planes[i].xyz))
      return false;
  }
  return true;
}

bool sphereVisible(mat4 m, vec3 c, float r) {
  return sweptSphereVisible(m, c, r, vec3(0.0));
}

// a camera-relative box swept along dir, as sweptSphereVisible(): it is visible if anything inside it is
bool sweptBoxVisible(mat4 m, vec3 bmin, vec3 bmax, vec3 dir) {
  vec4 r0 = vec4(m[0][0], m[1][0], m[2][0], m[3][0]);
  vec4 r1 = vec4(m[0][1], m[1][1], m[2][1], m[3][1]);
  vec4 r2 = vec4(m[0][2], m[1][2], m[2][2], m[3][2]);
  vec4 r3 = vec4(m[0][3], m[1][3], m[2][3], m[3][3]);
  vec4 planes[5] = vec4[5](r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2);
  for (int i = 0; i != 5; i++) {
    float d = dot(planes[i].xyz, mix(bmin, bmax, step(0.0, planes[i].xyz))) + planes[i].w;
    if (max(d, d + dot(planes[i].xyz, dir)) < 0.0)
      return false;
  }
  return true;
}

// a shadow caster whose shadow can fall into the view of m: the sphere swept away from the sun down to the shadow floor
bool shadowVisible(PerFrame pf, mat4 m, vec3 c, float r) {
  vec3 L = normalize(pf.lightDir.xyz);
  return sweptSphereVisible(m, c, r, -L * min(max(c.y + r - pf.shadowFloor, 0.0) / max(L.y, 0.02), 2000.0));
}
)";

// Forest scattering: one candidate tree per cell of a jittered grid around the camera, kept by the canopy cover (plus young
// trees along the forest edges and a few solitary trees in the meadows); species and size from the ecology. Every tree is
// sorted into the lists it is drawn from: geometry (per prototype and distance bucket) or impostors, and the shadow casters.
// Nothing switches abruptly: the geometry cross-fades into the impostors, and the impostors fade out at the far end.
const char* codeForestCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%

%PER_FRAME%
%TREE_COMMON%

layout(std430, buffer_reference) writeonly buffer TreeInstancesRW { TreeInstance instances[]; };
layout(std430, buffer_reference) buffer ForestCounters { uint count[]; };
layout(std430, buffer_reference) readonly buffer HeightBounds { vec2 minMax[]; };
%OCCLUSION_FUNC%

layout(push_constant) uniform constants {
  PerFrame perFrame;
  TreeInstancesRW inst;
  ForestCounters counters;
  ForestProtos protos;
  Occlusion occlusion;
  HeightBounds heights; // the terrain's (min, max) height of every node of a level of its quadtree (kForestBoundsNode)
  ivec2 cellOrigin;
  uint gridSize;
  float density;
  float leafLodDist;  // the distance buckets of the geometry trees (see kLodBuckets)
  float nearRange;    // the geometry trees end here
  float fadeBand;     // cross-fade between the geometry and the impostors before nearRange
  float farRange;     // the impostors end here, fading out over the last quarter
  float shadowSwitch; // shadow casters: geometry closer than this, impostors further away
  float blockPad;     // how far a tree reaches from its cell and from the ground: the largest one
  uint farCasters;    // the far cascade's cache is redrawn: its casters are wanted
} pc;

shared bool sBlockVisible;

%CONSTS%

// the camera's impostors of a distance bucket (see kImpostorBuckets): the first two hold kMaxImpostors >> 7 each, every
// next one twice as many, the last one half of them all
uint impostorBucketSize(uint b) {
  return kMaxImpostors >> (kImpostorBuckets - max(b, 1u));
}

uint impostorBucketFirst(uint b) {
  return b == 0u ? 0u : impostorBucketSize(b);
}
%HASH_FUNC%
%TERRAIN_FUNC%

vec2 rand2(uvec2 h) {
  return vec2(h >> 8u) * (1.0 / 16777216.0);
}

vec3 shadowFarCoords(vec3 s) {
  return s * pc.perFrame.shadowFarScale.xyz + pc.perFrame.shadowFarOffset.xyz;
}

// Whether any tree of the block of cells from cell0 can be kept (see main()): the box around them all (the terrain's
// height range under it) in the view, or casting a shadow into it from the near shadow box, or in the far cascade. As the
// tests of the trees, but of the box: it holds their bounding spheres. (Most of the blocks out of the view are in the far
// cascade: they are scattered only when its cache is redrawn)
bool blockVisible(ivec2 cell0) {
  vec3 cam = pc.perFrame.cameraPos.xyz;
  vec2 lo = vec2(cell0) * kForestCell;
  vec2 hi = vec2(cell0 + int(kForestBlock)) * kForestCell;
  if (distance(clamp(cam.xz, lo, hi), cam.xz) > pc.farRange)
    return false;
  lo -= pc.blockPad;
  hi += pc.blockPad;
  ivec2 n0 = clamp(ivec2(floor((lo + kFarHalf) / kForestBoundsNode)), ivec2(0), ivec2(kForestBoundsDim - 1u));
  ivec2 n1 = clamp(ivec2(floor((hi + kFarHalf) / kForestBoundsNode)), ivec2(0), ivec2(kForestBoundsDim - 1u));
  vec2 range = vec2(1e30, -1e30);
  for (int y = n0.y; y <= n1.y; y++)
    for (int x = n0.x; x <= n1.x; x++) {
      vec2 mm = pc.heights.minMax[uint(y) * kForestBoundsDim + uint(x)];
      range = vec2(min(range.x, mm.x), max(range.y, mm.y));
    }
  vec3 bmin = vec3(lo.x, range.x - pc.blockPad, lo.y) - cam;
  vec3 bmax = vec3(hi.x, range.y + pc.blockPad, hi.y) - cam;
  mat4 viewProj = pc.perFrame.proj * pc.perFrame.view;
  if (sweptBoxVisible(viewProj, bmin, bmax, vec3(0.0)))
    return true;
  // the shadow maps are orthographic: the box's corners bound it in both
  vec2 sMin = vec2(1e30), sMax = vec2(-1e30), fMin = vec2(1e30), fMax = vec2(-1e30);
  for (int i = 0; i != 8; i++) {
    vec3 c = vec3((i & 1) != 0 ? bmax.x : bmin.x, (i & 2) != 0 ? bmax.y : bmin.y, (i & 4) != 0 ? bmax.z : bmin.z);
    vec4 sh = pc.perFrame.light * vec4(c, 1.0);
    vec3 shf = shadowFarCoords(sh.xyz / sh.w);
    sMin = min(sMin, sh.xy);
    sMax = max(sMax, sh.xy);
    fMin = min(fMin, shf.xy);
    fMax = max(fMax, shf.xy);
  }
  bool isInFar = all(lessThan(fMin, vec2(1.0))) && all(greaterThan(fMax, vec2(0.0)));
  if (isInFar && pc.farCasters != 0u)
    return true;
  bool isInNear = all(lessThan(sMin, vec2(1.0))) && all(greaterThan(sMax, vec2(0.0)));
  // as shadowVisible(), swept as far as its highest point is swept
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 sweep = -L * min(max(bmax.y - pc.perFrame.shadowFloor, 0.0) / max(L.y, 0.02), 2000.0);
  return isInNear && sweptBoxVisible(viewProj, bmin, bmax, sweep);
}

// d: distance to the nearest point of the bounding sphere, where the leaf LOD keeps the most leaves
void pushGeometry(uint list, uint proto, float d, TreeInstance inst) {
  // the leaf LOD keeps (leafLodDist / d)^kLeafLodPower: bucket b where it keeps 2^-b .. 2^-(b+1)
  uint bucket = d > pc.leafLodDist ? min(uint(kLeafLodPower * log2(d / pc.leafLodDist)), kLodBuckets - 1u) : 0u;
  uint slot = (list * kNumForestProtos + proto) * kLodBuckets + bucket;
  uint i = atomicAdd(pc.counters.count[slot], 1u);
  if (i < kMaxNearTrees)
    pc.inst.instances[slot * kMaxNearTrees + i] = inst;
}

void main() {
  // most of the blocks are behind the camera and out of the shadow maps: their trees are not scattered at all
  if (gl_LocalInvocationIndex == 0u)
    sBlockVisible = blockVisible(pc.cellOrigin + ivec2(gl_WorkGroupID.xy * kForestBlock));
  barrier();
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  if (!sBlockVisible || id.x >= int(pc.gridSize) || id.y >= int(pc.gridSize))
    return;
  ivec2 cell = pc.cellOrigin + id;
  uvec2 h0 = pcg2d(uvec2(cell) * uvec2(1597334677u, 3812015801u) + uvec2(0x9e3779b9u, 0x7f4a7c15u));
  uvec2 h1 = pcg2d(h0 ^ uvec2(0x85ebca6bu, 0xc2b2ae35u));
  uvec2 h2 = pcg2d(h1 ^ uvec2(0x27d4eb2fu, 0x165667b1u));
  vec2 r0 = rand2(h0);
  vec2 r1 = rand2(h1);
  vec2 r2 = rand2(h2);

  vec2 p = (vec2(cell) + 0.1 + 0.8 * r0) * kForestCell;
  vec3 cam = pc.perFrame.cameraPos.xyz;
  float dHoriz = distance(p, cam.xz);
  if (dHoriz > pc.farRange || max(abs(p.x), abs(p.y)) > kFarHalf - 1024.0)
    return;
  vec4 attr = terrainAttrib(p, kForestCell);
  float canopy = attr.g;
  // trees follow the canopy cover; along the edges a mantle of young trees; a few big solitary broadleaves stand in the
  // meadows where trees would grow (about 20 per square kilometer)
  float edge = 4.0 * canopy * (1.0 - canopy);
  vec4 eco = terrainEco(p, kForestCell);
  float pTree = canopy * pc.density;
  float pYoung = 0.45 * edge * smoothstep(0.08, 0.25, canopy); // (the mantle: along the forest's edge, not out in the meadow)
  // bushes: the decoration between the grass and the trees (the sparse, far-reaching level of Battlefield 3's terrain
  // decoration, Widmark 2012): in clumps, along the forest edges (the forest spreading) and over the pastures above the
  // valley floor and on its slopes; the flat valley meadows stay open. Present at every distance: nothing pops in
  float h = terrainHeight(p, 1.0);
  float tanSlope = attr.a * 4.0;
  float clumps = smoothstep(-0.2, 0.8, noised(p * 0.012 + vec2(41.0, 9.0)).x + 0.6 * noised(p * 0.05 + vec2(3.0, 17.0)).x);
  // (the trees are the far-reaching level: wood pastures on the slopes above the valley, with groups of trees that still
  // show kilometers away where a bush is smaller than a pixel)
  float pSolitary = (0.0012 * smoothstep(0.6, 0.85, eco.b) + 0.007 * clumps * smoothstep(80.0, 400.0, h) *
                     (1.0 - smoothstep(1700.0, 2000.0, h))) * (1.0 - canopy);
  float pBush = (0.04 + 0.35 * edge * (1.0 - canopy) + 0.1 * smoothstep(80.0, 400.0, h) + 0.1 * smoothstep(0.1, 0.4, tanSlope)) *
                clumps * (1.0 - smoothstep(0.5, 0.9, canopy)) * (1.0 - smoothstep(1900.0, 2300.0, h)) *
                (1.0 - smoothstep(0.6, 1.0, tanSlope)); // (not on the rock)
  if (r1.x >= pTree + pYoung + pSolitary + pBush)
    return;
  bool young = r1.x >= pTree && r1.x < pTree + pYoung;
  bool solitary = r1.x >= pTree + pYoung && r1.x < pTree + pYoung + pSolitary;
  bool bush = r1.x >= pTree + pYoung + pSolitary;
  if (bush && canopy < 0.2 && fract(r1.y * 31.7 + r0.y * 7.9) < 0.015) { // one in 70 out in the open grew into a tree
    bush = false;
    solitary = true;
  }
  // a mature tree out in the open (alone, or one of a few scattered over a meadow) grows into an open-grown giant; one
  // in three: they keep their distance (a giant's crown is 20-30 meters across)
  if (!young && !bush && !solitary && canopy < 0.2) {
    if (fract(r1.y * 23.3 + r0.x * 11.1) > 0.35)
      return;
    solitary = true;
  }

  float wet = eco.r;
  uint proto;
  if (solitary && r2.y >= 0.1 * eco.g) {
    proto = kNumForestProtos - kNumGiants + min(uint(fract(r2.x * 7.31) * float(kNumGiants)), kNumGiants - 1u); // a giant
  } else if (r2.y < eco.g * (young ? 0.6 : (solitary ? 1.0 : (bush ? 0.15 + 0.6 * smoothstep(1300.0, 1800.0, h) : 1.0)))) {
    proto = min(uint(r2.x * 3.0), 2u); // spruces
  } else {
    // broadleaves: birch is the pioneer (edges, young stands, wet ground, high up), oak likes the dry lowlands, maple
    // the moist ones; one species dominates each stand
    vec3 w = vec3(0.3 + 1.2 * edge + (young ? 1.0 : 0.0) + 0.8 * smoothstep(0.6, 0.9, wet) + smoothstep(900.0, 1500.0, h),
                  (0.4 + wet) * (1.0 - smoothstep(900.0, 1300.0, h)),
                  (1.2 - wet) * (1.0 - smoothstep(600.0, 1100.0, h)));
    uint dominant = min(uint(eco.a * 3.0), 2u);
    w[dominant] *= 4.0;
    if (bush) { // the rounder, denser crowns (a birch's narrow crown on its long trunk reads as a small tree, not a bush)
      w.yz += 1.0;
      w.x *= 0.05;
    }
    float pick = fract(r2.x * 7.31) * (w.x + w.y + w.z);
    uint species = pick < w.x ? 0u : (pick < w.x + w.y ? 1u : 2u);
    proto = 3u + 2u * species + (fract(r2.x * 17.9) < 0.5 ? 0u : 1u);
  }
  // size: vigour of the site, smaller trees towards the edges; young trees are a fraction of it
  float rnd = fract(r1.y * 13.7 + r0.x * 3.1);
  float scale = eco.b * (young ? 0.3 + 0.2 * rnd : (0.8 + 0.4 * rnd) * mix(0.75, 1.0, smoothstep(0.3, 0.9, canopy)));
  if (!young && !bush) // the fewer the neighbors, the wider and taller a tree grows
    scale *= mix(1.0, 1.3, 1.0 - smoothstep(0.2, 0.6, canopy));
  if (solitary) // the giants of the meadows, centuries old (their own prototypes; a lone spruce grows big as well)
    scale = max(eco.b, 0.85) * (proto < 3u ? 1.5 + 0.3 * rnd : 0.9 + 0.25 * rnd);
  scale = bush ? mix(0.15, 0.35, rnd * rnd) : max(scale, 0.2);
  float angle = fract(r1.y * 3.71 + r0.y * 5.3) * 6.2831853;
  uint variant = (h2.x >> 4u) % kAnimVariants;
  uint rotation = (h2.y >> 7u) & 3u;
  float opacity = 1.0 - smoothstep(0.75 * pc.farRange, pc.farRange, dHoriz);

  TreeInstance inst;
  // (a bush: the crown half sunk into the ground, the stems below it are hidden in the grass and the crown's own shade)
  ForestProto fp = pc.protos.protos[proto];
  float sink = bush ? max(fp.sphere.y - 0.2 * fp.sphere.w, 0.0) * scale : 0.3 * scale;
  inst.posScale = vec4(p.x, h - sink, p.y, scale);
  inst.rot = vec2(cos(angle), sin(angle));
  inst.fade = 1.0;
  inst.bits = proto | (variant << 8u) | (rotation << 16u) | (uint(opacity * 255.0 + 0.5) << 24u);

  vec3 center = instTransform(inst, fp.sphere.xyz) - cam;
  float R = fp.sphere.w * scale;
  float d = length(center);

  // shadow casters inside the shadow box: the geometry up close, the impostors further away
  vec4 sh = pc.perFrame.light * vec4(center, 1.0);
  float rs = R * length(vec3(pc.perFrame.light[0][0], pc.perFrame.light[1][0], pc.perFrame.light[2][0]));
  // (cross-fading in a band: the geometry drops leaves and segments, the impostor grows from its densest parts); only
  // those whose shadows can fall into the view
  if (sh.x > -rs && sh.x < 1.0 + rs && sh.y > -rs && sh.y < 1.0 + rs &&
      shadowVisible(pc.perFrame, pc.perFrame.proj * pc.perFrame.view, center, R)) {
    float geometry = 1.0 - smoothstep(pc.shadowSwitch - 0.5 * pc.fadeBand, pc.shadowSwitch + 0.5 * pc.fadeBand, d);
    if (geometry > 0.0) {
      inst.fade = -geometry;
      pushGeometry(1u, proto, d - R, inst);
    }
    if (geometry < 1.0) {
      inst.fade = geometry;
      uint i = atomicAdd(pc.counters.count[kNearSlots + 1u], 1u);
      if (i < kMaxShadowImpostors)
        pc.inst.instances[kShadowImpostorBase + i] = inst;
    }
  }

  // the far cascade: every tree in it as an impostor (when its cache is redrawn)
  vec3 shf = shadowFarCoords(sh.xyz / sh.w);
  float rsf = rs * pc.perFrame.shadowFarScale.x;
  if (pc.farCasters != 0u && shf.x > -rsf && shf.x < 1.0 + rsf && shf.y > -rsf && shf.y < 1.0 + rsf) {
    inst.fade = 0.0;
    uint i = atomicAdd(pc.counters.count[kNearSlots + 2u], 1u);
    if (i < kMaxFarShadowImpostors)
      pc.inst.instances[kFarShadowImpostorBase + i] = inst;
  }

  if (!sphereVisible(pc.perFrame.proj * pc.perFrame.view, center, R))
    return;
  bool occluded = boxOccluded(pc.occlusion, center - R, center + R);
  // geometry up close, cross-fading into the impostor
  inst.fade = 1.0 - smoothstep(pc.nearRange - pc.fadeBand, pc.nearRange, d);
  if (inst.fade > 0.0) {
    if (occluded)
      atomicAdd(pc.counters.count[kNearSlots + 3u], 1u);
    else
      pushGeometry(0u, proto, d - R, inst);
  }
  if (inst.fade < 1.0 && opacity > 0.0) {
    if (occluded) {
      atomicAdd(pc.counters.count[kNearSlots + 4u], 1u);
    } else {
      atomicAdd(pc.counters.count[kNearSlots], 1u);
      uint bucket = min(uint(max(log2(d / 100.0), 0.0) * 1.5), kImpostorBuckets - 1u);
      uint i = atomicAdd(pc.counters.count[kNearSlots + 5u + bucket], 1u);
      if (i < impostorBucketSize(bucket))
        pc.inst.instances[kImpostorBase + impostorBucketFirst(bucket) + i] = inst;
    }
  }
}
)";

// Builds the indirect draws of the forest from the counters
const char* codeForestIndirectCompute = R"(
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

%TREE_COMMON%

layout(std430, buffer_reference) readonly buffer ForestCounters { uint count[]; };
// 4 words per command: VkDrawMeshTasksIndirectCommandEXT for the stems and the leaves (a task shader thread per segment
// or leaf cluster of every tree), then the number of trees (see treesInDraw()); VkDrawIndirectCommand for the impostors
layout(std430, buffer_reference) writeonly buffer IndirectDraws { uvec4 cmds[]; };

layout(push_constant) uniform constants {
  ForestCounters counters;
  TreeDraws draws;
  IndirectDraws cmds;
} pc;

%CONSTS%

// the camera's impostors of a distance bucket (see kImpostorBuckets): the first two hold kMaxImpostors >> 7 each, every
// next one twice as many, the last one half of them all
uint impostorBucketSize(uint b) {
  return kMaxImpostors >> (kImpostorBuckets - max(b, 1u));
}

uint impostorBucketFirst(uint b) {
  return b == 0u ? 0u : impostorBucketSize(b);
}

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < kForestDraws) {
    // i = ((list * kTreeDrawLevels + level) * kLodBuckets + bucket) * kNumForestProtos + proto
    uint proto = i % kNumForestProtos;
    uint bucket = (i / kNumForestProtos) % kLodBuckets;
    uint list = i / (kNumForestProtos * kLodBuckets * kTreeDrawLevels);
    uint slot = (list * kNumForestProtos + proto) * kLodBuckets + bucket;
    uint n = min(pc.counters.count[slot], kMaxNearTrees);
    uint count = pc.draws.draws[i].count;
    pc.cmds.cmds[i] = uvec4((n * count + kTreeTaskSize - 1u) / kTreeTaskSize, 1u, 1u, n);
  } else if (i == kForestDraws) {
    pc.cmds.cmds[i] = uvec4(4u, min(pc.counters.count[kNearSlots], kMaxImpostors), 0u, kImpostorBase);
  } else if (i == kForestDraws + 1u) {
    pc.cmds.cmds[i] = uvec4(4u, min(pc.counters.count[kNearSlots + 1u], kMaxShadowImpostors), 0u, kShadowImpostorBase);
  } else if (i == kForestDraws + 2u) {
    pc.cmds.cmds[i] = uvec4(4u, min(pc.counters.count[kNearSlots + 2u], kMaxFarShadowImpostors), 0u, kFarShadowImpostorBase);
  } else if (i < kForestDraws + 3u + kImpostorBuckets) {
    uint b = i - kForestDraws - 3u;
    pc.cmds.cmds[i] = uvec4(4u, min(pc.counters.count[kNearSlots + 5u + b], impostorBucketSize(b)), 0u,
                            kImpostorBase + impostorBucketFirst(b));
  }
}
)";

// Hi-Z: the depth of a frame (reversed-Z, the farthest sample of each pixel) in a pyramid of farthest depths, for the
// occlusion culling of the next frame (see boxOccluded()). Level 0 is at half the resolution, each texel the farthest
// of the 2x2 below it (rounded up: the last row and column take the edge twice); the levels follow each other in a buffer
const char* codeHiZCompute = R"(
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

%BINDLESS%

layout(std430, buffer_reference) buffer HiZ { float depth[]; };

layout(push_constant) uniform constants {
  HiZ hiz;
  uvec2 srcSize;
  uvec2 dstSize;
  uint srcOffset; // ~0u: the depth texture
  uint dstOffset;
  uint texDepth;
  uint samp;
} pc;

void main() {
  uvec2 xy = gl_GlobalInvocationID.xy;
  if (any(greaterThanEqual(xy, pc.dstSize)))
    return;
  float farthest = 1.0;
  for (uint j = 0u; j != 2u; j++)
    for (uint i = 0u; i != 2u; i++) {
      uvec2 s = min(xy * 2u + uvec2(i, j), pc.srcSize - 1u);
      float d = pc.srcOffset == ~0u
                    ? texelFetch(nonuniformEXT(sampler2D(kTextures2D[pc.texDepth], kSamplers[pc.samp])), ivec2(s), 0).r
                    : pc.hiz.depth[pc.srcOffset + s.y * pc.srcSize.x + s.x];
      farthest = min(farthest, d);
    }
  pc.hiz.depth[pc.dstOffset + xy.y * pc.dstSize.x + xy.x] = farthest;
}
)";

// clang-format on

// mirrors %GRASS_PC%
struct GrassPushConstants {
  uint64_t perFrame;
  uint64_t counters;
  glm::ivec2 tileOrigin;
  uint32_t gridSize;
  uint32_t counterSlot;
  float tileSize;
  float density;
  float bladesPerPixel;
  float range;
  vec2 lodDist;
  float maxWidening;
  float pixelAngle;
  uint64_t camera;
  uint64_t occlusion;
  glm::ivec2 fieldOrigin;
  uint32_t texField;
  float baseDensity;
};

struct PerFrame {
  mat4 proj;
  mat4 view;
  mat4 light;
  mat4 invViewProj;
  vec4 cameraPos;
  vec4 lightDir;
  vec4 viewport;
  vec4 shadowFarScale;
  vec4 shadowFarOffset;
  vec4 shadowFarFade;
  mat4 casterView;
  float time;
  uint32_t windTex;
  uint32_t windSamp;
  uint32_t texShadow;
  uint32_t sampShadow;
  uint32_t texSSAO;
  uint32_t sampSSAO;
  float season;
  float snow;
  float leafLodDist;
  uint32_t texHeight;
  uint32_t texAttrib;
  uint32_t texHeightFar;
  uint32_t texAttribFar;
  uint32_t texEco;
  uint32_t texEcoFar;
  uint32_t sampTerrain;
  float terrainLodBase;
  float snowLine;
  uint32_t texTransmittance;
  uint32_t texSkyView;
  uint32_t texAerial;
  uint32_t sampAtmosphere;
  float aerialScale;
  uint32_t texTerrainShadow;
  uint32_t texTerrainShadowFar;
  uint32_t texSkyVisibility;
  uint32_t texSkyVisibilityFar;
  uint32_t texAerialTransmittance;
  uint32_t texSkyShadow;
  uint64_t skyLight;
  uint64_t clouds;
  uint64_t forestProtos;
  uint32_t sampImpostor;
  uint32_t texShadowFar;
  float shadowFloor;
  uint32_t texLeafAtlas;
  float rain;
  float wetness;
  float puddles;
  float soaked;
  mat4 prevViewProj;
  uint32_t texSceneDepth;
  uint32_t texSceneColor;
  uint32_t sampScene;
  uint32_t texShafts;
};
static_assert(sizeof(PerFrame) == 6 * 64 + 6 * 16 + 40 * 4 + 32);

// mirrors Clouds in codeCloudParams
struct CloudParams {
  vec4 layer;
  vec4 wind;
  vec4 shadow;
  vec4 cirrus;
  uint32_t texShape, texDetail, sampRepeat, texShadow, texCloud, texCloudDepth, sampClamp, texPanorama;
  float overcast;
  uint32_t pad[3];
  vec4 flash;
  vec4 strike;
};
static_assert(sizeof(CloudParams) == 144);
// the impostor bake keeps an array of them: buffer references need 16-byte alignment
constexpr size_t kBakeViewStride = (sizeof(PerFrame) + 15) & ~size_t(15);

// GLSL constants shared by the shaders (injected as %CONSTS%); the floats round-trip exactly
// coarseRates: the primitives choose their shading rates (COARSE_RATES)
static std::string makeShaderConstants(bool coarseRates) {
  std::string s = "#ifndef CONSTS_GLSL\n#define CONSTS_GLSL\n";
  if (coarseRates)
    s += "#define COARSE_RATES\n";
  auto addUint = [&s](const char* name, uint32_t value) {
    s += std::string("const uint ") + name + " = " + std::to_string(value) + "u;\n";
  };
  auto addFloat = [&s](const char* name, float value) {
    char buf[64];
    snprintf(buf, sizeof(buf), "const float %s = %.9g;\n", name, value);
    s += buf;
    if (!strpbrk(strchr(buf, '='), ".e"))
      s.insert(s.size() - 2, ".0");
  };
  addFloat("kWorldHalf", kWorldHalf);
  addFloat("kFarHalf", kFarHalf);
  addUint("kHeightmapSize", kHeightmapSize);
  addUint("kFarHeightmapSize", kFarHeightmapSize);
  addFloat("kNearTexel", 2.0f * kWorldHalf / kHeightmapSize);
  addFloat("kFarTexel", 2.0f * kFarHalf / kFarHeightmapSize);
  addFloat("kTerrainBlendWidth", kTerrainBlendWidth);
  s += "const int kPatchQuads = " + std::to_string(kPatchQuads) + ";\n";
  addFloat("kLeafNodeSize", kLeafNodeSize);
  addFloat("kAerialMaxKm", kAerialMaxKm);
  addUint("kAerialLutSize", kAerialLutSize);
  addUint("kBloomLevels", kBloomLevels);
  addUint("kNumForestProtos", kNumForestProtos);
  addUint("kNumGiants", kNumGiants);
  addUint("kAnimVariants", kAnimVariants);
  addUint("kAnimSlots", kAnimSlots);
  addUint("kLodBuckets", kLodBuckets);
  addUint("kFarBucket", kFarBucket);
  addFloat("kLeafKeepMin", kLeafKeepMin);
  addFloat("kLeafLodPower", kLeafLodPower);
  addUint("kLeafAtlasTile", kLeafAtlasTile);
  addUint("kLeafAtlasPad", kLeafAtlasPad);
  addUint("kLeafAtlasShapes", kLeafAtlasShapes);
  addUint("kTreeLists", kTreeLists);
  addUint("kTreeDrawLevels", kTreeDrawLevels);
  addUint("kMaxStemLevels", kMaxStemLevels);
  addUint("kMaxNearTrees", kMaxNearTrees);
  addUint("kNearSlots", kNearSlots);
  addUint("kImpostorBase", kImpostorBase);
  addUint("kMaxImpostors", kMaxImpostors);
  addUint("kImpostorBuckets", kImpostorBuckets);
  addUint("kShadowImpostorBase", kShadowImpostorBase);
  addUint("kMaxShadowImpostors", kMaxShadowImpostors);
  addUint("kFarShadowImpostorBase", kFarShadowImpostorBase);
  addUint("kMaxFarShadowImpostors", kMaxFarShadowImpostors);
  addUint("kForestDraws", kForestDraws);
  addUint("kTreeTaskSize", kTreeTaskSize);
  addFloat("kForestCell", kForestCell);
  addUint("kForestBlock", kForestBlock);
  addFloat("kForestBoundsNode", kLeafNodeSize * float(1u << kForestBoundsLevel));
  addUint("kForestBoundsDim", (1u << (kTerrainLevels - 1)) >> kForestBoundsLevel);
  addUint("kImpostorFrames", kImpostorFrames);
  addFloat("kCoarseGrassDist", kCoarseGrassDist);
  addUint("kGrassField", kGrassField);
  addFloat("kGrassFieldCell", kGrassFieldCell);
  addFloat("kCoarseTerrainDist", kCoarseTerrainDist);
  addUint("kImpostorFrameRes", kImpostorFrameRes);
  return s + "#endif\n";
}

// CPU mirror of the GLSL hash and value noise in codeHashFunc (bit-exact hashes)
static uint32_t pcg2dX(int32_t ix, int32_t iy) {
  uint32_t x = (uint32_t)ix * 1664525u + 1013904223u;
  uint32_t y = (uint32_t)iy * 1664525u + 1013904223u;
  x += y * 1664525u;
  y += x * 1664525u;
  x ^= x >> 16u;
  y ^= y >> 16u;
  x += y * 1664525u;
  y += x * 1664525u;
  x ^= x >> 16u;
  return x;
}

static float hashCell(int32_t ix, int32_t iy) {
  return float(pcg2dX(ix, iy) >> 8u) * (1.0f / 16777216.0f);
}

static float valueNoise(float px, float py) {
  const float flx = floorf(px), fly = floorf(py);
  const int32_t ix = (int32_t)flx, iy = (int32_t)fly;
  const float fx = px - flx, fy = py - fly;
  const float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
  const float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
  const float a = hashCell(ix, iy), b = hashCell(ix + 1, iy), c = hashCell(ix, iy + 1), d = hashCell(ix + 1, iy + 1);
  return 2.0f * (a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy) - 1.0f;
}

// CPU mirror of terrainDetail() in codeTerrainFunc
static float terrainDetailCPU(float x, float z, float spacing) {
  float h = 0.0f;
  float lambda = 16.0f;
  float amp = 0.25f;
  for (int i = 0; i != 3; i++) {
    const float w = 1.0f - glm::smoothstep(0.25f * lambda, 0.5f * lambda, spacing);
    h += amp * w * valueNoise(x / lambda + float(i) * 17.31f, z / lambda + float(i) * 7.17f);
    lambda *= 0.5f;
    amp *= 0.5f;
  }
  return h;
}

// Topographic wetness index ln(a / tan(slope)) (Beven & Kirkby 1979) from multiple-flow-direction accumulation
// (Quinn et al. 1991) on a downsampled heightmap, normalized to [0..1]: streams, hollows and valley floors are wet,
// ridges and steep slopes dry
static std::vector<uint8_t> computeWetness(const std::vector<float>& heights, uint32_t size, float texel, uint32_t outSize) {
  const uint32_t f = size / outSize;
  const float cell = texel * float(f);
  const uint32_t n = outSize * outSize;
  std::vector<float> h(n, 0.0f);
  for (uint32_t z = 0; z != size; z++)
    for (uint32_t x = 0; x != size; x++)
      h[(z / f) * outSize + x / f] += heights[(size_t)z * size + x] / float(f * f);

  // water flows from the highest cell down, split between the lower neighbors by slope and contour length
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&h](uint32_t a, uint32_t b) { return h[a] > h[b]; });
  constexpr int kDX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  constexpr int kDZ[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  constexpr float kDist[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.4142f, 1.4142f, 1.4142f, 1.4142f};
  constexpr float kContour[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.354f, 0.354f, 0.354f, 0.354f};
  std::vector<float> acc(n, 1.0f);
  for (const uint32_t i : order) {
    const int x = int(i % outSize), z = int(i / outSize);
    float w[8] = {};
    float sum = 0.0f;
    for (int k = 0; k != 8; k++) {
      const int nx = x + kDX[k], nz = z + kDZ[k];
      if (nx < 0 || nz < 0 || nx >= (int)outSize || nz >= (int)outSize)
        continue;
      const float drop = h[i] - h[nz * outSize + nx];
      if (drop > 0.0f) {
        w[k] = powf(drop / (kDist[k] * cell), 1.1f) * kContour[k];
        sum += w[k];
      }
    }
    if (sum <= 0.0f)
      continue; // a pit or a flat: the water stays
    for (int k = 0; k != 8; k++)
      if (w[k] > 0.0f)
        acc[(z + kDZ[k]) * outSize + x + kDX[k]] += acc[i] * w[k] / sum;
  }

  auto H = [&](int x, int z) { return h[std::clamp(z, 0, (int)outSize - 1) * outSize + std::clamp(x, 0, (int)outSize - 1)]; };
  std::vector<float> twi(n);
  for (int z = 0; z != (int)outSize; z++)
    for (int x = 0; x != (int)outSize; x++) {
      const float gx = (H(x + 1, z) - H(x - 1, z)) / (2.0f * cell);
      const float gz = (H(x, z + 1) - H(x, z - 1)) / (2.0f * cell);
      twi[z * outSize + x] = logf(acc[z * outSize + x] * cell / std::max(sqrtf(gx * gx + gz * gz), 0.05f));
    }
  // normalize by percentiles, then soften the flow lines a little
  std::vector<float> sorted = twi;
  std::nth_element(sorted.begin(), sorted.begin() + n / 20, sorted.end());
  const float lo = sorted[n / 20];
  std::nth_element(sorted.begin(), sorted.begin() + n - n / 100, sorted.end());
  const float hi = sorted[n - n / 100];
  for (float& t : twi)
    t = std::clamp((t - lo) / (hi - lo), 0.0f, 1.0f);
  for (int pass = 0; pass != 2; pass++) {
    std::vector<float> tmp(n);
    for (int z = 0; z != (int)outSize; z++)
      for (int x = 0; x != (int)outSize; x++) {
        float sum = 0.0f;
        for (int dz = -1; dz <= 1; dz++)
          for (int dx = -1; dx <= 1; dx++)
            sum += twi[std::clamp(z + dz, 0, (int)outSize - 1) * outSize + std::clamp(x + dx, 0, (int)outSize - 1)];
        tmp[z * outSize + x] = sum / 9.0f;
      }
    twi.swap(tmp);
  }
  std::vector<uint8_t> out(n);
  for (uint32_t i = 0; i != n; i++)
    out[i] = uint8_t(twi[i] * 255.0f + 0.5f);
  return out;
}

// CPU copies of the generated heightmaps (mip 0), used for placement, camera collision and quadtree bounds
struct Heightfield {
  std::vector<float> nearH; // kHeightmapSize^2, covers [-kWorldHalf..kWorldHalf]
  std::vector<float> farH; // kFarHeightmapSize^2, covers [-kFarHalf..kFarHalf]

  static float texel(const std::vector<float>& h, uint32_t size, int x, int y) {
    x = std::clamp(x, 0, (int)size - 1);
    y = std::clamp(y, 0, (int)size - 1);
    return h[(size_t)y * size + x];
  }
  // cubic B-spline, same as heightBicubic() at mip 0
  static float bicubic(const std::vector<float>& h, uint32_t size, float half, float x, float z) {
    const float sx = (x / (2.0f * half) + 0.5f) * size - 0.5f;
    const float sz = (z / (2.0f * half) + 0.5f) * size - 0.5f;
    const float ix = floorf(sx), iz = floorf(sz);
    auto weights = [](float f, float* w) {
      const float f2 = f * f, f3 = f2 * f;
      w[0] = (1.0f - 3.0f * f + 3.0f * f2 - f3) / 6.0f;
      w[1] = (4.0f - 6.0f * f2 + 3.0f * f3) / 6.0f;
      w[2] = (1.0f + 3.0f * f + 3.0f * f2 - 3.0f * f3) / 6.0f;
      w[3] = f3 / 6.0f;
    };
    float wx[4], wz[4];
    weights(sx - ix, wx);
    weights(sz - iz, wz);
    float result = 0.0f;
    for (int j = 0; j != 4; j++)
      for (int i = 0; i != 4; i++)
        result += wx[i] * wz[j] * texel(h, size, (int)ix - 1 + i, (int)iz - 1 + j);
    return result;
  }
  static float farBlend(float x, float z) {
    const float nearTexel = 2.0f * kWorldHalf / kHeightmapSize;
    return glm::smoothstep(kWorldHalf - kTerrainBlendWidth, kWorldHalf - 16.0f * nearTexel, std::max(fabsf(x), fabsf(z)));
  }
  // same as terrainHeight(p, 1.0) in GLSL
  float height(float x, float z) const {
    const float t = farBlend(x, z);
    float h = 0.0f;
    if (t < 1.0f)
      h = bicubic(nearH, kHeightmapSize, kWorldHalf, x, z);
    if (t > 0.0f)
      h = glm::mix(h, bicubic(farH, kFarHeightmapSize, kFarHalf, x, z), t);
    return h + terrainDetailCPU(x, z, 1.0f);
  }
};

// CDLOD quadtree (Strugar 2009) with min/max heights per node; level 0 = kLeafNodeSize nodes
struct TerrainNode {
  vec2 origin;
  uint32_t lod;
  uint32_t pad;
};

struct Frustum {
  vec4 planes[6];
  // planes from a camera-relative clip matrix, Vulkan clip space (0 <= z <= w)
  explicit Frustum(const mat4& m) {
    auto row = [&m](int i) { return vec4(m[0][i], m[1][i], m[2][i], m[3][i]); };
    planes[0] = row(3) + row(0);
    planes[1] = row(3) - row(0);
    planes[2] = row(3) + row(1);
    planes[3] = row(3) - row(1);
    planes[4] = row(2);
    planes[5] = row(3) - row(2);
  }
  bool intersects(const vec3& mn, const vec3& mx) const {
    for (const vec4& p : planes) {
      const vec3 v(p.x > 0 ? mx.x : mn.x, p.y > 0 ? mx.y : mn.y, p.z > 0 ? mx.z : mn.z);
      if (p.x * v.x + p.y * v.y + p.z * v.z + p.w < 0.0f)
        return false;
    }
    return true;
  }
};

struct TerrainQuadtree {
  static constexpr uint32_t kLeafCells = 1u << (kTerrainLevels - 1); // leaf nodes per side
  std::vector<vec2> minMax[kTerrainLevels]; // per level: (min, max) height of every node

  void build(const Heightfield& hf) {
    const float nearTexel = 2.0f * kWorldHalf / kHeightmapSize;
    const float farTexel = 2.0f * kFarHalf / kFarHeightmapSize;
    constexpr float kMargin = 0.5f; // procedural detail amplitude
    minMax[0].resize((size_t)kLeafCells * kLeafCells);
    // the bicubic B-spline stays within the convex hull of its 4x4 texels: scan the texels each node can reach
    auto scan = [](const std::vector<float>& h, uint32_t size, float half, float texel, float x0, float z0, float x1, float z1, vec2& mm) {
      const int i0 = (int)floorf((x0 + half) / texel - 0.5f) - 1, i1 = (int)floorf((x1 + half) / texel - 0.5f) + 2;
      const int j0 = (int)floorf((z0 + half) / texel - 0.5f) - 1, j1 = (int)floorf((z1 + half) / texel - 0.5f) + 2;
      for (int j = j0; j <= j1; j++)
        for (int i = i0; i <= i1; i++) {
          const float v = Heightfield::texel(h, size, i, j);
          mm.x = std::min(mm.x, v);
          mm.y = std::max(mm.y, v);
        }
    };
    auto buildRows = [&](uint32_t rowBegin, uint32_t rowEnd) {
      for (uint32_t iz = rowBegin; iz != rowEnd; iz++)
        for (uint32_t ix = 0; ix != kLeafCells; ix++) {
          const float x0 = -kFarHalf + ix * kLeafNodeSize, z0 = -kFarHalf + iz * kLeafNodeSize;
          const float x1 = x0 + kLeafNodeSize, z1 = z0 + kLeafNodeSize;
          vec2 mm(FLT_MAX, -FLT_MAX);
          const float d0 = std::max(std::max(fabsf(x0), fabsf(x1)), std::max(fabsf(z0), fabsf(z1)));
          const bool insideNear = std::max(std::max(-x0, x1), std::max(-z0, z1)) < kWorldHalf;
          if (insideNear)
            scan(hf.nearH, kHeightmapSize, kWorldHalf, nearTexel, x0, z0, x1, z1, mm);
          if (!insideNear || d0 > kWorldHalf - kTerrainBlendWidth)
            scan(hf.farH, kFarHeightmapSize, kFarHalf, farTexel, x0, z0, x1, z1, mm);
          minMax[0][(size_t)iz * kLeafCells + ix] = vec2(mm.x - kMargin, mm.y + kMargin);
        }
    };
    const uint32_t numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t != numThreads; t++)
      threads.emplace_back(buildRows, kLeafCells * t / numThreads, kLeafCells * (t + 1) / numThreads);
    for (std::thread& t : threads)
      t.join();
    for (uint32_t l = 1; l != kTerrainLevels; l++) {
      const uint32_t n = kLeafCells >> l;
      minMax[l].resize((size_t)n * n);
      for (uint32_t iz = 0; iz != n; iz++)
        for (uint32_t ix = 0; ix != n; ix++) {
          const uint32_t c = 2 * n;
          const vec2 a = minMax[l - 1][(size_t)(2 * iz) * c + 2 * ix], b = minMax[l - 1][(size_t)(2 * iz) * c + 2 * ix + 1];
          const vec2 d = minMax[l - 1][(size_t)(2 * iz + 1) * c + 2 * ix], e = minMax[l - 1][(size_t)(2 * iz + 1) * c + 2 * ix + 1];
          minMax[l][(size_t)iz * n + ix] =
              vec2(std::min(std::min(a.x, b.x), std::min(d.x, e.x)), std::max(std::max(a.y, b.y), std::max(d.y, e.y)));
        }
    }
  }

  // ranges[l] = lodBase * 2^l; nodes outside the frustum are skipped, everything is relative to the camera
  void select(const vec3& cameraPos, float lodBase, const Frustum& frustum, std::vector<TerrainNode>& out) const {
    out.clear();
    selectNode(kTerrainLevels - 1, 0, 0, cameraPos, lodBase, frustum, out);
  }

 private:
  void nodeBox(uint32_t level, uint32_t ix, uint32_t iz, const vec3& cameraPos, vec3& mn, vec3& mx) const {
    const float size = kLeafNodeSize * float(1u << level);
    const vec2 mm = minMax[level][(size_t)iz * (kLeafCells >> level) + ix];
    mn = vec3(-kFarHalf + ix * size, mm.x, -kFarHalf + iz * size) - cameraPos;
    mx = vec3(-kFarHalf + (ix + 1) * size, mm.y, -kFarHalf + (iz + 1) * size) - cameraPos;
  }
  static bool inRange(const vec3& mn, const vec3& mx, float range) {
    const vec3 d = glm::max(glm::max(mn, -mx), vec3(0.0f)); // distance from the origin (camera) to the box
    return glm::dot(d, d) <= range * range;
  }
  // returns false if the node is out of its range: the parent then covers its area
  bool selectNode(uint32_t level,
                  uint32_t ix,
                  uint32_t iz,
                  const vec3& cameraPos,
                  float lodBase,
                  const Frustum& frustum,
                  std::vector<TerrainNode>& out) const {
    vec3 mn, mx;
    nodeBox(level, ix, iz, cameraPos, mn, mx);
    const float range = lodBase * float(1u << level);
    if (level != kTerrainLevels - 1 && !inRange(mn, mx, range))
      return false;
    if (!frustum.intersects(mn, mx))
      return true;
    const vec2 origin(-kFarHalf + ix * kLeafNodeSize * float(1u << level), -kFarHalf + iz * kLeafNodeSize * float(1u << level));
    if (level == 0 || !inRange(mn, mx, 0.5f * range)) {
      if (out.size() < kMaxTerrainNodes)
        out.push_back({origin, level, 0});
      return true;
    }
    for (uint32_t c = 0; c != 4; c++) {
      const uint32_t cx = 2 * ix + (c & 1), cz = 2 * iz + (c >> 1);
      if (!selectNode(level - 1, cx, cz, cameraPos, lodBase, frustum, out)) {
        // the child is beyond its own range: draw it at the child's level, fully morphed to this level's resolution
        vec3 cmn, cmx;
        nodeBox(level - 1, cx, cz, cameraPos, cmn, cmx);
        if (frustum.intersects(cmn, cmx) && out.size() < kMaxTerrainNodes) {
          const float childSize = kLeafNodeSize * float(1u << (level - 1));
          out.push_back({vec2(-kFarHalf + cx * childSize, -kFarHalf + cz * childSize), level - 1, 0});
        }
      }
    }
    return true;
  }
};

// a smoothed time with its recent history, as in GPUStageTimer of the LVK samples (Bistro.h)
struct TimeStat {
  static constexpr uint32_t kHistory = 128;
  double ms = 0.0;
  float history[kHistory] = {}; // ms, the newest last
  uint32_t numHistory = 0;
  void add(double t) {
    ms = numHistory ? glm::mix(ms, t, 0.25) : t;
    std::copy(history + 1, history + kHistory, history);
    history[kHistory - 1] = float(ms);
    numHistory = std::min(numHistory + 1, kHistory);
  }
};

// a row of a time window: its time with a sparkline of the history; a row with children opens into them
struct TimeRow {
  const char* name;
  const TimeStat* stat;
  ImVec4 color;
  const TimeRow* children = nullptr;
  uint32_t numChildren = 0;
};

// a window of times in the style of GPUStageTimer::drawWindow() of the LVK samples (Bistro.h): a table of the rows, each with a
// sparkline (ImPlot); it starts 10 pixels off a corner of the screen and keeps that corner where it is when it resizes (a row
// opens or closes), until it is dragged elsewhere
struct TimeWindow {
  const char* title;
  ImVec2 pivot; // the corner: (0, 1) bottom left, (1, 1) bottom right
  ImVec2 corner = {};
  uint32_t framesDrawn = 0;
  bool dragged = false;

  void draw(const TimeRow* rows, uint32_t numRows) {
    if (framesDrawn < 2) {
      // an auto-resized window gets its size only on its second frame
      framesDrawn++;
      const ImGuiViewport* v = ImGui::GetMainViewport();
      corner = ImVec2(v->WorkPos.x + 10.0f + pivot.x * (v->WorkSize.x - 20.0f), v->WorkPos.y + 10.0f + pivot.y * (v->WorkSize.y - 20.0f));
    }
    if (!dragged)
      ImGui::SetNextWindowPos(corner, ImGuiCond_Always, pivot);
    ImGui::SetNextWindowBgAlpha(0.8f);
    ImGui::Begin(title,
                 nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                     ImGuiWindowFlags_NoNav);
    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
        !ImGui::IsAnyItemHovered())
      dragged = true;
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left))
      dragged = false;
    if (ImGui::BeginTable(title, 3)) {
      ImGui::TableSetupColumn("Stage");
      // as wide as "00.00": the window keeps its width as the times change
      ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("00.00").x);
      ImGui::TableSetupColumn("History", ImGuiTableColumnFlags_WidthFixed, 12.0f * ImGui::GetFontSize());
      ImGui::TableHeadersRow();
      drawRows(rows, numRows);
      ImGui::EndTable();
    }
    const ImVec2 pos = ImGui::GetWindowPos(), size = ImGui::GetWindowSize();
    corner = ImVec2(pos.x + pivot.x * size.x, pos.y + pivot.y * size.y);
    ImGui::End();
  }

 private:
  void drawRows(const TimeRow* rows, uint32_t numRows, bool isChild = false) {
    // a row which opens has an arrow: the names of the others line up with its name, its children are indented under it
    bool isTree = isChild;
    for (uint32_t r = 0; r != numRows; r++)
      isTree |= rows[r].numChildren != 0;
    for (uint32_t r = 0; r != numRows; r++) {
      const TimeRow& row = rows[r];
      const float* values = row.stat->history + TimeStat::kHistory - row.stat->numHistory;
      const uint32_t numValues = row.stat->numHistory;
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      bool isOpen = false;
      if (row.numChildren) {
        ImGui::PushStyleColor(ImGuiCol_Text, row.color);
        isOpen = ImGui::TreeNodeEx(row.name, ImGuiTreeNodeFlags_SpanAvailWidth);
        ImGui::PopStyleColor();
      } else if (isTree) {
        ImGui::PushStyleColor(ImGuiCol_Text, row.color);
        ImGui::TreeNodeEx(row.name, ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen);
        ImGui::PopStyleColor();
      } else {
        ImGui::TextColored(row.color, "%s", row.name);
      }
      ImGui::TableSetColumnIndex(1);
      const float ms = numValues ? values[numValues - 1] : 0.0f;
      // right-aligned: the digits of the font are equally wide (9.995 prints as "10.00")
      ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::CalcTextSize(ms < 9.995f ? "0" : "").x);
      ImGui::TextColored(row.color, "%.2f", ms);
      ImGui::TableSetColumnIndex(2);
#if defined(LVK_WITH_IMPLOT)
      const float sparklineHeight = ImGui::GetTextLineHeight() * 1.5f;
      if (numValues < 2) {
        // the window keeps its size once the sparklines appear
        ImGui::Dummy(ImVec2(0.0f, sparklineHeight));
      } else {
        const float maxTime = *std::max_element(values, values + numValues);
        ImGui::PushID(row.name);
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0, 0));
        ImPlot::SetNextAxesLimits(0, TimeStat::kHistory - 1, 0.0, std::max(1.2f * maxTime, 0.01f), ImGuiCond_Always);
        if (ImPlot::BeginPlot("##sparkline", ImVec2(-1, sparklineHeight), ImPlotFlags_CanvasOnly)) {
          ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations);
          // right-aligned: the newest measurement is always at the right edge
          const double xstart = double(TimeStat::kHistory - numValues);
          ImPlot::PlotShaded(
              "##sparkline", values, numValues, 0.0, 1.0, xstart, ImPlotSpec(ImPlotProp_LineColor, row.color, ImPlotProp_FillAlpha, 0.4f));
          ImPlot::PlotLine("##sparkline", values, numValues, 1.0, xstart, ImPlotSpec(ImPlotProp_LineColor, row.color));
          ImPlot::EndPlot();
        }
        ImPlot::PopStyleVar();
        ImGui::PopID();
      }
#endif // LVK_WITH_IMPLOT
      if (isOpen) {
        drawRows(row.children, row.numChildren, true);
        ImGui::TreePop();
      }
    }
  }
};

// the GPU passes (named by GpuProfiler::mark()) in the stages of the "GPU time" window
struct GpuStage {
  const char* name;
  ImVec4 color;
  const char* passes[6];
};
const GpuStage kGpuStages[] = {
    {"Simulation", ImVec4(1.0f, 0.5f, 0.2f, 1.0f), {"Wind", "Grass motion", "Tree animation", "Forest"}},
    {"Lighting", ImVec4(1.0f, 0.85f, 0.3f, 1.0f), {"Terrain light", "Atmosphere LUTs", "Clouds"}},
    {"Shadows", ImVec4(0.6f, 0.6f, 0.6f, 1.0f), {"Shadow near", "Shadow far"}},
    {"Depth, SSAO, Hi-Z", ImVec4(0.4f, 1.0f, 0.5f, 1.0f), {"Depth prepass", "SSAO", "Light shafts", "Hi-Z"}},
    {"Scene", ImVec4(0.4f, 0.7f, 1.0f, 1.0f), {"Trees", "Impostors", "Grass", "Terrain", "Sky", "Rain"}},
    {"Post", ImVec4(0.75f, 0.6f, 1.0f, 1.0f), {"Bloom", "Post", "ImGui"}},
};
constexpr uint32_t kNumGpuStages = uint32_t(LVK_ARRAY_NUM_ELEMENTS(kGpuStages));
constexpr uint32_t kMaxGpuStagePasses = uint32_t(LVK_ARRAY_NUM_ELEMENTS(kGpuStages[0].passes));

// GPU pass timing with timestamp queries; results are read back kSlots frames later. Every pass is one of kGpuStages (a pass
// skipped in a frame, as the SSAO when it is off, takes no time)
struct GpuProfiler {
  static constexpr uint32_t kSlots = 4;
  static constexpr uint32_t kMaxMarks = 24;
  lvk::Holder<lvk::QueryPoolHandle> pool;
  const char* slotNames[kSlots][kMaxMarks] = {};
  uint32_t slotCount[kSlots] = {};
  uint32_t numMarks = 0;
  uint64_t frame = 0;
  TimeStat frameTime; // the first mark to the last
  TimeStat stageTime[kNumGpuStages];
  TimeStat passTime[kNumGpuStages][kMaxGpuStagePasses];

  void beginFrame(lvk::IContext* ctx, lvk::ICommandBuffer& buffer) {
    const uint32_t slot = frame % kSlots;
    if (const uint32_t num = slotCount[slot]) {
      uint64_t ts[kMaxMarks] = {};
      ctx->getQueryPoolResults(pool, slot * kMaxMarks, num, sizeof(uint64_t) * num, ts, sizeof(uint64_t));
      const double toMs = ctx->getTimestampPeriodToMs();
      double times[kNumGpuStages][kMaxGpuStagePasses] = {};
      for (uint32_t i = 1; i != num; i++) {
        const char* name = slotNames[slot][i];
        bool isKnown = false;
        for (uint32_t s = 0; s != kNumGpuStages; s++)
          for (uint32_t p = 0; p != kMaxGpuStagePasses && kGpuStages[s].passes[p]; p++)
            if (!strcmp(name, kGpuStages[s].passes[p])) {
              times[s][p] += double(ts[i] - ts[i - 1]) * toMs;
              isKnown = true;
            }
        LVK_ASSERT_MSG(isKnown, "a GPU pass of no stage in kGpuStages");
        (void)isKnown;
      }
      for (uint32_t s = 0; s != kNumGpuStages; s++) {
        double stage = 0.0;
        for (uint32_t p = 0; p != kMaxGpuStagePasses && kGpuStages[s].passes[p]; p++) {
          passTime[s][p].add(times[s][p]);
          stage += times[s][p];
        }
        stageTime[s].add(stage);
      }
      frameTime.add(double(ts[num - 1] - ts[0]) * toMs);
    }
    buffer.cmdResetQueryPool(pool, slot * kMaxMarks, kMaxMarks);
    numMarks = 0;
    mark(buffer, "begin");
  }
  // ends the pass named 'name'
  void mark(lvk::ICommandBuffer& buffer, const char* name) {
    const uint32_t slot = frame % kSlots;
    if (numMarks == kMaxMarks)
      return;
    slotNames[slot][numMarks] = name;
    buffer.cmdWriteTimestamp(pool, slot * kMaxMarks + numMarks++);
  }
  void endFrame() {
    slotCount[frame % kSlots] = numMarks;
    frame++;
  }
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
  float seed;
  float collar;
};
static_assert(sizeof(TreeSegment) == 128);

struct SegmentAnim {
  vec4 rot;
  vec4 trans;
  vec4 bend;
};

struct SegmentPose {
  vec3 transX;
  uint32_t bendsX;
  vec3 transZ;
  uint32_t bendsZ;
  uint32_t halves[4];
};
static_assert(sizeof(SegmentPose) == 48);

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

// a leaf is drawn while this is below the share the leaf LOD keeps (see codeLeafPC)
static float leafLodOrder(const TreeLeaf& l) {
  return glm::fract(l.rnd * 7.31f + 0.13f);
}

// mirror the forest structs of codeTreeCommon
struct TreeInstance {
  vec4 posScale;
  vec2 rot;
  float fade;
  uint32_t bits;
};
static_assert(sizeof(TreeInstance) == 32);

struct TreeDraw {
  uint32_t first;
  uint32_t count;
  uint32_t instFirst;
  uint32_t pad;
};

struct ForestProto {
  vec4 sphere;
  glm::uvec4 tex;
};

// CPU mirror of codeImpostorFunc
static vec3 hemiOctDecode(vec2 uv) {
  const vec2 e = uv * 2.0f - 1.0f;
  const vec2 p = vec2(e.x + e.y, e.x - e.y) * 0.5f;
  return glm::normalize(vec3(p.x, 1.0f - fabsf(p.x) - fabsf(p.y), p.y));
}

static void frameBasis(const vec3& d, vec3& right, vec3& up) {
  right = fabsf(d.y) > 0.999f ? vec3(1.0f, 0.0f, 0.0f) : glm::normalize(glm::cross(vec3(0.0f, 1.0f, 0.0f), d));
  up = glm::cross(d, right);
}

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
  // the character of an individual (the open-grown giants): what its history did to it. The prevailing wind and the
  // light come from -x
  float lean = 0.0f; // degrees: the trunk leans downwind (+x)
  float windward = 0.0f; // radians over a stem: the limbs bend downwind
  float sided = 0.0f; // 0..1: the share of the limbs the windward side lost (a crown pushed to one side)
  float deadLimbs = 0.0f; // the share of the upper limbs that died back: bare in every season (a stag-headed oak)
  float brokenLimbs = 0.0f; // the share of the limbs broken off: stubs
  float forkHeight = 0.0f; // > 0: where the trunk forks (fraction of its height), instead of at the crown base
  float forkAngle = 0.0f; // > 0: degrees between the leaders of the fork
  int sprigLeaves = 0; // > 0: the leaves come in sprigs (leafy shoots) of this many instead of one by one
  float sprigShare = 1.0f; // the share of the leaf positions that grow a sprig
  float gnarl = 0.0f; // 0..1: an old trunk, gnarled: buttress roots, burls, a twist (see gnarledRadius())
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

// the giants of the meadows: grown in the open, with no neighbors to compete with for the light, a tree spends
// its growth on width instead of height; a short, thick bole forking low into heavy limbs that spread almost
// horizontally, a broad dome of a crown reaching down to the grass. Twice the forest trees' height: the crown holds
// several times their foliage (more twigs, many more, smaller leaves: a dense leaf mass) to stay as dense. Each one has its
// own history (in the manner of growth simulators such as TreeGen Studio: the site and the years shape the tree)
static Species makeGiant(Species sp, uint32_t giant) {
  sp.scale *= 1.9f;
  sp.scaleV = 0.0f;
  sp.baseSize = 0.2f;
  sp.shape = 2; // hemispherical
  sp.ratio *= 2.1f; // a thick, old bole
  sp.flare = 0.6f; // the buttress roots spread it (see gnarl)
  sp.gnarl = 0.7f;
  sp.baseSplits = 3;
  sp.attractionUp = 0.5f; // the twigs turn up: the outer surface of leaves
  sp.lv[1].length = 0.62f;
  sp.lv[1].downAngle = 62.0f;
  sp.lv[1].downAngleV = 18.0f;
  sp.lv[1].curve = -10.0f; // the limbs sweep out, then up
  sp.lv[1].curveBack = 30.0f;
  sp.lv[1].branches *= 2;
  sp.lv[2].branches += 5;
  sp.lv[2].length = 0.6f;
  sp.lv[3].branches += 4;
  sp.leavesPerStem *= 4;
  sp.sprigLeaves = 8; // clumps of foliage with gaps between them, not leaves spread evenly over the crown
  sp.sprigShare = 0.25f;
  sp.leafScale *= 0.65f; // (the forest trees' leaves are oversized to fill their sparser crowns)
  switch (giant) {
  case 0: // the patriarch: a squat, ancient oak, wider than it is tall, its limbs heavy enough to sag to the grass
    sp.scale *= 0.8f;
    sp.baseSize = 0.16f;
    sp.ratio *= 1.35f;
    sp.lv[1].length = 1.05f;
    sp.lv[1].downAngle = 82.0f;
    sp.lv[1].curve = -35.0f;
    sp.lv[1].curveBack = 45.0f;
    sp.brokenLimbs = 0.08f;
    sp.gnarl = 1.0f;
    break;
  case 1: // the twins: a trunk that forked young into two leaders, a crown like two domes grown together
    sp.baseSplits = 1;
    sp.forkHeight = 0.15f;
    sp.forkAngle = 64.0f;
    sp.baseSize = 0.42f;
    sp.lv[1].downAngle = 60.0f;
    break;
  case 2: // stag-headed: centuries old, its crown dying back from the top; bare, bleached limbs above the leaves
    sp.scale *= 1.1f;
    sp.deadLimbs = 0.8f;
    sp.gnarl = 1.0f;
    sp.brokenLimbs = 0.15f;
    sp.lv[1].segSplits = 0.2f;
    break;
  case 3: // the windswept: leaning away from the prevailing wind, its crown streaming downwind
    sp.lean = 13.0f;
    sp.windward = 1.3f;
    sp.sided = 0.85f;
    sp.lv[1].downAngle = 65.0f;
    break;
  case 4: // the tall maple: a high, vase-shaped crown on three leaders
    sp.scale *= 1.15f;
    sp.shape = 6; // inverse conical
    sp.forkHeight = 0.28f;
    sp.forkAngle = 30.0f;
    sp.baseSize = 0.35f;
    sp.lv[1].downAngle = 50.0f;
    sp.lv[1].length = 0.65f;
    sp.gnarl = 0.4f;
    break;
  case 5: // the leaning maple: reaching out from where a forest edge once shaded it, one-sided, a broken limb
    sp.lean = 14.0f;
    sp.sided = 0.9f;
    sp.windward = 0.25f;
    sp.brokenLimbs = 0.1f;
    break;
  }
  return sp;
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
  : sp_(sp), treeIndex_(treeIndex), rng_(rng), segments_(segments), leaves_(leaves), sprigRng_(treeIndex * 7919u + 17u) {}

  float build(const vec3& base) {
    const float height = std::max(sp_.scale + rndS() * sp_.scaleV, 1.0f);
    const float lean = glm::radians(sp_.lean);
    const vec3 dir = glm::normalize(vec3(rndS() * 0.04f + sinf(lean), cosf(lean), rndS() * 0.04f));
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
  // a stem's sub-segments: the nodes between them, their directions, the tangents and reference directions at the nodes,
  // and the segments emitted for them
  struct StemPath {
    std::vector<vec3> nodes;
    std::vector<vec3> dirs;
    std::vector<vec3> tangents;
    std::vector<vec3> frames;
    std::vector<uint32_t> segIds;
    int numSubs() const {
      return int(dirs.size());
    }
  };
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
    bool dead = false; // a dead limb: no leaves
    float collar = 0.0f; // see TreeSegment::collar
  };

  float rnd01() { return dist01_(rng_); }
  float rndS() { return dist01_(rng_) * 2.0f - 1.0f; }
  float sprig01() { return dist01_(sprigRng_); }
  float sprigS() { return dist01_(sprigRng_) * 2.0f - 1.0f; }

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
    const int baseSplitSub = std::max(1, (int)lroundf((sp_.forkHeight > 0.0f ? sp_.forkHeight : sp_.baseSize) * res));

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
      if (st.level >= 1 && sp_.windward > 0.0f)
        dir = rotateTowards(dir, glm::normalize(vec3(1.0f, 0.2f, 0.0f)), sp_.windward / res);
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
      std::vector<TreeSegment>& out = segments_[st.level];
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
          .collar = k == 0 ? st.collar : 0.0f,
      });
      prev = segIds[k];
    }

    const StemPath path = {
        .nodes = std::move(nodes),
        .dirs = std::move(dirs),
        .tangents = std::move(tangents),
        .frames = std::move(frames),
        .segIds = std::move(segIds),
    };
    growChildren(st, path);
    if (numClones == 0) {
      // terminal leaf at the tip of the twig
      const bool isLastLevel = st.level == sp_.levels - 1;
      if (isLastLevel && !st.dead)
        addLeaf(path.nodes.back(), path.dirs.back(), path.frames.back(), path.segIds.back(), 1.0f);
      return;
    }

    growClones(st, path, numClones);
  }

  // 4. children (next stem level) or leaves (last stem level) along every sub-segment
  void growChildren(const StemStart& st, const StemPath& path) {
    const int res = sp_.lv[st.level].curveRes;
    const float segLen = st.length / float(res);
    if (sp_.sprigLeaves > 0 && st.level >= 1 && st.level < sp_.levels - 1 && !st.dead)
      growShortShoots(st, path, segLen);
    const bool lastLevel = st.level == sp_.levels - 1;
    float carry = rnd01();
    float rotAcc = rnd01() * 360.0f;
    int counter = 0;
    for (int k = 0; k < path.numSubs(); k++) {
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

      const vec3 t0 = path.tangents[k] * segLen;
      const vec3 t1 = path.tangents[k + 1] * segLen;
      for (int c = 0; c < n; c++) {
        const float t = glm::mix(tStart, 1.0f, glm::clamp((float(c) + 0.5f + rndS() * 0.35f) / float(n), 0.02f, 0.98f));
        const float z = (float(i) + t) / res;
        const vec3 p = hermite(path.nodes[k], t0, path.nodes[k + 1], t1, t);
        const vec3 pd = glm::normalize(hermiteTangent(path.nodes[k], t0, path.nodes[k + 1], t1, t));
        const vec3 frame = orthonormalize(glm::mix(path.frames[k], path.frames[k + 1], t), pd);
        const float rHere = radiusAt(st, z);

        if (lastLevel) {
          if (st.dead)
            continue;
          const float angle = nextRotation(sp_.leafRotate, 15.0f, rotAcc, counter);
          const vec3 radial = rotateAround(frame, pd, angle);
          const float down = glm::radians(sp_.leafDownAngle + rndS() * 10.0f);
          addLeaf(p + radial * rHere, glm::normalize(cosf(down) * pd + sinf(down) * radial), radial, path.segIds[k], t);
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
        bool dead = st.dead, broken = false;
        if (st.level == 0) {
          // the history of a limb: lost on the windward side, broken off, or died back high in the crown
          const vec2 h(radial.x, radial.z);
          const float downwind = glm::length(h) > 1e-4f ? h.x / glm::length(h) : 0.0f;
          if (rnd01() < sp_.sided * 0.5f * (1.0f - downwind))
            continue;
          broken = rnd01() < sp_.brokenLimbs;
          dead = rnd01() < sp_.deadLimbs * glm::smoothstep(0.35f, 0.8f, z);
          if (broken)
            childLength *= 0.2f + 0.2f * rnd01();
          else if (dead)
            childLength *= 1.15f; // the dead tops stand above the living crown
        }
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
            .parent = path.segIds[k],
            .attachT = t,
            .lengthNorm = glm::clamp(childLength / maxLength, 0.0f, 1.2f),
            .density = broken ? 0.0f : (dead ? 0.35f : 1.0f),
            .dead = dead,
            // out of the parent's bark, within its first segment
            .collar = std::min(rHere / std::max(glm::length(glm::cross(childDir, pd)), 0.3f),
                               0.6f * childLength / float(C.curveRes)),
        });
      }
    }
  }

  // 5. clones: split the stem, rotate the clones apart and bend them back over the remaining sub-segments
  void growClones(const StemStart& st, const StemPath& path, int numClones) {
    const StemLevelParams& L = sp_.lv[st.level];
    const int res = L.curveRes;
    const float segLen = st.length / float(res);
    const int nextSub = st.firstSub + path.numSubs();
    const int remaining = res - nextSub;
    // a fork grows out of the stem, not out of a cut: the clones start inside the stem, each flush with its surface on its
    // own side, and the stem closes into the crotch between them (a short cone inside the clones) instead of ending open
    const float rEnd = radiusAt(st, float(nextSub) / res);
    const vec3 endPos = path.nodes.back();
    {
      const float capLen = 1.2f * rEnd;
      const float arc0 = st.arc + float(path.numSubs()) * segLen;
      const vec3 capDir = path.dirs.back();
      segments_[st.level].push_back({
          .p0 = endPos,
          .r0 = rEnd,
          .p1 = endPos + capDir * capLen,
          .r1 = 0.15f * rEnd,
          .t0 = capDir * capLen,
          .parent = path.segIds.back(),
          .t1 = capDir * capLen,
          .tree = treeIndex_,
          .n0 = path.frames.back(),
          .stemLength = st.length,
          .n1 = path.frames.back(),
          .level = float(st.level),
          .arc0 = arc0,
          .arc1 = arc0 + capLen,
          .attachT = 1.0f,
          .stemRadius = st.radius,
          .ao0 = 1.0f,
          .ao1 = 1.0f,
          .seed = 0.5f, // (no random number: the rest of the tree stays as it was)
      });
    }
    const float splitAngle = glm::radians(st.level == 0 ? (sp_.forkAngle > 0.0f ? 0.5f * sp_.forkAngle : 25.0f) + rndS() * 5.0f
                                                         : L.splitAngle + rndS() * 8.0f);
    const float spin = rnd01() * 6.2831853f;
    const int numStems = numClones + 1;
    const vec3 endDir = path.dirs.back();
    for (int c = 0; c < numStems; c++) {
      const vec3 away = rotateAround(path.frames.back(), endDir, spin + 6.2831853f * float(c) / float(numStems));
      const vec3 cloneDir = glm::normalize(cosf(splitAngle) * endDir + sinf(splitAngle) * away);
      StemStart clone = st;
      clone.dir = cloneDir;
      clone.right = orthonormalize(path.frames.back(), cloneDir);
      clone.radius = st.radius / sqrtf(float(numStems)) * 1.15f;
      const float rClone = std::min(radiusAt(clone, float(nextSub) / res), rEnd);
      clone.pos = endPos + away * (rEnd - rClone) - endDir * (0.6f * rEnd);
      clone.parent = path.segIds.back();
      clone.attachT = 1.0f;
      clone.collar = 0.0f;
      clone.firstSub = nextSub;
      clone.arc = st.arc + float(path.numSubs()) * segLen;
      clone.density = std::min(1.0f, st.density * 1.5f / float(numStems));
      clone.cloneTarget = st.level == 0 ? vec3(0, 1, 0) : endDir;
      clone.cloneCorrection = splitAngle * 0.5f / float(std::max(remaining, 1));
      growStem(clone);
    }
  }

  // the short shoots of the inner branches (spurs and epicormic sprigs): foliage inside the crown, not only at its rim
  void growShortShoots(const StemStart& st, const StemPath& path, float segLen) {
    const float perMeter = st.level == 1 ? 1.5f : 3.0f;
    for (int k = 0; k < path.numSubs(); k++) {
      const float z = (float(st.firstSub + k) + 0.5f) / float(sp_.lv[st.level].curveRes);
      if (z < (st.level == 1 ? 0.35f : 0.15f))
        continue;
      const int n = int(segLen * perMeter + sprig01());
      const vec3 t0 = path.tangents[k] * segLen;
      const vec3 t1 = path.tangents[k + 1] * segLen;
      for (int c = 0; c != n; c++) {
        const float t = sprig01();
        const vec3 p = hermite(path.nodes[k], t0, path.nodes[k + 1], t1, t);
        const vec3 pd = glm::normalize(hermiteTangent(path.nodes[k], t0, path.nodes[k + 1], t1, t));
        const vec3 radial = rotateAround(orthonormalize(glm::mix(path.frames[k], path.frames[k + 1], t), pd), pd, sprig01() * 6.2832f);
        const float down = glm::radians(55.0f + sprigS() * 15.0f);
        addSprig(p + radial * radiusAt(st, z), glm::normalize(cosf(down) * pd + sinf(down) * radial), path.segIds[k], t);
      }
    }
  }

  // a leafy shoot: a season's growth, its leaves alternate along a short twig, smaller towards its tip
  void addSprig(const vec3& p, const vec3& dir, uint32_t segment, float t) {
    const vec3 up(0.0f, 1.0f, 0.0f);
    const vec3 shoot = glm::normalize(dir + up * 0.3f);
    const vec3 frame = anyPerpendicular(shoot);
    const float size = sp_.leafScale * (1.0f + sprigS() * sp_.leafScaleV);
    const float length = size * 2.5f;
    float angle = sprig01() * glm::two_pi<float>();
    for (int i = 0; i != sp_.sprigLeaves; i++) {
      const float u = (float(i) + 0.5f) / float(sp_.sprigLeaves);
      angle += glm::radians(140.0f + sprigS() * 20.0f);
      const bool tip = i + 1 == sp_.sprigLeaves;
      const float out = glm::radians(tip ? 10.0f : 50.0f + sprigS() * 12.0f);
      const vec3 leafDir = glm::normalize(cosf(out) * shoot + sinf(out) * rotateAround(frame, shoot, angle));
      const vec3 normal = rotateAround(orthonormalize(up, leafDir), leafDir, sprigS() * 0.6f);
      leaves_.push_back({
          .pos = p + shoot * (length * u),
          .size = size * (1.15f - 0.4f * u) * (1.0f + sprigS() * 0.1f),
          .dir = leafDir,
          .segment = segment,
          .normal = normal,
          .segT = t,
          .rnd = sprig01(),
          .shape = sp_.leafShape,
          .ao = 1.0f,
          .kind = LeafKind_Leaf,
      });
    }
  }

  void addLeaf(const vec3& p, const vec3& dir, const vec3& radial, uint32_t segment, float t) {
    if (sp_.sprigLeaves > 0) {
      // the draws of a single leaf (its turn, size and number): the tree grows the same with or without the sprigs
      rndS();
      rndS();
      rnd01();
      if (sprig01() < sp_.sprigShare)
        addSprig(p, dir, segment, t);
      return;
    }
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
  std::mt19937 sprigRng_; // the sprigs draw their own numbers: they leave the shape of the tree as it was
};

// mirror codeLeafPC
struct LeafCluster {
  vec3 center;
  float radius;
  float extent;
  uint32_t first;
  uint32_t counts;
  uint32_t segFirst;
};
static_assert(sizeof(LeafCluster) == 32);

// the leaves first..first+count, in the order they grew (twig by twig, one branch after the other): in clusters of
// consecutive leaves of a tree, close together and on a few consecutive segments (see codeLeafTask); each one's leaves
// in the order the leaf LOD thins them out
static void buildLeafClusters(std::vector<TreeLeaf>& leaves,
                              uint32_t first,
                              uint32_t count,
                              const std::vector<TreeSegment>& segments,
                              const std::vector<LeafShape>& shapes,
                              std::vector<LeafCluster>& clusters) {
  const uint32_t end = first + count;
  for (uint32_t i = first, n = 0; i != end; i += n) {
    uint32_t segMin = leaves[i].segment, segMax = segMin;
    vec3 mn = leaves[i].pos, mx = mn;
    for (n = 1; i + n != end && n != kTreeTaskSize; n++) {
      const TreeLeaf& l = leaves[i + n];
      const uint32_t sMin = std::min(segMin, l.segment), sMax = std::max(segMax, l.segment);
      const vec3 bMin = glm::min(mn, l.pos), bMax = glm::max(mx, l.pos);
      const bool sameTree = segments[l.segment].tree == segments[leaves[i].segment].tree;
      const bool compact = sMax - sMin < kMaxClusterSegments && glm::length(bMax - bMin) < kMaxClusterExtent;
      if (!sameTree || !compact)
        break;
      segMin = sMin;
      segMax = sMax;
      mn = bMin;
      mx = bMax;
    }
    std::sort(leaves.begin() + i, leaves.begin() + i + n, [](const TreeLeaf& a, const TreeLeaf& b) {
      return leafLodOrder(a) < leafLodOrder(b);
    });
    LeafCluster c = {
        .center = 0.5f * (mn + mx),
        .first = i,
        .counts = n | (segMax - segMin + 1) << 8,
        .segFirst = segMin,
    };
    for (uint32_t k = i; k != i + n; k++) {
      const vec4 b = shapes[leaves[k].shape].bbox;
      const float corner = glm::length(vec2(std::max(fabsf(b.x), fabsf(b.z)), std::max(fabsf(b.y), fabsf(b.w))));
      c.radius = std::max(c.radius, glm::length(leaves[k].pos - c.center));
      c.extent = std::max(c.extent, leaves[k].size * corner);
    }
    clusters.push_back(c);
  }
}

// canopy occlusion: the share of the sky each element sees through the crown. The leaves are splatted into a grid of
// leaf area density; rays over the upper hemisphere (cosine-weighted) gather the optical depth of the foliage, Beer-Lambert
// with randomly oriented leaves (G = 0.5, Monsi and Saeki 1953; the turbid-medium model of canopy radiative transfer).
// Returns the mean extinction coefficient of the crown (1/m): G * leaf area / crown volume (the 1 m cells with leaves)
static float computeCanopyAO(std::vector<TreeSegment> (&segments)[kMaxStemLevels],
                            const size_t (&segStart)[kMaxStemLevels],
                            std::vector<TreeLeaf>& leaves,
                            size_t leafStart) {
  if (leafStart >= leaves.size())
    return 0.0f;
  constexpr float kVoxel = 0.3f; // m
  constexpr float kLeafArea = 0.4f; // one side of a leaf, relative to its length squared
  vec3 lo(FLT_MAX), hi(-FLT_MAX);
  for (size_t i = leafStart; i < leaves.size(); i++) {
    lo = glm::min(lo, leaves[i].pos - vec3(leaves[i].size));
    hi = glm::max(hi, leaves[i].pos + vec3(leaves[i].size));
  }
  const glm::ivec3 dim = glm::clamp(glm::ivec3(glm::ceil((hi - lo) / kVoxel)), glm::ivec3(1), glm::ivec3(128));
  const vec3 cell = (hi - lo) / vec3(dim);
  std::vector<float> lad(size_t(dim.x) * dim.y * dim.z, 0.0f); // m2 of leaves per m3
  auto index = [&](const vec3& p, size_t& idx) {
    const glm::ivec3 c = glm::ivec3(glm::floor((p - lo) / cell));
    if (glm::any(glm::lessThan(c, glm::ivec3(0))) || glm::any(glm::greaterThanEqual(c, dim)))
      return false;
    idx = (size_t(c.z) * dim.y + c.y) * dim.x + c.x;
    return true;
  };
  const float cellVolume = cell.x * cell.y * cell.z;
  for (size_t i = leafStart; i < leaves.size(); i++) {
    size_t idx;
    if (index(leaves[i].pos, idx))
      lad[idx] += kLeafArea * leaves[i].size * leaves[i].size / cellVolume;
  }
  // cosine-weighted directions over the upper hemisphere (Hammersley)
  constexpr uint32_t kRays = 24;
  vec3 dirs[kRays];
  for (uint32_t i = 0; i != kRays; i++) {
    const float u = (float(i) + 0.5f) / float(kRays);
    uint32_t bits = i;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    const float phi = 2.0f * glm::pi<float>() * float(bits) * 2.3283064e-10f;
    const float r = sqrtf(u);
    dirs[i] = vec3(r * cosf(phi), sqrtf(1.0f - u), r * sinf(phi));
  }
  const float step = std::min(cell.x, std::min(cell.y, cell.z));
  auto ao = [&](const vec3& p) {
    float sum = 0.0f;
    for (const vec3& d : dirs) {
      float tau = 0.0f;
      for (float t = 0.5f * kVoxel; tau < 8.0f; t += step) {
        size_t idx;
        const vec3 q = p + d * t;
        if (glm::any(glm::lessThan(q, lo)) || glm::any(glm::greaterThan(q, hi)))
          break;
        if (index(q, idx))
          tau += 0.5f * lad[idx] * step;
      }
      sum += expf(-tau);
    }
    return sum / float(kRays);
  };
  // in parallel: every thread takes every n-th element
  const uint32_t numThreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> threads;
  for (uint32_t k = 0; k != numThreads; k++) {
    threads.emplace_back([&, k]() {
      for (size_t i = leafStart + k; i < leaves.size(); i += numThreads)
        leaves[i].ao = ao(leaves[i].pos);
      for (uint32_t l = 0; l != kMaxStemLevels; l++) {
        for (size_t i = segStart[l] + k; i < segments[l].size(); i += numThreads) {
          segments[l][i].ao0 = ao(segments[l][i].p0);
          segments[l][i].ao1 = ao(segments[l][i].p1);
        }
      }
    });
  }
  for (std::thread& t : threads)
    t.join();
  float leafArea = 0.0f;
  std::unordered_set<uint64_t> crownCells;
  for (size_t i = leafStart; i < leaves.size(); i++) {
    leafArea += kLeafArea * leaves[i].size * leaves[i].size;
    const glm::ivec3 c = glm::ivec3(glm::floor(leaves[i].pos - lo)) & 0xFFFF;
    crownCells.insert(uint64_t(c.x) | (uint64_t(c.y) << 16u) | (uint64_t(c.z) << 32u));
  }
  const float extinction = 0.5f * leafArea / float(crownCells.size());
  return extinction;
}

// F toggles the fly-by (a plain GLFW callback: no captures)
static bool g_flybyToggle = false;
static bool g_recordToggle = false;
static int g_flybyStep = 0; // the fly-by's previous (-1) or next (+1) shot: the arrow keys

// Airplane: a glTF model with metallic-roughness materials (constant factors), flattened into one mesh in model space
// (the nose along -Z, up along +Y, meters). The propeller's blades come last: they spin around the model's Z axis
// through the propeller's hub and are drawn as a translucent disk of motion-blurred copies.
const char* codeAirplaneCommon = R"(
struct AirplaneVertex {
  float px, py, pz;
  uint color;    // linear base color (RGBA8)
  float nx, ny, nz;
  uint material; // x = metallic, y = roughness (unorm8)
};
layout(std430, buffer_reference) readonly buffer AirplaneVertices {
  AirplaneVertex v[];
};
layout(push_constant) uniform constants {
  PerFrame perFrame;
  AirplaneVertices vertices;
  mat4 model;     // model -> camera-relative world (a rigid transform)
  vec4 propeller; // xy = the hub in model space, z = the blades' angle, w = the arc they sweep over during a frame
  uint copies;    // of the blades over that arc
} pc;
)";

const char* codeAirplaneVS = R"(
layout (location=0) out vec3 v_Normal;
layout (location=1) out vec3 v_WorldPos;
layout (location=2) out vec4 v_ShadowCoords;
layout (location=3) flat out vec3 v_Color;
layout (location=4) flat out vec2 v_Material;

%PER_FRAME%
%AIRPLANE_COMMON%

void main() {
  AirplaneVertex a = pc.vertices.v[gl_VertexIndex];
  vec3 p = vec3(a.px, a.py, a.pz);
  vec3 n = vec3(a.nx, a.ny, a.nz);
#ifdef BLADES
  float angle = pc.propeller.z + pc.propeller.w * (float(gl_InstanceIndex) + 0.5) / float(pc.copies);
  mat2 r = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
  p.xy = pc.propeller.xy + r * (p.xy - pc.propeller.xy);
  n.xy = r * n.xy;
#endif
  vec3 rel = (pc.model * vec4(p, 1.0)).xyz;
  v_Normal = mat3(pc.model) * n;
  v_WorldPos = rel + pc.perFrame.cameraPos.xyz;
  v_ShadowCoords = pc.perFrame.light * vec4(rel, 1.0);
  v_Color = unpackUnorm4x8(a.color).rgb;
  v_Material = unpackUnorm4x8(a.material).xy;
  gl_Position = pc.perFrame.proj * pc.perFrame.view * vec4(rel, 1.0);
}
)";

const char* codeAirplaneFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec3 v_WorldPos;
layout (location=2) in vec4 v_ShadowCoords;
layout (location=3) flat in vec3 v_Color;
layout (location=4) flat in vec2 v_Material;
layout (location=0) out vec4 out_FragColor;

%PER_FRAME%
%AIRPLANE_COMMON%
%SHADOW_FUNC%
%AERIAL_FUNC%

void main() {
  vec3 N = normalize(gl_FrontFacing ? v_Normal : -v_Normal);
  vec3 L = normalize(pc.perFrame.lightDir.xyz);
  vec3 V = normalize(pc.perFrame.cameraPos.xyz - v_WorldPos);
  vec3 base = v_Color;
  float metallic = v_Material.x;
  float roughness = max(v_Material.y, 0.1);
  // metals: a colored specular, approximated by a scalar F0 and a tint
  float peak = max(base.r, max(base.g, base.b));
  float F0 = mix(0.04, peak, metallic);
  vec3 tint = mix(vec3(1.0), base / max(peak, 1e-4), metallic);
  // in the open air: no SSAO and no horizon, the sky light (with its ground bounce) from all around
  vec3 E = sunIrradiance(v_WorldPos) * shadow(v_ShadowCoords);
  vec3 color = base * (1.0 - metallic) / PI * (E * max(dot(N, L), 0.0) + skyIrradiance(N)) +
               tint * (E * specularGGX(N, V, L, roughness, F0) + skySpecular(N, V, roughness, F0, 1.0));
#ifdef BLADES
  // the copies overlap: together the blades block about a third of the background, more of it towards the hub
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), 2.5 / float(pc.copies));
#else
  out_FragColor = vec4(outputRadiance(color, v_WorldPos), 1.0);
#endif
}
)";

struct AirplaneVertex {
  vec3 pos;
  uint32_t color; // linear base color, RGBA8
  vec3 normal;
  uint32_t material; // x = metallic, y = roughness (unorm8)
};
static_assert(sizeof(AirplaneVertex) == 32);

struct AirplaneMesh {
  std::vector<AirplaneVertex> vertices;
  std::vector<uint32_t> indices;
  uint32_t numBodyIndices = 0; // the airframe, then the propeller's blades
  vec2 hub = vec2(0.0f);       // the propeller's axis (along Z) in model space
};

// A binary glTF: every triangle primitive of the default scene, transformed into model space. The propeller is the node
// named "propeller": its primitives that reach out from its axis are the blades (its spinner turns unseen).
static AirplaneMesh loadAirplane(const std::vector<uint8_t>& glb) {
  AirplaneMesh mesh;
  cgltf_options options = {};
  cgltf_data* data = nullptr;
  if (glb.empty() || cgltf_parse(&options, glb.data(), glb.size(), &data) != cgltf_result_success)
    return mesh;
  if (cgltf_load_buffers(&options, data, nullptr) != cgltf_result_success) {
    cgltf_free(data);
    return mesh;
  }
  std::vector<uint32_t> blades;
  for (cgltf_size n = 0; n != data->nodes_count; n++) {
    const cgltf_node& node = data->nodes[n];
    if (!node.mesh)
      continue;
    mat4 world;
    cgltf_node_transform_world(&node, glm::value_ptr(world));
    const mat3 normalMatrix = glm::inverseTranspose(mat3(world));
    const bool propeller = node.name && !strcmp(node.name, "propeller");
    if (propeller)
      mesh.hub = vec2(world[3]);
    for (cgltf_size p = 0; p != node.mesh->primitives_count; p++) {
      const cgltf_primitive& prim = node.mesh->primitives[p];
      const cgltf_accessor* positions = nullptr;
      const cgltf_accessor* normals = nullptr;
      for (cgltf_size a = 0; a != prim.attributes_count; a++) {
        if (prim.attributes[a].type == cgltf_attribute_type_position)
          positions = prim.attributes[a].data;
        if (prim.attributes[a].type == cgltf_attribute_type_normal)
          normals = prim.attributes[a].data;
      }
      if (prim.type != cgltf_primitive_type_triangles || !positions || !normals)
        continue;
      vec4 baseColor(0.8f, 0.8f, 0.8f, 1.0f);
      float metallic = 1.0f, roughness = 1.0f;
      if (prim.material && prim.material->has_pbr_metallic_roughness) {
        const cgltf_pbr_metallic_roughness& pbr = prim.material->pbr_metallic_roughness;
        baseColor = glm::make_vec4(pbr.base_color_factor);
        metallic = pbr.metallic_factor;
        roughness = pbr.roughness_factor;
      }
      const uint32_t color = glm::packUnorm4x8(baseColor);
      const uint32_t material = glm::packUnorm4x8(vec4(metallic, roughness, 0.0f, 0.0f));
      const uint32_t first = (uint32_t)mesh.vertices.size();
      float reach = 0.0f;
      for (cgltf_size v = 0; v != positions->count; v++) {
        vec3 pos, normal;
        cgltf_accessor_read_float(positions, v, glm::value_ptr(pos), 3);
        cgltf_accessor_read_float(normals, v, glm::value_ptr(normal), 3);
        pos = vec3(world * vec4(pos, 1.0f));
        mesh.vertices.push_back({pos, color, glm::normalize(normalMatrix * normal), material});
        reach = std::max(reach, glm::length(vec2(pos) - mesh.hub));
      }
      std::vector<uint32_t>& out = propeller && reach > 0.5f ? blades : mesh.indices;
      const cgltf_size count = prim.indices ? prim.indices->count : positions->count;
      for (cgltf_size i = 0; i != count; i++)
        out.push_back(first + (uint32_t)(prim.indices ? cgltf_accessor_read_index(prim.indices, i) : i));
    }
  }
  cgltf_free(data);
  mesh.numBodyIndices = (uint32_t)mesh.indices.size();
  mesh.indices.insert(mesh.indices.end(), blades.begin(), blades.end());
  return mesh;
}

// snow cover as a function of the season [0..4)
// a compute shader and its pipeline: LightweightVK creates the pipeline when it is first bound, from the module
struct ComputeProgram {
  lvk::Holder<lvk::ShaderModuleHandle> module;
  lvk::Holder<lvk::ComputePipelineHandle> pipeline;
  operator lvk::ComputePipelineHandle() const {
    return pipeline;
  }
};

// workgroups of tile x tile invocations covering width x height
static lvk::Dimensions numGroups(uint32_t width, uint32_t height, uint32_t tile) {
  return {(width + tile - 1) / tile, (height + tile - 1) / tile, 1};
}

static float snowFromSeason(float s) {
  return std::max(1.0f - glm::smoothstep(0.35f, 0.8f, s), glm::smoothstep(3.75f, 3.98f, s));
}

static const char* seasonName(float s) {
  constexpr const char* names[] = {"Winter", "Spring", "Summer", "Fall"};
  return names[std::clamp(int(s + 0.5f) % 4, 0, 3)];
}

// Uncompressed video (see --record): an OpenDML AVI of bottom-up 24-bit frames in RIFF segments under 1 GB each (no 4 GB
// limit), which players and editors take as is
struct AviWriter {
  static constexpr uint64_t kSegmentBytes = 1ull << 30;
  static constexpr uint32_t kMaxSegments = 4096; // the super index's room: 4 TB
  FILE* file = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t rowBytes = 0;
  uint32_t frames = 0;
  uint32_t framesFirstSegment = 0;
  uint64_t pos = 0;
  uint64_t riffAt = 0;
  uint64_t moviAt = 0;
  uint64_t avihAt = 0;
  uint64_t strhAt = 0;
  uint64_t indxAt = 0;
  uint64_t dmlhAt = 0;
  std::vector<uint32_t> chunks; // this segment's frames: their data's offsets from moviAt
  std::vector<uint8_t> row;
  std::vector<uint8_t> superIndex; // per segment: its ix00's offset, size, frames
  std::vector<uint8_t> buf;

  void put16(uint32_t v) {
    buf.insert(buf.end(), {uint8_t(v), uint8_t(v >> 8)});
  }
  void put32(uint32_t v) {
    buf.insert(buf.end(), {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)});
  }
  void put64(uint64_t v) {
    put32(uint32_t(v));
    put32(uint32_t(v >> 32));
  }
  void putFourCC(const char* c) {
    buf.insert(buf.end(), c, c + 4);
  }
  void flush() {
    fwrite(buf.data(), 1, buf.size(), file);
    pos += buf.size();
    buf.clear();
  }
  void seek(uint64_t at) {
#if defined(_WIN32)
    _fseeki64(file, int64_t(at), SEEK_SET);
#else
    fseeko(file, off_t(at), SEEK_SET);
#endif
  }
  void patch(uint64_t at, const std::vector<uint8_t>& bytes) {
    seek(at);
    fwrite(bytes.data(), 1, bytes.size(), file);
    seek(pos);
  }
  void patch32(uint64_t at, uint32_t v) {
    patch(at, {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)});
  }
  bool open(const char* fileName, uint32_t w, uint32_t h, float fps) {
    file = fopen(fileName, "wb");
    if (!file)
      return false;
    width = w;
    height = h;
    rowBytes = (w * 3 + 3) & ~3u;
    row.resize(rowBytes);
    const uint32_t frameBytes = rowBytes * h;
    const uint32_t rate = uint32_t(fps * 1000.0f + 0.5f);
    putFourCC("RIFF");
    put32(0);
    putFourCC("AVI ");
    putFourCC("LIST");
    put32(4 + (8 + 56) + (12 + (8 + 56) + (8 + 40) + (8 + 24 + 16 * kMaxSegments)) + (12 + 8 + 248));
    putFourCC("hdrl");
    putFourCC("avih");
    put32(56);
    avihAt = pos + buf.size();
    put32(uint32_t(1e6f / fps));
    put32(uint32_t(frameBytes * fps));
    for (const uint32_t v : {0u, 0u, 0u, 0u, 1u, frameBytes, w, h, 0u, 0u, 0u, 0u}) // flags, frames (patched), streams...
      put32(v);
    putFourCC("LIST");
    put32(4 + (8 + 56) + (8 + 40) + (8 + 24 + 16 * kMaxSegments));
    putFourCC("strl");
    putFourCC("strh");
    put32(56);
    strhAt = pos + buf.size();
    putFourCC("vids");
    putFourCC("DIB ");
    for (const uint32_t v : {0u, 0u, 0u, 1000u, rate, 0u, 0u, frameBytes, ~0u, 0u}) // ..., scale, rate, start, length (patched)
      put32(v);
    put16(0);
    put16(0);
    put16(w);
    put16(h);
    putFourCC("strf");
    put32(40);
    for (const uint32_t v : {40u, w, h})
      put32(v);
    put16(1);  // planes
    put16(24); // bits
    for (const uint32_t v : {0u, frameBytes, 0u, 0u, 0u, 0u})
      put32(v);
    putFourCC("indx");
    put32(24 + 16 * kMaxSegments);
    indxAt = pos + buf.size();
    put16(4); // longs per entry
    buf.insert(buf.end(), {0, 0}); // an index of indexes
    put32(0);
    putFourCC("00db");
    buf.resize(buf.size() + 12 + 16 * kMaxSegments);
    putFourCC("LIST");
    put32(4 + 8 + 248);
    putFourCC("odml");
    putFourCC("dmlh");
    put32(248);
    dmlhAt = pos + buf.size();
    buf.resize(buf.size() + 248);
    flush();
    beginMovi();
    return true;
  }
  void beginMovi() {
    moviAt = pos;
    putFourCC("LIST");
    put32(0);
    putFourCC("movi");
    flush();
  }
  void endSegment() {
    const uint64_t ixAt = pos;
    putFourCC("ix00");
    put32(24 + 8 * uint32_t(chunks.size()));
    put16(2); // longs per entry
    buf.insert(buf.end(), {0, 1}); // an index of chunks
    put32(uint32_t(chunks.size()));
    putFourCC("00db");
    put64(moviAt);
    put32(0);
    for (const uint32_t offset : chunks) {
      put32(offset);
      put32(rowBytes * height);
    }
    flush();
    patch32(moviAt + 4, uint32_t(pos - moviAt - 8));
    patch32(riffAt + 4, uint32_t(pos - riffAt - 8));
    const uint64_t ixSize = 8 + 24 + 8 * chunks.size();
    for (int i = 0; i != 8; i++)
      superIndex.push_back(uint8_t(ixAt >> (8 * i)));
    for (const uint32_t v : {uint32_t(ixSize), uint32_t(chunks.size())})
      for (int i = 0; i != 4; i++)
        superIndex.push_back(uint8_t(v >> (8 * i)));
    if (!framesFirstSegment)
      framesFirstSegment = uint32_t(chunks.size());
    chunks.clear();
  }
  // RGBA or BGRA, top-down
  void writeFrame(const uint8_t* pixels, bool bgra) {
    const uint32_t frameBytes = rowBytes * height;
    const bool segmentFull = !chunks.empty() && pos - riffAt + 8 + frameBytes + 32 + 8 * (chunks.size() + 1) > kSegmentBytes;
    if (segmentFull && superIndex.size() / 16 + 1 < kMaxSegments) {
      endSegment();
      riffAt = pos;
      putFourCC("RIFF");
      put32(0);
      putFourCC("AVIX");
      flush();
      beginMovi();
    }
    putFourCC("00db");
    put32(frameBytes);
    flush();
    chunks.push_back(uint32_t(pos - moviAt));
    const int r = bgra ? 2 : 0;
    for (uint32_t y = height; y-- > 0;) {
      const uint8_t* src = pixels + size_t(y) * width * 4;
      for (uint32_t x = 0; x != width; x++, src += 4) {
        row[3 * x + 0] = src[2 - r];
        row[3 * x + 1] = src[1];
        row[3 * x + 2] = src[r];
      }
      fwrite(row.data(), 1, rowBytes, file);
    }
    pos += frameBytes;
    frames++;
  }
  void close() {
    endSegment();
    patch32(avihAt + 16, framesFirstSegment);
    patch32(strhAt + 32, frames);
    patch32(dmlhAt, frames);
    patch32(indxAt + 4, uint32_t(superIndex.size() / 16));
    patch(indxAt + 24, superIndex);
    fclose(file);
    file = nullptr;
  }
};

VULKAN_APP_MAIN {
  const VulkanAppConfig cfg{
      .width = -90,
      .height = -90,
      .resizable = true,
      .initialCameraPos = vec3(0.0f, 2.2f, 11.0f),
      .initialCameraTarget = vec3(0.0f, 2.0f, 0.0f),
      .contextConfig = {.enableFragmentShadingRate = true}, // the impostors in the shadow map (see drawImpostors())
  };
  VULKAN_APP_DECLARE(app, cfg);

  lvk::IContext* ctx = app.ctx_.get();

  // command line: --camera-preset <n> --camera-offset <x> <y> <z> --season <0..4> --sun <elevation> <azimuth> --exposure <e>
  // --clouds <coverage 0..1> --no-clouds --rain <0..1> --weather <s> --lightning <s> --flyby [--flyby-time <seconds>]
  // --airplane --no-occlusion --no-shadow-cache --tree-shadow-distance <m>
  // --record <file.avi> [--record-fps <n>] [--record-frames <n>]: an uncompressed video (see recordFrame())
  int initialPreset = 0;
  float mistDensity = 0.0003f; // the mist near the ground (1/m): the light shafts through the crowns
  vec3 cameraOffset(0.0f); // moves the camera preset (repeatable motion tests together with --screenshot-frame)
  float season = 2.0f; // summer
  float sunElevation = 15.0f; // degrees from horizontal
  float sunAzimuth = 125.0f; // degrees around Y axis
  float exposure = 6.0f;
  bool autoExposure = true;
  float exposureCompensation = 0.0f; // EV
  bool logTimings = false; // print the GPU pass timings every 120 frames
  const char* recordFile = nullptr;
  float recordFps = 30.0f; // at most 30
  uint32_t recordFrames = 0; // 0: the rest of the fly-by (--flyby), or 10 s
  bool noGrass = false;
  bool noForest = false;
  bool noOcclusion = false; // the forest without occlusion culling (for comparisons)
  float initialTreeShadowDistance = 0.0f; // the far cascade's half-size (0: the default)
  bool noShadowCache = false; // the far cascade drawn whole every frame (for comparisons)
  bool cloudsEnabled = true;
  float cloudCoverage = 0.45f;
  float rainAmount = 0.0f; // [0..1]
  float weatherStart = -1.0f; // s: the weather cycle starts at this time of it (see kForecast), < 0 = off
  float firstLightning = -1.0f; // s: the first strike (repeatable shots), < 0 = at random
  bool flybyAtStart = false; // the demo plays its fly-by from the start
  float flybyStartTime = 0.0f; // seconds into the fly-by (repeatable shots together with --screenshot-frame)
  bool airplaneEnabled = false; // the airplane in the free camera too
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--camera-preset") && i + 1 < argc)
      initialPreset = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--camera-offset") && i + 3 < argc) {
      cameraOffset.x = (float)atof(argv[++i]);
      cameraOffset.y = (float)atof(argv[++i]);
      cameraOffset.z = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--season") && i + 1 < argc)
      season = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--sun") && i + 2 < argc) {
      sunElevation = (float)atof(argv[++i]);
      sunAzimuth = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--mist") && i + 1 < argc) {
      mistDensity = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--exposure") && i + 1 < argc) {
      exposure = (float)atof(argv[++i]);
      autoExposure = false;
    } else if (!strcmp(argv[i], "--clouds") && i + 1 < argc) {
      cloudCoverage = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--rain") && i + 1 < argc) {
      rainAmount = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--lightning") && i + 1 < argc) {
      firstLightning = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--weather") && i + 1 < argc) {
      weatherStart = std::max((float)atof(argv[++i]), 0.0f);
    } else if (!strcmp(argv[i], "--no-clouds")) {
      cloudsEnabled = false;
    } else if (!strcmp(argv[i], "--no-grass"))
      noGrass = true;
    else if (!strcmp(argv[i], "--no-forest"))
      noForest = true;
    else if (!strcmp(argv[i], "--no-occlusion"))
      noOcclusion = true;
    else if (!strcmp(argv[i], "--tree-shadow-distance") && i + 1 < argc)
      initialTreeShadowDistance = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--no-shadow-cache"))
      noShadowCache = true;
    else if (!strcmp(argv[i], "--profile"))
      logTimings = true;
    else if (!strcmp(argv[i], "--flyby"))
      flybyAtStart = true;
    else if (!strcmp(argv[i], "--airplane"))
      airplaneEnabled = true;
    else if (!strcmp(argv[i], "--record") && i + 1 < argc)
      recordFile = argv[++i];
    else if (!strcmp(argv[i], "--record-fps") && i + 1 < argc)
      recordFps = std::clamp((float)atof(argv[++i]), 1.0f, 30.0f);
    else if (!strcmp(argv[i], "--record-frames") && i + 1 < argc)
      recordFrames = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--flyby-time") && i + 1 < argc) {
      flybyAtStart = true;
      flybyStartTime = (float)atof(argv[++i]);
    }
  }

  // Inject shared GLSL snippets into %PLACEHOLDER%s; snippets may contain other snippets (repeated ones have include guards)
  // coarse shading (see kCoarseImpostorBucket) if the device has 2x2 fragments
  const lvk::Dimensions coarseRate = [ctx]() {
    const ldr::Span<const lvk::Dimensions> rates = ctx->getSupportedFragmentShadingRates();
    const lvk::Dimensions rate = {2u, 2u, 1};
    return std::find(rates.begin(), rates.end(), rate) != rates.end() ? rate : lvk::Dimensions{};
  }();
  const bool hasCoarseRate = coarseRate.width > 1;
  bool coarseShading = hasCoarseRate; // the far impostors, the grass and the terrain (the UI can turn it off)
  const std::string shaderConstants = makeShaderConstants(hasCoarseRate);
  auto buildShader = [&shaderConstants](const char* src) -> std::string {
    struct Snippet {
      const char* placeholder;
      const char* code;
    };
    const Snippet snippets[] = {
        {"%BINDLESS%", codeBindless},
        {"%RESOLVE_FUNC%", codeResolveFunc},
        {"%PER_FRAME%", codePerFrame},
        {"%TERRAIN_MAP%", codeTerrainMap},
        {"%TERRAIN_FUNC%", codeTerrainFunc},
        {"%SHADOW_FUNC%", codeShadowFunc},
        {"%WIND_FUNC%", codeWindFunc},
        {"%NOISE_FUNC%", codeNoiseFunc},
        {"%TREE_COMMON%", codeTreeCommon},
        {"%TREE_WIND%", codeTreeWind},
        {"%LEAF_SHAPE%", codeLeafShape},
        {"%HASH_FUNC%", codeHashFunc},
        {"%ATMOSPHERE_FUNC%", codeAtmosphereFunc},
        {"%SKY_LIGHT%", codeSkyLight},
        {"%CLOUD_PARAMS%", codeCloudParams},
        {"%CLOUD_FUNC%", codeCloudFunc},
        {"%AERIAL_FUNC%", codeAerialFunc},
        {"%LANDSCAPE_FUNC%", codeLandscapeFunc},
        {"%GRASS_FUNC%", codeGrassFunc},
        {"%GRASS_PC%", codeGrassPC},
        {"%OCCLUSION_FUNC%", codeOcclusionFunc},
        {"%STEM_PC%", codeStemPC},
        {"%LEAF_PC%", codeLeafPC},
        {"%COVERAGE_FUNC%", codeCoverageFunc},
        {"%IMPOSTOR_FUNC%", codeImpostorFunc},
        {"%TERRAIN_LAYOUT%", codeTerrainLayout},
        {"%CROWN_FUNC%", codeCrownFunc},
        {"%CROWN_OUT%", codeCrownOut},
        {"%AIRPLANE_COMMON%", codeAirplaneCommon},
        {"%RAIN_PC%", codeRainPC},
        {"%BOLT_PC%", codeBoltPC},
        {"%CONSTS%", shaderConstants.c_str()},
    };
    std::string s(src);
    for (bool replaced = true; replaced;) {
      replaced = false;
      for (const Snippet& snippet : snippets) {
        const size_t pos = s.find(snippet.placeholder);
        if (pos != std::string::npos) {
          s.replace(pos, strlen(snippet.placeholder), snippet.code);
          replaced = true;
        }
      }
    }
    return s;
  };
  auto createShader = [&](const char* src, lvk::ShaderStage stage, const char* debugName) {
    const std::string code = buildShader(src);
    return ctx->createShaderModule({code.c_str(), stage, debugName});
  };
  // the same shader with preprocessor definitions in front of it
  auto createShaderVariant = [&](const char* defines, const char* src, lvk::ShaderStage stage, const char* debugName) {
    const std::string code = std::string(defines) + buildShader(src);
    return ctx->createShaderModule({code.c_str(), stage, debugName});
  };
  // debugName: "Pipeline: <name>", a string literal (the pipeline keeps it until it is created)
  auto createComputeProgram = [&](const char* src, const char* debugName, const char* defines = "") {
    const std::string moduleName = std::string("Shader Module: ") + (strchr(debugName, ':') + 2);
    lvk::Holder<lvk::ShaderModuleHandle> module = createShaderVariant(defines, src, lvk::Stage_Comp, moduleName.c_str());
    lvk::Holder<lvk::ComputePipelineHandle> pipeline = ctx->createComputePipeline({.smComp = module, .debugName = debugName});
    return ComputeProgram{.module = std::move(module), .pipeline = std::move(pipeline)};
  };
  // a texture the compute shaders write and the other passes sample (3D with a depth)
  auto createStorageTexture = [ctx](lvk::Dimensions dimensions, lvk::Format format, const char* debugName) {
    return ctx->createTexture({
        .type = dimensions.depth > 1 ? lvk::TextureType_3D : lvk::TextureType_2D,
        .format = format,
        .dimensions = dimensions,
        .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
        .debugName = debugName,
    });
  };
  // a storage buffer in device memory (data: its initial contents, or none)
  auto createDeviceBuffer = [ctx](size_t size, const void* data, const char* debugName) {
    return ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = size,
        .data = data,
        .debugName = debugName,
    });
  };

  // Terrain: generate the heightmaps and attributes on the GPU, then read the heights back for the CPU
  auto createTerrainTexture = [ctx](uint32_t size, lvk::Format format, const char* debugName) {
    return ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = format,
        .dimensions = {size, size},
        .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
        .numMipLevels = lvk::calcNumMipLevels(size, size),
        .debugName = debugName,
    });
  };
  lvk::Holder<lvk::TextureHandle> texHeight = createTerrainTexture(kHeightmapSize, lvk::Format_R_F32, "Texture: heightmap");
  lvk::Holder<lvk::TextureHandle> texHeightFar = createTerrainTexture(kFarHeightmapSize, lvk::Format_R_F32, "Texture: heightmap (far)");
  lvk::Holder<lvk::TextureHandle> texAttrib = createTerrainTexture(kHeightmapSize, lvk::Format_RGBA_UN8, "Texture: terrain attributes");
  lvk::Holder<lvk::TextureHandle> texAttribFar =
      createTerrainTexture(kFarHeightmapSize, lvk::Format_RGBA_UN8, "Texture: terrain attributes (far)");
  lvk::Holder<lvk::TextureHandle> texEco = createTerrainTexture(kHeightmapSize, lvk::Format_RGBA_UN8, "Texture: terrain ecology");
  lvk::Holder<lvk::TextureHandle> texEcoFar =
      createTerrainTexture(kFarHeightmapSize, lvk::Format_RGBA_UN8, "Texture: terrain ecology (far)");
  std::vector<uint8_t> attribNear; // CPU copy of the near attributes (canopy cover for the camera presets)
  lvk::Holder<lvk::SamplerHandle> terrainSampler = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: terrain",
  });

  // Atmosphere LUTs
  lvk::Holder<lvk::TextureHandle> texTransmittance =
      createStorageTexture({kTransmittanceLutW, kTransmittanceLutH}, lvk::Format_RGBA_F16, "Texture: transmittance LUT");
  lvk::Holder<lvk::TextureHandle> texMultiScat =
      createStorageTexture({kMultiScatLutSize, kMultiScatLutSize}, lvk::Format_RGBA_F16, "Texture: multiple scattering LUT");
  lvk::Holder<lvk::TextureHandle> texSkyView =
      createStorageTexture({kSkyViewLutW, kSkyViewLutH}, lvk::Format_RGBA_F16, "Texture: sky-view LUT");
  lvk::Holder<lvk::TextureHandle> texAerial =
      createStorageTexture({kAerialLutW, kAerialLutH, kAerialLutSize}, lvk::Format_RGBA_F16, "Texture: aerial perspective LUT");
  lvk::Holder<lvk::TextureHandle> texAerialT = createStorageTexture(
      {kAerialLutW, kAerialLutH, kAerialLutSize}, lvk::Format_RGBA_F16, "Texture: aerial perspective transmittance LUT");
  lvk::Holder<lvk::TextureHandle> texSkyShadow =
      createStorageTexture({kAerialLutW, kAerialLutH}, lvk::Format_RGBA_F16, "Texture: sky shadows");
  lvk::Holder<lvk::SamplerHandle> atmosphereSampler = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .wrapW = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: atmosphere",
  });

  const ComputeProgram pipelineTransmittance = createComputeProgram(codeTransmittanceLutCompute, "Pipeline: transmittance LUT");
  const ComputeProgram pipelineMultiScat = createComputeProgram(codeMultiScatLutCompute, "Pipeline: multiple scattering LUT");

  Heightfield heightfield;
  TerrainQuadtree quadtree;
  {
    const double t0 = glfwGetTime();
    const ComputeProgram pipelineErode = createComputeProgram(codeTerrainErodeCompute, "Pipeline: terrain erosion");
    const ComputeProgram pipelineGen = createComputeProgram(codeTerrainGenCompute, "Pipeline: terrain gen");
    const ComputeProgram pipelineAttrib = createComputeProgram(codeTerrainAttribCompute, "Pipeline: terrain attributes");

    // 1. the macro relief: uplift and erosion over the far extent (ping-pong; in batches, so no submission runs for long)
    lvk::Holder<lvk::TextureHandle> texMacro[2];
    for (uint32_t i = 0; i != 2; i++)
      texMacro[i] = createStorageTexture({kMacroSize, kMacroSize}, lvk::Format_RGBA_F32, "Texture: macro relief");
    for (uint32_t step = 0; step <= kErosionSteps;) {
      lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
      buffer.cmdBindComputePipeline(pipelineErode);
      for (const uint32_t end = std::min(step + 250, kErosionSteps + 1); step != end; step++) {
        lvk::TextureHandle src = texMacro[(step + 1) & 1], dst = texMacro[step & 1];
        const struct {
          vec2 origin;
          float texel;
          uint32_t size, texIn, texOut, init;
        } erodePC = {vec2(-kFarHalf), 2.0f * kFarHalf / kMacroSize, kMacroSize, src.index(), dst.index(), step == 0 ? 1u : 0u};
        lvk::TextureHandle images[] = {src, dst};
        buffer.cmdPushConstants(erodePC);
        buffer.cmdDispatch(numGroups(kMacroSize, kMacroSize, 16), {.storageImages = images});
      }
      ctx->wait(ctx->submit(buffer));
    }
    const lvk::TextureHandle macro = texMacro[kErosionSteps & 1];
    const double tErosion = glfwGetTime();

    // 2. heightmaps: the macro relief and their detail
    struct TerrainMaps {
      lvk::TextureHandle height, attrib, eco;
      uint32_t size;
      float half;
      int32_t octaves;
    };
    const TerrainMaps maps[] = {
        {texHeight, texAttrib, texEco, kHeightmapSize, kWorldHalf, 6},
        {texHeightFar, texAttribFar, texEcoFar, kFarHeightmapSize, kFarHalf, 3},
    };
    {
      lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
      for (const TerrainMaps& m : maps) {
        const struct {
          vec2 origin;
          float texel;
          uint32_t size;
          uint32_t texOut;
          int32_t octaves;
          uint32_t texMacro;
          float macroHalf;
          uint32_t macroSize;
        } genPC = {vec2(-m.half), 2.0f * m.half / m.size, m.size, m.height.index(), m.octaves, macro.index(), kFarHalf, kMacroSize};
        lvk::TextureHandle sampledImages[] = {macro};
        buffer.cmdBindComputePipeline(pipelineGen);
        buffer.cmdPushConstants(genPC);
        buffer.cmdDispatch(numGroups(m.size, m.size, 16), {.sampledImages = sampledImages, .storageImages = {m.height}});
      }
      ctx->wait(ctx->submit(buffer));
    }
    heightfield.nearH.resize((size_t)kHeightmapSize * kHeightmapSize);
    heightfield.farH.resize((size_t)kFarHeightmapSize * kFarHeightmapSize);
    ctx->download(texHeight, {.dimensions = {kHeightmapSize, kHeightmapSize, 1}}, heightfield.nearH.data());
    ctx->download(texHeightFar, {.dimensions = {kFarHeightmapSize, kFarHeightmapSize, 1}}, heightfield.farH.data());

    // 3. hydrology on the CPU: where the water gathers (both maps in parallel)
    constexpr uint32_t kWetnessSize = 1024;
    std::vector<uint8_t> wetNear, wetFar;
    {
      std::thread farThread(
          [&] { wetFar = computeWetness(heightfield.farH, kFarHeightmapSize, 2.0f * kFarHalf / kFarHeightmapSize, kWetnessSize); });
      wetNear = computeWetness(heightfield.nearH, kHeightmapSize, 2.0f * kWorldHalf / kHeightmapSize, kWetnessSize);
      farThread.join();
    }
    const double tWet = glfwGetTime();
    lvk::Holder<lvk::TextureHandle> texWetness[2];
    for (uint32_t i = 0; i != 2; i++) {
      texWetness[i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_R_UN8,
          .dimensions = {kWetnessSize, kWetnessSize},
          .usage = lvk::TextureUsageBits_Sampled,
          .data = i == 0 ? wetNear.data() : wetFar.data(),
          .debugName = "Texture: wetness",
      });
    }

    // 4. attributes and ecology, mipmaps and the static atmosphere LUTs
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    for (uint32_t i = 0; i != 2; i++) {
      const TerrainMaps& m = maps[i];
      const struct {
        vec2 origin;
        float texel;
        uint32_t size;
        uint32_t texHeight;
        uint32_t texOut;
        uint32_t texWetness;
        uint32_t texEcoOut;
        uint32_t samp;
      } attribPC = {vec2(-m.half),
                    2.0f * m.half / m.size,
                    m.size,
                    m.height.index(),
                    m.attrib.index(),
                    texWetness[i].index(),
                    m.eco.index(),
                    terrainSampler.index()};
      lvk::TextureHandle sampledImages[] = {m.height, texWetness[i]};
      lvk::TextureHandle storageImages[] = {m.attrib, m.eco};
      buffer.cmdBindComputePipeline(pipelineAttrib);
      buffer.cmdPushConstants(attribPC);
      buffer.cmdDispatch(numGroups(m.size, m.size, 16), {.sampledImages = sampledImages, .storageImages = storageImages});
      buffer.cmdGenerateMipmap(m.height);
      buffer.cmdGenerateMipmap(m.attrib);
      buffer.cmdGenerateMipmap(m.eco);
    }
    ctx->wait(ctx->submit(buffer));
    attribNear.resize((size_t)kHeightmapSize * kHeightmapSize * 4);
    ctx->download(texAttrib, {.dimensions = {kHeightmapSize, kHeightmapSize, 1}}, attribNear.data());
    LLOGL("Terrain: erosion in %.0f ms, heightmaps and wetness in %.0f ms\n", (tErosion - t0) * 1000.0, (tWet - tErosion) * 1000.0);

    const double t1 = glfwGetTime();
    quadtree.build(heightfield);
    const vec2 range = quadtree.minMax[kTerrainLevels - 1][0];
    LLOGL("Terrain: generated in %.0f ms, quadtree in %.0f ms, heights %.1f..%.1f m\n",
          (t1 - t0) * 1000.0,
          (glfwGetTime() - t1) * 1000.0,
          range.x,
          range.y);
  }
  auto groundHeight = [&heightfield](float x, float z) { return heightfield.height(x, z); };
  const float terrainMaxHeight = quadtree.minMax[kTerrainLevels - 1][0].y + 1.0f;

  // Generate trees
  std::vector<TreeSegment> treeSegments;
  std::vector<TreeLeaf> treeLeaves;
  std::vector<TreeInfo> treeInfos;
  uint32_t levelOffset[kMaxStemLevels] = {};
  uint32_t speciesCount[Species_Count] = {};
  uint32_t fieldSegCount[kMaxStemLevels] = {};
  uint32_t fieldLeafCount = 0;
  uint32_t protoSegFirst[kNumForestProtos][kMaxStemLevels] = {};
  uint32_t protoSegCount[kNumForestProtos][kMaxStemLevels] = {};
  uint32_t protoLeafFirst[kNumForestProtos] = {};
  uint32_t protoLeafCount[kNumForestProtos] = {};
  vec4 protoSphere[kNumForestProtos] = {};
  float protoExtinction[kNumForestProtos] = {}; // mean extinction of the crown (1/m), for the impostors' self-shadowing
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
      base.y = groundHeight(base.x, base.z) - 0.15f; // sink the trunk into the ground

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

    for (uint32_t l = 0; l != kMaxStemLevels; l++)
      fieldSegCount[l] = (uint32_t)segmentsByLevel[l].size();
    fieldLeafCount = (uint32_t)treeLeaves.size();

    // forest prototypes: forest-sized trees grown in their local space (base at the origin)
    const SpeciesId protoSpecies[kNumForestProtos] = {Species_Spruce,
                                                      Species_Spruce,
                                                      Species_Spruce,
                                                      Species_Birch,
                                                      Species_Birch,
                                                      Species_Maple,
                                                      Species_Maple,
                                                      Species_Oak,
                                                      Species_Oak,
                                                      // the giants (see below)
                                                      Species_Oak,
                                                      Species_Oak,
                                                      Species_Oak,
                                                      Species_Oak,
                                                      Species_Maple,
                                                      Species_Maple};
    for (uint32_t p = 0; p != kNumForestProtos; p++) {
      Species sp = species[protoSpecies[p]];
      sp.scale *= 2.4f;
      sp.scaleV *= 2.0f;
      sp.leafScale *= 1.9f;
      if (p >= kNumForestProtos - kNumGiants)
        sp = makeGiant(sp, p - (kNumForestProtos - kNumGiants));

      size_t segStart[kMaxStemLevels];
      for (uint32_t l = 0; l != kMaxStemLevels; l++)
        segStart[l] = segmentsByLevel[l].size();
      const size_t leafStart = treeLeaves.size();

      TreeBuilder builder(sp, (uint32_t)treeInfos.size(), treeRng, segmentsByLevel, treeLeaves);
      const float height = builder.build(vec3(0.0f));
      protoExtinction[p] = computeCanopyAO(segmentsByLevel, segStart, treeLeaves, leafStart);
      treeInfos.push_back({
          .base = vec4(0.0f, 0.0f, 0.0f, float(protoSpecies[p])),
          .params = vec4((dist01(treeRng) - 0.5f) * 0.25f, sp.evergreen ? 1.0f : 0.0f, float(sp.lobes), sp.lobeDepth),
          .extra = vec4(height, sp.gnarl, float(p) * 17.31f, 0.0f),
      });

      // bounding sphere of the stems and leaves
      vec3 mn(FLT_MAX), mx(-FLT_MAX);
      for (uint32_t l = 0; l != kMaxStemLevels; l++) {
        for (size_t i = segStart[l]; i != segmentsByLevel[l].size(); i++) {
          const TreeSegment& seg = segmentsByLevel[l][i];
          mn = glm::min(mn, glm::min(seg.p0 - seg.r0, seg.p1 - seg.r1));
          mx = glm::max(mx, glm::max(seg.p0 + seg.r0, seg.p1 + seg.r1));
        }
        protoSegFirst[p][l] = (uint32_t)segStart[l];
        protoSegCount[p][l] = uint32_t(segmentsByLevel[l].size() - segStart[l]);
      }
      for (size_t i = leafStart; i != treeLeaves.size(); i++) {
        mn = glm::min(mn, treeLeaves[i].pos - treeLeaves[i].size);
        mx = glm::max(mx, treeLeaves[i].pos + treeLeaves[i].size);
      }
      const vec3 center = 0.5f * (mn + mx);
      float radius = 0.0f;
      for (uint32_t l = 0; l != kMaxStemLevels; l++)
        for (size_t i = segStart[l]; i != segmentsByLevel[l].size(); i++)
          radius = std::max(radius, glm::length(segmentsByLevel[l][i].p1 - center) + segmentsByLevel[l][i].r1);
      for (size_t i = leafStart; i != treeLeaves.size(); i++)
        radius = std::max(radius, glm::length(treeLeaves[i].pos - center) + treeLeaves[i].size * 1.2f);
      protoSphere[p] = vec4(center, radius);
      protoLeafFirst[p] = (uint32_t)leafStart;
      protoLeafCount[p] = uint32_t(treeLeaves.size() - leafStart);
    }

    // concatenate stem levels (one draw call per level) and remap the encoded segment references
    for (uint32_t l = 0; l != kMaxStemLevels; l++) {
      levelOffset[l] = (uint32_t)treeSegments.size();
      treeSegments.insert(treeSegments.end(), segmentsByLevel[l].begin(), segmentsByLevel[l].end());
    }
    auto remap = [&levelOffset](uint32_t encoded) {
      return encoded == kNoParent ? kNoParent : levelOffset[encoded >> 28] + (encoded & 0x0FFFFFFFu);
    };
    for (TreeSegment& s : treeSegments)
      s.parent = remap(s.parent);
    for (TreeLeaf& l : treeLeaves)
      l.segment = remap(l.segment);
    for (uint32_t p = 0; p != kNumForestProtos; p++)
      for (uint32_t l = 0; l != kMaxStemLevels; l++)
        protoSegFirst[p][l] += levelOffset[l];
  }
  const uint32_t totalSegments = (uint32_t)treeSegments.size();
  const uint32_t animLevelFirst[kMaxStemLevels] = {levelOffset[0], levelOffset[1], levelOffset[2], levelOffset[3]};
  const uint32_t totalLeaves = (uint32_t)treeLeaves.size();
  const std::vector<LeafShape> leafShapes = makeLeafShapes();
  // the leaves are drawn in clusters: the field trees' first, then each prototype's
  std::vector<LeafCluster> leafClusters;
  buildLeafClusters(treeLeaves, 0, fieldLeafCount, treeSegments, leafShapes, leafClusters);
  const uint32_t fieldClusterCount = (uint32_t)leafClusters.size();
  uint32_t protoClusterFirst[kNumForestProtos] = {};
  uint32_t protoClusterCount[kNumForestProtos] = {};
  for (uint32_t p = 0; p != kNumForestProtos; p++) {
    protoClusterFirst[p] = (uint32_t)leafClusters.size();
    buildLeafClusters(treeLeaves, protoLeafFirst[p], protoLeafCount[p], treeSegments, leafShapes, leafClusters);
    protoClusterCount[p] = uint32_t(leafClusters.size() - protoClusterFirst[p]);
  }

  LLOGL("Trees: %u, stem segments: %u, leaves/blossoms/fruits: %u in %u clusters\n",
        (uint32_t)treeInfos.size(),
        totalSegments,
        totalLeaves,
        (uint32_t)leafClusters.size());

  lvk::Holder<lvk::BufferHandle> bufTreeSegments =
      createDeviceBuffer(treeSegments.size() * sizeof(TreeSegment), treeSegments.data(), "Buffer: tree segments");

  lvk::Holder<lvk::BufferHandle> bufSegmentAnims =
      createDeviceBuffer(treeSegments.size() * sizeof(SegmentAnim) * kAnimSlots, nullptr, "Buffer: tree segment animation");
  // the trees' poses: a variant after another, then the rest pose (zero)
  lvk::Holder<lvk::BufferHandle> bufSegmentPoses =
      createDeviceBuffer(treeSegments.size() * sizeof(SegmentPose) * (kAnimVariants + 1), nullptr, "Buffer: tree segment poses");

  lvk::Holder<lvk::BufferHandle> bufTreeInfos =
      createDeviceBuffer(treeInfos.size() * sizeof(TreeInfo), treeInfos.data(), "Buffer: tree infos");

  lvk::Holder<lvk::BufferHandle> bufLeaves =
      createDeviceBuffer(treeLeaves.size() * sizeof(TreeLeaf), treeLeaves.data(), "Buffer: tree leaves");

  lvk::Holder<lvk::BufferHandle> bufLeafShapes =
      createDeviceBuffer(leafShapes.size() * sizeof(LeafShape), leafShapes.data(), "Buffer: leaf shapes");

  // the leaf atlas (see codeLeafAtlasCompute): its first level computed, the others filtered from it
  static_assert(kLeafAtlasShapes == LeafShape_Fruit);
  lvk::Holder<lvk::TextureHandle> leafAtlas = ctx->createTexture({
      .format = lvk::Format_R_F16,
      .dimensions = {kLeafAtlasTile * kLeafAtlasShapes, kLeafAtlasTile},
      .usage = lvk::TextureUsageBits_Sampled,
      .numMipLevels = kLeafAtlasMips,
      .debugName = "Texture: leaf atlas",
  });
  {
    const ComputeProgram program = createComputeProgram(codeLeafAtlasCompute, "Pipeline: leaf atlas");
    lvk::Holder<lvk::TextureHandle> level =
        createStorageTexture({kLeafAtlasTile * kLeafAtlasShapes, kLeafAtlasTile}, lvk::Format_R_F16, "Texture: leaf atlas level 0");
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    buffer.cmdBindComputePipeline(program.pipeline);
    const struct {
      uint64_t shapes;
      uint32_t texOut;
    } pc = {ctx->gpuAddress(bufLeafShapes), level.index()};
    buffer.cmdPushConstants(pc);
    lvk::TextureHandle images[] = {level};
    buffer.cmdDispatch(numGroups(kLeafAtlasTile * kLeafAtlasShapes, kLeafAtlasTile, 16), {.storageImages = images});
    buffer.cmdCopyImage(level, leafAtlas, {kLeafAtlasTile * kLeafAtlasShapes, kLeafAtlasTile, 1});
    buffer.cmdGenerateMipmap(leafAtlas);
    ctx->wait(ctx->submit(buffer));
  }

  lvk::Holder<lvk::BufferHandle> bufLeafClusters =
      createDeviceBuffer(leafClusters.size() * sizeof(LeafCluster), leafClusters.data(), "Buffer: leaf clusters");

  // Forest: tree instances, draw ranges, per-frame counters and indirect draws, prototypes and their impostor atlases
  std::vector<TreeInstance> initialInstances(kNumTreeInstances);
  initialInstances[kIdentityInstance] = {
      .posScale = vec4(0.0f, 0.0f, 0.0f, 1.0f), .rot = vec2(1.0f, 0.0f), .fade = 1.0f, .bits = 255u << 24};
  initialInstances[kBakeInstance] = initialInstances[kIdentityInstance];
  initialInstances[kBakeInstance].bits |= kAnimVariants << 8; // the rest pose
  lvk::Holder<lvk::BufferHandle> bufTreeInstances =
      createDeviceBuffer(initialInstances.size() * sizeof(TreeInstance), initialInstances.data(), "Buffer: tree instances");
  initialInstances = {};
  std::vector<TreeDraw> treeDraws(kBakeDraws + kNumForestProtos * kTreeDrawLevels);
  for (uint32_t level = 0; level != kTreeDrawLevels; level++) {
    const bool leaves = level == kMaxStemLevels;
    for (uint32_t p = 0; p != kNumForestProtos; p++) {
      for (uint32_t list = 0; list != kTreeLists; list++) {
        for (uint32_t b = 0; b != kLodBuckets; b++) {
          const uint32_t slot = (list * kNumForestProtos + p) * kLodBuckets + b;
          // the twigs are much thinner than a texel of the shadow map and than a pixel in the far distance buckets; the thin
          // branches too, one bucket further (beyond ~90 m: under a pixel wide, culled one segment at a time otherwise)
          const bool skip = !leaves && ((level == kMaxStemLevels - 1 && (list == 1 || b >= kFarBucket)) ||
                                        (level == kMaxStemLevels - 2 && b > kFarBucket));
          treeDraws[((list * kTreeDrawLevels + level) * kLodBuckets + b) * kNumForestProtos + p] = {
              .first = leaves ? protoClusterFirst[p] : protoSegFirst[p][level],
              .count = leaves ? protoClusterCount[p] : (skip ? 0u : protoSegCount[p][level]),
              .instFirst = slot * kMaxNearTrees,
          };
        }
      }
      treeDraws[kBakeDraws + p * kTreeDrawLevels + level] = {
          .first = leaves ? protoClusterFirst[p] : protoSegFirst[p][level],
          .count = leaves ? protoClusterCount[p] : protoSegCount[p][level],
          .instFirst = kBakeInstance,
      };
    }
    treeDraws[kFieldDraws + level] = {
        .first = leaves ? 0u : levelOffset[level],
        .count = leaves ? fieldClusterCount : fieldSegCount[level],
        .instFirst = kIdentityInstance,
    };
  }
  lvk::Holder<lvk::BufferHandle> bufTreeDraws =
      createDeviceBuffer(treeDraws.size() * sizeof(TreeDraw), treeDraws.data(), "Buffer: tree draws");
  uint32_t forestStats[kForestCounters] = {}; // read back from a previous frame
  lvk::Holder<lvk::BufferHandle> bufForestCounters = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(forestStats),
      .data = forestStats,
      .debugName = "Buffer: forest counters",
  });
  lvk::Holder<lvk::BufferHandle> bufTreeIndirect = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_Indirect,
      .storage = lvk::StorageType_Device,
      .size = kIndirectStride * (kForestDraws + 3 + kImpostorBuckets),
      .debugName = "Buffer: forest indirect draws",
  });
  lvk::Holder<lvk::BufferHandle> bufBakePerFrame =
      createDeviceBuffer(kBakeViewStride * kImpostorFrames * kImpostorFrames, nullptr, "Buffer: impostor bake views");

  // impostor atlases: albedo + coverage, normal + AO, depth + translucency (premultiplied by the coverage, so the mips
  // average them correctly); baked row by row through 4x MSAA scratch targets
  const lvk::Format kAtlasFormats[3] = {lvk::Format_RGBA_UN8, lvk::Format_RGBA_UN8, lvk::Format_RGBA_UN8};
  lvk::Holder<lvk::TextureHandle> impostorAtlas[kNumForestProtos][3];
  ForestProto forestProtos[kNumForestProtos] = {};
  for (uint32_t p = 0; p != kNumForestProtos; p++) {
    for (uint32_t i = 0; i != 3; i++)
      impostorAtlas[p][i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = kAtlasFormats[i],
          .dimensions = {kImpostorAtlasSize, kImpostorAtlasSize},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .numMipLevels = lvk::calcNumMipLevels(kImpostorAtlasSize, kImpostorAtlasSize),
          .debugName = "Texture: impostor atlas",
      });
    forestProtos[p] = {
        .sphere = protoSphere[p],
        .tex = {impostorAtlas[p][0].index(),
                impostorAtlas[p][1].index(),
                impostorAtlas[p][2].index(),
                glm::floatBitsToUint(protoExtinction[p])},
    };
  }
  lvk::Holder<lvk::TextureHandle> bakeMSAA[3], bakeResolve[3];
  for (uint32_t i = 0; i != 3; i++) {
    bakeMSAA[i] = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = kAtlasFormats[i],
        .dimensions = {kImpostorAtlasSize, kImpostorFrameRes},
        .numSamples = kMSAASamples,
        .usage = lvk::TextureUsageBits_Attachment,
        .debugName = "Texture: impostor bake (MSAA)",
    });
    bakeResolve[i] = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = kAtlasFormats[i],
        .dimensions = {kImpostorAtlasSize, kImpostorFrameRes},
        .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
        .debugName = "Texture: impostor bake (row)",
    });
  }
  lvk::Holder<lvk::TextureHandle> bakeDepth = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_F32,
      .dimensions = {kImpostorAtlasSize, kImpostorFrameRes},
      .numSamples = kMSAASamples,
      .usage = lvk::TextureUsageBits_Attachment,
      .debugName = "Texture: impostor bake depth (MSAA)",
  });
  lvk::Holder<lvk::BufferHandle> bufForestProtos = createDeviceBuffer(sizeof(forestProtos), forestProtos, "Buffer: forest prototypes");
  // the culling of the forest's blocks (see blockVisible()): the terrain's height ranges, and how far a tree reaches
  const std::vector<vec2>& heightBounds = quadtree.minMax[kForestBoundsLevel];
  lvk::Holder<lvk::BufferHandle> bufHeightBounds =
      createDeviceBuffer(heightBounds.size() * sizeof(vec2), heightBounds.data(), "Buffer: terrain height bounds");
  float forestBlockPad = 0.0f;
  for (const vec4& s : protoSphere)
    forestBlockPad = std::max(forestBlockPad, kMaxTreeScale * (glm::length(vec3(s)) + s.w) + 1.0f);
  // the covered part of every baked view (see codeImpostorBoundsCompute), until it is baked: all of it
  const std::vector<vec4> impostorBounds(kNumForestProtos * kImpostorFrames * kImpostorFrames, vec4(0.0f, 0.0f, 1.0f, 1.0f));
  lvk::Holder<lvk::BufferHandle> bufImpostorBounds =
      createDeviceBuffer(impostorBounds.size() * sizeof(vec4), impostorBounds.data(), "Buffer: impostor bounds");
  lvk::Holder<lvk::SamplerHandle> impostorSampler = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: impostor",
  });

  lvk::Holder<lvk::BufferHandle> bufPerFrame = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(PerFrame),
      .debugName = "Buffer: per frame",
  });

  // Wind displacement texture (256x256 RGBA16F storage image)
  lvk::Holder<lvk::TextureHandle> windTexture = createStorageTexture({kWindTexSize, kWindTexSize}, lvk::Format_RGBA_F16, "Texture: wind");
  // the grass's motion (see codeGrassFieldCompute): the previous frame's field and this one's, in turn
  lvk::Holder<lvk::TextureHandle> grassField[] = {
      createStorageTexture({kGrassField, kGrassField}, lvk::Format_RGBA_UI32, "Texture: grass motion 0"),
      createStorageTexture({kGrassField, kGrassField}, lvk::Format_RGBA_UI32, "Texture: grass motion 1"),
  };
  uint32_t grassFieldFrame = 0;
  glm::ivec2 grassFieldOrigin(0);
  bool grassFieldValid = false;

  lvk::Holder<lvk::SamplerHandle> windSampler = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Repeat,
      .wrapV = lvk::SamplerWrap_Repeat,
      .debugName = "Sampler: wind",
  });

  // Shadow map resources
  lvk::Holder<lvk::TextureHandle> shadowMap = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_F32,
      .dimensions = {kShadowMapSize, kShadowMapSize},
      .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
      .debugName = "Texture: shadow map",
  });
  lvk::Holder<lvk::TextureHandle> shadowMapFar = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_F32,
      .dimensions = {kShadowMapFarSize, kShadowMapFarSize},
      .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
      .debugName = "Texture: shadow map (far cascade)",
  });
  // the far cascade's impostors, cached: they stand still, so they are drawn again only when the sun, the forest or its
  // impostors change, or when the far box has to move (see the shadow pass); every frame starts from a copy of them
  lvk::Holder<lvk::TextureHandle> shadowMapFarCache = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_F32,
      .dimensions = {kShadowMapFarSize, kShadowMapFarSize},
      .usage = lvk::TextureUsageBits_Attachment,
      .debugName = "Texture: shadow map (far cascade, cached impostors)",
  });
  struct {
    bool valid = false;
    bool dirty = true; // an impostor was baked again
    glm::dvec3 center = {}; // of the box, in light space
    vec3 lightDir = {};
    float halfSize = 0.0f;
    std::array<float, 7> settings = {}; // what else the impostors drawn depend on
  } farShadowCache;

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
  lvk::Holder<lvk::BufferHandle> bufPerFrameShadowFar = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(PerFrame),
      .debugName = "Buffer: per frame (far shadow cascade)",
  });

  // grass statistics: blades drawn per pass, kGrassCounterSlots frames in flight, read back when a slot is reused
  constexpr uint32_t kGrassCounterSlots = 4;
  lvk::Holder<lvk::BufferHandle> bufGrassCounters = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(uint32_t) * 3 * kGrassCounterSlots,
      .debugName = "Buffer: grass counters",
  });
  memset(ctx->getMappedPtr(bufGrassCounters), 0, sizeof(uint32_t) * 3 * kGrassCounterSlots);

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
      .data = whitePixel,
      .debugName = "Texture: white 1x1",
  });

  // Shader modules
  lvk::Holder<lvk::ShaderModuleHandle> smTerrainVert = createShader(codeTerrainVS, lvk::Stage_Vert, "Shader Module: terrain (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smTerrainFrag = createShader(codeTerrainFS, lvk::Stage_Frag, "Shader Module: terrain (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smFullscreenVert = createShader(codeFullscreenVS, lvk::Stage_Vert, "Shader Module: fullscreen (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smSkyFrag = createShader(codeSkyFS, lvk::Stage_Frag, "Shader Module: sky (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smPostFrag = createShader(codePostFS, lvk::Stage_Frag, "Shader Module: post (frag)");
  // the grass's mesh workgroups (vertices, triangles and invocations for as many blades of 1 segment as fit): as large as they
  // get in the depth passes, smaller in the main pass, whose vertices carry attributes
  const char* kGrassMeshDepth = "#define GRASS_MESH_VERTICES 255\n#define GRASS_MESH_PRIMITIVES 250\n#define GRASS_MESH_THREADS 96\n";
  const char* kGrassMeshMain = "#define GRASS_MESH_VERTICES 128\n#define GRASS_MESH_PRIMITIVES 120\n#define GRASS_MESH_THREADS 64\n";
  lvk::Holder<lvk::ShaderModuleHandle> smGrassTask =
      createShaderVariant(kGrassMeshMain, codeGrassTask, lvk::Stage_Task, "Shader Module: grass (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassMesh =
      createShaderVariant(kGrassMeshMain, codeGrassMesh, lvk::Stage_Mesh, "Shader Module: grass (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassTaskDepth =
      createShaderVariant(kGrassMeshDepth, codeGrassTask, lvk::Stage_Task, "Shader Module: grass depth (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassMeshDepth =
      createShaderVariant(kGrassMeshDepth, codeGrassMesh, lvk::Stage_Mesh, "Shader Module: grass depth (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassFrag = createShader(codeGrassFS, lvk::Stage_Frag, "Shader Module: grass (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smDepthOnlyFrag = createShader(codeDepthOnlyFS, lvk::Stage_Frag, "Shader Module: depth only (frag)");

  // Tree shader modules
  lvk::Holder<lvk::ShaderModuleHandle> smStemTask = createShader(codeStemTask, lvk::Stage_Task, "Shader Module: stem (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smStemMesh = createShader(codeStemMesh, lvk::Stage_Mesh, "Shader Module: stem (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smStemFrag =
      createShaderVariant("#define DEPTH_EQUAL\n", codeStemFS, lvk::Stage_Frag, "Shader Module: stem (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafTask = createShader(codeLeafTask, lvk::Stage_Task, "Shader Module: leaf (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafMesh = createShader(codeLeafMesh, lvk::Stage_Mesh, "Shader Module: leaf (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafFrag =
      createShaderVariant("#define DEPTH_EQUAL\n", codeLeafFS, lvk::Stage_Frag, "Shader Module: leaf (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafShadowFrag =
      createShader(codeLeafShadowFS, lvk::Stage_Frag, "Shader Module: leaf shadow (frag)");
  // the depth prepass (4x, the main pass's depth): the samples the stems and leaves cover, as the main pass would (the
  // cross-fade, alpha-to-coverage); the main pass then shades them behind an equal depth test, each sample once
  lvk::Holder<lvk::ShaderModuleHandle> smStemDepthFrag =
      createShaderVariant("#define DEPTH_PREPASS\n", codeStemFS, lvk::Stage_Frag, "Shader Module: stem depth prepass (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafDepthFrag =
      createShaderVariant("#define DEPTH_PREPASS\n", codeLeafFS, lvk::Stage_Frag, "Shader Module: leaf depth prepass (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smStemBakeFrag =
      createShaderVariant("#define IMPOSTOR_BAKE\n", codeStemFS, lvk::Stage_Frag, "Shader Module: stem impostor bake (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smLeafBakeFrag =
      createShaderVariant("#define IMPOSTOR_BAKE\n", codeLeafFS, lvk::Stage_Frag, "Shader Module: leaf impostor bake (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smImpostorVert = createShader(codeImpostorVS, lvk::Stage_Vert, "Shader Module: impostor (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smImpostorFrag = createShader(codeImpostorFS, lvk::Stage_Frag, "Shader Module: impostor (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smImpostorCoarseFrag =
      createShaderVariant("#define COARSE\n", codeImpostorFS, lvk::Stage_Frag, "Shader Module: impostor coarse (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smImpostorShadowFrag =
      createShaderVariant("#define SHADOW_PASS\n", codeImpostorFS, lvk::Stage_Frag, "Shader Module: impostor shadow (frag)");

  // Pipelines
  const ComputeProgram pipelineWind = createComputeProgram(codeWindCompute, "Pipeline: wind compute");
  const ComputeProgram pipelineGrassField = createComputeProgram(codeGrassFieldCompute, "Pipeline: grass motion");

  const ComputeProgram pipelineTreeAnim = createComputeProgram(codeTreeAnimCompute, "Pipeline: tree animation compute");

  const ComputeProgram pipelineSkyView = createComputeProgram(codeSkyViewLutCompute, "Pipeline: sky-view LUT");

  const ComputeProgram pipelineAerial = createComputeProgram(codeAerialLutCompute, "Pipeline: aerial perspective LUT");
  const ComputeProgram pipelineSkyLight = createComputeProgram(codeSkyLightCompute, "Pipeline: sky light");
  lvk::Holder<lvk::RenderPipelineHandle> pipelinePost = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smFullscreenVert,
      .smFrag = smPostFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: post",
  });
  const ComputeProgram pipelineTerrainShadow = createComputeProgram(codeTerrainLightCompute, "Pipeline: terrain shadows");
  const ComputeProgram pipelineSkyVisibility =
      createComputeProgram(codeTerrainLightCompute, "Pipeline: sky visibility", "#define SKY_VISIBILITY\n");
  // the light on the landscape: the near map at 8 m, the far one at 64 m
  constexpr uint32_t kTerrainLightSize = 2048, kTerrainLightSizeFar = 1024;
  lvk::Holder<lvk::TextureHandle> texTerrainShadow =
      createStorageTexture({kTerrainLightSize, kTerrainLightSize}, lvk::Format_RG_F32, "Texture: terrain shadows");
  lvk::Holder<lvk::TextureHandle> texTerrainShadowFar =
      createStorageTexture({kTerrainLightSizeFar, kTerrainLightSizeFar}, lvk::Format_RG_F32, "Texture: terrain shadows (far)");
  lvk::Holder<lvk::TextureHandle> texSkyVisibility =
      createStorageTexture({kTerrainLightSize, kTerrainLightSize}, lvk::Format_R_UN8, "Texture: sky visibility");
  lvk::Holder<lvk::TextureHandle> texSkyVisibilityFar =
      createStorageTexture({kTerrainLightSizeFar, kTerrainLightSizeFar}, lvk::Format_R_UN8, "Texture: sky visibility (far)");
  vec3 terrainShadowSun(0.0f); // the sun direction of the terrain shadows
  bool skyVisibilityReady = false;
  const ComputeProgram pipelineBloom = createComputeProgram(codeBloomCompute, "Pipeline: bloom");
  const ComputeProgram pipelineExposure = createComputeProgram(codeExposureCompute, "Pipeline: exposure");
  // the sky light and the exposure
  const vec4 initialSkyLight[10] = {{}, {}, {}, {}, {}, {}, {}, {}, {}, vec4(6.0f, 0.0f, 0.0f, 0.0f)};
  lvk::Holder<lvk::BufferHandle> bufSkyLight = createDeviceBuffer(sizeof(initialSkyLight), initialSkyLight, "Buffer: sky light");
  bool exposureReset = true;

  // Clouds: the noise volumes (generated once), the cloud shadow map around the camera, the clouds seen by the camera at
  // half resolution (new samples and the accumulated history, recreated on resize)
  constexpr uint32_t kCloudShapeSize = 128, kCloudDetailSize = 32, kCloudShadowSize = 512;
  constexpr float kCloudShadowHalf = 32000.0f;
  lvk::Holder<lvk::TextureHandle> texCloudShape =
      createStorageTexture({kCloudShapeSize, kCloudShapeSize, kCloudShapeSize}, lvk::Format_RGBA_UN8, "Texture: cloud shape noise");
  lvk::Holder<lvk::TextureHandle> texCloudDetail =
      createStorageTexture({kCloudDetailSize, kCloudDetailSize, kCloudDetailSize}, lvk::Format_RGBA_UN8, "Texture: cloud detail noise");
  lvk::Holder<lvk::TextureHandle> texCloudShadow =
      createStorageTexture({kCloudShadowSize, kCloudShadowSize}, lvk::Format_R_F16, "Texture: cloud shadows");
  lvk::Holder<lvk::SamplerHandle> cloudSampler = ctx->createSampler({.debugName = "Sampler: cloud noise"});
  lvk::Holder<lvk::BufferHandle> bufClouds = createDeviceBuffer(sizeof(CloudParams), nullptr, "Buffer: clouds");
  const ComputeProgram pipelineCloudNoise = createComputeProgram(codeCloudNoiseCompute, "Pipeline: cloud noise");
  const ComputeProgram pipelineCloudShadow = createComputeProgram(codeCloudShadowCompute, "Pipeline: cloud shadows");
  const ComputeProgram pipelineClouds = createComputeProgram(codeCloudCompute, "Pipeline: clouds");
  const ComputeProgram pipelineCloudPanorama =
      createComputeProgram(codeCloudCompute, "Pipeline: cloud panorama", "#define CLOUD_PANORAMA\n");
  constexpr uint32_t kCloudPanoramaW = 64, kCloudPanoramaH = 32;
  lvk::Holder<lvk::TextureHandle> texCloudPanorama =
      createStorageTexture({kCloudPanoramaW, kCloudPanoramaH}, lvk::Format_RGBA_F16, "Texture: cloud panorama");
  const ComputeProgram pipelineCloudTemporal = createComputeProgram(codeCloudTemporalCompute, "Pipeline: cloud accumulation");
  {
    const double t0 = glfwGetTime();
    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
    buf.cmdBindComputePipeline(pipelineCloudNoise);
    auto generate = [&buf](lvk::TextureHandle tex, uint32_t size, uint32_t detail) {
      const struct {
        uint32_t texOut, size, detail;
      } pc = {tex.index(), size, detail};
      buf.cmdPushConstants(pc);
      buf.cmdDispatch({size / 4, size / 4, size / 4}, {.storageImages = {tex}});
    };
    generate(texCloudShape, kCloudShapeSize, 0);
    generate(texCloudDetail, kCloudDetailSize, 1);
    ctx->wait(ctx->submit(buf));
    LLOGL("Clouds: noise volumes in %.0f ms\n", (glfwGetTime() - t0) * 1000.0);
  }
  lvk::Holder<lvk::TextureHandle> cloudNew, cloudNewDepth, cloudHistory[2], cloudHistoryDepth[2];
  uint32_t cloudParity = 0;
  uint32_t cloudFrame = 0;
  // the cloud shadows are updated a few rows at a time while what they depend on stays (see the cloud shadow pass)
  constexpr uint32_t kCloudShadowRowStep = 4;
  bool cloudShadowValid = false;
  uint32_t cloudShadowFrame = 0;
  vec3 cloudShadowSun(0.0f);
  vec2 cloudShadowCenter(0.0f);
  vec4 cloudShadowLayer(0.0f);
  bool cloudHistoryValid = false;
  bool sceneColorValid = false; // the first level of the bloom holds the previous frame (the puddles' mirror)
  bool screenReflections = true;
  float cloudBase = 3300.0f, cloudThickness = 2700.0f; // m
  float cloudDensity = 0.04f; // extinction of the densest cloud (1/m)
  float cirrusCoverage = 0.5f;
  float cirrusOpticalDepth = 0.25f; // vertical, the densest cirrus
  float cloudWindSpeed = 12.0f; // m/s
  float cloudWindDirection = 70.0f; // degrees
  mat4 prevViewProjRel(1.0f);
  vec3 prevCameraPos(0.0f);

  lvk::Holder<lvk::RenderPipelineHandle> pipelineTerrain = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smTerrainVert,
      .smFrag = smTerrainFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: terrain",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineSky = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smFullscreenVert,
      .smFrag = smSkyFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: sky",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineGrass = ctx->createRenderPipeline({
      .smTask = smGrassTask,
      .smMesh = smGrassMesh,
      .smFrag = smGrassFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: grass",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowTerrain = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smTerrainVert,
      .smFrag = smDepthOnlyFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow terrain",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowGrass = ctx->createRenderPipeline({
      .smTask = smGrassTaskDepth,
      .smMesh = smGrassMeshDepth,
      .smFrag = smDepthOnlyFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow grass",
  });

  // Depth prepass pipelines: the main pass's depth (4x), which it then shades behind an equal depth test; resolved for the SSAO
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthTerrain = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smTerrainVert,
      .smFrag = smDepthOnlyFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: depth prepass terrain",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthGrass = ctx->createRenderPipeline({
      .smTask = smGrassTaskDepth,
      .smMesh = smGrassMeshDepth,
      .smFrag = smDepthOnlyFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: depth prepass grass",
  });

  // Tree pipelines: the same vertex (task and mesh) shaders are used for the main, shadow and depth passes
  lvk::Holder<lvk::RenderPipelineHandle> pipelineStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smStemTask,
      .smMesh = smStemMesh,
      .smFrag = smStemFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_Back,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: stem",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smLeafTask,
      .smMesh = smLeafMesh,
      .smFrag = smLeafFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples, // the coverage is the depth prepass's (alpha-to-coverage there)
      .debugName = "Pipeline: leaf",
  });

  // Airplane: a Cessna 208 Caravan (CC0, Zuujis free game assets) for the fly-by
  const AirplaneMesh airplane = loadAirplane(app.loadFile((app.folderThirdParty_ + "free-game-assets-aircraft/c208b.glb").c_str()));
  if (airplane.indices.empty())
    LLOGW("Cannot load the airplane (third-party/deps/src/free-game-assets-aircraft/c208b.glb)\n");
  lvk::Holder<lvk::BufferHandle> bufAirplaneVertices =
      createDeviceBuffer(std::max<size_t>(airplane.vertices.size(), 1) * sizeof(AirplaneVertex),
                         airplane.vertices.empty() ? nullptr : airplane.vertices.data(),
                         "Buffer: airplane vertices");
  lvk::Holder<lvk::BufferHandle> bufAirplaneIndices = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Index,
      .storage = lvk::StorageType_Device,
      .size = std::max<size_t>(airplane.indices.size(), 1) * sizeof(uint32_t),
      .data = airplane.indices.empty() ? nullptr : airplane.indices.data(),
      .debugName = "Buffer: airplane indices",
  });
  lvk::Holder<lvk::ShaderModuleHandle> smAirplaneVert = createShader(codeAirplaneVS, lvk::Stage_Vert, "Shader Module: airplane (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smAirplaneFrag = createShader(codeAirplaneFS, lvk::Stage_Frag, "Shader Module: airplane (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smBladesVert =
      createShaderVariant("#define BLADES\n", codeAirplaneVS, lvk::Stage_Vert, "Shader Module: airplane blades (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smBladesFrag =
      createShaderVariant("#define BLADES\n", codeAirplaneFS, lvk::Stage_Frag, "Shader Module: airplane blades (frag)");
  lvk::Holder<lvk::RenderPipelineHandle> pipelineAirplane = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smAirplaneVert,
      .smFrag = smAirplaneFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: airplane",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineBlades = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smBladesVert,
      .smFrag = smBladesFrag,
      .color = {{
          .format = kHDRFormat,
          .blendEnabled = true,
          .srcRGBBlendFactor = lvk::BlendFactor_SrcAlpha,
          .srcAlphaBlendFactor = lvk::BlendFactor_Zero,
          .dstRGBBlendFactor = lvk::BlendFactor_OneMinusSrcAlpha,
          .dstAlphaBlendFactor = lvk::BlendFactor_One,
      }},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: airplane blades",
  });
  lvk::Holder<lvk::ShaderModuleHandle> smRainVert = createShader(codeRainVS, lvk::Stage_Vert, "Shader Module: rain (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smRainFrag = createShader(codeRainFS, lvk::Stage_Frag, "Shader Module: rain (frag)");
  lvk::Holder<lvk::RenderPipelineHandle> pipelineRain = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smRainVert,
      .smFrag = smRainFrag,
      .color = {{
          .format = kHDRFormat,
          .blendEnabled = true,
          .srcRGBBlendFactor = lvk::BlendFactor_SrcAlpha,
          .srcAlphaBlendFactor = lvk::BlendFactor_Zero,
          .dstRGBBlendFactor = lvk::BlendFactor_OneMinusSrcAlpha,
          .dstAlphaBlendFactor = lvk::BlendFactor_One,
      }},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: rain",
  });
  lvk::Holder<lvk::ShaderModuleHandle> smBoltVert = createShader(codeBoltVS, lvk::Stage_Vert, "Shader Module: lightning (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smBoltFrag = createShader(codeBoltFS, lvk::Stage_Frag, "Shader Module: lightning (frag)");
  lvk::Holder<lvk::RenderPipelineHandle> pipelineBolt = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smBoltVert,
      .smFrag = smBoltFrag,
      .color = {{
          .format = kHDRFormat,
          .blendEnabled = true,
          .srcRGBBlendFactor = lvk::BlendFactor_SrcAlpha,
          .srcAlphaBlendFactor = lvk::BlendFactor_Zero,
          .dstRGBBlendFactor = lvk::BlendFactor_OneMinusSrcAlpha,
          .dstAlphaBlendFactor = lvk::BlendFactor_One,
      }},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: lightning",
  });
  constexpr uint32_t kMaxBoltSegments = 2048; // (a buffer update takes 64 KB at most)
  lvk::Holder<lvk::BufferHandle> bufBolt = createDeviceBuffer(kMaxBoltSegments * 2 * sizeof(vec4), nullptr, "Buffer: lightning");
  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowAirplane = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smVert = smAirplaneVert,
      .smFrag = smDepthOnlyFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow airplane",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smStemTask,
      .smMesh = smStemMesh,
      .smFrag = smDepthOnlyFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow stem",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smLeafTask,
      .smMesh = smLeafMesh,
      .smFrag = smLeafShadowFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow leaf",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smStemTask,
      .smMesh = smStemMesh,
      .smFrag = smStemDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_Back,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: depth prepass stem",
  });

  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smLeafTask,
      .smMesh = smLeafMesh,
      .smFrag = smLeafDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .alphaToCoverage = true,
      .debugName = "Pipeline: depth prepass leaf",
  });

  // Forest pipelines: impostor bake (MSAA, three targets), impostors, shadow impostors, scattering and indirect draws
  lvk::Holder<lvk::RenderPipelineHandle> pipelineBakeStem = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smStemTask,
      .smMesh = smStemMesh,
      .smFrag = smStemBakeFrag,
      .color = {{.format = kAtlasFormats[0]}, {.format = kAtlasFormats[1]}, {.format = kAtlasFormats[2]}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_Back,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: impostor bake stem",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineBakeLeaf = ctx->createRenderPipeline({
      .topology = lvk::Topology_Triangle,
      .smTask = smLeafTask,
      .smMesh = smLeafMesh,
      .smFrag = smLeafBakeFrag,
      .color = {{.format = kAtlasFormats[0]}, {.format = kAtlasFormats[1]}, {.format = kAtlasFormats[2]}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .alphaToCoverage = true,
      .debugName = "Pipeline: impostor bake leaf",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineImpostor = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smImpostorVert,
      .smFrag = smImpostorFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: impostor",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineImpostorCoarse = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smImpostorVert,
      .smFrag = smImpostorCoarseFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: impostor coarse",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowImpostor = ctx->createRenderPipeline({
      .topology = lvk::Topology_TriangleStrip,
      .smVert = smImpostorVert,
      .smFrag = smImpostorShadowFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow impostor",
  });
  const ComputeProgram pipelineForest = createComputeProgram(codeForestCompute, "Pipeline: forest");
  const ComputeProgram pipelineForestIndirect = createComputeProgram(codeForestIndirectCompute, "Pipeline: forest indirect draws");
  const ComputeProgram pipelineHiZ = createComputeProgram(codeHiZCompute, "Pipeline: Hi-Z");
  const ComputeProgram pipelineImpostorBounds = createComputeProgram(codeImpostorBoundsCompute, "Pipeline: impostor bounds");
  // occlusion culling of the forest against the previous frame's depth (the main pass, resolved to the farthest sample of
  // each pixel) as a pyramid of farthest depths; nothing to go by after a cut, a jump of the camera or a resize
  struct OcclusionParams {
    mat4 prevViewProj;
    vec4 cameraDelta;
    glm::uvec4 screen; // xy = size in pixels, z = levels, w = 1: culling on
    uint64_t hiz;
    uint64_t pad;
  };
  lvk::Holder<lvk::BufferHandle> bufOcclusion = createDeviceBuffer(sizeof(OcclusionParams), nullptr, "Buffer: occlusion");
  lvk::Holder<lvk::BufferHandle> bufHiZ; // (recreated on resize)
  struct HiZLevel {
    glm::uvec2 size;
    uint32_t offset;
  };
  std::vector<HiZLevel> hizLevels;
  bool hizValid = false; // the pyramid holds the previous frame
  bool occlusionCulling = !noOcclusion;
  vec3 prevCameraForward(0.0f);

  // SSAO compute pipelines
  const ComputeProgram pipelineSSAO = createComputeProgram(codeSSAOCompute, "Pipeline: SSAO");
  const ComputeProgram pipelineShafts = createComputeProgram(codeShaftsCompute, "Pipeline: light shafts");

  const ComputeProgram pipelineSSAOBlur = createComputeProgram(codeSSAOBlurCompute, "Pipeline: SSAO blur");

  // Light/shadow constants
  const mat4 scaleBias = mat4(0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0.5, 0.5, 0, 1);

  // ImGui parameters
  float windStrength = 0.5f;
  float windFrequency = 6.0f; // waves per 128 m wind tile
  float windSpeed = 1.5f;
  float gustStrength = 0.3f;
  float gustFrequency = 1.0f;
  float windAngle = 45.0f; // degrees
  float treeWind = 1.0f;
  float depthBiasMeters = 0.03f;
  float shadowDistance = 60.0f; // half-size of the shadow box around the camera
  // half-size of the far cascade (the trees)
  float shadowDistanceFar = initialTreeShadowDistance > 0.0f ? initialTreeShadowDistance : 1500.0f;
  bool showShadowMap = false;
  float ssaoRadius = 0.5f;
  float ssaoBias = 0.025f;
  float ssaoIntensity = 1.2f;
  bool ssaoEnabled = true;
  bool animateSeasons = false;
  float seasonSpeed = 0.1f; // seasons per second
  float leafLodDist = 22.0f;
  float terrainLodBase = 160.0f; // CDLOD range of the finest level (1 m vertex spacing)
  // forest
  bool forestEnabled = !noForest;
  float forestDensity = 0.85f; // trees per cell of full canopy cover
  float forestNearRange = 400.0f; // geometry trees end here
  float forestFadeBand = 24.0f; // cross-fade between the geometry and the impostors
  float forestFarRange = 4000.0f; // impostors end here
  float impostorSeason[kNumForestProtos]; // season of the last bake
  float bakeLeafKeep = 0.0f; // leaf LOD of the last bake
  std::fill(impostorSeason, impostorSeason + kNumForestProtos, -100.0f);
  // grass
  bool grassEnabled = !noGrass;
  float grassDensity = 400.0f;      // blades per square meter
  float grassNearDensity = 1200.0f; // up close (see grassKeep())
  float grassBladesPerPixel = 1.0f;
  float grassRange = 600.0f;
  float grassShadowRange = 40.0f;
  float grassLodDist = 12.0f;
  float grassMaxWidening = 4.0f;
  float grassTileSize = 4.0f;
  uint32_t grassBlades[3] = {}; // drawn in the main, depth and shadow passes (a few frames ago)
  uint32_t grassCounterSlot = 0;
  uint64_t grassFrame = 0;
  float aerialScale = 1.0f;
  float haze = 3.0f; // aerosols relative to a clear atmosphere
  float lutHaze = -1.0f; // of the transmittance and multiple scattering LUTs
  // weather: the rain brings the clouds and the haze (overcast follows it), the surfaces get wet and puddles fill (they
  // dry out after it). The weather cycle follows a forecast instead: the cumulus builds up, a front's deck moves in with
  // its gusts, showers turn into a downpour, it eases off, the deck breaks up and the sun dries the ground
  struct WeatherKey {
    float t, cumulus, deck, rain, wind; // s; cumulus adds to the cloud coverage, wind to the wind (relative)
    const char* name;
  };
  constexpr float kWeatherPeriod = 240.0f;
  constexpr WeatherKey kForecast[] = {
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, "Fair"},
      {30.0f, 0.25f, 0.0f, 0.0f, 0.1f, "Cumulus building"},
      {55.0f, 0.3f, 0.45f, 0.0f, 0.6f, "A front moving in"},
      {70.0f, 0.3f, 0.6f, 0.35f, 0.8f, "Showers"},
      {90.0f, 0.3f, 1.0f, 1.0f, 1.0f, "Downpour"},
      {125.0f, 0.3f, 1.0f, 0.8f, 0.6f, "Downpour"},
      {145.0f, 0.3f, 0.7f, 0.3f, 0.4f, "Easing off"},
      {160.0f, 0.25f, 0.5f, 0.0f, 0.3f, "The rain stops"},
      {185.0f, 0.15f, 0.15f, 0.0f, 0.1f, "Clearing"},
      {205.0f, 0.0f, 0.0f, 0.0f, 0.0f, "Drying"},
      {kWeatherPeriod, 0.0f, 0.0f, 0.0f, 0.0f, "Fair"},
  };
  constexpr uint32_t kNumForecastKeys = sizeof(kForecast) / sizeof(kForecast[0]);
  auto forecast = [&](float t) {
    t = fmodf(t, kWeatherPeriod);
    uint32_t i = 1;
    while (i + 1 < kNumForecastKeys && kForecast[i].t < t)
      i++;
    const WeatherKey& a = kForecast[i - 1];
    const WeatherKey& b = kForecast[i];
    const float x = glm::smoothstep(a.t, b.t, t);
    return WeatherKey{.t = t,
                      .cumulus = glm::mix(a.cumulus, b.cumulus, x),
                      .deck = glm::mix(a.deck, b.deck, x),
                      .rain = glm::mix(a.rain, b.rain, x),
                      .wind = glm::mix(a.wind, b.wind, x),
                      .name = a.name};
  };
  constexpr uint32_t kForecastSamples = 96;
  float forecastRain[kForecastSamples];
  for (uint32_t i = 0; i != kForecastSamples; i++)
    forecastRain[i] = forecast(kWeatherPeriod * float(i) / float(kForecastSamples)).rain;
  constexpr uint32_t kMaxRainDrops = 300000;
  constexpr float kRainMaxSpeed = 5.0f; // m/s: the camera carries the rain along when faster
  const vec3 kRainBox(40.0f, 24.0f, 40.0f);
  vec3 rainDrift(0.0f); // see codeRainPC
  bool weatherCycle = weatherStart >= 0.0f;
  float weatherTime = std::max(weatherStart, 0.0f); // s, see kForecast
  float weatherSpeed = 1.0f;
  float overcast = rainAmount;
  float wetness = rainAmount > 0.0f ? 1.0f : 0.0f;
  float puddles = wetness;
  float soaked = puddles;
  float washed = wetness; // [0..1] the rain has washed the aerosols out of the air: crisp after it, hazy again in minutes
  // lightning in a heavy rain's deck (a rain of kLightningRain and up): strikes at random where the camera looks
  constexpr float kLightningRain = 0.75f;
  constexpr float kLightningNear = 8000.0f, kLightningFar = 11000.0f; // m from the camera: never close by
  bool lightningEnabled = true;
  std::mt19937 lightningRng(2024);
  std::uniform_real_distribution<float> uniform01(0.0f, 1.0f);
  float lightningWait = firstLightning; // s until the next strike
  float lightningAge = -1.0f; // s since the strike began (< 0: none)
  vec3 lightningPos(0.0f); // xz = world, y = the height in the cloud layer [0..1]
  // the strokes (high-speed video statistics): a third of the flashes are one stroke, the others ~4 tens of ms apart
  // (log-uniform 30..120 ms); some keep glowing a while (a continuing current)
  float lightningStrokes[7] = {}; // when the return strokes come (s after the strike began), < 0 = none
  float lightningCurrent[7] = {}; // how long each keeps glowing (s)
  float lightningEnd = 0.0f;
  // the bolt (most strikes reach the ground): the dielectric breakdown model's pattern, grown cell by cell on a grid in the plane facing
  // the camera from the cloud base down to the ground (Kim and Lin, "Physically Based Animation and Rendering of Lightning", 2004; its
  // potentials in closed form: Kim et al., "Fast Simulation of Laplacian Growth", 2007; Yun et al., "Physically inspired, interactive
  // lightning generation", 2017). A candidate next to the channel has the potential sum(1 - R/r) over the channel's cells, plus a pull
  // towards the ground; the channel grows into one with a chance of its normalized potential^5 (a few long forks). The main channel runs
  // from the cell that reaches the ground back up; the forks are fainter, the shorter the fainter (the shortest dropped). Jittered off
  // the grid, with a random walk in depth. Two points per segment, w = 1 the main channel, less a fork (see codeBoltPC)
  std::vector<vec4> boltPoints;
  bool boltDirty = false;
  vec3 boltFoot(0.0f); // where the main channel meets the ground
  bool boltGrounded = false;
  auto makeBolt = [&](vec3 top, vec3 eye) {
    boltPoints.clear();
    boltDirty = true;
    boltGrounded = false;
    constexpr int kW = 48, kH = 72;
    const float bottom = groundHeight(top.x, top.z) - 30.0f;
    if (top.y - bottom < 200.0f)
      return;
    const float cellSize = (top.y - bottom) / float(kH - 1);
    const vec3 toBolt = vec3(top.x - eye.x, 0.0f, top.z - eye.z);
    const vec3 ahead = glm::length(toBolt) > 1.0f ? glm::normalize(toBolt) : vec3(0.0f, 0.0f, 1.0f);
    const vec3 across(-ahead.z, 0.0f, ahead.x);
    struct Cell {
      int x, y, parent;
    };
    std::vector<Cell> cells;
    std::vector<int> owner(kW * kH, -1);
    std::vector<float> phi(kW * kH, 0.0f);
    std::vector<int> candidates; // grid cells next to the channel
    std::vector<int> slot(kW * kH, -1); // where a cell is in candidates
    auto add = [&](int x, int y, int parent) {
      const int g = y * kW + x;
      owner[g] = (int)cells.size();
      cells.push_back({x, y, parent});
      if (slot[g] >= 0) {
        slot[candidates.back()] = slot[g];
        candidates[slot[g]] = candidates.back();
        candidates.pop_back();
        slot[g] = -1;
      }
      for (int c : candidates)
        phi[c] += 1.0f - 0.5f / hypotf(float(c % kW - x), float(c / kW - y));
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
          const int nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= kW || ny >= kH || owner[ny * kW + nx] >= 0 || slot[ny * kW + nx] >= 0)
            continue;
          float p = 0.0f;
          for (const Cell& cell : cells)
            p += 1.0f - 0.5f / hypotf(float(nx - cell.x), float(ny - cell.y));
          phi[ny * kW + nx] = p;
          slot[ny * kW + nx] = (int)candidates.size();
          candidates.push_back(ny * kW + nx);
        }
    };
    add(kW / 2, 0, -1);
    int tip = -1;
    std::vector<float> chance;
    while (tip < 0 && cells.size() < 1500 && !candidates.empty()) {
      const float pull = 0.3f * float(cells.size()) / float(kH);
      float lo = FLT_MAX, hi = -FLT_MAX;
      for (int c : candidates) {
        lo = std::min(lo, phi[c] + pull * float(c / kW));
        hi = std::max(hi, phi[c] + pull * float(c / kW));
      }
      chance.clear();
      float sum = 0.0f;
      for (int c : candidates) {
        const float v = (phi[c] + pull * float(c / kW) - lo) / std::max(hi - lo, 1e-6f);
        sum += v * v * v * v * v;
        chance.push_back(sum);
      }
      const size_t k = std::lower_bound(chance.begin(), chance.end(), sum * uniform01(lightningRng)) - chance.begin();
      const int c = candidates[std::min(k, candidates.size() - 1)], x = c % kW, y = c / kW;
      int parent = -1; // the neighbour on the channel nearest the top
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
          const int nx = x + dx, ny = y + dy;
          const int o = nx < 0 || ny < 0 || nx >= kW || ny >= kH ? -1 : owner[ny * kW + nx];
          if (o >= 0 && (parent < 0 || cells[o].y < cells[parent].y))
            parent = o;
        }
      add(x, y, parent);
      if (y == kH - 1)
        tip = (int)cells.size() - 1;
    }
    // how far each fork runs on below a cell (cells only follow their parents)
    std::vector<int> length(cells.size(), 0);
    for (size_t i = cells.size() - 1; i > 0; i--)
      length[cells[i].parent] = std::max(length[cells[i].parent], length[i] + 1);
    std::vector<bool> main(cells.size(), false);
    for (int i = tip; i >= 0; i = cells[i].parent)
      main[i] = true;
    std::vector<vec3> pos(cells.size());
    std::vector<float> depth(cells.size(), 0.0f);
    for (size_t i = 0; i != cells.size(); i++) {
      if (cells[i].parent >= 0)
        depth[i] = depth[cells[i].parent] + cellSize * (uniform01(lightningRng) - 0.5f);
      const float jx = 0.8f * uniform01(lightningRng) - 0.4f, jy = 0.8f * uniform01(lightningRng) - 0.4f;
      pos[i] = top + across * ((float(cells[i].x - kW / 2) + jx) * cellSize) + ahead * depth[i] -
               vec3(0.0f, (float(cells[i].y) + jy) * cellSize, 0.0f);
    }
    boltGrounded = tip >= 0;
    if (boltGrounded)
      boltFoot = vec3(pos[tip].x, groundHeight(pos[tip].x, pos[tip].z), pos[tip].z);
    // each cell's segment in 4, its midpoints displaced (fractal: the channel zig-zags at every scale, not only the grid's)
    auto zigzag = [&](vec4 a, vec4 b, int levels, auto&& self) -> void {
      if (levels == 0 || boltPoints.size() + 2 > 2 * kMaxBoltSegments) {
        boltPoints.push_back(a);
        boltPoints.push_back(b);
        return;
      }
      const float len = glm::distance(vec3(a), vec3(b));
      const vec3 offset = (vec3(uniform01(lightningRng), uniform01(lightningRng), uniform01(lightningRng)) - 0.5f) * (0.5f * len);
      const vec4 m = vec4(0.5f * (vec3(a) + vec3(b)) + offset, 0.5f * (a.w + b.w));
      self(a, m, levels - 1, self);
      self(m, b, levels - 1, self);
    };
    for (size_t i = 1; i != cells.size(); i++) {
      const int p = cells[i].parent;
      if (!main[i] && length[i] < 4)
        continue;
      const float w = main[i] ? 1.0f : std::min(0.15f + 0.5f * float(length[i]) / 15.0f, 0.6f);
      const float wp = main[i] ? 1.0f : std::min(0.15f + 0.5f * float(length[p]) / 15.0f, 0.6f);
      zigzag(vec4(pos[p], main[i] ? 1.0f : main[p] ? w : wp), vec4(pos[i], w), 2, zigzag);
    }
  };
  // the flash: x = the main channel, y = the branches. A faint leader, then the return strokes, each a blinding peak that
  // dies off in ~50 ms; only the first lights the branches (the later ones follow the main channel down)
  auto lightningAt = [&](float age) {
    if (age < 0.0f)
      return vec2(0.0f);
    const float leader = 0.1f * glm::smoothstep(0.0f, 0.05f, age) * (1.0f - glm::smoothstep(0.06f, 0.09f, age));
    vec2 b(leader);
    for (int i = 0; i != 7; i++) {
      const float t = lightningStrokes[i];
      if (t < 0.0f || age < t)
        continue;
      const float s = age - t, current = lightningCurrent[i];
      const float glow = current > 0.0f ? 0.3f * (s < current ? 1.0f : expf(-(s - current) / 0.03f)) : 0.1f * expf(-s / 0.1f);
      const float stroke = expf(-s / 0.05f) + glow;
      b += vec2(stroke, i == 0 ? stroke : 0.0f);
    }
    return b;
  };
  // the surfaces: wet within seconds of the rain, the puddles fill once the ground is soaked (in ~10 s of a downpour);
  // after it the sun and the wind dry them (slower under the deck), the mud where the water stood last
  auto stepSurfaces = [&](float dt, float rain, float deck, float wind) {
    const float drying = (0.3f + 0.7f * (1.0f - deck)) * (1.0f + 0.5f * wind);
    if (rain > 0.02f) {
      wetness = std::min(wetness + dt * rain / 4.0f, 1.0f);
      if (wetness > 0.5f)
        puddles = std::min(puddles + dt * rain / 8.0f, 1.0f);
    } else {
      wetness = std::max(wetness - dt * drying / 60.0f, 0.0f);
      puddles = std::max(puddles - dt * drying / 480.0f, 0.0f);
    }
    soaked = std::max(soaked - dt * drying / 800.0f, puddles);
    washed = rain > 0.02f ? std::min(washed + dt * rain / 40.0f, 1.0f) : std::max(washed - dt / 300.0f, 0.0f);
  };
  // a jump in the cycle: the surfaces as the cycle before left them
  auto seekWeather = [&](float t) {
    wetness = puddles = soaked = washed = 0.0f;
    constexpr float kStep = 0.5f;
    for (float s = 0.0f; s < kWeatherPeriod + t; s += kStep) {
      const WeatherKey w = forecast(s);
      stepSurfaces(kStep, w.rain, w.deck, w.wind);
    }
    weatherTime = t;
  };
  if (weatherCycle)
    seekWeather(weatherTime);
  float cameraSpeed = 10.0f; // m/s, Shift = x10
  bool cameraClampToGround = true;
  bool profileGpu = true;
  bool showFps = true;

  // Terrain buffers: one index buffer for all CDLOD patches, per-frame node lists for the camera and the shadow map
  std::vector<uint16_t> patchIndices;
  for (uint32_t z = 0; z != kPatchQuads; z++)
    for (uint32_t x = 0; x != kPatchQuads; x++) {
      // the diagonal must run from (x, z) to (x + 1, z + 1): morphing then degenerates fine triangles into coarse ones
      const uint16_t i00 = uint16_t(z * (kPatchQuads + 1) + x), i10 = i00 + 1;
      const uint16_t i01 = uint16_t(i00 + kPatchQuads + 1), i11 = i01 + 1;
      patchIndices.insert(patchIndices.end(), {i00, i11, i10, i00, i01, i11});
    }
  const uint32_t numPatchIndices = (uint32_t)patchIndices.size();
  lvk::Holder<lvk::BufferHandle> bufPatchIndices = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Index,
      .storage = lvk::StorageType_Device,
      .size = patchIndices.size() * sizeof(uint16_t),
      .data = patchIndices.data(),
      .debugName = "Buffer: terrain patch indices",
  });
  lvk::Holder<lvk::BufferHandle> bufTerrainNodes =
      createDeviceBuffer(kMaxTerrainNodes * sizeof(TerrainNode), nullptr, "Buffer: terrain nodes (camera)");
  lvk::Holder<lvk::BufferHandle> bufTerrainNodesShadow =
      createDeviceBuffer(kMaxTerrainNodes * sizeof(TerrainNode), nullptr, "Buffer: terrain nodes (shadow)");
  std::vector<TerrainNode> terrainNodes, terrainNodesShadow;
  terrainNodes.reserve(kMaxTerrainNodes);
  terrainNodesShadow.reserve(kMaxTerrainNodes);

  GpuProfiler profiler;
  profiler.pool = ctx->createQueryPool(GpuProfiler::kSlots * GpuProfiler::kMaxMarks, "Query pool: GPU passes");
  // the CPU time of a frame: its update (the camera, the terrain node selection, everything before the commands), recording the
  // commands and submitting them; the rest of the time from one frame to the next is waiting (for the GPU, a command buffer, a
  // swapchain image, the display)
  struct {
    TimeStat frame, update, commands, submit, wait;
  } cpuTime;
  std::chrono::steady_clock::time_point cpuPrevFrameStart = {};
  double cpuPrevFrameMs = 0.0;
  using Clock = std::chrono::steady_clock;
  auto msSince = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
  TimeWindow gpuTimeWindow = {.title = "GPU time", .pivot = ImVec2(0.0f, 1.0f)};
  TimeWindow cpuTimeWindow = {.title = "CPU time", .pivot = ImVec2(1.0f, 1.0f)};

  // Camera presets
  struct CameraPreset {
    const char* name;
    vec3 pos;
    vec3 target;
  };
  std::vector<CameraPreset> presets;
  {
    presets.push_back({"Meadow", vec3(0.0f, groundHeight(0.0f, 11.0f) + 6.0f, 11.0f), vec3(0.0f, groundHeight(0.0f, 0.0f) + 5.8f, 0.0f)});
    const float h0 = groundHeight(0.0f, 300.0f);
    presets.push_back({"Valley", vec3(0.0f, h0 + 60.0f, 300.0f), vec3(0.0f, h0 + 150.0f, -3000.0f)});
    // the highest summit within 7 km, looking back at the central valley
    vec3 peak(0.0f, -FLT_MAX, 0.0f);
    for (uint32_t z = 0; z < kHeightmapSize; z += 4)
      for (uint32_t x = 0; x < kHeightmapSize; x += 4) {
        const float px = -kWorldHalf + (x + 0.5f) * (2.0f * kWorldHalf / kHeightmapSize);
        const float pz = -kWorldHalf + (z + 0.5f) * (2.0f * kWorldHalf / kHeightmapSize);
        const float h = heightfield.nearH[(size_t)z * kHeightmapSize + x];
        if (px * px + pz * pz < 7000.0f * 7000.0f && h > peak.y)
          peak = vec3(px, h, pz);
      }
    const vec3 toValley = glm::normalize(vec3(-peak.x, 0.0f, -peak.z));
    const vec3 summitPos = peak + toValley * 30.0f;
    presets.push_back({"Summit",
                       vec3(summitPos.x, std::max(peak.y, groundHeight(summitPos.x, summitPos.z)) + 6.0f, summitPos.z),
                       vec3(0.0f, 0.5f * peak.y, 0.0f)});
    presets.push_back({"Flight", vec3(-2500.0f, groundHeight(-2500.0f, 3500.0f) + 700.0f, 3500.0f), vec3(1500.0f, 500.0f, -3000.0f)});
    // eye level in the valley, looking across the meadows towards the mountains
    presets.push_back({"Prairie",
                       vec3(150.0f, groundHeight(150.0f, 400.0f) + 1.7f, 400.0f),
                       vec3(-250.0f, groundHeight(-250.0f, -400.0f) + 10.0f, -400.0f)});
    // looking down at the meadows from a low flight
    presets.push_back(
        {"Overview", vec3(300.0f, groundHeight(300.0f, 600.0f) + 40.0f, 600.0f), vec3(100.0f, groundHeight(100.0f, 400.0f), 400.0f)});
    // inside the forest nearest to the meadows: dense canopy all around, gentle ground, looking away from the valley
    {
      const float texel = 2.0f * kWorldHalf / kHeightmapSize;
      auto attribAt = [&](float x, float z, int channel) {
        const int ix = std::clamp(int((x + kWorldHalf) / texel), 0, (int)kHeightmapSize - 1);
        const int iz = std::clamp(int((z + kWorldHalf) / texel), 0, (int)kHeightmapSize - 1);
        return attribNear[((size_t)iz * kHeightmapSize + ix) * 4 + channel] / 255.0f;
      };
      vec2 best(0.0f, -500.0f);
      float bestDist = FLT_MAX;
      for (float z = -3000.0f; z <= 3000.0f; z += 32.0f)
        for (float x = -3000.0f; x <= 3000.0f; x += 32.0f) {
          const float d = sqrtf(x * x + z * z);
          if (d >= bestDist || attribAt(x, z, 1) < 0.95f || attribAt(x, z, 3) * 4.0f > 0.3f)
            continue;
          bool dense = true;
          for (int k = 0; k != 12 && dense; k++) {
            const float a = float(k) * 0.5236f;
            dense = attribAt(x + 100.0f * cosf(a), z + 100.0f * sinf(a), 1) > 0.9f;
          }
          if (dense) {
            best = vec2(x, z);
            bestDist = d;
          }
        }
      const vec2 dir = glm::length(best) > 1.0f ? glm::normalize(best) : vec2(0.0f, -1.0f);
      const vec2 target = best + dir * 50.0f;
      presets.push_back({"Forest",
                         vec3(best.x, groundHeight(best.x, best.y) + 1.7f, best.y),
                         vec3(target.x, groundHeight(target.x, target.y) + 6.0f, target.y)});
      // above the same forest: the geometry trees below blend into the impostors towards the mountains
      const vec2 far = best + dir * 400.0f;
      presets.push_back(
          {"Canopy", vec3(best.x, groundHeight(best.x, best.y) + 32.0f, best.y), vec3(far.x, groundHeight(far.x, far.y) + 10.0f, far.y)});
    }
    // the clouds from the meadows, looking up across the sky with the sun to the side
    {
      const float a = glm::radians(sunAzimuth + 120.0f);
      const vec3 pos(150.0f, groundHeight(150.0f, 400.0f) + 1.7f, 400.0f);
      presets.push_back({"Cumulus", pos, pos + vec3(sinf(a), 0.45f, cosf(a)) * 100.0f});
      // above the clouds: the cloud tops in the sunlight, the mountains below
      const float b = glm::radians(sunAzimuth + 60.0f);
      const vec3 high(0.0f, 7500.0f, 0.0f);
      presets.push_back({"Above Clouds", high, high + vec3(sinf(b), -0.15f, cosf(b)) * 100.0f});
    }
  }
  auto applyPreset = [&](int index, vec3 offset = vec3(0.0f)) {
    const CameraPreset& p = presets[std::clamp(index, 0, (int)presets.size() - 1)];
    app.positioner_.lookAt(p.pos + offset, p.target + offset, vec3(0.0f, 1.0f, 0.0f));
    app.cfg_.initialCameraPos = p.pos + offset;
    app.cfg_.initialCameraTarget = p.target + offset;
  };
  applyPreset(initialPreset, cameraOffset);

  // Fly-by: the demo plays itself, a sequence of cinematic shots in the manner of the terrain trailer of Ghost Recon
  // Wildlands ("Terrain Tools and Technology", GDC 2017): slow camera moves of about ten seconds, each shot in its own
  // light and weather (dawn haze with the sun in the frame, crisp air over the ridges, backlit grass, a sunset), joined by
  // fades through black and framed by letterbox bars. A shot is a cubic Bezier path for the camera and one for its target,
  // eased at both ends; the scene parameters are interpolated along it. F toggles it, moving the camera hands it back.
  // A shot can have an airplane fly through it along a Bezier curve of its own.
  struct FlybyShot {
    const char* name;
    float duration; // seconds
    vec3 pos[4]; // Bezier control points of the camera
    vec3 target[4]; // and of the point it looks at
    vec2 fov; // degrees, at the start and at the end of the shot
    float sunElevation; // the sun stays put during a shot (a moving sun marches the terrain shadows every frame)
    float sunAzimuth;
    vec2 season;
    vec2 clouds; // coverage
    float haze, wind, ev; // aerosols, wind strength, exposure compensation
    float clearance; // the camera stays this high above the ground
    float planeDuration = 0.0f; // an airplane flies along planePath (a Bezier curve) over this many seconds from the start
    std::array<vec3, 4> planePath = {};
    // a storm: the rain's deck closes over the sky from stormStart (s) for stormLength, the rain (up to stormRain) follows
    // it, the wind picks up; lightning strikes at lightningAt (s) and at random after it. From stormEnd (s) it breaks up
    // again over stormLength, the rain stopping first. Every shot starts dry
    float stormStart = -1.0f, stormLength = 0.0f, stormRain = 0.0f, stormEnd = FLT_MAX;
    float lightningAt = -1.0f;
    float mist = 0.0003f; // the ground mist (1/m): the light shafts
  };
  std::vector<FlybyShot> flybyShots;
  {
    auto findPreset = [&](const char* name) -> const CameraPreset& {
      for (const CameraPreset& p : presets)
        if (!strcmp(p.name, name))
          return p;
      return presets[0];
    };
    auto above = [&](vec2 xz, float h) { return vec3(xz.x, groundHeight(xz.x, xz.y) + h, xz.y); };
    auto at = [](vec2 xz, float y) { return vec3(xz.x, y, xz.y); };
    auto line = [](vec3 a, vec3 b) -> std::array<vec3, 4> { return {a, glm::mix(a, b, 1.0f / 3.0f), glm::mix(a, b, 2.0f / 3.0f), b}; };
    auto azimuthOf = [](vec2 d) { return glm::degrees(atan2f(d.x, d.y)); }; // the sun's azimuth in that direction
    auto rotate = [](vec2 d, float degrees) {
      const float a = glm::radians(degrees);
      return vec2(d.x * cosf(a) - d.y * sinf(a), d.x * sinf(a) + d.y * cosf(a));
    };
    auto shot = [&](FlybyShot s, std::array<vec3, 4> pos, std::array<vec3, 4> target) {
      std::copy(pos.begin(), pos.end(), s.pos);
      std::copy(target.begin(), target.end(), s.target);
      flybyShots.push_back(s);
    };
    const vec3 summit = findPreset("Summit").pos;
    const vec2 peak(summit.x, summit.z);
    const vec2 toPeak = glm::length(peak) > 1.0f ? glm::normalize(peak) : vec2(0.0f, -1.0f); // from the central valley
    const vec2 side(-toPeak.y, toPeak.x);
    const CameraPreset& forest = findPreset("Forest");
    const vec2 forestXZ(forest.pos.x, forest.pos.z);
    const vec2 forestDir = glm::normalize(vec2(forest.target.x, forest.target.z) - forestXZ);
    const vec2 prairie(150.0f, 400.0f);
    const vec2 prairieDir = glm::normalize(vec2(-250.0f, -400.0f) - prairie);

    // sunset: on the summit, pushing in towards the valley, the sun on the far mountains
    {
      const vec2 toValley = -toPeak;
      const vec2 a = peak + toPeak * 25.0f, b = peak + toValley * 65.0f;
      // an old bush plane comes up out of the hazy valley in a lazy turn, climbs over the summit and roars past
      const vec3 end = above(b, 4.0f), f(toValley.x, 0.0f, toValley.y), r(-toValley.y, 0.0f, toValley.x), up(0.0f, 1.0f, 0.0f);
      shot({.name = "Sunset", .duration = 12.0f, .fov = {44.0f, 40.0f}, .sunElevation = 2.0f,
            .sunAzimuth = azimuthOf(rotate(toValley, 18.0f)), .season = {2.0f, 2.0f},
            .clouds = {0.4f, 0.4f}, .haze = 6.0f, .wind = 0.4f, .ev = 0.2f, .clearance = 3.0f, .planeDuration = 14.0f,
            .planePath = {end + 470.0f * f + 60.0f * r - 12.0f * up, end + 310.0f * f + 40.0f * r - 10.0f * up,
                          end + 150.0f * f - 40.0f * r + 2.0f * up, end - 15.0f * f - 45.0f * r + 10.0f * up},
            .mist = 0.0f},
           line(above(a, 5.0f), above(b, 4.0f)),
           line(at(peak + toValley * 3000.0f, 0.55f * summit.y), at(peak + toValley * 3000.0f, 0.45f * summit.y)));
    }
    // the storm: a slow flight over the wet meadows towards the low sun in a gap of the mountains; a front's deck rolls
    // over at once, it pours and the far mountains light up with lightning; then it passes, the sun on the wet valley
    {
      const float heading = glm::radians(-132.3f), pitch = glm::radians(-0.5f);
      const vec3 dir(sinf(heading) * cosf(pitch), sinf(pitch), cosf(heading) * cosf(pitch));
      const vec3 a(288.0f, 40.0f, 600.0f), b = a + vec3(dir.x, 0.0f, dir.z) * 180.0f;
      shot({.name = "Storm", .duration = 26.0f, .fov = {47.0f, 45.0f}, .sunElevation = 11.0f, .sunAzimuth = 226.0f,
            .season = {2.0f, 2.0f}, .clouds = {0.4f, 0.5f}, .haze = 6.0f, .wind = 0.5f, .ev = 0.2f, .clearance = 30.0f,
            .stormStart = 0.0f, .stormLength = 8.0f, .stormRain = 0.95f, .stormEnd = 17.0f, .lightningAt = 10.5f},
           line(a, b), line(a + dir * 4000.0f, b + dir * 4000.0f));
    }
    // sunbeams: inside the forest, a slow truck to the right past the low sun shining through the foliage: its rays
    // slanting through the mist between the trunks sweep past
    {
      const float heading = glm::radians(76.2f), pitch = glm::radians(4.1f);
      const vec2 fwd(sinf(heading), cosf(heading)), right(-fwd.y, fwd.x);
      const vec2 a(-479.0f, 580.0f), b = a + right * 6.0f;
      const vec3 dir(fwd.x * cosf(pitch), sinf(pitch), fwd.y * cosf(pitch));
      shot({.name = "Sunbeams", .duration = 12.0f, .fov = {40.0f, 40.0f}, .sunElevation = 13.0f, .sunAzimuth = 78.0f,
            .season = {2.0f, 2.0f}, .clouds = {0.3f, 0.3f}, .haze = 4.0f, .wind = 0.4f, .ev = 0.0f, .clearance = 0.8f,
            .mist = 0.0006f},
           line(above(a, 1.1f), above(b, 1.1f)), line(above(a, 1.1f) + dir * 500.0f, above(b, 1.1f) + dir * 500.0f));
    }
    // dawn: rising over the valley towards the sun, the haze glowing in its light
    shot({.name = "Dawn", .duration = 10.0f, .fov = {50.0f, 46.0f}, .sunElevation = 2.5f, .sunAzimuth = 192.0f,
          .season = {2.0f, 2.0f}, .clouds = {0.3f, 0.3f}, .haze = 9.0f, .wind = 0.3f, .ev = 0.3f, .clearance = 20.0f},
         {above({0.0f, 1500.0f}, 120.0f), above({0.0f, 1200.0f}, 150.0f), above({0.0f, 800.0f}, 190.0f), above({30.0f, 450.0f}, 230.0f)},
         line(above({-300.0f, -4000.0f}, 180.0f), above({200.0f, -4000.0f}, 260.0f)));
    // the ridges: a telephoto pass along the summit's flank in a raking light that carves out every gully
    shot({.name = "Ridges", .duration = 10.0f, .fov = {32.0f, 30.0f}, .sunElevation = 12.0f,
          .sunAzimuth = azimuthOf(side + 0.3f * toPeak), .season = {2.0f, 2.0f},
          .clouds = {0.5f, 0.5f}, .haze = 2.0f, .wind = 0.5f, .ev = 0.3f, .clearance = 60.0f},
         line(at(peak - toPeak * 1900.0f + side * 900.0f, summit.y + 220.0f),
              at(peak - toPeak * 1600.0f - side * 400.0f, summit.y + 330.0f)),
         line(at(peak + side * 250.0f, summit.y - 180.0f), at(peak - side * 250.0f, summit.y - 220.0f)));
    // the meadow: a low dolly through the grass, the wind running over it, the low sun shining through the blades
    {
      const vec2 a = prairie, b = prairie + prairieDir * 60.0f;
      const vec2 sun = rotate(prairieDir, -35.0f);
      shot({.name = "Meadow", .duration = 9.0f, .fov = {58.0f, 52.0f}, .sunElevation = 10.0f,
            .sunAzimuth = azimuthOf(sun), .season = {2.0f, 2.0f}, .clouds = {0.45f, 0.45f}, .haze = 4.0f,
            .wind = 1.5f, .ev = 0.2f, .clearance = 0.6f},
           line(above(a, 0.8f), above(b, 1.4f)),
           line(above(a + prairieDir * 500.0f, 6.0f), above(b + rotate(prairieDir, 6.0f) * 500.0f, 14.0f)));
    }
    // the canopy: skimming over the treetops, then rising to reveal the valley
    {
      const vec2 a = forestXZ - forestDir * 60.0f, b = forestXZ + forestDir * 160.0f;
      const vec2 sun = rotate(-forestDir, 40.0f);
      shot({.name = "Canopy", .duration = 9.0f, .fov = {52.0f, 48.0f}, .sunElevation = 35.0f,
            .sunAzimuth = azimuthOf(sun), .season = {2.0f, 2.0f}, .clouds = {0.5f, 0.5f}, .haze = 2.0f, .wind = 0.8f,
            .ev = 0.0f, .clearance = 28.0f},
           {above(a, 30.0f), above(glm::mix(a, b, 0.4f), 30.0f), above(glm::mix(a, b, 0.75f), 40.0f), above(b, 80.0f)},
           {above(a + forestDir * 300.0f, 5.0f), above(a + forestDir * 600.0f, 10.0f), above(b + forestDir * 1200.0f, 40.0f),
            above(b + forestDir * 2000.0f, 80.0f)});
    }
    // the seasons: a slow crane away from the forest edge while the year turns from summer into winter
    shot({.name = "Seasons", .duration = 12.0f, .fov = {45.0f, 45.0f}, .sunElevation = 24.0f, .sunAzimuth = 125.0f,
          .season = {2.0f, 3.9f}, .clouds = {0.4f, 0.65f}, .haze = 3.0f, .wind = 0.7f, .ev = 0.0f, .clearance = 5.0f},
         line(above({330.0f, 640.0f}, 14.0f), above({420.0f, 760.0f}, 110.0f)),
         line(above({100.0f, 400.0f}, 4.0f), above({80.0f, 380.0f}, 0.0f)));
  }
  float flybyLength = 0.0f;
  for (const FlybyShot& s : flybyShots)
    flybyLength += s.duration;
  // Video recording (--record, or R to start and stop): frames into an uncompressed AVI (written on a thread while the next
  // frame renders), without the controls (the FPS and the timings stay). --record: every frame, a fixed time step of 1/fps,
  // then the app quits. R: the app runs free and a frame is kept every 1/fps (the ones between skipped); slower than that,
  // the time step is held at 1/fps and every frame kept: the video stays smooth
  bool recording = recordFile != nullptr;
  const bool quitAfterRecording = recording;
  if (recording && !recordFrames)
    recordFrames = uint32_t(ceilf((flybyAtStart ? std::max(flybyLength - flybyStartTime, 0.0f) : 10.0f) * recordFps));
  std::string recordName = recordFile ? recordFile : "";
  uint32_t recordedFrames = 0;
  float recordSince = 0.0f; // the time since the last kept frame (R)
  std::thread recordWriter;
  AviWriter avi;
  // (the app's main loop knows no other way out off screen: its flag, reached through a member pointer from a subclass)
  struct AppExit : VulkanApp {
    using Flag = bool VulkanApp::*;
    static Flag flag() {
      return &AppExit::exitRequested_;
    }
  };
  auto stopRecording = [&]() {
    if (recordWriter.joinable())
      recordWriter.join();
    if (avi.file) {
      avi.close();
      LLOGL("Recorded %u frames to %s\n", recordedFrames, recordName.c_str());
    }
    recording = false;
    if (app.window_)
      glfwSetWindowTitle(app.window_, "Simple example");
  };
  // R: the next free 001_GrassField_<n>.avi in the current folder, until R again
  auto startRecording = [&]() {
    for (uint32_t n = 1;; n++) {
      recordName = "001_GrassField_" + std::to_string(n) + ".avi";
      FILE* f = fopen(recordName.c_str(), "rb");
      if (!f)
        break;
      fclose(f);
    }
    recording = true;
    recordedFrames = 0;
    recordSince = 1.0f / recordFps; // keep the first one
    recordFrames = 0; // no end
    if (app.window_)
      glfwSetWindowTitle(app.window_, ("Simple example - recording " + recordName + " (R stops)").c_str());
  };
  auto recordFrame = [&](lvk::TextureHandle texture) {
    ctx->wait({});
    const lvk::Dimensions dim = ctx->getDimensions(texture);
    const lvk::Format format = ctx->getFormat(texture);
    std::vector<uint8_t> pixels(size_t(dim.width) * dim.height * 4);
    ctx->download(texture, {.dimensions = {dim.width, dim.height}}, pixels.data());
    if (recordWriter.joinable())
      recordWriter.join();
    if (!recordedFrames) {
      if (!avi.open(recordName.c_str(), dim.width, dim.height, recordFps)) {
        LLOGW("Cannot write %s\n", recordName.c_str());
        stopRecording();
        if (quitAfterRecording)
          app.*AppExit::flag() = true;
        return;
      }
      LLOGL("Recording %ux%u at %.0f fps (%.1f GB a minute) to %s...\n", dim.width, dim.height, recordFps,
            double(avi.rowBytes) * dim.height * recordFps * 60.0 / 1e9, recordName.c_str());
    }
    const bool bgra = format == lvk::Format_BGRA_UN8 || format == lvk::Format_BGRA_SRGB8;
    recordWriter = std::thread([&avi, pixels = std::move(pixels), bgra]() { avi.writeFrame(pixels.data(), bgra); });
    if (++recordedFrames == recordFrames) {
      stopRecording();
      if (quitAfterRecording) {
        app.*AppExit::flag() = true;
        if (app.window_)
          glfwSetWindowShouldClose(app.window_, GLFW_TRUE);
      }
    } else if (recordedFrames % 600 == 0) {
      LLOGL("Recorded %u frames\n", recordedFrames);
    }
  };
  struct {
    bool active = false;
    float time = 0.0f;
    int shot = -1;
    float letterbox = 0.0f; // 0..1: how far the bars are in
    bool navBar = true; // the previous / next shot buttons
  } flyby;
  float fovDeg = 45.0f;
  // the airplane in the free camera: an endless loop over the central valley, a figure eight with a wobble, flown at a
  // steady speed; it follows the ground at a smoothed height (the hills under it and around, raised by a clearance)
  constexpr float kFreePlaneSpeed = 45.0f; // m/s
  constexpr int kLoopPoints = 512;
  std::vector<vec3> freeLoop(kLoopPoints);
  std::vector<float> freeLoopDist(kLoopPoints + 1, 0.0f); // the distance along the loop to every point
  {
    std::vector<float> ground(kLoopPoints), smooth(kLoopPoints);
    for (int i = 0; i != kLoopPoints; i++) {
      const float a = glm::two_pi<float>() * i / kLoopPoints;
      // along the valley in front of the default camera (it looks towards -Z): the crossing ~700 m ahead, one end over it
      const vec2 p(420.0f * sinf(2.0f * a) + 120.0f * cosf(3.0f * a), -700.0f + 800.0f * sinf(a) + 100.0f * sinf(3.0f * a + 0.7f));
      freeLoop[i] = vec3(p.x, 0.0f, p.y);
      ground[i] = groundHeight(p.x, p.y);
    }
    auto at = [](int i) { return (i % kLoopPoints + kLoopPoints) % kLoopPoints; };
    for (int i = 0; i != kLoopPoints; i++) { // the highest ground ahead and behind (~100 m)
      smooth[i] = ground[i];
      for (int j = -8; j <= 8; j++)
        smooth[i] = std::max(smooth[i], ground[at(i + j)]);
    }
    for (int pass = 0; pass != 3; pass++) { // then gentle climbs and descents
      for (int i = 0; i != kLoopPoints; i++) {
        float sum = 0.0f;
        for (int j = -16; j <= 16; j++)
          sum += smooth[at(i + j)];
        ground[i] = sum / 33.0f;
      }
      std::swap(ground, smooth);
    }
    for (int i = 0; i != kLoopPoints; i++) {
      const float a = glm::two_pi<float>() * i / kLoopPoints;
      freeLoop[i].y = smooth[i] + 55.0f + 25.0f * sinf(2.0f * a + 1.0f);
    }
    for (int i = 0; i != kLoopPoints; i++)
      freeLoopDist[i + 1] = freeLoopDist[i] + glm::distance(freeLoop[i], freeLoop[at(i + 1)]);
  }
  // a point on the loop at a distance along it (Catmull-Rom through the points)
  auto freeLoopAt = [&](float d) {
    const float length = freeLoopDist.back();
    d = fmodf(fmodf(d, length) + length, length);
    const int i = std::clamp(int(std::upper_bound(freeLoopDist.begin(), freeLoopDist.end(), d) - freeLoopDist.begin()) - 1, 0,
                             kLoopPoints - 1);
    const float t = (d - freeLoopDist[i]) / std::max(freeLoopDist[i + 1] - freeLoopDist[i], 1e-3f);
    const vec3& p0 = freeLoop[(i + kLoopPoints - 1) % kLoopPoints];
    const vec3& p1 = freeLoop[i];
    const vec3& p2 = freeLoop[(i + 1) % kLoopPoints];
    const vec3& p3 = freeLoop[(i + 2) % kLoopPoints];
    return 0.5f * (2.0f * p1 + (p2 - p0) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t * t +
                   (3.0f * p1 - p0 - 3.0f * p2 + p3) * t * t * t);
  };
  float freePlaneDistance = 0.0f;
  auto startFlyby = [&](float time) {
    flyby = {.active = true, .time = time, .letterbox = flyby.letterbox, .navBar = flyby.navBar};
  };
  // a cut to the start of another shot (wrapping around)
  auto startFlybyShot = [&](int index) {
    const int count = (int)flybyShots.size();
    index = (index % count + count) % count;
    float time = 0.0f;
    for (int i = 0; i != index; i++)
      time += flybyShots[i].duration;
    flyby.time = time;
  };
  // the scene stays as the fly-by's last frame left it: the camera, the sun, the season, the weather, the exposure
  auto stopFlyby = [&]() {
    flyby.active = false;
  };
  app.addKeyCallback([](GLFWwindow*, int key, int, int action, int) {
    if (key == GLFW_KEY_F && action == GLFW_PRESS && !ImGui::GetIO().WantTextInput) // (not while typing into a field)
      g_flybyToggle = true;
    if (key == GLFW_KEY_R && action == GLFW_PRESS && !ImGui::GetIO().WantTextInput)
      g_recordToggle = true;
    const bool isStep = (key == GLFW_KEY_LEFT || key == GLFW_KEY_RIGHT) && action != GLFW_RELEASE && !ImGui::GetIO().WantTextInput;
    if (isStep)
      g_flybyStep = key == GLFW_KEY_LEFT ? -1 : 1;
  });
  if (flybyAtStart)
    startFlyby(flybyStartTime);

  // the render targets (recreated on resize)
  lvk::Holder<lvk::TextureHandle> msaaColor;
  lvk::Holder<lvk::TextureHandle> hdrColor; // the resolved main pass
  lvk::Holder<lvk::TextureHandle> bloomDown[kBloomLevels], bloomUp[kBloomLevels];
  float bloomStrength = 0.04f;
  lvk::Holder<lvk::TextureHandle> msaaDepth;
  lvk::Holder<lvk::TextureHandle> ssaoDepthPrepass;
  lvk::Holder<lvk::TextureHandle> hizDepth; // the main pass's depth, the farthest sample of each pixel
  lvk::Holder<lvk::TextureHandle> ssaoRaw;
  lvk::Holder<lvk::TextureHandle> shaftsTex;
  lvk::Holder<lvk::TextureHandle> ssaoBlurred;
  uint32_t msaaWidth = 0, msaaHeight = 0;

  // mirror the push constants of codeStemPC and codeLeafPC
  struct StemPushConstants {
    uint64_t perFrame, segs, poses, trees;
    uint32_t sides, rings;
    uint64_t inst, draws;
    uint32_t poseStride;
    uint64_t cmds, occlusion;
  };
  struct LeafPushConstants {
    uint64_t perFrame, segs, poses, trees, leaves, shapes, inst, draws;
    uint32_t poseStride;
    uint64_t cmds, occlusion, clusters;
  };
  // strip: a shadow caster, one quad per ring (see stemVertex())
  auto stemSides = [](uint32_t level, bool far = false, bool strip = false) {
    return strip ? 1u : far ? kStemTessellationFar[level][0] : kStemTessellation[level][0];
  };
  auto stemRings = [](uint32_t level, bool far = false) {
    return far ? kStemTessellationFar[level][1] : kStemTessellation[level][1];
  };
  // indirect: the trees of each draw are in its indirect command; occlusion: the camera's passes
  auto pushStem = [&](lvk::ICommandBuffer& buffer, uint64_t perFrame, uint32_t level, uint32_t draw, bool far = false,
                      bool strip = false, bool indirect = false, bool occlusion = false) {
    const StemPushConstants pc = {
        .perFrame = perFrame,
        .segs = ctx->gpuAddress(bufTreeSegments),
        .poses = ctx->gpuAddress(bufSegmentPoses),
        .trees = ctx->gpuAddress(bufTreeInfos),
        .sides = stemSides(level, far, strip),
        .rings = stemRings(level, far),
        .inst = ctx->gpuAddress(bufTreeInstances),
        .draws = ctx->gpuAddress(bufTreeDraws) + draw * sizeof(TreeDraw),
        .poseStride = totalSegments,
        .cmds = indirect ? ctx->gpuAddress(bufTreeIndirect) + draw * kIndirectStride : 0,
        .occlusion = occlusion ? ctx->gpuAddress(bufOcclusion) : 0,
    };
    buffer.cmdPushConstants(pc);
  };
  // the task workgroups of a draw of 'count' segments or leaf clusters of one tree
  auto treeTasks = [](uint32_t count) {
    return lvk::Dimensions{(count + kTreeTaskSize - 1) / kTreeTaskSize, 1, 1};
  };
  auto pushLeaf = [&](lvk::ICommandBuffer& buffer, uint64_t perFrame, uint32_t draw, bool indirect = false, bool occlusion = false) {
    const LeafPushConstants pc = {
        .perFrame = perFrame,
        .segs = ctx->gpuAddress(bufTreeSegments),
        .poses = ctx->gpuAddress(bufSegmentPoses),
        .trees = ctx->gpuAddress(bufTreeInfos),
        .leaves = ctx->gpuAddress(bufLeaves),
        .shapes = ctx->gpuAddress(bufLeafShapes),
        .inst = ctx->gpuAddress(bufTreeInstances),
        .draws = ctx->gpuAddress(bufTreeDraws) + draw * sizeof(TreeDraw),
        .poseStride = totalSegments,
        .cmds = indirect ? ctx->gpuAddress(bufTreeIndirect) + draw * kIndirectStride : 0,
        .occlusion = occlusion ? ctx->gpuAddress(bufOcclusion) : 0,
        .clusters = ctx->gpuAddress(bufLeafClusters),
    };
    buffer.cmdPushConstants(pc);
  };
  // Draws the field trees and a list of geometry forest trees (0 = camera, 1 = shadow casters): per stem level and for the
  // leaf clusters, one draw for the field trees and one indirect multi-draw per prototype and distance bucket
  auto drawTrees = [&](lvk::ICommandBuffer& buffer,
                       lvk::BufferHandle perFrameBuffer,
                       lvk::RenderPipelineHandle stemPipeline,
                       lvk::RenderPipelineHandle leafPipeline,
                       uint32_t list,
                       bool forest = true) {
    const uint64_t perFrame = ctx->gpuAddress(perFrameBuffer);
    const bool drawForest = forest && forestEnabled;
    constexpr uint32_t kDrawsPerLevel = kNumForestProtos * kLodBuckets;
    const bool strip = list == 1; // the shadow casters: the stems as strips across the sunlight
    const bool occlusion = list == 0;
    buffer.cmdBindRenderPipeline(stemPipeline);
    for (uint32_t l = 0; l != kMaxStemLevels; l++) {
      if (fieldSegCount[l]) {
        pushStem(buffer, perFrame, l, kFieldDraws + l, false, strip, false, occlusion);
        buffer.cmdDrawMeshTasks(treeTasks(fieldSegCount[l]));
      }
      if (drawForest) {
        // the far distance buckets with a coarser tessellation
        const uint32_t draw = (list * kTreeDrawLevels + l) * kDrawsPerLevel;
        const uint32_t drawFar = draw + kFarBucket * kNumForestProtos;
        pushStem(buffer, perFrame, l, draw, false, strip, true, occlusion);
        buffer.cmdDrawMeshTasksIndirect(bufTreeIndirect, draw * kIndirectStride, drawFar - draw, kIndirectStride);
        pushStem(buffer, perFrame, l, drawFar, true, strip, true, occlusion);
        buffer.cmdDrawMeshTasksIndirect(
            bufTreeIndirect, drawFar * kIndirectStride, (kLodBuckets - kFarBucket) * kNumForestProtos, kIndirectStride);
      }
    }
    buffer.cmdBindRenderPipeline(leafPipeline);
    if (fieldClusterCount) {
      pushLeaf(buffer, perFrame, kFieldDraws + kMaxStemLevels, false, occlusion);
      buffer.cmdDrawMeshTasks(treeTasks(fieldClusterCount));
    }
    if (drawForest) {
      const uint32_t draw = (list * kTreeDrawLevels + kMaxStemLevels) * kDrawsPerLevel;
      pushLeaf(buffer, perFrame, draw, true, occlusion);
      buffer.cmdDrawMeshTasksIndirect(bufTreeIndirect, draw * kIndirectStride, kDrawsPerLevel, kIndirectStride);
    }
  };

  auto drawImpostors =
      // list: 0 = the camera, 1 = the shadow map, 2 = the far shadow cascade
      [&](lvk::ICommandBuffer& buffer, lvk::RenderPipelineHandle pipeline, lvk::BufferHandle perFrameBuffer, uint32_t list) {
        if (!forestEnabled)
          return;
        buffer.cmdBindRenderPipeline(pipeline);
        const struct {
          uint64_t perFrame;
          uint64_t inst;
          uint64_t protos;
          uint32_t samp;
          uint32_t shadowPass;
          uint64_t bounds;
        } pc = {
            .perFrame = ctx->gpuAddress(perFrameBuffer),
            .inst = ctx->gpuAddress(bufTreeInstances),
            .protos = ctx->gpuAddress(bufForestProtos),
            .samp = impostorSampler.index(),
            .shadowPass = list ? 1u : 0u,
            .bounds = ctx->gpuAddress(bufImpostorBounds),
        };
        buffer.cmdPushConstants(pc);
        // the near shadow map's texels are several times finer than the impostors': one fragment shades a block of them
        const bool coarse = list == 1 && hasCoarseRate;
        if (coarse)
          buffer.cmdSetFragmentShadingRate(coarseRate);
        if (list == 0) {
          // the camera's: nearest first, the far buckets coarse (their own shader: the coverage of 4 pixels)
          const uint32_t fine = coarseShading ? kCoarseImpostorBucket : kImpostorBuckets;
          buffer.cmdDrawIndirect(bufTreeIndirect, (kForestDraws + 3) * kIndirectStride, fine, kIndirectStride);
          if (fine != kImpostorBuckets) {
            buffer.cmdBindRenderPipeline(pipelineImpostorCoarse);
            buffer.cmdPushConstants(pc);
            buffer.cmdSetFragmentShadingRate(coarseRate);
            buffer.cmdDrawIndirect(bufTreeIndirect, (kForestDraws + 3 + fine) * kIndirectStride, kImpostorBuckets - fine, kIndirectStride);
            buffer.cmdSetFragmentShadingRate({});
          }
        } else {
          buffer.cmdDrawIndirect(bufTreeIndirect, (kForestDraws + list) * kIndirectStride, 1, kIndirectStride);
        }
        if (coarse)
          buffer.cmdSetFragmentShadingRate({});
      };

  // Bakes the impostor of a prototype: kImpostorFrames^2 orthographic views of the upper hemisphere in the rest pose,
  // rendered with the material code of the stem and leaf shaders, one row of views at a time through 4x MSAA targets
  // (resolved: premultiplied by the coverage); then the mip chains
  auto bakeImpostor = [&](lvk::ICommandBuffer& buffer, const PerFrame& current, uint32_t p) {
    const vec3 center = vec3(protoSphere[p]);
    const float R = protoSphere[p].w;
    std::vector<uint8_t> views(kBakeViewStride * kImpostorFrames * kImpostorFrames);
    for (uint32_t j = 0; j != kImpostorFrames; j++) {
      for (uint32_t i = 0; i != kImpostorFrames; i++) {
        const vec3 d = hemiOctDecode(vec2(float(i), float(j)) / float(kImpostorFrames - 1));
        vec3 right, up;
        frameBasis(d, right, up);
        mat4 proj(1.0f);
        proj[0][0] = 1.0f / R;
        proj[1][1] = 1.0f / R;
        proj[2][2] = -1.0f / (2.0f * R); // the sphere spans the view depths R..3R -> [0..1]
        proj[3][2] = -0.5f;
        PerFrame& v = *reinterpret_cast<PerFrame*>(views.data() + (j * kImpostorFrames + i) * kBakeViewStride);
        v = current;
        v.proj = proj;
        v.view = mat4(glm::transpose(mat3(right, up, d)));
        v.light = mat4(1.0f);
        v.cameraPos = vec4(center + d * (2.0f * R), float(kImpostorFrameRes));
        v.leafLodDist = -bakeLeafKeep;
      }
    }
    // cmdUpdateBuffer() takes at most 64 KiB at a time
    for (size_t offset = 0; offset < views.size(); offset += 65536)
      buffer.cmdUpdateBuffer(bufBakePerFrame, offset, std::min<size_t>(65536, views.size() - offset), views.data() + offset);
    for (uint32_t i = 0; i != 3; i++)
      buffer.cmdClearColorImage(impostorAtlas[p][i], {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}});
    lvk::TextureHandle sampled[] = {windTexture};
    lvk::BufferHandle buffers[] = {bufSegmentPoses, bufBakePerFrame};
    for (uint32_t row = 0; row != kImpostorFrames; row++) {
      lvk::RenderPass renderPass = {.depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearDepth = 1.0f}};
      lvk::Framebuffer framebuffer = {.depthStencil = {bakeDepth}};
      for (uint32_t i = 0; i != 3; i++) {
        renderPass.color[i] = {
            .loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearColor = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}};
        framebuffer.color[i] = {.texture = bakeMSAA[i], .resolveTexture = bakeResolve[i]};
      }
      buffer.cmdBeginRendering(renderPass, framebuffer, {.sampledImages = sampled, .buffers = buffers});
      buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
      for (uint32_t pass = 0; pass != 2; pass++) {
        buffer.cmdBindRenderPipeline(pass == 0 ? pipelineBakeStem : pipelineBakeLeaf);
        for (uint32_t col = 0; col != kImpostorFrames; col++) {
          const uint32_t x = col * kImpostorFrameRes;
          buffer.cmdBindViewport({float(x), 0.0f, float(kImpostorFrameRes), float(kImpostorFrameRes), 0.0f, 1.0f});
          buffer.cmdBindScissorRect({x, 0, kImpostorFrameRes, kImpostorFrameRes});
          const uint64_t perFrame = ctx->gpuAddress(bufBakePerFrame) + (row * kImpostorFrames + col) * kBakeViewStride;
          if (pass == 0) {
            for (uint32_t l = 0; l != kMaxStemLevels; l++) {
              if (!protoSegCount[p][l])
                continue;
              pushStem(buffer, perFrame, l, kBakeDraws + p * kTreeDrawLevels + l);
              buffer.cmdDrawMeshTasks(treeTasks(protoSegCount[p][l]));
            }
          } else if (protoClusterCount[p]) {
            pushLeaf(buffer, perFrame, kBakeDraws + p * kTreeDrawLevels + kMaxStemLevels);
            buffer.cmdDrawMeshTasks(treeTasks(protoClusterCount[p]));
          }
        }
      }
      buffer.cmdEndRendering();
      for (uint32_t i = 0; i != 3; i++)
        buffer.cmdCopyImage(
            bakeResolve[i], impostorAtlas[p][i], {kImpostorAtlasSize, kImpostorFrameRes, 1}, {}, {0, int32_t(row * kImpostorFrameRes), 0});
    }
    for (uint32_t i = 0; i != 3; i++)
      buffer.cmdGenerateMipmap(impostorAtlas[p][i]);
    // the covered part of each view (the impostor vertex shaders read it)
    const struct {
      uint64_t bounds;
      uint32_t tex, first;
    } boundsPC = {
        .bounds = ctx->gpuAddress(bufImpostorBounds),
        .tex = impostorAtlas[p][0].index(),
        .first = p * kImpostorFrames * kImpostorFrames,
    };
    buffer.cmdBindComputePipeline(pipelineImpostorBounds);
    buffer.cmdPushConstants(boundsPC);
    buffer.cmdDispatch({kImpostorFrames, kImpostorFrames, 1},
                       {.sampledImages = {lvk::TextureHandle(impostorAtlas[p][0])},
                        .buffers = {lvk::BufferHandle(bufImpostorBounds)},
                        .buffersSrcStages = lvk::PipelineStageBits_Vertex});
  };
  std::vector<lvk::TextureHandle> impostorTextures;
  for (uint32_t p = 0; p != kNumForestProtos; p++)
    for (uint32_t i = 0; i != 3; i++)
      impostorTextures.push_back(impostorAtlas[p][i]);
  bool animRestCleared = false;

  float simulatedTime = 0.0f;
  // the controls (hidden in the fly-by), the FPS and the timings
  auto drawUI = [&](const vec3& cameraPos) {
    if (!flyby.active && !recording) {
      ImGui::SetNextWindowPos({10, 10}, ImGuiCond_Once);
      ImGui::SetNextWindowCollapsed(true, ImGuiCond_Once);
      ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
      // one page per subject
      if (ImGui::BeginTabBar("Pages")) {
        if (ImGui::BeginTabItem("Rendering")) {
          ImGui::Text("Camera");
          if (ImGui::Button("Fly-by (F)"))
            startFlyby(0.0f);
          ImGui::SameLine();
          if (ImGui::Button("Record (R)")) // an uncompressed AVI at 30 fps, without the UI; R again stops it
            g_recordToggle = true;
          ImGui::SameLine();
          ImGui::SliderFloat("Camera Speed", &cameraSpeed, 1.0f, 2000.0f, "%.0f m/s", ImGuiSliderFlags_Logarithmic);
          ImGui::Checkbox("Stay Above Ground", &cameraClampToGround);
          ImGui::SameLine();
          ImGui::Checkbox("Airplane", &airplaneEnabled);
          ImGui::SameLine();
          ImGui::Checkbox("Fly-by Navigation", &flyby.navBar);
          for (size_t i = 0; i != presets.size(); i++) {
            if (i)
              ImGui::SameLine();
            ImGui::PushID((int)i); // the preset names repeat other labels ("Forest")
            if (ImGui::Button(presets[i].name))
              applyPreset((int)i);
            ImGui::PopID();
          }
          ImGui::Text("Position: %.0f, %.0f, %.0f (%.1f m above ground)",
                      cameraPos.x,
                      cameraPos.y,
                      cameraPos.z,
                      cameraPos.y - groundHeight(cameraPos.x, cameraPos.z));
          {
            const mat4 view = app.camera_.getViewMatrix();
            const vec3 forward = -vec3(view[0][2], view[1][2], view[2][2]);
            ImGui::Text("Looking: azimuth %.1f deg, %.1f deg up, FOV %.0f deg", // (azimuths as the sun's)
                        glm::degrees(atan2f(forward.x, forward.z)),
                        glm::degrees(asinf(std::clamp(forward.y, -1.0f, 1.0f))),
                        fovDeg);
          }
          ImGui::Separator();
          ImGui::Checkbox("Auto Exposure", &autoExposure);
          if (autoExposure)
            ImGui::SliderFloat("Exposure Compensation", &exposureCompensation, -3.0f, 3.0f, "%+.1f EV");
          else
            ImGui::SliderFloat("Exposure", &exposure, 0.5f, 60.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
          ImGui::SliderFloat("Bloom", &bloomStrength, 0.0f, 0.2f, "%.3f");
          ImGui::Separator();
          ImGui::Checkbox("SSAO", &ssaoEnabled);
          if (ssaoEnabled) {
            ImGui::SliderFloat("SSAO Radius", &ssaoRadius, 0.1f, 2.0f);
            ImGui::SliderFloat("SSAO Bias", &ssaoBias, 0.001f, 0.1f, "%.3f");
            ImGui::SliderFloat("SSAO Intensity", &ssaoIntensity, 0.5f, 3.0f);
          }
          ImGui::Separator();
          ImGui::BeginDisabled(!hasCoarseRate);
          ImGui::Checkbox("Coarse Shading (2x2) - VK_KHR_fragment_shading_rate", &coarseShading);
          ImGui::EndDisabled();
          ImGui::Separator();
          ImGui::Checkbox("GPU and CPU Timings", &profileGpu);
          ImGui::SameLine();
          ImGui::Checkbox("FPS", &showFps);
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Sun")) {
          ImGui::SliderFloat("Sun Elevation", &sunElevation, -5.0f, 89.0f, "%.0f deg");
          ImGui::SliderFloat("Sun Azimuth", &sunAzimuth, 0.0f, 360.0f, "%.0f deg");
          ImGui::Separator();
          ImGui::SliderFloat("Shadow Distance", &shadowDistance, 20.0f, 400.0f, "%.0f m");
          ImGui::SliderFloat("Tree Shadow Distance", &shadowDistanceFar, 100.0f, 1500.0f, "%.0f m");
          ImGui::SliderFloat("Depth Bias", &depthBiasMeters, 0.0f, 0.3f, "%.3f m");
          ImGui::Checkbox("Show Shadow Map", &showShadowMap);
          if (showShadowMap) {
            ImGui::Image(shadowMap.index(), ImVec2(256, 256));
            ImGui::SameLine();
            ImGui::Image(shadowMapFar.index(), ImVec2(256, 256));
          }
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Sky")) {
          ImGui::SliderFloat("Aerial Perspective", &aerialScale, 0.0f, 4.0f);
          ImGui::SliderFloat("Haze", &haze, 0.0f, 12.0f, "%.1f");
          ImGui::SliderFloat("Ground Mist", &mistDensity, 0.0f, 0.001f, "%.4f / m");
          ImGui::Separator();
          ImGui::Checkbox("Clouds", &cloudsEnabled);
          ImGui::SliderFloat("Cloud Coverage", &cloudCoverage, 0.0f, 1.0f, "%.2f");
          ImGui::SliderFloat("Cloud Density", &cloudDensity, 0.005f, 0.2f, "%.3f / m", ImGuiSliderFlags_Logarithmic);
          ImGui::SliderFloat("Cloud Base", &cloudBase, 1000.0f, 8000.0f, "%.0f m");
          ImGui::SliderFloat("Cloud Thickness", &cloudThickness, 300.0f, 6000.0f, "%.0f m");
          ImGui::SliderFloat("Cloud Wind Speed", &cloudWindSpeed, 0.0f, 60.0f, "%.0f m/s");
          ImGui::SliderFloat("Cloud Wind Direction", &cloudWindDirection, 0.0f, 360.0f, "%.0f deg");
          ImGui::SliderFloat("Cirrus Coverage", &cirrusCoverage, 0.0f, 1.0f, "%.2f");
          ImGui::SliderFloat("Cirrus Optical Depth", &cirrusOpticalDepth, 0.0f, 1.0f, "%.2f");
          ImGui::Separator();
          ImGui::BeginDisabled(weatherCycle);
          ImGui::SliderFloat("Rain", &rainAmount, 0.0f, 1.0f, "%.2f");
          ImGui::EndDisabled();
          ImGui::BeginDisabled(rainAmount < kLightningRain);
          ImGui::Checkbox("Lightning", &lightningEnabled);
          ImGui::SameLine();
          if (ImGui::Button("Strike"))
            firstLightning = lightningWait = 0.0f; // (the next frame)
          ImGui::EndDisabled();
          ImGui::Checkbox("Weather Cycle", &weatherCycle);
          if (weatherCycle) {
            if (ImGui::SliderFloat("Weather Time", &weatherTime, 0.0f, kWeatherPeriod, "%.0f s"))
              seekWeather(weatherTime);
            ImGui::SliderFloat("Weather Speed", &weatherSpeed, 0.25f, 8.0f, "x%.2f", ImGuiSliderFlags_Logarithmic);
            // the rain over the cycle
            ImGui::PlotLines("##Forecast", forecastRain, kForecastSamples, 0, forecast(weatherTime).name, 0.0f, 1.0f, ImVec2(0.0f, 40.0f));
          }
          ImGui::Text("Overcast %.2f, wetness %.2f, puddles %.2f, mud %.2f", overcast, wetness, puddles, soaked);
          ImGui::Text("Aerosols washed out by the rain: %.0f%%", 100.0f * 0.6f * washed);
          ImGui::Checkbox("Screen-Space Reflections", &screenReflections);
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Terrain & Forest")) {
          ImGui::SliderFloat("Terrain LOD Distance", &terrainLodBase, 80.0f, 400.0f, "%.0f m");
          ImGui::Text("%u patches (%u in the shadow map), %.2fM triangles",
                      (uint32_t)terrainNodes.size(),
                      (uint32_t)terrainNodesShadow.size(),
                      float(terrainNodes.size() * kPatchQuads * kPatchQuads * 2) * 1e-6f);
          ImGui::Separator();
          char seasonFormat[32];
          snprintf(seasonFormat, sizeof(seasonFormat), "%%.2f (%s)", seasonName(season));
          ImGui::SliderFloat("Season", &season, 0.0f, 3.999f, seasonFormat);
          ImGui::Checkbox("Cycle Seasons", &animateSeasons);
          if (animateSeasons)
            ImGui::SliderFloat("Season Speed", &seasonSpeed, 0.01f, 0.5f);
          ImGui::Separator();
          ImGui::Checkbox("Forest", &forestEnabled);
          ImGui::SameLine();
          ImGui::Checkbox("Occlusion Culling", &occlusionCulling);
          ImGui::SliderFloat("Forest Density", &forestDensity, 0.1f, 1.0f);
          ImGui::SliderFloat("Geometry Range", &forestNearRange, 40.0f, 800.0f, "%.0f m");
          ImGui::SliderFloat("Cross-fade Band", &forestFadeBand, 1.0f, 60.0f, "%.0f m");
          ImGui::SliderFloat("Impostor Range", &forestFarRange, 500.0f, 6000.0f, "%.0f m");
          ImGui::SliderFloat("Leaf LOD Distance", &leafLodDist, 5.0f, 60.0f);
          ImGui::Separator();
          ImGui::Text("%u trees: %u oak, %u maple, %u birch, %u spruce, %u apple",
                      (uint32_t)treeInfos.size(),
                      speciesCount[Species_Oak],
                      speciesCount[Species_Maple],
                      speciesCount[Species_Birch],
                      speciesCount[Species_Spruce],
                      speciesCount[Species_Apple]);
          ImGui::Text("%u stem segments, %u leaves", totalSegments, totalLeaves);
          uint32_t near[kTreeLists] = {};
          for (uint32_t i = 0; i != kNearSlots; i++)
            near[i / (kNumForestProtos * kLodBuckets)] += forestStats[i];
          ImGui::Text("Geometry trees %u (shadow %u), impostors %u (shadow %u, far %u)",
                      near[0],
                      near[1],
                      forestStats[kNearSlots],
                      forestStats[kNearSlots + 1],
                      forestStats[kNearSlots + 2]);
          ImGui::Text("Occluded: geometry trees %u, impostors %u", forestStats[kNearSlots + 3], forestStats[kNearSlots + 4]);
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Grass")) {
          ImGui::Checkbox("Grass", &grassEnabled);
          ImGui::SliderFloat("Grass Density", &grassDensity, 50.0f, 1000.0f, "%.0f / m2");
          ImGui::SliderFloat("Near Grass Density", &grassNearDensity, 50.0f, 2000.0f, "%.0f / m2");
          ImGui::SliderFloat("Blades Per Pixel", &grassBladesPerPixel, 0.1f, 4.0f, "%.2f");
          ImGui::SliderFloat("Grass Range", &grassRange, 20.0f, 1000.0f, "%.0f m");
          ImGui::SliderFloat("Grass Shadow Range", &grassShadowRange, 0.0f, 100.0f, "%.0f m");
          ImGui::SliderFloat("Blade LOD Distance", &grassLodDist, 2.0f, 50.0f, "%.0f m");
          ImGui::SliderFloat("Max Blade Widening", &grassMaxWidening, 1.0f, 8.0f);
          ImGui::Text("Blades: %.2fM (depth %.2fM, shadow %.2fM)",
                      grassBlades[0] * 1e-6f,
                      grassBlades[1] * 1e-6f,
                      grassBlades[2] * 1e-6f);
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Wind")) {
          ImGui::SliderFloat("Wind Strength", &windStrength, 0.0f, 2.0f);
          ImGui::SliderFloat("Wind Direction", &windAngle, 0.0f, 360.0f, "%.0f deg");
          ImGui::SliderFloat("Wind Frequency", &windFrequency, 1.0f, 16.0f, "%.0f");
          ImGui::SliderFloat("Wind Speed", &windSpeed, 0.5f, 5.0f);
          ImGui::SliderFloat("Gust Strength", &gustStrength, 0.0f, 1.0f);
          ImGui::SliderFloat("Gust Frequency", &gustFrequency, 1.0f, 4.0f, "%.0f");
          ImGui::SliderFloat("Tree Wind Response", &treeWind, 0.0f, 3.0f);
          ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
      }
      ImGui::End();
    }
    // the fly-by: its shot, the previous and the next one (in the bar at the bottom; the arrow keys work without it)
    if (flyby.active && flyby.navBar && !recording && flyby.shot >= 0) {
      const ImGuiIO& io = ImGui::GetIO();
      ImGui::SetNextWindowPos({0.5f * io.DisplaySize.x, io.DisplaySize.y - 8.0f}, ImGuiCond_Always, {0.5f, 1.0f});
      ImGui::SetNextWindowBgAlpha(0.35f);
      const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing;
      ImGui::Begin("Fly-by", nullptr, flags);
      if (ImGui::ArrowButton("Previous", ImGuiDir_Left))
        g_flybyStep = -1;
      ImGui::SameLine();
      ImGui::Text("%d/%d  %-8s", flyby.shot + 1, (int)flybyShots.size(), flybyShots[flyby.shot].name);
      ImGui::SameLine();
      if (ImGui::ArrowButton("Next", ImGuiDir_Right))
        g_flybyStep = 1;
      ImGui::End();
    }
    // the FPS and the timings in the fly-by too
    if (showFps)
      app.drawFPS();
    if (profileGpu) {
      // the stages of several passes open into them
      TimeRow passRows[kNumGpuStages][kMaxGpuStagePasses] = {};
      TimeRow gpuRows[1 + kNumGpuStages] = {{"Frame", &profiler.frameTime, ImVec4(1.0f, 1.0f, 1.0f, 1.0f)}};
      for (uint32_t s = 0; s != kNumGpuStages; s++) {
        uint32_t numPasses = 0;
        for (; numPasses != kMaxGpuStagePasses && kGpuStages[s].passes[numPasses]; numPasses++)
          passRows[s][numPasses] = {kGpuStages[s].passes[numPasses], &profiler.passTime[s][numPasses], kGpuStages[s].color};
        if (numPasses > 1)
          gpuRows[1 + s] = {kGpuStages[s].name, &profiler.stageTime[s], kGpuStages[s].color, passRows[s], numPasses};
        else
          gpuRows[1 + s] = {kGpuStages[s].name, &profiler.stageTime[s], kGpuStages[s].color};
      }
      gpuTimeWindow.draw(gpuRows, 1 + kNumGpuStages);
      const TimeRow cpuRows[] = {
          {"Frame", &cpuTime.frame, ImVec4(1.0f, 1.0f, 1.0f, 1.0f)},
          {"Update", &cpuTime.update, ImVec4(1.0f, 0.5f, 0.2f, 1.0f)},
          {"Commands", &cpuTime.commands, ImVec4(0.4f, 0.7f, 1.0f, 1.0f)},
          {"Submit", &cpuTime.submit, ImVec4(0.75f, 0.6f, 1.0f, 1.0f)},
          {"Waiting", &cpuTime.wait, ImVec4(0.6f, 0.6f, 0.6f, 1.0f)}, // the rest of the frame interval
      };
      cpuTimeWindow.draw(cpuRows, uint32_t(LVK_ARRAY_NUM_ELEMENTS(cpuRows)));
    }
  };

  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    LVK_PROFILER_FUNCTION();
    if (g_recordToggle) {
      g_recordToggle = false;
      if (recording)
        stopRecording();
      else
        startRecording();
    }
    if (recording)
      deltaSeconds = quitAfterRecording ? 1.0f / recordFps : std::min(deltaSeconds, 1.0f / recordFps);

    const Clock::time_point cpuFrameStart = Clock::now();
    if (cpuPrevFrameMs > 0.0) {
      const double intervalMs = std::chrono::duration<double, std::milli>(cpuFrameStart - cpuPrevFrameStart).count();
      cpuTime.wait.add(std::max(intervalMs - cpuPrevFrameMs, 0.0));
    }
    cpuPrevFrameStart = cpuFrameStart;
    double cpuWaitMs = 0.0; // in this frame
    const float aspectRatio = views[0].aspectRatio;
    const uint32_t width = views[0].scissorRect.width;
    const uint32_t height = views[0].scissorRect.height;

    // Recreate the render targets on resize
    if (msaaWidth != width || msaaHeight != height) {
      msaaWidth = width;
      msaaHeight = height;
      hdrColor = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = kHDRFormat,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .debugName = "Texture: HDR color",
      });
      {
        const lvk::Dimensions dim = {(width + 1) / 2, (height + 1) / 2};
        const lvk::Dimensions dimNew = {(dim.width + 1) / 2, (dim.height + 1) / 2}; // one of every 2x2 marched each frame
        cloudNew = createStorageTexture(dimNew, lvk::Format_RGBA_F16, "Texture: clouds");
        cloudNewDepth = createStorageTexture(dimNew, lvk::Format_R_F16, "Texture: cloud distance");
        for (uint32_t i = 0; i != 2; i++) {
          cloudHistory[i] = createStorageTexture(dim, lvk::Format_RGBA_F16, "Texture: clouds (accumulated)");
          cloudHistoryDepth[i] = createStorageTexture(dim, lvk::Format_R_F16, "Texture: cloud distance (accumulated)");
        }
        cloudHistoryValid = false;
      }
      sceneColorValid = false;
      for (uint32_t i = 0; i != kBloomLevels; i++) {
        const lvk::Dimensions dim = {std::max(width >> (i + 1), 1u), std::max(height >> (i + 1), 1u)};
        bloomDown[i] = createStorageTexture(dim, lvk::Format_RGBA_F16, "Texture: bloom (down)");
        bloomUp[i] = createStorageTexture(dim, lvk::Format_RGBA_F16, "Texture: bloom (up)");
      }
      msaaColor = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = kHDRFormat,
          .dimensions = {width, height},
          .numSamples = kMSAASamples,
          .usage = lvk::TextureUsageBits_Attachment,
          .debugName = "Texture: MSAA color",
      });
      msaaDepth = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_Z_F32,
          .dimensions = {width, height},
          .numSamples = kMSAASamples,
          .usage = lvk::TextureUsageBits_Attachment,
          .debugName = "Texture: MSAA depth",
      });
      hizDepth = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_Z_F32,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .debugName = "Texture: Hi-Z depth",
      });
      {
        hizLevels.clear();
        glm::uvec2 size(width, height);
        uint32_t offset = 0;
        do {
          size = (size + 1u) / 2u;
          hizLevels.push_back({size, offset});
          offset += size.x * size.y;
        } while (size.x > 1 || size.y > 1);
        bufHiZ = createDeviceBuffer(offset * sizeof(float), nullptr, "Buffer: Hi-Z");
        hizValid = false;
      }
      ssaoDepthPrepass = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_Z_F32,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .debugName = "Texture: SSAO depth prepass",
      });
      ssaoRaw = createStorageTexture({(width + 1) / 2, (height + 1) / 2}, lvk::Format_RGBA_F16, "Texture: SSAO raw");
      shaftsTex = createStorageTexture({(width + 1) / 2, (height + 1) / 2}, lvk::Format_RGBA_F16, "Texture: light shafts");
      ssaoBlurred = createStorageTexture({width, height}, lvk::Format_RGBA_F16, "Texture: SSAO blurred");
    }

    // the fly-by: F toggles it; moving the camera (the keys, or the mouse outside the UI) hands the camera back
    if (g_flybyToggle) {
      g_flybyToggle = false;
      if (flyby.active)
        stopFlyby();
      else
        startFlyby(0.0f);
    }
    if (g_flybyStep) {
      if (flyby.active && !flybyShots.empty())
        startFlybyShot(flyby.shot + g_flybyStep);
      g_flybyStep = 0;
    }
    if (flyby.active) {
      const CameraPositioner_FirstPerson::Movement& m = app.positioner_.movement_;
      const bool isCameraTakenOver = m.forward_ || m.backward_ || m.left_ || m.right_ || m.up_ || m.down_ ||
                                     (app.mouseState_.pressedLeft && !ImGui::GetIO().WantCaptureMouse);
      if (isCameraTakenOver)
        stopFlyby();
    }
    float fade = 1.0f; // through black between the shots
    struct {
      bool visible = false;
      float time = 0.0f; // along its path
      vec3 pos, vel, acc;
    } plane;
    // position, velocity and acceleration along a Bezier curve flown in T seconds
    auto flyPlane = [&plane](const std::array<vec3, 4>& P, float T, float t) {
      const float w = std::clamp(t / T, 0.0f, 1.0f), v = 1.0f - w;
      plane = {.visible = true, .time = t,
               .pos = v * v * v * P[0] + 3.0f * v * v * w * P[1] + 3.0f * v * w * w * P[2] + w * w * w * P[3],
               .vel = 3.0f * (v * v * (P[1] - P[0]) + 2.0f * v * w * (P[2] - P[1]) + w * w * (P[3] - P[2])) / T,
               .acc = 6.0f * (v * (P[2] - 2.0f * P[1] + P[0]) + w * (P[3] - 2.0f * P[2] + P[1])) / (T * T)};
    };
    if (flyby.active && !flybyShots.empty()) {
      flyby.time = fmodf(flyby.time, flybyLength);
      int index = 0;
      float t = flyby.time;
      while (index + 1 < (int)flybyShots.size() && t >= flybyShots[index].duration)
        t -= flybyShots[index++].duration;
      const FlybyShot& shot = flybyShots[index];
      if (index != flyby.shot) {
        // a cut: the exposure and the clouds' history start over
        flyby.shot = index;
        exposureReset = true;
        cloudHistoryValid = false;
        hizValid = false;
        weatherCycle = false;
        overcast = wetness = puddles = soaked = washed = 0.0f;
        lightningAge = lightningWait = -1.0f;
      }
      const float x = std::clamp(t / shot.duration, 0.0f, 1.0f);
      const float u = glm::mix(x, x * x * (3.0f - 2.0f * x), 0.6f); // eased at both ends, still moving there
      auto bezier = [u](const vec3* p) {
        const float v = 1.0f - u;
        return v * v * v * p[0] + 3.0f * v * v * u * p[1] + 3.0f * v * u * u * p[2] + u * u * u * p[3];
      };
      vec3 pos = bezier(shot.pos);
      pos.y = std::max(pos.y, groundHeight(pos.x, pos.z) + shot.clearance);
      app.positioner_.lookAt(pos, bezier(shot.target), vec3(0.0f, 1.0f, 0.0f));
      fovDeg = glm::mix(shot.fov.x, shot.fov.y, u);
      sunElevation = shot.sunElevation;
      sunAzimuth = shot.sunAzimuth;
      season = glm::mix(shot.season.x, shot.season.y, x);
      animateSeasons = false;
      cloudsEnabled = true;
      cloudCoverage = glm::mix(shot.clouds.x, shot.clouds.y, x);
      haze = shot.haze;
      mistDensity = shot.mist;
      const float storm = shot.stormStart < 0.0f ? 0.0f
                                                 : glm::smoothstep(shot.stormStart, shot.stormStart + shot.stormLength, t) *
                                                       (1.0f - glm::smoothstep(shot.stormEnd, shot.stormEnd + shot.stormLength, t));
      overcast = storm;
      rainAmount = shot.stormRain * glm::smoothstep(0.4f, 1.0f, storm);
      if (shot.lightningAt >= 0.0f && t >= shot.lightningAt && t - deltaSeconds < shot.lightningAt)
        firstLightning = lightningWait = 0.0f; // (see the "Strike" button)
      windStrength = shot.wind * (1.0f + 1.5f * storm);
      exposureCompensation = shot.ev;
      if (shot.planeDuration > 0.0f)
        flyPlane(shot.planePath, shot.planeDuration, t);
      constexpr float kFade = 0.9f;
      fade = std::min(glm::smoothstep(0.0f, kFade, t), glm::smoothstep(0.0f, kFade, shot.duration - t));
      flyby.time += deltaSeconds;
    }
    if (!flyby.active && airplaneEnabled) {
      // velocity and acceleration from the neighbouring points (half a second ahead and behind)
      const float d = freePlaneDistance, h = 0.5f * kFreePlaneSpeed;
      const vec3 prev = freeLoopAt(d - h), pos = freeLoopAt(d), next = freeLoopAt(d + h);
      plane = {.visible = true, .time = d / kFreePlaneSpeed, .pos = pos, .vel = (next - prev) / 1.0f,
               .acc = (next - 2.0f * pos + prev) / 0.25f};
      freePlaneDistance = fmodf(freePlaneDistance + deltaSeconds * kFreePlaneSpeed, freeLoopDist.back());
    }
    flyby.letterbox = std::clamp(flyby.letterbox + (flyby.active ? deltaSeconds : -deltaSeconds) / 0.8f, 0.0f, 1.0f);

    const float fov = glm::radians(fovDeg);
    // screenshots and videos run with a fixed time step: the same frame number shows the same wind, whatever the frame rate
    simulatedTime += deltaSeconds;
    const float currentTime = simulatedTime;

    if (animateSeasons)
      season = fmodf(season + deltaSeconds * seasonSpeed, 4.0f);
    const float snow = snowFromSeason(season);

    float cumulus = 0.0f, gusts = 0.0f; // the weather cycle's (see kForecast)
    if (weatherCycle) {
      const float dt = deltaSeconds * weatherSpeed;
      weatherTime = fmodf(weatherTime + dt, kWeatherPeriod);
      const WeatherKey w = forecast(weatherTime);
      rainAmount = w.rain;
      overcast = w.deck;
      cumulus = w.cumulus;
      gusts = w.wind;
      stepSurfaces(dt, rainAmount, overcast, gusts);
    } else {
      if (!flyby.active) // (the fly-by sets the deck)
        overcast += (rainAmount - overcast) * std::min(deltaSeconds / (rainAmount > overcast ? 6.0f : 25.0f), 1.0f);
      stepSurfaces(deltaSeconds, rainAmount, overcast, 0.0f);
    }
    const float windNow = windStrength * (1.0f + 1.5f * gusts);
    // the air: moister and hazier under the deck, a mist in the rain, which washes the aerosols out: crisp after it (not
    // too hazy: a turbid sky turns grey). In steps: the transmittance and multiple scattering LUTs are rebuilt on a change
    const float hazeNow = roundf((haze * (1.0f + overcast) * (1.0f - 0.6f * washed) + 3.0f * rainAmount) * 20.0f) / 20.0f;
    const float deck = cloudsEnabled ? overcast : 0.0f; // the rain's cloud deck: the light beneath it comes from the clouds
    // lightning: a strike now and then in a heavy rain (Poisson: random waits)
    if (lightningAge >= 0.0f) {
      lightningAge += deltaSeconds;
      if (lightningAge > lightningEnd)
        lightningAge = -1.0f;
    } else if (lightningEnabled && cloudsEnabled && rainAmount >= kLightningRain) {
      // per second: every ~8 s from kLightningRain, every ~5 s in a downpour
      const float heavy = (rainAmount - kLightningRain) / (1.0f - kLightningRain);
      const float rate = glm::mix(0.12f, 0.2f, heavy) * glm::smoothstep(0.3f, 0.7f, overcast);
      if (lightningWait < 0.0f && rate > 0.0f)
        lightningWait = -logf(1.0f - uniform01(lightningRng)) / rate;
      lightningWait -= deltaSeconds;
      if (lightningWait < 0.0f && (rate > 0.0f || firstLightning >= 0.0f)) {
        const bool forced = firstLightning >= 0.0f; // (always with a bolt)
        firstLightning = -1.0f;
        // where the camera looks: across the middle of the view, far away; of a dozen spots, the one where the most of a
        // bolt from the deck's base (see kDeckBase) down to the ground clears the terrain in front
        const vec3 eye = app.camera_.getPosition();
        const mat4 view = app.camera_.getViewMatrix();
        const vec3 forward = -vec3(view[0][2], view[1][2], view[2][2]);
        const float halfH = atanf(tanf(0.5f * glm::radians(fovDeg)) * views[0].aspectRatio);
        const float deckBase = glm::mix(cloudBase, std::min(cloudBase, 1100.0f), deck) + 450.0f * deck;
        int bestSeen = -1;
        for (int i = 0; i != 12; i++) {
          const float a = atan2f(forward.x, forward.z) + 0.8f * halfH * (2.0f * uniform01(lightningRng) - 1.0f);
          const float r = glm::mix(kLightningNear, kLightningFar, uniform01(lightningRng));
          const vec2 xz(eye.x + r * sinf(a), eye.z + r * cosf(a));
          const float ground = groundHeight(xz.x, xz.y);
          int seen = 0; // of 12 points up the bolt, those in sight
          for (int k = 0; k != 12; k++) {
            const vec3 q(xz.x, glm::mix(ground, deckBase, (float(k) + 0.5f) / 12.0f), xz.y);
            bool clear = true;
            for (int j = 1; j != 48 && clear; j++) {
              const vec3 o = glm::mix(eye, q, float(j) / 48.0f);
              clear = groundHeight(o.x, o.z) < o.y;
            }
            seen += clear ? 1 : 0;
          }
          if (seen > bestSeen) {
            bestSeen = seen;
            lightningPos = vec3(xz.x, 0.0f, xz.y);
          }
        }
        lightningPos.y = glm::mix(0.2f, 0.5f, uniform01(lightningRng)); // the height in the clouds (a fraction)
        boltPoints.clear();
        // to the ground, from inside the deck
        if (uniform01(lightningRng) < 0.75f || forced)
          makeBolt(vec3(lightningPos.x, deckBase + 400.0f, lightningPos.z), eye);
        const int strokes = uniform01(lightningRng) < 0.33f ? 1 : 2 + int(uniform01(lightningRng) * 5.99f);
        float t = 0.08f;
        lightningEnd = 0.0f;
        for (int i = 0; i != 7; i++) {
          lightningStrokes[i] = i < strokes ? t : -1.0f;
          lightningCurrent[i] = uniform01(lightningRng) < 0.3f ? glm::mix(0.04f, 0.2f, uniform01(lightningRng)) : 0.0f;
          if (i < strokes)
            lightningEnd = t + lightningCurrent[i] + 0.4f;
          t += 0.03f * powf(4.0f, uniform01(lightningRng));
        }
        lightningAge = 0.0f;
        lightningWait = -1.0f;
      }
    }
    const vec2 flashNow = lightningAt(lightningAge);
    const float flash = flashNow.x;

    // camera: speed, stay above the ground and inside the far heightmap
    app.positioner_.maxSpeed_ = cameraSpeed;
    app.positioner_.acceleration_ = cameraSpeed * 15.0f;
    {
      vec3 p = app.camera_.getPosition();
      const float limit = kFarHalf - 1024.0f;
      p.x = std::clamp(p.x, -limit, limit);
      p.z = std::clamp(p.z, -limit, limit);
      if (cameraClampToGround)
        p.y = std::max(p.y, groundHeight(p.x, p.z) + 0.5f);
      if (p != app.camera_.getPosition())
        app.positioner_.setPosition(p);
    }
    const vec3 cameraPos = app.camera_.getPosition();
    // (a jump, such as a camera preset, is no motion)
    const vec3 cameraStep = (cameraPos - prevCameraPos) / std::max(deltaSeconds, 1e-3f);
    const vec3 cameraVelocity = glm::length(cameraStep) < 100.0f ? cameraStep : vec3(0.0f);
    const float speed = glm::length(cameraVelocity);
    const vec3 rainVelocity = speed > kRainMaxSpeed ? cameraVelocity * (kRainMaxSpeed / speed) : cameraVelocity;
    rainDrift = glm::mod(rainDrift + (cameraVelocity - rainVelocity) * deltaSeconds, kRainBox);

    // the airplane: the nose along its velocity, banked into the turn (its wings carry gravity and the acceleration),
    // rocked by a little turbulence; the model is in meters, the nose along -Z
    mat4 planeModel(1.0f);
    if (plane.visible && !airplane.indices.empty()) {
      const vec3 F = glm::normalize(plane.vel);
      const vec3 lift = vec3(0.0f, 9.81f, 0.0f) + plane.acc;
      const float roll = glm::radians(1.5f * sinf(1.7f * plane.time) + 0.8f * sinf(4.1f * plane.time + 1.0f));
      const vec3 level = glm::normalize(lift - F * glm::dot(lift, F));
      const vec3 U = level * cosf(roll) + glm::cross(F, level) * sinf(roll);
      planeModel = mat4(vec4(glm::cross(F, U), 0.0f), vec4(U, 0.0f), vec4(-F, 0.0f), vec4(plane.pos - cameraPos, 1.0f));
    }
    // a 3-blade propeller at ~1800 rpm: the blades smear into a disk, a frame sweeps over the arc between two blades
    auto drawAirplane = [&](lvk::ICommandBuffer& buf, lvk::RenderPipelineHandle pipeline, lvk::BufferHandle perFrame, bool blades) {
      if (!plane.visible || airplane.indices.empty())
        return;
      const struct {
        uint64_t perFrame;
        uint64_t vertices;
        mat4 model;
        vec4 propeller;
        uint32_t copies;
      } pc = {
          .perFrame = ctx->gpuAddress(perFrame),
          .vertices = ctx->gpuAddress(bufAirplaneVertices),
          .model = planeModel,
          .propeller = vec4(airplane.hub, fmodf(currentTime * 30.0f, 1.0f) * glm::two_pi<float>(), glm::two_pi<float>() / 3.0f),
          .copies = 48,
      };
      buf.cmdBindRenderPipeline(pipeline);
      buf.cmdPushConstants(&pc, blades ? sizeof(pc) : offsetof(decltype(pc), propeller), 0); // the airframe reads no more
      buf.cmdBindIndexBuffer(bufAirplaneIndices, lvk::IndexFormat_UI32);
      if (blades)
        buf.cmdDrawIndexed((uint32_t)airplane.indices.size() - airplane.numBodyIndices, pc.copies, airplane.numBodyIndices);
      else
        buf.cmdDrawIndexed(airplane.numBodyIndices);
    };

    // camera-relative view (rotation only) and reversed-Z projection with an infinite far plane: depth = zNear / -z_view
    const mat4 viewRel = mat4(mat3(app.camera_.getViewMatrix()));
    const vec3 cameraForward = -vec3(viewRel[0][2], viewRel[1][2], viewRel[2][2]);
    mat4 projMatrix = glm::perspective(fov, aspectRatio, kNearPlane, 1000.0f);
    projMatrix[2][2] = 0.0f;
    projMatrix[2][3] = -1.0f;
    projMatrix[3][2] = kNearPlane;
    const mat4 viewProjRel = projMatrix * viewRel;

    // Compute light direction from sun angles; the atmosphere tints the sunlight
    const float elevRad = glm::radians(sunElevation);
    const float aziRad = glm::radians(sunAzimuth);
    const vec3 lightDir = normalize(vec3(
        cosf(elevRad) * sinf(aziRad),
        sinf(elevRad),
        cosf(elevRad) * cosf(aziRad)));

    // Shadow box around the camera, shifted forward and centered on the ground; its center snaps to shadow map texels in
    // absolute light space, so the shadows do not swim while the camera moves. The light frustum is deep enough for distant
    // mountains.
    constexpr float kShadowDepth = 8000.0f;
    const vec3 lightUp = fabsf(lightDir.y) > 0.99f ? vec3(0.0f, 0.0f, 1.0f) : vec3(0.0f, 1.0f, 0.0f);
    const mat4 lightRot = glm::lookAt(vec3(0.0f), -lightDir, lightUp);
    const glm::dmat3 lightRotD = glm::dmat3(mat3(lightRot));
    const glm::dvec3 cameraLS = lightRotD * glm::dvec3(cameraPos);
    // the center of a box in light space (absolute)
    auto shadowBoxCenter = [&](float halfSize, uint32_t mapSize) {
      vec2 fwd(-viewRel[0][2], -viewRel[2][2]);
      fwd = glm::length(fwd) > 1e-3f ? glm::normalize(fwd) : vec2(0.0f);
      const double texelWorld = 2.0 * halfSize / mapSize;
      // on the ground: the box is a column along the sunlight, centered on the camera it would land far away from it when
      // the camera flies high
      const vec2 xz = vec2(cameraPos.x, cameraPos.z) + fwd * (0.4f * halfSize);
      glm::dvec3 centerLS = lightRotD * glm::dvec3(xz.x, std::min(cameraPos.y, groundHeight(xz.x, xz.y)), xz.y);
      centerLS.x = floor(centerLS.x / texelWorld) * texelWorld;
      centerLS.y = floor(centerLS.y / texelWorld) * texelWorld;
      return centerLS;
    };
    // the camera-relative light view of a box
    auto shadowBoxView = [&](const glm::dvec3& centerLS) {
      return glm::translate(mat4(1.0f), -vec3(centerLS - cameraLS)) * lightRot;
    };
    auto shadowProj = [&](float halfSize) {
      mat4 m = glm::ortho(-halfSize, halfSize, -halfSize, halfSize, -kShadowDepth, kShadowDepth);
      // Vulkan [0,1] depth range (GLM defaults to OpenGL [-1,1])
      m[2][2] = -1.0f / (2.0f * kShadowDepth);
      m[3][2] = 0.5f;
      return m;
    };
    const mat4 lightViewRel = shadowBoxView(shadowBoxCenter(shadowDistance, kShadowMapSize));
    // the lowest ground around the near shadow box (the shadows of the forest end there; see shadowVisible()): a grid
    // over twice its size, with a margin for the dips between the samples
    float shadowFloor = cameraPos.y;
    for (int i = -4; i <= 4; i++)
      for (int j = -4; j <= 4; j++) {
        const vec2 xz = vec2(cameraPos.x, cameraPos.z) + vec2(float(i), float(j)) * (0.5f * shadowDistance);
        shadowFloor = std::min(shadowFloor, groundHeight(xz.x, xz.y));
      }
    shadowFloor -= 10.0f;
    const mat4 lightProj = shadowProj(shadowDistance);
    // the far cascade: the same orientation and depth range, so it is the near one scaled and offset
    const float farHalf = std::max(shadowDistanceFar, shadowDistance);
    // its impostors are cached: the box stays where they were drawn until it is 4% of its size away from where it would be
    // (walking: every few seconds; at the far edge of the box the shadows end up to 16 m sooner or later)
    const glm::dvec3 farCenter = shadowBoxCenter(farHalf, kShadowMapFarSize);
    const bool farShadowMoved = !farShadowCache.valid || farShadowCache.lightDir != lightDir || farShadowCache.halfSize != farHalf ||
                                glm::length(glm::dvec2(farCenter - farShadowCache.center)) > (noShadowCache ? 0.0 : 0.04 * farHalf);
    if (farShadowMoved) {
      farShadowCache.center = farCenter;
      farShadowCache.lightDir = lightDir;
      farShadowCache.halfSize = farHalf;
    }
    const mat4 lightViewRelFar = shadowBoxView(farShadowCache.center);
    // the fade box: where the box would be now, relative to the map (in its coordinates)
    const glm::dvec3 farFadeDelta = (farCenter - farShadowCache.center) / (2.0 * farHalf);
    const mat4 lightProjFar = shadowProj(farHalf);
    const glm::dmat4 nearToFar =
        glm::dmat4(scaleBias * lightProjFar * lightViewRelFar) * glm::inverse(glm::dmat4(scaleBias * lightProj * lightViewRel));
    const vec4 shadowFarScale(float(nearToFar[0][0]), float(nearToFar[1][1]), float(nearToFar[2][2]), 1.0f / (2.0f * kShadowDepth));
    const vec4 shadowFarOffset(float(nearToFar[3][0]), float(nearToFar[3][1]), float(nearToFar[3][2]), 0.0f);

    // CDLOD node selection for the camera and the shadow map (same LOD ranges, so the terrain shadows itself correctly)
    quadtree.select(cameraPos, terrainLodBase, Frustum(viewProjRel), terrainNodes);
    quadtree.select(cameraPos, terrainLodBase, Frustum(lightProj * lightViewRel), terrainNodesShadow);

    const PerFrame perFrame = {
        .proj = projMatrix,
        .view = viewRel,
        .light = scaleBias * lightProj * lightViewRel,
        .invViewProj = glm::inverse(viewProjRel),
        .cameraPos = vec4(cameraPos, float(height)),
        .lightDir = vec4(lightDir, -depthBiasMeters / (2.0f * kShadowDepth)),
        .viewport = vec4(float(width), float(height), 1.0f / float(width), 1.0f / float(height)),
        .shadowFarScale = shadowFarScale,
        .shadowFarOffset = shadowFarOffset,
        .shadowFarFade = vec4(float(farFadeDelta.x), float(farFadeDelta.y), 0.0f, 0.0f),
        .casterView = mat4(0.0f),
        .time = currentTime,
        .windTex = windTexture.index(),
        .windSamp = windSampler.index(),
        .texShadow = shadowMap.index(),
        .sampShadow = shadowSampler.index(),
        .texSSAO = ssaoEnabled ? ssaoBlurred.index() : whiteTex.index(),
        .sampSSAO = ssaoSampler.index(),
        .season = season,
        .snow = snow,
        .leafLodDist = leafLodDist,
        .texHeight = texHeight.index(),
        .texAttrib = texAttrib.index(),
        .texHeightFar = texHeightFar.index(),
        .texAttribFar = texAttribFar.index(),
        .texEco = texEco.index(),
        .texEcoFar = texEcoFar.index(),
        .sampTerrain = terrainSampler.index(),
        .terrainLodBase = terrainLodBase,
        .snowLine = glm::mix(2350.0f, 900.0f, snow),
        .texTransmittance = texTransmittance.index(),
        .texSkyView = texSkyView.index(),
        .texAerial = texAerial.index(),
        .sampAtmosphere = atmosphereSampler.index(),
        .aerialScale = aerialScale,
        .texTerrainShadow = texTerrainShadow.index(),
        .texTerrainShadowFar = texTerrainShadowFar.index(),
        .texSkyVisibility = texSkyVisibility.index(),
        .texSkyVisibilityFar = texSkyVisibilityFar.index(),
        .texAerialTransmittance = texAerialT.index(),
        .texSkyShadow = texSkyShadow.index(),
        .skyLight = ctx->gpuAddress(bufSkyLight),
        .clouds = ctx->gpuAddress(bufClouds),
        .forestProtos = ctx->gpuAddress(bufForestProtos),
        .sampImpostor = impostorSampler.index(),
        .texShadowFar = shadowMapFar.index(),
        .shadowFloor = shadowFloor - cameraPos.y,
        .texLeafAtlas = leafAtlas.index(),
        .rain = rainAmount,
        .wetness = wetness,
        .puddles = puddles,
        .soaked = soaked,
        .prevViewProj = prevViewProjRel * glm::translate(mat4(1.0f), cameraPos - prevCameraPos),
        .texSceneDepth = ssaoDepthPrepass.index(),
        .texSceneColor = screenReflections && sceneColorValid ? bloomDown[0].index() : 0u,
        .sampScene = ssaoSampler.index(),
        .texShafts = mistDensity > 0.0f ? shaftsTex.index() : 0u,
    };

    // the clouds drift with the wind and slowly evolve; the shadow map follows the camera in whole texels
    const uint32_t cloudCur = cloudParity ^ 1u;
    const float cloudWindRad = glm::radians(cloudWindDirection);
    const float cloudShadowTexel = 2.0f * kCloudShadowHalf / kCloudShadowSize;
    // a rain's deck hangs lower (its base ~1.5 km, see deckDensity())
    const float layerBase = glm::mix(cloudBase, std::min(cloudBase, 1100.0f), deck);
    const float layerTop = cloudBase + glm::mix(cloudThickness, std::max(cloudThickness, 4500.0f), overcast);
    const CloudParams cloudParams = {
        .layer = vec4(layerBase,
                      layerTop,
                      std::min(cloudCoverage + cumulus, 1.0f), // the deck covers the sky (see cloudDeck())
                      cloudDensity * (1.0f + 3.0f * overcast)),
        .wind = vec4(-vec2(cosf(cloudWindRad), sinf(cloudWindRad)) * (cloudWindSpeed * currentTime),
                     -0.1f * cloudWindSpeed * currentTime,
                     cloudsEnabled ? 1.0f : 0.0f),
        .shadow = vec4(floorf(cameraPos.x / cloudShadowTexel) * cloudShadowTexel,
                       floorf(cameraPos.z / cloudShadowTexel) * cloudShadowTexel,
                       kCloudShadowHalf,
                       0.0f),
        .cirrus = vec4(8000.0f, cirrusCoverage * (1.0f - overcast), cirrusOpticalDepth, cloudWindRad), // hidden by the deck
        .texShape = texCloudShape.index(),
        .texDetail = texCloudDetail.index(),
        .sampRepeat = cloudSampler.index(),
        .texShadow = texCloudShadow.index(),
        .texCloud = cloudHistory[cloudCur].index(),
        .texCloudDepth = cloudHistoryDepth[cloudCur].index(),
        .sampClamp = atmosphereSampler.index(),
        .texPanorama = cloudsEnabled ? texCloudPanorama.index() : ~0u,
        .overcast = deck,
        .flash = vec4(lightningPos.x, glm::mix(layerBase, layerTop, lightningPos.y), lightningPos.z, 40.0f * flash),
        .strike = vec4(boltFoot, boltGrounded && !boltPoints.empty() ? flashNow.x : 0.0f),
    };

    // the shadow maps: the main camera's constants, seen from the light
    // casterView: the casters whose shadows cannot fall into it are culled (0: none)
    auto perFrameFromLight = [&perFrame](const mat4& proj, const mat4& view, uint32_t mapSize, float leafLodDist, const mat4& casterView) {
      PerFrame pf = perFrame;
      pf.proj = proj;
      pf.view = view;
      pf.light = mat4(1.0f);
      pf.casterView = casterView;
      pf.cameraPos.w = float(mapSize);
      pf.leafLodDist = leafLodDist;
      return pf;
    };
    const PerFrame perFrameShadow = perFrameFromLight(lightProj, lightViewRel, kShadowMapSize, perFrame.leafLodDist, viewProjRel);
    // the far cascade's field trees: a few leaves, scaled up (the same coverage); all its casters (it is cached)
    const PerFrame perFrameShadowFar = perFrameFromLight(lightProjFar, lightViewRelFar, kShadowMapFarSize, -0.12f, mat4(0.0f));

    const double cpuUpdateMs = msSince(cpuFrameStart);
    const Clock::time_point cpuCommandsStart = Clock::now();
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    cpuWaitMs += msSince(cpuCommandsStart);

    // grass statistics from kGrassCounterSlots frames ago, then reuse the slot
    {
      grassCounterSlot = uint32_t(grassFrame++ % kGrassCounterSlots);
      uint32_t* counters = reinterpret_cast<uint32_t*>(ctx->getMappedPtr(bufGrassCounters)) + 3 * grassCounterSlot;
      if (grassFrame > kGrassCounterSlots)
        std::copy(counters, counters + 3, grassBlades);
      std::fill(counters, counters + 3, 0u);
    }

    const bool profiling = profileGpu;
    if (profiling)
      profiler.beginFrame(ctx, buffer);
    auto markPass = [&](const char* name) {
      if (profiling)
        profiler.mark(buffer, name);
    };

    buffer.cmdUpdateBuffer(bufPerFrame, perFrame);
    buffer.cmdUpdateBuffer(bufPerFrameShadow, perFrameShadow);
    buffer.cmdUpdateBuffer(bufPerFrameShadowFar, perFrameShadowFar);
    buffer.cmdUpdateBuffer(bufClouds, cloudParams);
    if (boltDirty && !boltPoints.empty())
      buffer.cmdUpdateBuffer(bufBolt, 0, boltPoints.size() * sizeof(vec4), boltPoints.data());
    boltDirty = false;
    if (!terrainNodes.empty())
      buffer.cmdUpdateBuffer(bufTerrainNodes, 0, terrainNodes.size() * sizeof(TerrainNode), terrainNodes.data());
    if (!terrainNodesShadow.empty())
      buffer.cmdUpdateBuffer(bufTerrainNodesShadow, 0, terrainNodesShadow.size() * sizeof(TerrainNode), terrainNodesShadow.data());

    // the grass's motion: this frame's field (see codeGrassFieldCompute)
    const glm::ivec2 fieldOrigin =
        glm::ivec2(glm::floor(vec2(cameraPos.x, cameraPos.z) / kGrassFieldCell)) - glm::ivec2(kGrassField / 2);
    const lvk::TextureHandle grassFieldPrev = grassField[grassFieldFrame & 1];
    const lvk::TextureHandle grassFieldCur = grassField[(grassFieldFrame + 1) & 1];

    auto drawTerrain =
        [&](lvk::RenderPipelineHandle pipeline, lvk::BufferHandle perFrameBuffer, lvk::BufferHandle nodes, uint32_t numNodes) {
          if (!numNodes)
            return;
          buffer.cmdBindRenderPipeline(pipeline);
          buffer.cmdBindIndexBuffer(bufPatchIndices, lvk::IndexFormat_UI16);
          const struct {
            uint64_t perFrame;
            uint64_t nodes;
          } pc = {
              .perFrame = ctx->gpuAddress(perFrameBuffer),
              .nodes = ctx->gpuAddress(nodes),
          };
          buffer.cmdPushConstants(pc);
          buffer.cmdDrawIndexed(numPatchIndices, numNodes);
        };
    // GPU-driven grass: a grid of tiles around the camera, one task shader thread per tile
    auto drawGrass = [&](lvk::RenderPipelineHandle pipeline, lvk::BufferHandle perFrameBuffer, uint32_t pass, float range) {
      if (!grassEnabled || range <= 0.0f)
        return;
      const uint32_t gridSize = 2 * uint32_t(ceilf(range / grassTileSize)) + 1;
      const GrassPushConstants pc = {
          .perFrame = ctx->gpuAddress(perFrameBuffer),
          .counters = ctx->gpuAddress(bufGrassCounters),
          .tileOrigin = glm::ivec2(glm::floor(vec2(cameraPos.x, cameraPos.z) / grassTileSize)) - glm::ivec2(gridSize / 2),
          .gridSize = gridSize,
          .counterSlot = grassCounterSlot * 3 + pass,
          .tileSize = grassTileSize,
          .density = std::max(grassNearDensity, grassDensity),
          .bladesPerPixel = grassBladesPerPixel * (pass == 2 ? 0.3f : 1.0f), // sparser shadow casters
          .range = range,
          .lodDist = vec2(grassLodDist, 3.0f * grassLodDist),
          .maxWidening = grassMaxWidening,
          .pixelAngle = 2.0f / (projMatrix[1][1] * float(height)),
          .camera = pass == 2 ? ctx->gpuAddress(bufPerFrame) : 0,
          .occlusion = pass == 2 ? 0 : ctx->gpuAddress(bufOcclusion),
          .fieldOrigin = fieldOrigin,
          .texField = grassFieldCur.index(),
          .baseDensity = grassDensity,
      };
      buffer.cmdBindRenderPipeline(pipeline);
      buffer.cmdPushConstants(pc);
      buffer.cmdDrawMeshTasks({(gridSize * gridSize + 31) / 32, 1, 1});
    };
    lvk::TextureHandle terrainTextures[] = {windTexture, texHeight, texHeightFar, texAttrib, texAttribFar, grassFieldCur};

    // 1. Compute pass: generate wind texture
    {
      const float windRad = glm::radians(windAngle);
      const WindParams windParams = {
          .time = currentTime,
          .windStrength = windNow,
          .windFreq = windFrequency,
          .windSpeed = windSpeed,
          .gustStrength = gustStrength * (1.0f + 2.0f * gusts),
          .gustFreq = gustFrequency,
          .windDirX = cosf(windRad),
          .windDirY = sinf(windRad),
          .texOut = windTexture.index(),
          .texSize = kWindTexSize,
      };
      buffer.cmdBindComputePipeline(pipelineWind);
      buffer.cmdPushConstants(windParams);
      buffer.cmdDispatch(numGroups(kWindTexSize, kWindTexSize, 16), {.storageImages = {lvk::TextureHandle(windTexture)}});
    }
    markPass("Wind");

    // 1b. Compute pass: the grass's motion, from the previous frame's (a walker at the camera when it is at eye level, not
    // flying by)
    {
      const glm::ivec2 shift = fieldOrigin - grassFieldOrigin;
      const bool walking = !flyby.active && cameraPos.y - groundHeight(cameraPos.x, cameraPos.z) < 3.0f;
      const bool valid = grassFieldValid && abs(shift.x) < int(kGrassField) && abs(shift.y) < int(kGrassField);
      const struct {
        uint64_t perFrame;
        glm::ivec2 origin;
        vec4 walker; // (at 16 bytes, as in GLSL)
        glm::ivec2 shift;
        uint32_t texPrev;
        uint32_t texOut;
        float dt;
        uint32_t valid;
      } pc = {
          .perFrame = ctx->gpuAddress(bufPerFrame),
          .origin = fieldOrigin,
          .walker = vec4(cameraPos.x, cameraPos.z, 0.45f, walking ? 1.0f : 0.0f),
          .shift = shift,
          .texPrev = grassFieldPrev.index(),
          .texOut = grassFieldCur.index(),
          .dt = std::min(deltaSeconds, 0.1f),
          .valid = valid ? 1u : 0u,
      };
      buffer.cmdBindComputePipeline(pipelineGrassField);
      buffer.cmdPushConstants(pc);
      lvk::TextureHandle fieldSampled[] = {grassFieldPrev, windTexture};
      buffer.cmdDispatch(numGroups(kGrassField, kGrassField, 16), {.sampledImages = fieldSampled, .storageImages = {grassFieldCur}});
      grassFieldOrigin = fieldOrigin;
      grassFieldValid = true;
      grassFieldFrame++;
    }
    markPass("Grass motion");

    // 2. Compute pass: hierarchical tree animation (pass 0: per-segment bends, pass 1: accumulate the ancestors), for all
    // animation slots, and the poses of the variants; the pose after them stays zero (the rest pose)
    if (!animRestCleared) {
      buffer.cmdFillBuffer(bufSegmentPoses, sizeof(SegmentPose) * totalSegments * kAnimVariants, sizeof(SegmentPose) * totalSegments, 0);
      animRestCleared = true;
    }
    {
      buffer.cmdBindComputePipeline(pipelineTreeAnim);
      // pass 0 over all the segments; pass 1 over the levels 0-1, 2 and 3 in turn (see codeTreeAnimCompute)
      const uint32_t ranges[][3] = {{0, 0, totalSegments},
                                    {1, 0, animLevelFirst[2]},
                                    {1, animLevelFirst[2], animLevelFirst[3]},
                                    {1, animLevelFirst[3], totalSegments}};
      for (const uint32_t* range : ranges) {
        const uint32_t pass = range[0];
        const uint32_t count = range[2] - range[1];
        const struct {
          uint64_t perFrame;
          uint64_t segs;
          uint64_t anims;
          uint64_t poses;
          uint32_t numSegments;
          uint32_t pass;
          float treeWind;
          uint32_t first, count;
        } pc = {
            .perFrame = ctx->gpuAddress(bufPerFrame),
            .segs = ctx->gpuAddress(bufTreeSegments),
            .anims = ctx->gpuAddress(bufSegmentAnims),
            .poses = ctx->gpuAddress(bufSegmentPoses),
            .numSegments = totalSegments,
            .pass = pass,
            .treeWind = treeWind * (1.0f + 1.5f * gusts),
            .first = range[1],
            .count = count,
        };
        if (count == 0)
          continue;
        buffer.cmdPushConstants(pc);
        // (the previous frame's trees have read it)
        buffer.cmdDispatch({(count + 63) / 64, 1, 1},
                           {.sampledImages = {lvk::TextureHandle(windTexture)},
                            .buffers = {lvk::BufferHandle(bufSegmentAnims), lvk::BufferHandle(bufSegmentPoses)},
                            .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Transfer |
                                                lvk::PipelineStageBits_Task | lvk::PipelineStageBits_Mesh});
      }
    }
    markPass("Tree animation");

    // 2b. Occlusion culling of the forest and the grass: the previous frame's depth hides what is behind it (unless the
    // camera jumped: then there is nothing to go by)
    {
      const bool occlusion = occlusionCulling && hizValid && glm::distance(cameraPos, prevCameraPos) < 20.0f &&
                             glm::dot(cameraForward, prevCameraForward) > 0.9f;
      const OcclusionParams occlusionParams = {
          .prevViewProj = prevViewProjRel,
          .cameraDelta = vec4(cameraPos - prevCameraPos, 0.0f),
          .screen = glm::uvec4(width, height, (uint32_t)hizLevels.size(), occlusion ? 1u : 0u),
          .hiz = ctx->gpuAddress(bufHiZ),
      };
      buffer.cmdUpdateBuffer(bufOcclusion, occlusionParams);
    }

    // the far cascade's cache: redrawn when its box moved or what its trees look like changed (see "the far cascade" below)
    const std::array<float, 7> farShadowSettings = {forestEnabled ? 1.0f : 0.0f, forestDensity, forestNearRange,
                                                    forestFadeBand, forestFarRange, season, snow};

    // 2c. Forest: the impostors follow the seasons (all prototypes at start-up, then the most outdated one per frame);
    // the trees are scattered over the canopy cover and sorted into geometry trees, impostors and shadow casters
    if (forestEnabled) {
      auto seasonDistance = [](float a, float b) {
        const float d = fabsf(a - b);
        return std::min(d, 4.0f - d);
      };
      // the impostors show the trees as the geometry draws them at the cross-fade
      const float crossFade = std::max(forestNearRange - 0.5f * forestFadeBand, 1.0f);
      const float keep = std::max(powf(std::min(leafLodDist / crossFade, 1.0f), kLeafLodPower), kLeafKeepMin);
      if (fabsf(keep - bakeLeafKeep) > 1e-3f) {
        bakeLeafKeep = keep;
        for (float& s : impostorSeason)
          s = -100.0f;
      }
      uint32_t stale = 0;
      for (uint32_t p = 0; p != kNumForestProtos; p++) {
        if (impostorSeason[p] < -50.0f) {
          bakeImpostor(buffer, perFrame, p);
          farShadowCache.dirty = true;
          impostorSeason[p] = season;
        }
        if (seasonDistance(season, impostorSeason[p]) > seasonDistance(season, impostorSeason[stale]))
          stale = p;
      }
      if (seasonDistance(season, impostorSeason[stale]) > 0.02f) {
        bakeImpostor(buffer, perFrame, stale);
        farShadowCache.dirty = true;
        impostorSeason[stale] = season;
      }

      // statistics from a previous frame
      memcpy(forestStats, ctx->getMappedPtr(bufForestCounters), sizeof(forestStats));
      {
        bool overflow = forestStats[kNearSlots + 1] > kMaxShadowImpostors || forestStats[kNearSlots + 2] > kMaxFarShadowImpostors;
        for (uint32_t i = 0; i != kNearSlots; i++)
          overflow |= forestStats[i] > kMaxNearTrees;
        for (uint32_t i = 0; i != kImpostorBuckets; i++)
          overflow |= forestStats[kNearSlots + 5 + i] > (kMaxImpostors >> (kImpostorBuckets - std::max(i, 1u)));
        static bool warned = false;
        if (overflow && !warned)
          LLOGW("Forest: a tree list is full, trees are dropped\n");
        warned |= overflow;
      }
      buffer.cmdFillBuffer(bufForestCounters, 0, sizeof(forestStats), 0);
      const uint32_t gridSize = 2 * uint32_t(ceilf(forestFarRange / kForestCell)) + 1;
      const float L = leafLodDist;
      const struct {
        uint64_t perFrame, inst, counters, protos, occlusion, heights;
        glm::ivec2 cellOrigin;
        uint32_t gridSize;
        float density;
        float leafLodDist;
        float nearRange, fadeBand, farRange, shadowSwitch, blockPad;
        uint32_t farCasters;
      } forestPC = {
          .perFrame = ctx->gpuAddress(bufPerFrame),
          .inst = ctx->gpuAddress(bufTreeInstances),
          .counters = ctx->gpuAddress(bufForestCounters),
          .protos = ctx->gpuAddress(bufForestProtos),
          .occlusion = ctx->gpuAddress(bufOcclusion),
          .heights = ctx->gpuAddress(bufHeightBounds),
          .cellOrigin = glm::ivec2(glm::floor(vec2(cameraPos.x, cameraPos.z) / kForestCell)) - glm::ivec2(gridSize / 2),
          .gridSize = gridSize,
          .density = forestDensity,
          .leafLodDist = L,
          .nearRange = forestNearRange,
          .fadeBand = forestFadeBand,
          .farRange = forestFarRange,
          .shadowSwitch = std::min(forestNearRange, shadowDistance) - 0.5f * forestFadeBand,
          .blockPad = forestBlockPad,
          .farCasters = farShadowMoved || farShadowCache.dirty || farShadowSettings != farShadowCache.settings ? 1u : 0u,
      };
      buffer.cmdBindComputePipeline(pipelineForest);
      buffer.cmdPushConstants(forestPC);
      // the instances and draws of the previous frame may still be read by its draws
      lvk::BufferHandle forestBuffers[] = {bufForestCounters, bufTreeInstances, bufPerFrame, bufOcclusion, bufHiZ};
      buffer.cmdDispatch(numGroups(gridSize, gridSize, kForestBlock),
                         {.sampledImages = terrainTextures,
                          .buffers = forestBuffers,
                          .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Transfer |
                                              lvk::PipelineStageBits_Vertex | lvk::PipelineStageBits_Task |
                                              lvk::PipelineStageBits_Mesh | lvk::PipelineStageBits_DrawIndirect});
      const struct {
        uint64_t counters, draws, cmds;
      } indirectPC = {
          .counters = ctx->gpuAddress(bufForestCounters),
          .draws = ctx->gpuAddress(bufTreeDraws),
          .cmds = ctx->gpuAddress(bufTreeIndirect),
      };
      buffer.cmdBindComputePipeline(pipelineForestIndirect);
      buffer.cmdPushConstants(indirectPC);
      lvk::BufferHandle indirectBuffers[] = {bufForestCounters, bufTreeIndirect};
      buffer.cmdDispatch(
          {(kForestDraws + 3 + kImpostorBuckets + 63) / 64, 1, 1},
          {.buffers = indirectBuffers,
           .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Task | lvk::PipelineStageBits_DrawIndirect});
    }
    markPass("Forest");

    // 3a. Light on the landscape: the sky visibility once, the terrain shadows whenever the sun moves
    if (!skyVisibilityReady || terrainShadowSun != lightDir) {
      const vec2 sunH = glm::length(vec2(lightDir.x, lightDir.z)) > 1e-4f ? glm::normalize(vec2(lightDir.x, lightDir.z)) : vec2(1.0f, 0.0f);
      const float tanElevation = lightDir.y / std::max(glm::length(vec2(lightDir.x, lightDir.z)), 1e-4f);
      struct {
        vec4 sun;
        uint32_t texHeight, texHeightFar, samp, texOut, size;
        float extent;
      } pc = {
          .sun = vec4(sunH, tanElevation, terrainMaxHeight),
          .texHeight = texHeight.index(),
          .texHeightFar = texHeightFar.index(),
          .samp = terrainSampler.index(),
      };
      lvk::TextureHandle heights[] = {texHeight, texHeightFar};
      auto dispatch = [&](lvk::TextureHandle out, uint32_t size, float extent) {
        pc.texOut = out.index();
        pc.size = size;
        pc.extent = extent;
        buffer.cmdPushConstants(pc);
        buffer.cmdDispatch(numGroups(size, size, 16), {.sampledImages = heights, .storageImages = {out}});
      };
      if (!skyVisibilityReady) {
        buffer.cmdBindComputePipeline(pipelineSkyVisibility);
        dispatch(texSkyVisibility, kTerrainLightSize, kWorldHalf);
        dispatch(texSkyVisibilityFar, kTerrainLightSizeFar, kFarHalf);
        skyVisibilityReady = true;
      }
      if (terrainShadowSun != lightDir) {
        buffer.cmdBindComputePipeline(pipelineTerrainShadow);
        dispatch(texTerrainShadow, kTerrainLightSize, kWorldHalf);
        dispatch(texTerrainShadowFar, kTerrainLightSizeFar, kFarHalf);
        terrainShadowSun = lightDir;
      }
    }
    markPass("Terrain light");

    // 3. Atmosphere: sky-view and aerial perspective LUTs (Hillaire 2020); the transmittance and multiple scattering LUTs
    // only when the haze changes
    if (lutHaze != hazeNow) {
      lutHaze = hazeNow;
      const struct {
        uint32_t texOut, width, height;
        float haze;
      } transmittancePC = {texTransmittance.index(), kTransmittanceLutW, kTransmittanceLutH, hazeNow};
      buffer.cmdBindComputePipeline(pipelineTransmittance);
      buffer.cmdPushConstants(transmittancePC);
      buffer.cmdDispatch(numGroups(kTransmittanceLutW, kTransmittanceLutH, 16), {.storageImages = {texTransmittance}});
      const struct {
        uint32_t texOut, size, texTransmittance, samp;
        float haze;
      } multiScatPC = {texMultiScat.index(), kMultiScatLutSize, texTransmittance.index(), atmosphereSampler.index(), hazeNow};
      buffer.cmdBindComputePipeline(pipelineMultiScat);
      buffer.cmdPushConstants(multiScatPC);
      buffer.cmdDispatch(numGroups(kMultiScatLutSize, kMultiScatLutSize, 8),
                         {.sampledImages = {texTransmittance}, .storageImages = {texMultiScat}});
    }
    lvk::BufferHandle cloudBuffers[] = {bufClouds};
    struct CloudMarchPC {
      mat4 invViewProj;
      vec4 cameraPos, sunDir;
      uint64_t clouds, skyLight;
      uint32_t texOut, texOutDepth, width, height, texTransmittance, sampAtmosphere;
      uint32_t texDepth = ~0u;
      int32_t phaseX = 0, phaseY = 0;
    };
    if (cloudsEnabled) {
      // the clouds drift a few meters a frame over texels of 125 m: a quarter of the rows each frame, all of them when the
      // sun, the map's center or the cloud layer change
      const vec2 center = vec2(cloudParams.shadow.x, cloudParams.shadow.y);
      const bool isCloudShadowStale = !cloudShadowValid || lightDir != cloudShadowSun || center != cloudShadowCenter ||
                                      cloudParams.layer != cloudShadowLayer;
      const uint32_t rowStep = isCloudShadowStale ? 1u : kCloudShadowRowStep;
      const struct {
        vec4 sunDir;
        uint64_t clouds;
        uint32_t texOut, size, rowStep, rowPhase;
      } cloudShadowPC = {
          .sunDir = vec4(lightDir, 0.0f),
          .clouds = ctx->gpuAddress(bufClouds),
          .texOut = texCloudShadow.index(),
          .size = kCloudShadowSize,
          .rowStep = rowStep,
          .rowPhase = isCloudShadowStale ? 0u : cloudShadowFrame++ % kCloudShadowRowStep,
      };
      lvk::TextureHandle noise[] = {texCloudShape, texCloudDetail};
      buffer.cmdBindComputePipeline(pipelineCloudShadow);
      buffer.cmdPushConstants(cloudShadowPC);
      buffer.cmdDispatch({kCloudShadowSize / 8, kCloudShadowSize / (8 * rowStep), 1},
                         {.sampledImages = noise, .storageImages = {texCloudShadow}, .buffers = cloudBuffers});
      cloudShadowValid = true;
      cloudShadowSun = lightDir;
      cloudShadowCenter = center;
      cloudShadowLayer = cloudParams.layer;
    } else {
      cloudShadowValid = false;
    }
    {
      const float cameraRadius = 6360.0f + std::max(cameraPos.y * 0.001f, 0.002f);
      lvk::TextureHandle luts[] = {texTransmittance, texMultiScat};
      const struct {
        vec4 sunDir;
        uint32_t texOut, width, height, texTransmittance, texMultiScat, samp;
        float haze, overcast;
        uint64_t skyLight;
      } skyPC = {vec4(lightDir, cameraRadius),
                 texSkyView.index(),
                 kSkyViewLutW,
                 kSkyViewLutH,
                 texTransmittance.index(),
                 texMultiScat.index(),
                 atmosphereSampler.index(),
                 hazeNow,
                 deck,
                 ctx->gpuAddress(bufSkyLight)};
      lvk::BufferHandle atmosphereBuffers[] = {bufClouds, bufSkyLight};
      buffer.cmdBindComputePipeline(pipelineSkyView);
      buffer.cmdPushConstants(skyPC);
      buffer.cmdDispatch(numGroups(kSkyViewLutW, kSkyViewLutH, 16),
                         {.sampledImages = luts, .storageImages = {texSkyView}, .buffers = atmosphereBuffers});
      const struct {
        mat4 invViewProj;
        vec4 sunDir, cameraPos;
        uint32_t texOut, texOutT, texSkyShadow, width, height, texTransmittance, texMultiScat, samp;
        uint32_t texTerrainShadow, texTerrainShadowFar, sampTerrain;
        float haze;
        uint64_t clouds, skyLight;
      } aerialPC = {
          .invViewProj = perFrame.invViewProj,
          .sunDir = vec4(lightDir, cameraRadius),
          .cameraPos = vec4(cameraPos, 0.0f),
          .texOut = texAerial.index(),
          .texOutT = texAerialT.index(),
          .texSkyShadow = texSkyShadow.index(),
          .width = kAerialLutW,
          .height = kAerialLutH,
          .texTransmittance = texTransmittance.index(),
          .texMultiScat = texMultiScat.index(),
          .samp = atmosphereSampler.index(),
          .texTerrainShadow = texTerrainShadow.index(),
          .texTerrainShadowFar = texTerrainShadowFar.index(),
          .sampTerrain = terrainSampler.index(),
          .haze = hazeNow,
          .clouds = ctx->gpuAddress(bufClouds),
          .skyLight = ctx->gpuAddress(bufSkyLight),
      };
      lvk::TextureHandle aerialSampled[] = {texTransmittance, texMultiScat, texTerrainShadow, texTerrainShadowFar, texCloudShadow};
      buffer.cmdBindComputePipeline(pipelineAerial);
      buffer.cmdPushConstants(aerialPC);
      buffer.cmdDispatch(numGroups(kAerialLutW, kAerialLutH, 8),
                         {.sampledImages = aerialSampled,
                          .storageImages = {texAerial, texAerialT, texSkyShadow},
                          .buffers = atmosphereBuffers});
      // the clouds all around for the sky light (lit by the previous frame's sky light)
      if (cloudsEnabled) {
        const CloudMarchPC panoramaPC = {
            .cameraPos = vec4(cameraPos, 0.0f),
            .sunDir = vec4(lightDir, 0.0f),
            .clouds = ctx->gpuAddress(bufClouds),
            .skyLight = ctx->gpuAddress(bufSkyLight),
            .texOut = texCloudPanorama.index(),
            .width = kCloudPanoramaW,
            .height = kCloudPanoramaH,
            .texTransmittance = texTransmittance.index(),
            .sampAtmosphere = atmosphereSampler.index(),
        };
        lvk::TextureHandle panoramaSampled[] = {texCloudShape, texCloudDetail, texTransmittance};
        lvk::BufferHandle panoramaBuffers[] = {bufClouds, bufSkyLight};
        buffer.cmdBindComputePipeline(pipelineCloudPanorama);
        buffer.cmdPushConstants(panoramaPC);
        buffer.cmdDispatch({kCloudPanoramaW / 8, kCloudPanoramaH / 8, 1},
                           {.sampledImages = panoramaSampled,
                            .storageImages = {texCloudPanorama},
                            .buffers = panoramaBuffers,
                            .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Fragment});
      }
      // the landscape around reflects some light back: green, or white under snow
      const struct {
        vec4 sunDir, groundAlbedo;
        uint64_t result;
        uint32_t texSkyView, texTransmittance, samp, texClouds;
      } skyLightPC = {
          .sunDir = vec4(lightDir, cameraRadius),
          .groundAlbedo = vec4(glm::mix(vec3(0.05f, 0.075f, 0.035f), vec3(0.7f), snow), 1.0f - 0.9f * deck * deck * sqrtf(deck)),
          .result = ctx->gpuAddress(bufSkyLight),
          .texSkyView = texSkyView.index(),
          .texTransmittance = texTransmittance.index(),
          .samp = atmosphereSampler.index(),
          .texClouds = cloudsEnabled ? texCloudPanorama.index() : ~0u,
      };
      lvk::TextureHandle skyLuts[] = {texSkyView, texTransmittance, texCloudPanorama};
      lvk::BufferHandle skyLightBuffers[] = {bufSkyLight};
      buffer.cmdBindComputePipeline(pipelineSkyLight);
      buffer.cmdPushConstants(skyLightPC);
      buffer.cmdDispatch({1, 1, 1},
                         {.sampledImages = skyLuts,
                          .buffers = skyLightBuffers,
                          .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Fragment});
    }
    markPass("Atmosphere LUTs");


    // 4. Shadow pass: render depth from light perspective
    {
      lvk::Framebuffer shadowFramebuffer = {
          .depthStencil = {shadowMap},
      };
      std::vector<lvk::TextureHandle> shadowSampled(std::begin(terrainTextures), std::end(terrainTextures));
      shadowSampled.insert(shadowSampled.end(), impostorTextures.begin(), impostorTextures.end());
      lvk::BufferHandle treeBuffers[] = {bufSegmentPoses, bufTreeInstances, bufTreeIndirect, bufImpostorBounds};
      buffer.cmdBeginRendering(
          lvk::RenderPass{.color = {}, .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}},
          shadowFramebuffer,
          {.sampledImages = {shadowSampled.data(), shadowSampled.size()}, .buffers = treeBuffers});
      {
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
        drawTerrain(pipelineShadowTerrain, bufPerFrameShadow, bufTerrainNodesShadow, (uint32_t)terrainNodesShadow.size());
        drawGrass(pipelineShadowGrass, bufPerFrameShadow, 2, std::min(grassRange, grassShadowRange));
        drawTrees(buffer, bufPerFrameShadow, pipelineShadowStem, pipelineShadowLeaf, 1);
        drawImpostors(buffer, pipelineShadowImpostor, bufPerFrameShadow, 1);
        drawAirplane(buffer, pipelineShadowAirplane, bufPerFrameShadow, false);
      }
      buffer.cmdEndRendering();
      buffer.cmdTransitionToShaderReadOnly({ shadowMap }, {});
      markPass("Shadow near");

      // the far cascade: the trees only, every forest tree as its impostor (their crowns shade themselves through their
      // atlases), the field trees as geometry; and the airplane. The impostors stand still: they are drawn into the cache
      // only when its box moved or what they look like changed; every frame copies them, then draws what moves (the field
      // trees sway in the wind)
      if (farShadowMoved || farShadowCache.dirty || farShadowSettings != farShadowCache.settings) {
        lvk::Framebuffer cacheFramebuffer = {
            .depthStencil = {shadowMapFarCache},
        };
        buffer.cmdBeginRendering(
            lvk::RenderPass{.color = {}, .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}},
            cacheFramebuffer,
            {.sampledImages = {shadowSampled.data(), shadowSampled.size()}, .buffers = treeBuffers});
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
        drawImpostors(buffer, pipelineShadowImpostor, bufPerFrameShadowFar, 2);
        buffer.cmdEndRendering();
        farShadowCache.valid = true;
        farShadowCache.dirty = false;
        farShadowCache.settings = farShadowSettings;
      }
      buffer.cmdCopyImage(shadowMapFarCache, shadowMapFar, {kShadowMapFarSize, kShadowMapFarSize, 1});
      lvk::Framebuffer shadowFarFramebuffer = {
          .depthStencil = {shadowMapFar},
      };
      buffer.cmdBeginRendering(lvk::RenderPass{.color = {}, .depth = {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}},
                               shadowFarFramebuffer,
                               {.sampledImages = {shadowSampled.data(), shadowSampled.size()}, .buffers = treeBuffers});
      {
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
        drawTrees(buffer, bufPerFrameShadowFar, pipelineShadowStem, pipelineShadowLeaf, 1, false);
        drawAirplane(buffer, pipelineShadowAirplane, bufPerFrameShadowFar, false); // its shadow out to the far cascade
      }
      buffer.cmdEndRendering();
      buffer.cmdTransitionToShaderReadOnly({ shadowMapFar }, {});
    }
    markPass("Shadow far");

    // 5. Depth prepass (4x, the main pass's depth), reversed-Z: the trees, the grass and the terrain, with the samples they
    // cover in the main pass (the cross-fade masks, alpha-to-coverage); the main pass shades each of their samples once,
    // behind an equal depth test, instead of every layer of leaves and blades. Its sample 0 is the SSAO's depth
    {
      lvk::Framebuffer depthFB = {
          .depthStencil = {.texture = msaaDepth, .resolveTexture = ssaoDepthPrepass},
      };
      lvk::BufferHandle occlusionBuffers[] = {bufOcclusion, bufHiZ}; // the grass (see drawGrass)
      buffer.cmdBeginRendering(lvk::RenderPass{.color = {},
                                               .depth = {.loadOp = lvk::LoadOp_Clear,
                                                         .storeOp = lvk::StoreOp_Store,
                                                         .resolveMode = lvk::ResolveMode_SampleZero,
                                                         .clearDepth = 0.0f}},
                               depthFB,
                               {.sampledImages = terrainTextures, .buffers = occlusionBuffers});
      {
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Greater, .isDepthWriteEnabled = true});
        // the nearest first: the depth test rejects more of what is behind
        drawTrees(buffer, bufPerFrame, pipelineDepthStem, pipelineDepthLeaf, 0);
        drawGrass(pipelineDepthGrass, bufPerFrame, 1, grassRange);
        drawTerrain(pipelineDepthTerrain, bufPerFrame, bufTerrainNodes, (uint32_t)terrainNodes.size());
      }
      buffer.cmdEndRendering();
      buffer.cmdTransitionToShaderReadOnly({ ssaoDepthPrepass }, {});
    }
    markPass("Depth prepass");

    // Clouds: new samples, then accumulated with the history; after the depth prepass, so that the march ends at the scene
    if (cloudsEnabled) {
      const uint32_t cw = (width + 1) / 2, ch = (height + 1) / 2;
      // the pixel of every 2x2 marched this frame: all four in turn, diagonally first
      const glm::ivec2 kPhases[] = {glm::ivec2(0, 0), glm::ivec2(1, 1), glm::ivec2(1, 0), glm::ivec2(0, 1)};
      const glm::ivec2 phase = kPhases[cloudFrame % 4];
      const CloudMarchPC cloudPC = {
          .invViewProj = perFrame.invViewProj,
          .cameraPos = vec4(cameraPos, float(cloudFrame++ % 1024)),
          .sunDir = vec4(lightDir, 0.0f),
          .clouds = ctx->gpuAddress(bufClouds),
          .skyLight = ctx->gpuAddress(bufSkyLight),
          .texOut = cloudNew.index(),
          .texOutDepth = cloudNewDepth.index(),
          .width = cw,
          .height = ch,
          .texTransmittance = texTransmittance.index(),
          .sampAtmosphere = atmosphereSampler.index(),
          .texDepth = ssaoDepthPrepass.index(),
          .phaseX = phase.x,
          .phaseY = phase.y,
      };
      lvk::TextureHandle cloudSampled[] = {texCloudShape, texCloudDetail, texTransmittance, ssaoDepthPrepass};
      lvk::BufferHandle cloudMarchBuffers[] = {bufClouds, bufSkyLight};
      buffer.cmdBindComputePipeline(pipelineClouds);
      buffer.cmdPushConstants(cloudPC);
      buffer.cmdDispatch(numGroups((cw + 1) / 2, (ch + 1) / 2, 8),
                         {.sampledImages = cloudSampled, .storageImages = {cloudNew, cloudNewDepth}, .buffers = cloudMarchBuffers});
      const struct {
        mat4 prevViewProj, invViewProj;
        vec4 cameraDelta;
        uint32_t texNew, texNewDepth, texHistory, texHistoryDepth, texOut, texOutDepth, width, height, samp;
        int32_t phaseX, phaseY;
      } temporalPC = {
          .prevViewProj = prevViewProjRel,
          .invViewProj = perFrame.invViewProj,
          .cameraDelta = vec4(cameraPos - prevCameraPos, cloudHistoryValid ? 0.8f : 0.0f),
          .texNew = cloudNew.index(),
          .texNewDepth = cloudNewDepth.index(),
          .texHistory = cloudHistory[cloudParity].index(),
          .texHistoryDepth = cloudHistoryDepth[cloudParity].index(),
          .texOut = cloudHistory[cloudCur].index(),
          .texOutDepth = cloudHistoryDepth[cloudCur].index(),
          .width = cw,
          .height = ch,
          .samp = atmosphereSampler.index(),
          .phaseX = phase.x,
          .phaseY = phase.y,
      };
      lvk::TextureHandle temporalSampled[] = {cloudNew, cloudNewDepth, cloudHistory[cloudParity], cloudHistoryDepth[cloudParity]};
      buffer.cmdBindComputePipeline(pipelineCloudTemporal);
      buffer.cmdPushConstants(temporalPC);
      buffer.cmdDispatch(numGroups(cw, ch, 8),
                         {.sampledImages = temporalSampled, .storageImages = {cloudHistory[cloudCur], cloudHistoryDepth[cloudCur]}});
      cloudParity = cloudCur;
      cloudHistoryValid = true;
    } else {
      cloudHistoryValid = false;
    }
    prevViewProjRel = viewProjRel;
    prevCameraPos = cameraPos;
    prevCameraForward = cameraForward;
    markPass("Clouds");

    if (ssaoEnabled) {
      // 6. SSAO compute
      {
        const struct {
          uint32_t texDepth;
          uint32_t sampDepth;
          uint32_t texOut;
          uint32_t width;
          uint32_t height;
          float proj00;
          float proj11;
          float zNear;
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
            .zNear = kNearPlane,
            .radius = ssaoRadius,
            .bias = ssaoBias,
            .intensity = ssaoIntensity,
        };
        buffer.cmdBindComputePipeline(pipelineSSAO);
        buffer.cmdPushConstants(ssaoPC);
        buffer.cmdDispatch(numGroups((width + 1) / 2, (height + 1) / 2, 16),
                           {.sampledImages = {ssaoDepthPrepass}, .storageImages = {ssaoRaw}});
      }

      // 7. SSAO blur (reads ssaoRaw as sampled texture, writes ssaoBlurred as storage)
      {
        const struct {
          uint32_t texIn;
          uint32_t sampIn;
          uint32_t texOut;
          uint32_t width;
          uint32_t height;
          uint32_t texDepth;
          float zNear;
        } blurPC = {
            .texIn = ssaoRaw.index(),
            .sampIn = ssaoSampler.index(),
            .texOut = ssaoBlurred.index(),
            .width = width,
            .height = height,
            .texDepth = ssaoDepthPrepass.index(),
            .zNear = kNearPlane,
        };
        buffer.cmdBindComputePipeline(pipelineSSAOBlur);
        buffer.cmdPushConstants(blurPC);
        lvk::TextureHandle blurSampled[] = {ssaoRaw, ssaoDepthPrepass};
        buffer.cmdDispatch(numGroups(width, height, 16), {.sampledImages = blurSampled, .storageImages = {ssaoBlurred}});
      }
      markPass("SSAO");
    }

    if (mistDensity > 0.0f) {
      const struct {
        uint64_t perFrame;
        uint32_t texDepth;
        uint32_t sampDepth;
        uint32_t texOut;
        uint32_t width;
        uint32_t height;
        float density;
        float groundHeight;
        uint32_t frame;
      } shaftsPC = {
          .perFrame = ctx->gpuAddress(bufPerFrame),
          .texDepth = ssaoDepthPrepass.index(),
          .sampDepth = ssaoSampler.index(),
          .texOut = shaftsTex.index(),
          .width = width,
          .height = height,
          .density = mistDensity,
          .groundHeight = groundHeight(cameraPos.x, cameraPos.z),
          .frame = cloudFrame,
      };
      buffer.cmdBindComputePipeline(pipelineShafts);
      buffer.cmdPushConstants(shaftsPC);
      lvk::TextureHandle shaftsSampled[] = {ssaoDepthPrepass, shadowMap, shadowMapFar};
      buffer.cmdDispatch(numGroups((width + 1) / 2, (height + 1) / 2, 8), {.sampledImages = shaftsSampled, .storageImages = {shaftsTex}});
    }
    markPass("Light shafts");

    // Main render pass (4x MSAA, resolved into hdrColor), reversed-Z
    {
      lvk::Framebuffer framebuffer = {
          .color = {{.texture = msaaColor, .resolveTexture = hdrColor}},
          .depthStencil = {.texture = msaaDepth, .resolveTexture = hizDepth},
      };
      lvk::TextureHandle sampled[] = {
          shaftsTex,
          windTexture,
          grassFieldCur,
          ssaoEnabled ? lvk::TextureHandle(ssaoBlurred) : lvk::TextureHandle(whiteTex),
          texHeight,
          texHeightFar,
          texAttrib,
          texAttribFar,
          texTransmittance,
          texMultiScat,
          texSkyView,
          texAerial,
          texTerrainShadow,
          texTerrainShadowFar,
          texSkyVisibility,
          texSkyVisibilityFar,
          texAerialT,
          texSkyShadow,
          texCloudShadow,
          cloudHistory[cloudCur],
          cloudHistoryDepth[cloudCur],
          texCloudPanorama,
          ssaoDepthPrepass,
          bloomDown[0],
      };
      std::vector<lvk::TextureHandle> mainSampled(std::begin(sampled), std::end(sampled));
      lvk::BufferHandle mainBuffers[] = {bufSkyLight, bufImpostorBounds};
      mainSampled.insert(mainSampled.end(), impostorTextures.begin(), impostorTextures.end());
      buffer.cmdBeginRendering(
          lvk::RenderPass{
              .color = {{.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearColor = {0.0f, 0.0f, 0.0f, 1.0f}}},
              // the depth prepass; resolved to the farthest sample of each pixel (reversed-Z) for the Hi-Z
              .depth = {.loadOp = lvk::LoadOp_Load, .resolveMode = lvk::ResolveMode_Min}},
          framebuffer,
          {.sampledImages = {mainSampled.data(), mainSampled.size()}, .buffers = mainBuffers});
      {
        // what the depth prepass has not drawn: in front of it, it hides its samples from the equal depth test below
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Greater, .isDepthWriteEnabled = true});
        drawAirplane(buffer, pipelineAirplane, bufPerFrame, false);
        drawImpostors(buffer, pipelineImpostor, bufPerFrame, 0);
        markPass("Impostors");
        // what it has drawn: each sample it covers is shaded once
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Equal, .isDepthWriteEnabled = false});
        drawTrees(buffer, bufPerFrame, pipelineStem, pipelineLeaf, 0);
        markPass("Trees");
        // the grass and the terrain choose the rates of their primitives (COARSE_RATES)
        if (coarseShading)
          buffer.cmdSetFragmentShadingRate({1u, 1u, 1}, lvk::ShadingRateCombinerOp_Replace);
        drawGrass(pipelineGrass, bufPerFrame, 0, grassRange);
        markPass("Grass");
        drawTerrain(pipelineTerrain, bufPerFrame, bufTerrainNodes, (uint32_t)terrainNodes.size());
        markPass("Terrain");
        if (coarseShading)
          buffer.cmdSetFragmentShadingRate({});

        // sky: a fullscreen triangle at depth 0, visible only where nothing else was drawn
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_GreaterEqual, .isDepthWriteEnabled = false});
        buffer.cmdBindRenderPipeline(pipelineSky);
        const struct {
          uint64_t perFrame;
        } skyPC = {
            .perFrame = ctx->gpuAddress(bufPerFrame),
        };
        buffer.cmdPushConstants(skyPC);
        buffer.cmdDraw(3);
        markPass("Sky");

        // the rain: over everything in front of the sky, blended. It falls from the deck's base (kDeckBase): none
        // above it, fading out as the camera climbs into the cloud
        const float rainBase = cloudParams.layer.x + 450.0f * deck;
        const float rainHere = rainAmount * (1.0f - glm::smoothstep(rainBase - 100.0f, rainBase + 400.0f, cameraPos.y));
        const uint32_t numDrops = uint32_t(rainHere * float(kMaxRainDrops));
        if (numDrops) {
          const float windRad = glm::radians(windAngle);
          buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Greater, .isDepthWriteEnabled = false});
          buffer.cmdBindRenderPipeline(pipelineRain);
          const float shutter = std::clamp(deltaSeconds, 1.0f / 120.0f, 1.0f / 30.0f);
          const struct {
            vec4 fall, box, motion, drift;
            uint64_t perFrame;
          } rainPC = {
              .fall = vec4(6.0f * windNow * cosf(windRad), -8.0f, 6.0f * windNow * sinf(windRad), shutter),
              .box = vec4(kRainBox, 0.6f),
              .motion = vec4(rainVelocity, 0.0f),
              .drift = vec4(rainDrift, 0.0f),
              .perFrame = ctx->gpuAddress(bufPerFrame),
          };
          buffer.cmdPushConstants(rainPC);
          buffer.cmdDraw(6 * numDrops);
        }
        markPass("Rain");

        // lightning's bolt, during the strokes
        if (flashNow.x > 0.0f && !boltPoints.empty()) {
          buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Greater, .isDepthWriteEnabled = false});
          buffer.cmdBindRenderPipeline(pipelineBolt);
          for (uint32_t glow = 1; glow != ~0u; glow--) {
            const struct {
              uint64_t perFrame, segs;
              float brightness, branches, extinction;
              uint32_t glow;
              float cloudBase;
            } boltPC = {
                .perFrame = ctx->gpuAddress(bufPerFrame),
                .segs = ctx->gpuAddress(bufBolt),
                .brightness = flashNow.x,
                .branches = flashNow.y,
                .extinction = 0.05f * hazeNow + 0.5f * rainAmount, // (the haze: ~0.05/km per unit)
                .glow = glow,
                .cloudBase = cloudParams.layer.x + 450.0f * deck, // (the deck's, see kDeckBase)
            };
            buffer.cmdPushConstants(boltPC);
            buffer.cmdDraw(uint32_t(3 * boltPoints.size()));
          }
        }

        // the airplane's propeller disk: translucent, over everything behind it
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Greater, .isDepthWriteEnabled = false});
        drawAirplane(buffer, pipelineBlades, bufPerFrame, true);
      }
      buffer.cmdEndRendering();
    }

    // Auto exposure for the next frames
    {
      const struct {
        uint64_t state;
        uint32_t texHDR, samp;
        float dt, compensation, manual;
        uint32_t reset;
      } exposurePC = {
          .state = ctx->gpuAddress(bufSkyLight),
          .texHDR = hdrColor.index(),
          .samp = ssaoSampler.index(),
          .dt = lightningAge >= 0.0f ? 0.0f : deltaSeconds, // (held through a flash: no dark scene after it)
          .compensation = exposureCompensation - 0.5f * overcast, // a rainy day looks darker
          .manual = autoExposure ? 0.0f : exposure,
          .reset = exposureReset ? 1u : 0u,
      };
      exposureReset = false;
      lvk::TextureHandle hdr[] = {hdrColor};
      lvk::BufferHandle exposureBuffers[] = {bufSkyLight};
      buffer.cmdBindComputePipeline(pipelineExposure);
      buffer.cmdPushConstants(exposurePC);
      buffer.cmdDispatch({1, 1, 1},
                         {.sampledImages = hdr,
                          .buffers = exposureBuffers,
                          .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Fragment});
    }

    // Bloom: down the chain, then up again
    {
      auto pass = [&](lvk::TextureHandle in, lvk::TextureHandle add, lvk::TextureHandle out, uint32_t level, uint32_t mode) {
        const uint32_t w = std::max(width >> (level + 1), 1u), h = std::max(height >> (level + 1), 1u);
        const struct {
          uint32_t texIn, texAdd, texOut, samp, width, height, mode;
        } bloomPC = {in.index(), add.index(), out.index(), atmosphereSampler.index(), w, h, mode};
        buffer.cmdPushConstants(bloomPC);
        lvk::TextureHandle sampled[] = {in, add.valid() ? add : in};
        buffer.cmdDispatch(numGroups(w, h, 8), {.sampledImages = sampled, .storageImages = {out}});
      };
      buffer.cmdBindComputePipeline(pipelineBloom);
      for (uint32_t i = 0; i != kBloomLevels; i++)
        pass(i ? lvk::TextureHandle(bloomDown[i - 1]) : lvk::TextureHandle(hdrColor), {}, bloomDown[i], i, i ? 1u : 0u);
      for (uint32_t i = kBloomLevels - 1; i-- > 0;)
        pass(i == kBloomLevels - 2 ? bloomDown[i + 1] : bloomUp[i + 1], bloomDown[i], bloomUp[i], i, 2u);
    }
    markPass("Bloom");
    sceneColorValid = true;

    // Hi-Z of this frame's depth, for the occlusion culling of the next frame's forest and grass
    hizValid = false;
    if (occlusionCulling) {
      buffer.cmdBindComputePipeline(pipelineHiZ);
      lvk::TextureHandle hizSampled[] = {hizDepth};
      lvk::BufferHandle hizBuffers[] = {bufHiZ};
      for (size_t l = 0; l != hizLevels.size(); l++) {
        const struct {
          uint64_t hiz;
          glm::uvec2 srcSize;
          glm::uvec2 dstSize;
          uint32_t srcOffset;
          uint32_t dstOffset;
          uint32_t texDepth;
          uint32_t samp;
        } hizPC = {
            .hiz = ctx->gpuAddress(bufHiZ),
            .srcSize = l ? hizLevels[l - 1].size : glm::uvec2(width, height),
            .dstSize = hizLevels[l].size,
            .srcOffset = l ? hizLevels[l - 1].offset : ~0u,
            .dstOffset = hizLevels[l].offset,
            .texDepth = hizDepth.index(),
            .samp = ssaoSampler.index(),
        };
        buffer.cmdPushConstants(hizPC);
        // (the grass task shaders of this frame have read it)
        buffer.cmdDispatch(
            numGroups(hizPC.dstSize.x, hizPC.dstSize.y, 16),
            {.sampledImages = hizSampled,
             .buffers = hizBuffers,
             .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Transfer | lvk::PipelineStageBits_Task});
      }
      hizValid = true;
    }
    markPass("Hi-Z");

    // the swapchain image: waits while the GPU is behind
    const Clock::time_point cpuSwapchainStart = Clock::now();
    const lvk::TextureHandle swapchainTexture = ctx->getCurrentSwapchainTexture();
    cpuWaitMs += msSince(cpuSwapchainStart);

    // Post (tone mapping) and the UI on top
    {
      lvk::Framebuffer framebuffer = {
          .color = {{.texture = swapchainTexture}},
      };
      lvk::TextureHandle postSampled[] = {hdrColor, bloomUp[0]};
      buffer.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                               framebuffer,
                               {.sampledImages = postSampled});
      {
        buffer.cmdBindRenderPipeline(pipelinePost);
        const struct {
          uint32_t texHDR, samp, texBloom;
          float bloom, fade, letterbox;
        } postPC = {hdrColor.index(),
                    atmosphereSampler.index(),
                    bloomUp[0].index(),
                    bloomStrength,
                    fade,
                    flyby.letterbox * std::max(0.25f * (1.0f - aspectRatio / 2.39f), 0.0f)}; // half of cinemascope's bars
        buffer.cmdPushConstants(postPC);
        buffer.cmdDraw(3);
        markPass("Post");
        app.imgui_->beginFrame(framebuffer);
        drawUI(cameraPos);
        app.imgui_->endFrame(buffer);
      }
      buffer.cmdEndRendering();
    }
    markPass("ImGui");
    if (profiling) {
      profiler.endFrame();
      if (logTimings && profiler.frame % 120 == 0) {
        std::string line;
        for (uint32_t s = 0; s != kNumGpuStages; s++)
          for (uint32_t p = 0; p != kMaxGpuStagePasses && kGpuStages[s].passes[p]; p++) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%s %.2f | ", kGpuStages[s].passes[p], profiler.passTime[s][p].ms);
            line += buf;
          }
        uint32_t near[kTreeLists] = {};
        for (uint32_t i = 0; i != kNearSlots; i++)
          near[i / (kNumForestProtos * kLodBuckets)] += forestStats[i];
        LLOGL(
            "GPU ms: %stotal %.2f; CPU ms: frame %.2f (update %.2f, commands %.2f, submit %.2f), waiting %.2f; "
            "terrain patches %u (shadow %u); grass blades %.2fM (depth %.2fM, shadow %.2fM); "
            "forest: geometry %u (shadow %u), impostors %u (shadow %u), occluded geometry %u, impostors %u\n",
            line.c_str(),
            profiler.frameTime.ms,
            cpuTime.frame.ms,
            cpuTime.update.ms,
            cpuTime.commands.ms,
            cpuTime.submit.ms,
            cpuTime.wait.ms,
            (uint32_t)terrainNodes.size(),
            (uint32_t)terrainNodesShadow.size(),
            grassBlades[0] * 1e-6f,
            grassBlades[1] * 1e-6f,
            grassBlades[2] * 1e-6f,
            near[0],
            near[1],
            forestStats[kNearSlots],
            forestStats[kNearSlots + 1],
            forestStats[kNearSlots + 3],
            forestStats[kNearSlots + 4]);
      }
    }

    const Clock::time_point cpuSubmitStart = Clock::now();
    ctx->submit(buffer, swapchainTexture);
    const double cpuSubmitMs = msSince(cpuSubmitStart);
    const double cpuCommandsMs = std::chrono::duration<double, std::milli>(cpuSubmitStart - cpuCommandsStart).count() - cpuWaitMs;
    cpuTime.update.add(cpuUpdateMs);
    cpuTime.commands.add(cpuCommandsMs);
    cpuTime.submit.add(cpuSubmitMs);
    cpuPrevFrameMs = cpuUpdateMs + cpuCommandsMs + cpuSubmitMs;
    cpuTime.frame.add(cpuPrevFrameMs);
    if (recording) {
      // (its wait and download count as the CPU's wait in the next frame)
      const float frameTime = 1.0f / recordFps;
      recordSince += deltaSeconds;
      const bool due = quitAfterRecording || recordSince >= frameTime * 0.999f;
      if (due) {
        recordSince = std::min(std::max(recordSince - frameTime, 0.0f), frameTime);
        recordFrame(swapchainTexture);
      }
    }
  });
  // the window closed while recording: a shorter but playable video
  stopRecording();

  VULKAN_APP_EXIT();
}
