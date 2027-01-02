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
//  - density follows the ground area covered by a pixel (about one blade per pixel, more when seen from above, fewer
//    beyond 30 m); thinned out blades grow wider to keep coverage, and distant blades lean away from a camera looking down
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

#include "001_GrassField.h"

#include <filesystem>
#include <future>
#include <unordered_map>

#if defined(GRASS_NVPERF)
#include <lvk/vulkan/VulkanClasses.h>
#include <lvk/vulkan/VulkanUtils.h>
#include <nvperf_host_impl.h>
#include <NvPerfReportGeneratorVulkan.h>
#undef near
#undef far

// --nvperf <dir>: a report of the hardware counters (Nsight Perf SDK) for each GPU pass of kGpuStages, written as HTML and
// CSV into <dir>; it is collected over many replays of one frame (the time stands still), then the demo quits
struct NvPerfCapture {
  nv::perf::profiler::ReportGeneratorVulkan generator;
  nv::perf::ClockInfo clocks = {};
  lvk::VulkanContext* vk = nullptr;
  uint32_t triggerFrame = 300; // --nvperf-frame
  uint32_t frame = 0;
  bool triggered = false;
  bool collecting = false;
  // a range is named when it is opened, the pass is named by its mark at its end: the names come from the previous frame
  std::vector<const char*> names, prevNames;
  uint32_t numRanges = 0;
  uint32_t numMismatches = 0;
  bool isOpen = false;

  bool init(lvk::IContext* ctx, const char* dir) {
    vk = static_cast<lvk::VulkanContext*>(ctx);
    if (!generator.InitializeReportGenerator(vk->getVkInstance(), vk->getVkPhysicalDevice(), vk->getVkDevice(), vkGetInstanceProcAddr,
                                             vkGetDeviceProcAddr))
      return false;
    generator.SetFrameLevelRangeName("Frame");
    generator.SetNumNestingLevels(2);
    generator.SetMaxNumRanges(64);
    generator.outputOptions.directoryName = dir;
    generator.outputOptions.appendDateTimeToDirName = nv::perf::AppendDateTime::no;
    return true;
  }
  void setClocks(bool lock) {
    if (lock) {
      clocks = nv::perf::VulkanGetDeviceClockState(vk->getVkInstance(), vk->getVkPhysicalDevice(), vk->getVkDevice(), vkGetInstanceProcAddr,
                                                   vkGetDeviceProcAddr);
      nv::perf::VulkanSetDeviceClockState(vk->getVkInstance(),
                                          vk->getVkPhysicalDevice(),
                                          vk->getVkDevice(),
                                          NVPW_DEVICE_CLOCK_SETTING_LOCK_TO_RATED_TDP,
                                          vkGetInstanceProcAddr,
                                          vkGetDeviceProcAddr);
    } else {
      nv::perf::VulkanSetDeviceClockState(
          vk->getVkInstance(), vk->getVkPhysicalDevice(), vk->getVkDevice(), clocks, vkGetInstanceProcAddr, vkGetDeviceProcAddr);
    }
  }
  void frameStart() {
    collecting = generator.IsCollectingReport();
    generator.OnFrameStart(vk->deviceQueues_.graphicsQueue, vk->deviceQueues_.graphicsQueueFamilyIndex, vkGetInstanceProcAddr,
                           vkGetDeviceProcAddr);
    std::swap(names, prevNames);
    names.clear();
    numRanges = 0;
  }
  void open(VkCommandBuffer cmd) {
    if (collecting && numRanges < prevNames.size()) {
      generator.rangeCommands.PushRange(cmd, prevNames[numRanges]);
      isOpen = true;
    }
  }
  void beginCommands(lvk::ICommandBuffer& buffer) {
    open(lvk::getVkCommandBuffer(buffer));
  }
  // ends the pass named 'name' and opens the next one
  void mark(lvk::ICommandBuffer& buffer, const char* name) {
    names.push_back(name);
    const VkCommandBuffer cmd = lvk::getVkCommandBuffer(buffer);
    if (isOpen) {
      generator.rangeCommands.PopRange(cmd);
      isOpen = false;
      if (strcmp(prevNames[numRanges], name))
        numMismatches++;
    }
    numRanges++;
    open(cmd);
  }
  void endCommands(lvk::ICommandBuffer& buffer) {
    if (isOpen) {
      generator.rangeCommands.PopRange(lvk::getVkCommandBuffer(buffer));
      isOpen = false;
      numMismatches++;
    }
  }
  // true when the report is done
  bool frameEnd() {
    generator.OnFrameEnd();
    if (!triggered && ++frame >= triggerFrame) {
      setClocks(true);
      generator.StartCollectionOnNextFrame();
      triggered = true;
      LLOGL("Nsight Perf: collecting the counters at frame %u\n", frame);
    }
    if (!collecting || generator.IsCollectingReport())
      return false;
    setClocks(false);
    const std::string& dir = generator.outputOptions.directoryName;
    if (std::filesystem::exists(std::filesystem::path(dir) / "nvperf_metrics.csv"))
      LLOGL("Nsight Perf: the report is in %s (%u mislabeled passes)\n", dir.c_str(), numMismatches);
    else
      LLOGW("Nsight Perf: no report (see the NVPERF errors above)\n");
    return true;
  }
};
#endif // GRASS_NVPERF

#if defined(GRASS_AFTERMATH)
#include <lvk/vulkan/VulkanUtils.h>
#include <GFSDK_Aftermath.h>
#include <GFSDK_Aftermath_GpuCrashDump.h>
#include <GFSDK_Aftermath_GpuCrashDumpDecoding.h>
#include <map>
#include <mutex>

// --aftermath <dir>: Nsight Aftermath GPU crash dumps. On a GPU fault <dir> gets the dump (crash.nv-gpudmp, it opens in Nsight
// Graphics) and the dump decoded as JSON (crash.json: the faulting shaders and warps, mapped to the GLSL lines by the SPIR-V
// debug information); the process waits for them before it terminates
struct AftermathCrashDumps {
  std::string dir;
  std::mutex mutex;
  std::map<uint64_t, std::vector<uint8_t>> shaders; // SPIR-V by GFSDK_Aftermath_ShaderBinaryHash
  std::vector<std::pair<GFSDK_Aftermath_ShaderDebugInfoIdentifier, std::vector<uint8_t>>> debugInfos;
  VkDeviceDiagnosticsConfigCreateInfoNV diagnostics = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV,
      .flags = VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
               VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV |
               VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV,
  };

  static AftermathCrashDumps& get() {
    static AftermathCrashDumps dumps;
    return dumps;
  }
  bool enable(const char* outDir) {
    dir = outDir;
    std::filesystem::create_directories(dir);
    if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_EnableGpuCrashDumps(GFSDK_Aftermath_Version_API,
                                                                      GFSDK_Aftermath_GpuCrashDumpWatchedApiFlags_Vulkan,
                                                                      GFSDK_Aftermath_GpuCrashDumpFeatureFlags_DeferDebugInfoCallbacks,
                                                                      onCrashDump,
                                                                      onShaderDebugInfo,
                                                                      onDescription,
                                                                      nullptr,
                                                                      this)))
      return false;
    // a crash on the CPU after the device is lost (LVK goes on with it) waits for the dump
    SetUnhandledExceptionFilter([](EXCEPTION_POINTERS*) -> LONG {
      get().waitForDump();
      return EXCEPTION_CONTINUE_SEARCH;
    });
    return true;
  }
  void addShader(const void* spirv, size_t size) {
    const GFSDK_Aftermath_SpirvCode code = {spirv, (uint32_t)size};
    GFSDK_Aftermath_ShaderBinaryHash hash = {};
    if (GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetShaderHashSpirv(GFSDK_Aftermath_Version_API, &code, &hash))) {
      std::lock_guard<std::mutex> lock(mutex);
      shaders[hash.hash].assign((const uint8_t*)spirv, (const uint8_t*)spirv + size);
    }
  }
  // until the dump is written (or failed); the driver may take a moment to start it
  void waitForDump() {
    GFSDK_Aftermath_CrashDump_Status status = GFSDK_Aftermath_CrashDump_Status_Unknown;
    for (int i = 0; i != 300; i++) { // up to 30 s
      if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetCrashDumpStatus(&status)) || status == GFSDK_Aftermath_CrashDump_Status_Finished ||
          status == GFSDK_Aftermath_CrashDump_Status_CollectingDataFailed)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  void write(const std::string& name, const void* data, size_t size) const {
    if (FILE* f = fopen((std::filesystem::path(dir) / name).string().c_str(), "wb")) {
      fwrite(data, 1, size, f);
      fclose(f);
    }
  }

  static void GFSDK_AFTERMATH_CALL onCrashDump(const void* dump, const uint32_t size, void* user) {
    AftermathCrashDumps& self = *static_cast<AftermathCrashDumps*>(user);
    std::lock_guard<std::mutex> lock(self.mutex);
    self.write("crash.nv-gpudmp", dump, size);
    GFSDK_Aftermath_GpuCrashDump_Decoder decoder = {};
    if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GpuCrashDump_CreateDecoder(GFSDK_Aftermath_Version_API, dump, size, &decoder)))
      return;
    uint32_t jsonSize = 0;
    if (GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GpuCrashDump_GenerateJSON(decoder,
                                                                           GFSDK_Aftermath_GpuCrashDumpDecoderFlags_ALL_INFO,
                                                                           GFSDK_Aftermath_GpuCrashDumpFormatterFlags_UTF8_OUTPUT,
                                                                           lookupDebugInfo,
                                                                           lookupShader,
                                                                           nullptr,
                                                                           &self,
                                                                           &jsonSize))) {
      std::string json(jsonSize, '\0');
      if (GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GpuCrashDump_GetJSON(decoder, jsonSize, json.data())))
        self.write("crash.json", json.data(), strlen(json.c_str()));
    }
    GFSDK_Aftermath_GpuCrashDump_DestroyDecoder(decoder);
    LLOGW("Nsight Aftermath: a GPU crash dump is in %s\n", self.dir.c_str());
  }
  static void GFSDK_AFTERMATH_CALL onShaderDebugInfo(const void* info, const uint32_t size, void* user) {
    AftermathCrashDumps& self = *static_cast<AftermathCrashDumps*>(user);
    GFSDK_Aftermath_ShaderDebugInfoIdentifier id = {};
    if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetShaderDebugInfoIdentifier(GFSDK_Aftermath_Version_API, info, size, &id)))
      return;
    std::lock_guard<std::mutex> lock(self.mutex);
    self.debugInfos.emplace_back(id, std::vector<uint8_t>((const uint8_t*)info, (const uint8_t*)info + size));
    char name[64];
    snprintf(name, sizeof(name), "shader-%016llx%016llx.nvdbg", (unsigned long long)id.id[0], (unsigned long long)id.id[1]);
    self.write(name, info, size);
  }
  static void GFSDK_AFTERMATH_CALL onDescription(PFN_GFSDK_Aftermath_AddGpuCrashDumpDescription addValue, void*) {
    addValue(GFSDK_Aftermath_GpuCrashDumpDescriptionKey_ApplicationName, "001_GrassField");
  }
  // the decoder's lookups (called inside onCrashDump(), which holds the mutex)
  static void GFSDK_AFTERMATH_CALL lookupShader(const GFSDK_Aftermath_ShaderBinaryHash* hash,
                                                PFN_GFSDK_Aftermath_SetData setData,
                                                void* user) {
    const AftermathCrashDumps& self = *static_cast<const AftermathCrashDumps*>(user);
    const auto it = self.shaders.find(hash->hash);
    if (it != self.shaders.end())
      setData(it->second.data(), (uint32_t)it->second.size());
  }
  static void GFSDK_AFTERMATH_CALL lookupDebugInfo(const GFSDK_Aftermath_ShaderDebugInfoIdentifier* id,
                                                   PFN_GFSDK_Aftermath_SetData setData,
                                                   void* user) {
    const AftermathCrashDumps& self = *static_cast<const AftermathCrashDumps*>(user);
    for (const auto& [key, info] : self.debugInfos)
      if (key.id[0] == id->id[0] && key.id[1] == id->id[1])
        setData(info.data(), (uint32_t)info.size());
  }
};
#endif // GRASS_AFTERMATH

// a whole binary file; empty if there is none
static std::vector<uint8_t> readBinaryFile(const std::string& fileName) {
  std::vector<uint8_t> data;
  if (FILE* f = fopen(fileName.c_str(), "rb")) {
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    data.resize(size > 0 ? size_t(size) : 0);
    if (fread(data.data(), 1, data.size(), f) != data.size())
      data.clear();
    fclose(f);
  }
  return data;
}

VULKAN_APP_MAIN {
  // the pipeline cache (next to the executable): the driver compiles the pipelines on the first run only; saved at exit
  const std::string pipelineCacheFile = (std::filesystem::path(argv[0]).parent_path() / "001_GrassField.pipelines").string();
  const std::vector<uint8_t> pipelineCache = readBinaryFile(pipelineCacheFile);
#if defined(GRASS_NVPERF)
  const char* nvperfDir = nullptr;
  uint32_t nvperfFrame = 300;
  for (int i = 1; i < argc; i++)
    if (!strcmp(argv[i], "--nvperf") && i + 1 < argc)
      nvperfDir = argv[++i];
    else if (!strcmp(argv[i], "--nvperf-frame") && i + 1 < argc)
      nvperfFrame = (uint32_t)atoi(argv[++i]);
  // the extensions are added before the context exists (the physical device is not known: those for any NVIDIA GPU)
  std::vector<const char*> nvperfInstanceExtensions, nvperfDeviceExtensions;
  if (nvperfDir && nv::perf::InitializeNvPerf() &&
      nv::perf::VulkanAppendInstanceRequiredExtensions(nvperfInstanceExtensions, VK_API_VERSION_1_4)) {
    NVPW_VK_Profiler_GetRequiredDeviceExtensions_Params params = {NVPW_VK_Profiler_GetRequiredDeviceExtensions_Params_STRUCT_SIZE};
    params.apiVersion = VK_API_VERSION_1_4;
    if (NVPW_VK_Profiler_GetRequiredDeviceExtensions(&params) == NVPA_STATUS_SUCCESS)
      nvperfDeviceExtensions.assign(params.ppDeviceExtensionNames, params.ppDeviceExtensionNames + params.numDeviceExtensionNames);
    else
      nvperfDir = nullptr;
  } else if (nvperfDir) {
    LLOGW("Nsight Perf: cannot be initialized\n");
    nvperfDir = nullptr;
  }
#endif // GRASS_NVPERF
#if defined(GRASS_AFTERMATH)
  bool aftermath = false;
  for (int i = 1; i < argc; i++)
    if (!strcmp(argv[i], "--aftermath") && i + 1 < argc)
      aftermath = AftermathCrashDumps::get().enable(argv[++i]);
#endif // GRASS_AFTERMATH
  VulkanAppConfig cfg{
      .width = -90,
      .height = -90,
      .resizable = true,
      .initialCameraPos = vec3(0.0f, 2.2f, 11.0f),
      .initialCameraTarget = vec3(0.0f, 2.0f, 0.0f),
      .contextConfig =
          {
              .pipelineCacheData = pipelineCache.data(),
              .pipelineCacheDataSize = pipelineCache.size(),
              .enableFragmentShadingRate = true, // the impostors in the shadow map (see drawImpostors())
          },
  };
#if defined(GRASS_NVPERF)
  for (size_t i = 0; i != nvperfInstanceExtensions.size() && i != lvk::kMaxCustomExtensions; i++) {
    LLOGL("Nsight Perf: instance extension %s\n", nvperfInstanceExtensions[i]);
    cfg.contextConfig.extensionsInstance[i] = nvperfInstanceExtensions[i];
  }
  for (size_t i = 0; i != nvperfDeviceExtensions.size() && i != lvk::kMaxCustomExtensions; i++) {
    LLOGL("Nsight Perf: device extension %s\n", nvperfDeviceExtensions[i]);
    cfg.contextConfig.extensionsDevice[i] = nvperfDeviceExtensions[i];
  }
#endif // GRASS_NVPERF
#if defined(GRASS_AFTERMATH)
  if (aftermath) {
    const char* extensions[] = {VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME};
    uint32_t n = 0;
    while (cfg.contextConfig.extensionsDevice[n])
      n++;
    for (const char* e : extensions)
      cfg.contextConfig.extensionsDevice[n++] = e;
    cfg.contextConfig.extensionsDeviceFeatures = &AftermathCrashDumps::get().diagnostics; // (any device create info can be chained)
    LLOGL("Nsight Aftermath: GPU crash dumps are on\n");
  }
#endif // GRASS_AFTERMATH
  VULKAN_APP_DECLARE(app, cfg);

  lvk::IContext* ctx = app.ctx_.get();

  // the loading screen (in place of VulkanApp's "Loading..."): what is being done and a progress bar. The bar advances by
  // the expected time of each step (as measured on an RTX 3070 Ti); the first frame compiles the pipelines unless they
  // are in the cache (and bakes the impostors)
  const float loadFirstFrame = pipelineCache.empty() ? 5.0f : 0.4f;
  const float loadModule = 0.002f; // per shader module (64): compiled ahead on the worker threads
  struct {
    float done = 0.0f;
    float total = 2.2f; // (seconds: the steps below)
    const char* stage = "";
    double lastDraw = -1.0;
    double stageStart = 0.0;
  } loading;
  loading.total += 64 * loadModule + loadFirstFrame;
  auto drawLoading = [&](bool force) {
    const double now = glfwGetTime();
    if (!force && now - loading.lastDraw < 1.0 / 30.0)
      return;
    loading.lastDraw = now;
    glfwPollEvents(); // (the window keeps responding)
    int width = 0, height = 0;
    glfwGetFramebufferSize(app.window_, &width, &height);
    if (!width || !height)
      return;
    const lvk::Framebuffer framebuffer = {.color = {{.texture = ctx->getCurrentSwapchainTexture()}}};
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    app.imgui_->beginFrame(framebuffer);
    ImDrawList* draw = ImGui::GetForegroundDrawList();
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    const float unit = std::min(size.x, size.y);
    const float progress = std::min(loading.done / loading.total, 1.0f);
    // "Loading...", the bar below it, the stage and the percentage below the bar
    ImGui::PushFont(nullptr, unit / 16.0f);
    const ImVec2 title = ImGui::CalcTextSize("Loading...");
    draw->AddText(ImVec2(0.5f * (size.x - title.x), 0.5f * size.y - title.y - 0.03f * unit), IM_COL32_WHITE, "Loading...");
    ImGui::PopFont();
    const ImVec2 bar0(0.5f * size.x - 0.4f * unit, 0.5f * size.y), bar1(0.5f * size.x + 0.4f * unit, 0.5f * size.y + 0.012f * unit);
    draw->AddRectFilled(bar0, bar1, IM_COL32(255, 255, 255, 40), 0.006f * unit);
    draw->AddRectFilled(bar0, ImVec2(bar0.x + (bar1.x - bar0.x) * progress, bar1.y), IM_COL32(255, 255, 255, 220), 0.006f * unit);
    char text[128];
    snprintf(text, sizeof(text), "%s  %d%%", loading.stage, int(100.0f * progress));
    ImGui::PushFont(nullptr, unit / 36.0f);
    draw->AddText(ImVec2(bar0.x, bar1.y + 0.02f * unit), IM_COL32(255, 255, 255, 170), text);
    ImGui::PopFont();
    buffer.cmdBeginRendering({.color = {{.loadOp = lvk::LoadOp_Clear, .clearColor = {0.0f, 0.0f, 0.0f, 1.0f}}}}, framebuffer);
    app.imgui_->endFrame(buffer);
    buffer.cmdEndRendering();
    ctx->submit(buffer, framebuffer.color[0].texture);
  };
  // a new stage of the loading; a step of it done, which takes about this long (seconds)
  auto loadingStage = [&](const char* stage) {
    const double now = glfwGetTime();
    if (*loading.stage)
      LLOGL("Loading: %s in %.0f ms\n", loading.stage, (now - loading.stageStart) * 1000.0);
    loading.stage = stage;
    loading.stageStart = now;
    drawLoading(true);
  };
  auto loadingStep = [&](float seconds) {
    loading.done += seconds;
    drawLoading(false);
  };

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
        {"%FOREST_SCATTER%", codeForestScatter},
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
        {"%FERN_FUNC%", codeFernFunc},
        {"%ROCK_FUNC%", codeRockFunc},
        {"%WALL_COMMON%", codeWallCommon},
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
  // SPIR-V compiled on the worker threads, by stage and GLSL
  struct ShaderJob {
    std::string code;
    lvk::ShaderStage stage;
    ldr::Span<const uint8_t> spirv;
    std::future<void> done;
  };
  std::unordered_map<std::string, std::unique_ptr<ShaderJob>> shaderJobs;
  uint32_t numModules = 0, numPrefetched = 0;
  // GLSL to compile. The modules that share a task payload are not optimized: SPIRV-Tools' dead member elimination ignores
  // TaskPayloadWorkgroupEXT and trims the payload's structs to the members each stage reads (the grass's mesh shaders read the
  // tiles at the wrong offsets, then the GPU hangs): https://github.com/KhronosGroup/SPIRV-Tools/issues/7112
  auto glslDesc = [](const std::string& code, lvk::ShaderStage stage, const char* debugName) {
    lvk::ShaderModuleDesc desc(code.c_str(), stage, debugName);
    desc.optimizeSPIRV = !strstr(code.c_str(), "taskPayloadSharedEXT");
    return desc;
  };
  // from the prefetched SPIR-V (waits for it), else compiled here
  auto createModule = [&](const std::string& code, lvk::ShaderStage stage, const char* debugName) {
    loadingStep(loadModule);
    numModules++;
    const auto it = shaderJobs.find(std::to_string(int(stage)) + code);
    if (it != shaderJobs.end()) {
      ShaderJob& job = *it->second;
      job.done.wait();
      if (!job.spirv.empty()) {
        numPrefetched++;
#if defined(GRASS_AFTERMATH)
        if (aftermath)
          AftermathCrashDumps::get().addShader(job.spirv.data(), job.spirv.size());
#endif // GRASS_AFTERMATH
        lvk::Holder<lvk::ShaderModuleHandle> module = ctx->createShaderModule({job.spirv.data(), job.spirv.size(), stage, debugName});
        ctx->freeSPIRV(job.spirv);
        job.spirv = {};
        return module;
      }
    }
#if defined(GRASS_AFTERMATH)
    if (aftermath) { // the SPIR-V of every module for the crash dump decoder
      const ldr::Span<const uint8_t> spirv = ctx->compileShaderToSPIRV(glslDesc(code, stage, ""));
      AftermathCrashDumps::get().addShader(spirv.data(), spirv.size());
      lvk::Holder<lvk::ShaderModuleHandle> module = ctx->createShaderModule({spirv.data(), spirv.size(), stage, debugName});
      ctx->freeSPIRV(spirv);
      return module;
    }
#endif // GRASS_AFTERMATH
    return ctx->createShaderModule(glslDesc(code, stage, debugName));
  };
  auto createShader = [&](const char* src, lvk::ShaderStage stage, const char* debugName) {
    return createModule(buildShader(src), stage, debugName);
  };
  // the same shader with preprocessor definitions in front of it
  auto createShaderVariant = [&](const char* defines, const char* src, lvk::ShaderStage stage, const char* debugName) {
    return createModule(std::string(defines) + buildShader(src), stage, debugName);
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

  // the grass's mesh workgroups (vertices, triangles and invocations for as many blades of 1 segment as fit): as large as they
  // get in the depth passes, smaller in the main pass, whose vertices carry attributes
  const char* kGrassMeshDepth =
      "#define GRASS_MESH_VERTICES 192\n#define GRASS_MESH_PRIMITIVES 186\n#define GRASS_MESH_THREADS 64\n#define GRASS_DEPTH_ONLY\n";
  const char* kGrassMeshMain = "#define GRASS_MESH_VERTICES 128\n#define GRASS_MESH_PRIMITIVES 120\n#define GRASS_MESH_THREADS 64\n";
  // the near band (GRASS_NEAR): 5 blades of up to 12 segments (kGrassNearBlades, kGrassMaxSegments), in both passes alike
#define GRASS_NEAR_DEFINES \
  "#define GRASS_NEAR\n#define GRASS_MESH_VERTICES 185\n#define GRASS_MESH_PRIMITIVES 230\n#define GRASS_MESH_THREADS 32\n"
  const char* kGrassMeshNear = GRASS_NEAR_DEFINES;
  const char* kGrassMeshNearDepth = GRASS_NEAR_DEFINES "#define GRASS_DEPTH_ONLY\n";
#undef GRASS_NEAR_DEFINES
  // every shader module, compiled on the worker threads while the terrain and the trees are generated (unlisted ones compile on use)
  auto prefetchShader = [&](const char* defines, const char* src, lvk::ShaderStage stage) {
    std::string code = std::string(defines) + buildShader(src);
    std::string key = std::to_string(int(stage)) + code;
    if (shaderJobs.count(key))
      return;
    ShaderJob* job = new ShaderJob();
    job->code = std::move(code);
    job->stage = stage;
    shaderJobs[std::move(key)].reset(job);
    job->done = loaderExecutor().async(
        [job, ctx, glslDesc]() { job->spirv = ctx->compileShaderToSPIRV(glslDesc(job->code, job->stage, "")); });
  };
  {
    const lvk::ShaderStage comp = lvk::Stage_Comp, vert = lvk::Stage_Vert, frag = lvk::Stage_Frag;
    const lvk::ShaderStage task = lvk::Stage_Task, mesh = lvk::Stage_Mesh;
    // (the slowest first: the grass, the trees, the terrain)
    prefetchShader(kGrassMeshMain, codeGrassMesh, mesh);
    prefetchShader(kGrassMeshDepth, codeGrassMesh, mesh);
    prefetchShader(kGrassMeshMain, codeGrassTask, task);
    prefetchShader(kGrassMeshDepth, codeGrassTask, task);
    prefetchShader(kGrassMeshNear, codeGrassMesh, mesh);
    prefetchShader(kGrassMeshNearDepth, codeGrassMesh, mesh);
    prefetchShader(kGrassMeshNear, codeGrassTask, task);
    prefetchShader("", codeTerrainFS, frag);
    prefetchShader("", codeGrassFS, frag);
    prefetchShader("", codeStemMesh, mesh);
    prefetchShader("", codeLeafMesh, mesh);
    for (const char* src : {codeTransmittanceLutCompute, codeMultiScatLutCompute, codeTerrainErodeCompute, codeTerrainGenCompute,
                            codeTerrainAttribCompute, codeLeafAtlasCompute, codeDetailTextureCompute, codeWindCompute,
                            codeGrassFieldCompute, codeTreeAnimCompute, codeSkyViewLutCompute, codeAerialLutCompute,
                            codeSkyLightCompute, codeTerrainLightCompute, codeBloomCompute, codeExposureCompute,
                            codeCloudNoiseCompute, codeCloudShadowCompute, codeCloudCompute, codeCloudTemporalCompute,
                            codeForestCompute, codeForestIndirectCompute, codeHiZCompute, codeImpostorBoundsCompute,
                            codeSSAOCompute, codeShaftsCompute, codeSSAOBlurCompute})
      prefetchShader("", src, comp);
    prefetchShader("#define SKY_VISIBILITY\n", codeTerrainLightCompute, comp);
    prefetchShader("#define CLOUD_PANORAMA\n", codeCloudCompute, comp);
    for (const char* src : {codeTerrainVS, codeFullscreenVS, codeImpostorVS, codeAirplaneVS, codeRainVS, codeBoltVS})
      prefetchShader("", src, vert);
    for (const char* src : {codeSkyFS, codePostFS, codeDepthOnlyFS, codeGrassDepthFS, codeLeafShadowFS, codeImpostorFS,
                            codeAirplaneFS, codeRainFS, codeBoltFS})
      prefetchShader("", src, frag);
    prefetchShader("", codeStemTask, task);
    prefetchShader("", codeLeafTask, task);
    for (const char* defines : {"#define DEPTH_EQUAL\n", "#define DEPTH_PREPASS\n", "#define IMPOSTOR_BAKE\n"}) {
      prefetchShader(defines, codeStemFS, frag);
      prefetchShader(defines, codeLeafFS, frag);
    }
    prefetchShader("#define COARSE\n", codeImpostorFS, frag);
    prefetchShader("#define SHADOW_PASS\n", codeImpostorFS, frag);
    prefetchShader("#define BLADES\n", codeAirplaneVS, vert);
    prefetchShader("#define BLADES\n", codeAirplaneFS, frag);
  }

  loadingStage("Generating the terrain");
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
      loadingStep(0.04f);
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

    loadingStep(0.2f);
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

    loadingStep(0.15f);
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

  loadingStage("Growing the trees");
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
  // the crowns as ellipsoids around their leaves, for the sky visibility probes (see ForestProto::crown)
  vec4 protoCrown[kNumForestProtos] = {}, protoCrownExt[kNumForestProtos] = {};
  std::vector<vec4> fieldCrowns; // the field trees': two per tree (see codeSkyProbeCompute)
  {
    std::mt19937 treeRng(123);
    UniformFloat dist01{0.0f, 1.0f};
    UniformFloat distTree{-kFieldSize + 1.5f, kFieldSize - 1.5f};

    Species species[Species_Count];
    for (int i = 0; i != Species_Count; i++)
      species[i] = makeSpecies(SpeciesId(i));
    const float speciesWeights[Species_Count] = {0.25f, 0.2f, 0.2f, 0.2f, 0.15f};

    // place trees with minimum spacing, keeping a clearing in front of the initial camera; none on the footpaths
    auto attribAt = [&attribNear](float x, float z) {
      const float texel = 2.0f * kWorldHalf / kHeightmapSize;
      const size_t ix = std::clamp(int((x + kWorldHalf) / texel), 0, (int)kHeightmapSize - 1);
      const size_t iz = std::clamp(int((z + kWorldHalf) / texel), 0, (int)kHeightmapSize - 1);
      const uint8_t* a = &attribNear[(iz * kHeightmapSize + ix) * 4];
      return vec4(a[0], a[1], a[2], a[3]) / 255.0f;
    };
    std::vector<vec3> positions;
    for (int attempt = 0; positions.size() < kNumTrees && attempt < 100000; attempt++) {
      const vec3 candidate(distTree(treeRng), 0.0f, distTree(treeRng));
      if (glm::length(vec2(candidate.x, candidate.z - 3.0f)) < 6.5f)
        continue;
      if (onFootpathCPU(vec2(candidate.x, candidate.z), attribAt(candidate.x, candidate.z)))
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
    // each tree's elements, for its crown's occlusion (see computeCanopyAO()): all at once, once all the trees are grown
    struct Canopy {
      size_t segStart[kMaxStemLevels];
      size_t segEnd[kMaxStemLevels];
      size_t leafStart, leafEnd;
      int proto; // (-1: a field tree)
    };
    std::vector<Canopy> canopies;
    // the ellipsoid around the leaves from leafStart on (center, horizontal radius; vertical radius, mean extinction: G = 0.5
    // over the leaves' area, one side, in its volume; the trunk's radius, the first segment's)
    auto crownOf = [&treeLeaves, &segmentsByLevel](size_t trunkSeg, size_t leafStart, vec4& crown, vec4& ext) {
      vec3 lo(FLT_MAX), hi(-FLT_MAX);
      float area = 0.0f;
      for (size_t i = leafStart; i < treeLeaves.size(); i++) {
        lo = glm::min(lo, treeLeaves[i].pos - treeLeaves[i].size);
        hi = glm::max(hi, treeLeaves[i].pos + treeLeaves[i].size);
        area += 0.4f * treeLeaves[i].size * treeLeaves[i].size; // (see computeCanopyAO())
      }
      if (leafStart >= treeLeaves.size()) {
        crown = ext = vec4(0.0f);
        return;
      }
      const float rh = 0.5f * std::max(hi.x - lo.x, hi.z - lo.z), rv = 0.5f * (hi.y - lo.y);
      crown = vec4(0.5f * (lo + hi), rh);
      const float trunk = trunkSeg < segmentsByLevel[0].size() ? segmentsByLevel[0][trunkSeg].r0 : 0.0f;
      ext = vec4(rv, 0.5f * area / (4.0f / 3.0f * glm::pi<float>() * rh * rh * std::max(rv, 0.1f)), trunk, 0.0f);
    };
    auto canopyOf = [&](const size_t (&segStart)[kMaxStemLevels], size_t leafStart, int proto) {
      Canopy c = {.leafStart = leafStart, .leafEnd = treeLeaves.size(), .proto = proto};
      for (uint32_t l = 0; l != kMaxStemLevels; l++) {
        c.segStart[l] = segStart[l];
        c.segEnd[l] = segmentsByLevel[l].size();
      }
      return c;
    };
    for (uint32_t t = 0; t != positions.size(); t++) {
      loadingStep(0.01f);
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
      canopies.push_back(canopyOf(segStart, leafStart, -1));
      vec4 crown, crownExt;
      crownOf(segStart[0], leafStart, crown, crownExt);
      crownExt.w = glm::uintBitsToFloat(glm::packHalf2x16(vec2(base.x, base.z) - vec2(crown.x, crown.z)));
      fieldCrowns.push_back(crown);
      fieldCrowns.push_back(crownExt);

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
      const bool giant = p >= kNumForestProtos - kNumGiants;
      // larger leaves than the field trees' (to fill the taller crowns), but not much: more of them instead (an oak's are
      // ~19 cm, a maple's ~23 cm here; real ones are 10-15 cm). The giants keep theirs (see makeGiant())
      Species oldLeaves = sp;
      oldLeaves.leafScale *= 1.9f;
      sp.leafScale *= giant ? 1.9f : 1.45f;
      if (!giant)
        sp.leavesPerStem = int(float(sp.leavesPerStem) * 1.6f + 0.5f);
      if (giant)
        sp = makeGiant(sp, p - (kNumForestProtos - kNumGiants));

      size_t segStart[kMaxStemLevels];
      for (uint32_t l = 0; l != kMaxStemLevels; l++)
        segStart[l] = segmentsByLevel[l].size();
      const size_t leafStart = treeLeaves.size();

      // the leaves draw from the same numbers as the branches: these trees grow from a copy of them, and a throwaway tree
      // with the old leaves draws them as before, so the giants after them keep their shapes
      std::mt19937 protoRng = treeRng;
      TreeBuilder builder(sp, (uint32_t)treeInfos.size(), giant ? treeRng : protoRng, segmentsByLevel, treeLeaves);
      const float height = builder.build(vec3(0.0f));
      if (!giant) {
        std::vector<TreeSegment> scratchSegments[kMaxStemLevels];
        std::vector<TreeLeaf> scratchLeaves;
        TreeBuilder(oldLeaves, (uint32_t)treeInfos.size(), treeRng, scratchSegments, scratchLeaves).build(vec3(0.0f));
      }
      canopies.push_back(canopyOf(segStart, leafStart, int(p)));
      loadingStep(giant ? 0.06f : 0.01f);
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
      crownOf(segStart[0], leafStart, protoCrown[p], protoCrownExt[p]);
      protoLeafFirst[p] = (uint32_t)leafStart;
      protoLeafCount[p] = uint32_t(treeLeaves.size() - leafStart);
    }

    // the crowns' occlusion: the trees in parallel, each one's directions in parallel (the arrays grow no more)
    {
      // (a task each, the largest first)
      std::sort(canopies.begin(), canopies.end(), [](const Canopy& x, const Canopy& y) {
        return x.leafEnd - x.leafStart > y.leafEnd - y.leafStart;
      });
      tf::Taskflow taskflow;
      for (const Canopy& c : canopies)
        taskflow.emplace([&]() {
          const float extinction = computeCanopyAO(segmentsByLevel, c.segStart, c.segEnd, treeLeaves, c.leafStart, c.leafEnd);
          if (c.proto >= 0)
            protoExtinction[c.proto] = extinction;
        });
      loaderExecutor().run(taskflow).wait();
      loadingStep(0.35f);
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

  lvk::Holder<lvk::BufferHandle> bufSegmentChains =
      createDeviceBuffer(treeSegments.size() * sizeof(SegmentChain) * kAnimSlots, nullptr, "Buffer: tree segment chains");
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

  // the rock detail texture (see codeDetailTextureCompute): its first level computed, the others filtered from it
  constexpr uint32_t kDetailTextureSize = 1024;
  lvk::Holder<lvk::TextureHandle> detailTexture = ctx->createTexture({
      .format = lvk::Format_RGBA_UN8,
      .dimensions = {kDetailTextureSize, kDetailTextureSize},
      .usage = lvk::TextureUsageBits_Sampled,
      .numMipLevels = lvk::calcNumMipLevels(kDetailTextureSize, kDetailTextureSize),
      .debugName = "Texture: rock detail",
  });
  lvk::Holder<lvk::SamplerHandle> detailSampler =
      ctx->createSampler({.mipMap = lvk::SamplerMip_Linear, .maxAnisotropic = 8, .debugName = "Sampler: rock detail"});
  {
    const ComputeProgram program = createComputeProgram(codeDetailTextureCompute, "Pipeline: rock detail");
    lvk::Holder<lvk::TextureHandle> level =
        createStorageTexture({kDetailTextureSize, kDetailTextureSize}, lvk::Format_RGBA_UN8, "Texture: rock detail level 0");
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    buffer.cmdBindComputePipeline(program.pipeline);
    const struct {
      uint32_t texOut, size;
    } pc = {level.index(), kDetailTextureSize};
    buffer.cmdPushConstants(pc);
    lvk::TextureHandle images[] = {level};
    buffer.cmdDispatch(numGroups(kDetailTextureSize, kDetailTextureSize, 16), {.storageImages = images});
    buffer.cmdCopyImage(level, detailTexture, {kDetailTextureSize, kDetailTextureSize, 1});
    buffer.cmdGenerateMipmap(detailTexture);
    ctx->wait(ctx->submit(buffer));
  }

  // the meadow's canopy from above (see codeCanopyTextureCompute): as the rock detail
  constexpr uint32_t kCanopyTextureSize = 1024;
  lvk::Holder<lvk::TextureHandle> canopyTexture = ctx->createTexture({
      .format = lvk::Format_RGBA_UN8,
      .dimensions = {kCanopyTextureSize, kCanopyTextureSize},
      .usage = lvk::TextureUsageBits_Sampled,
      .numMipLevels = lvk::calcNumMipLevels(kCanopyTextureSize, kCanopyTextureSize),
      .debugName = "Texture: canopy",
  });
  {
    const ComputeProgram program = createComputeProgram(codeCanopyTextureCompute, "Pipeline: canopy");
    lvk::Holder<lvk::TextureHandle> level =
        createStorageTexture({kCanopyTextureSize, kCanopyTextureSize}, lvk::Format_RGBA_UN8, "Texture: canopy level 0");
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    buffer.cmdBindComputePipeline(program.pipeline);
    const struct {
      uint32_t texOut, size;
    } pc = {level.index(), kCanopyTextureSize};
    buffer.cmdPushConstants(pc);
    lvk::TextureHandle images[] = {level};
    buffer.cmdDispatch(numGroups(kCanopyTextureSize, kCanopyTextureSize, 16), {.storageImages = images});
    buffer.cmdCopyImage(level, canopyTexture, {kCanopyTextureSize, kCanopyTextureSize, 1});
    buffer.cmdGenerateMipmap(canopyTexture);
    ctx->wait(ctx->submit(buffer));
  }

  lvk::Holder<lvk::BufferHandle> bufLeafClusters =
      createDeviceBuffer(leafClusters.size() * sizeof(LeafCluster), leafClusters.data(), "Buffer: leaf clusters");

  loadingStage("Planting the forest");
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
        .crown = protoCrown[p],
        .crownExt = protoCrownExt[p],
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
  lvk::Holder<lvk::TextureHandle> shadowMapWalls = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_F32,
      .dimensions = {kShadowMapWallSize, kShadowMapWallSize},
      .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
      .debugName = "Texture: shadow map (dry-stone walls)",
  });
  // the far cascade's impostors, cached: they stand still, so they are drawn again only when the sun, the forest or its
  // impostors change, or when the far box has to move (see the shadow pass); every frame starts from a copy of them
  // Two of them: when the box moves, the next one is drawn over kFarCacheSlices frames (a part of its trees in each),
  // while the shadows still come from the current one
  lvk::Holder<lvk::TextureHandle> shadowMapFarCaches[2];
  for (uint32_t i = 0; i != 2; i++)
    shadowMapFarCaches[i] = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_Z_F32,
        .dimensions = {kShadowMapFarSize, kShadowMapFarSize},
        .usage = lvk::TextureUsageBits_Attachment,
        .debugName = i ? "Texture: shadow map (far cascade, cached impostors 1)" : "Texture: shadow map (far cascade, cached impostors 0)",
    });
  struct {
    uint32_t front = 0; // the cache the shadows come from (shadowMapFarCaches)
    int32_t slice = -1; // the slice of the next cache drawn this frame, -1: none
    glm::dvec3 nextCenter = {}; // of the next cache's box
    bool valid = false;
    bool dirty = true; // an impostor was baked again
    glm::dvec3 center = {}; // of the box, in light space
    vec3 lightDir = {};
    float halfSize = 0.0f;
    std::array<float, 7> settings = {}; // what else the impostors drawn depend on
  } farShadowCache;
  // the dry-stone walls' cascade, cached too: they stand still (see the shadow pass)
  struct {
    bool valid = false;
    bool walls = false; // drawn (see drawWalls)
    glm::dvec3 center = {}; // of the box, in light space
    vec3 lightDir = {};
  } wallShadowCache;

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
  lvk::Holder<lvk::BufferHandle> bufPerFrameShadowFarNext = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(PerFrame),
      .debugName = "Buffer: per frame (far shadow cascade, the next cache)",
  });
  lvk::Holder<lvk::BufferHandle> bufPerFrameShadowWalls = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(PerFrame),
      .debugName = "Buffer: per frame (walls' shadow cascade)",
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

  loadingStage("Compiling the shaders");
  // Shader modules
  lvk::Holder<lvk::ShaderModuleHandle> smTerrainVert = createShader(codeTerrainVS, lvk::Stage_Vert, "Shader Module: terrain (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smTerrainFrag = createShader(codeTerrainFS, lvk::Stage_Frag, "Shader Module: terrain (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smFullscreenVert = createShader(codeFullscreenVS, lvk::Stage_Vert, "Shader Module: fullscreen (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> smSkyFrag = createShader(codeSkyFS, lvk::Stage_Frag, "Shader Module: sky (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smPostFrag = createShader(codePostFS, lvk::Stage_Frag, "Shader Module: post (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassTask =
      createShaderVariant(kGrassMeshMain, codeGrassTask, lvk::Stage_Task, "Shader Module: grass (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassMesh =
      createShaderVariant(kGrassMeshMain, codeGrassMesh, lvk::Stage_Mesh, "Shader Module: grass (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassTaskDepth =
      createShaderVariant(kGrassMeshDepth, codeGrassTask, lvk::Stage_Task, "Shader Module: grass depth (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassMeshDepth =
      createShaderVariant(kGrassMeshDepth, codeGrassMesh, lvk::Stage_Mesh, "Shader Module: grass depth (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassTaskNear =
      createShaderVariant(kGrassMeshNear, codeGrassTask, lvk::Stage_Task, "Shader Module: grass near (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassMeshNear =
      createShaderVariant(kGrassMeshNear, codeGrassMesh, lvk::Stage_Mesh, "Shader Module: grass near (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassMeshNearDepth =
      createShaderVariant(kGrassMeshNearDepth, codeGrassMesh, lvk::Stage_Mesh, "Shader Module: grass near depth (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassFrag = createShader(codeGrassFS, lvk::Stage_Frag, "Shader Module: grass (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smDepthOnlyFrag = createShader(codeDepthOnlyFS, lvk::Stage_Frag, "Shader Module: depth only (frag)");
  lvk::Holder<lvk::ShaderModuleHandle> smGrassDepthFrag =
      createShader(codeGrassDepthFS, lvk::Stage_Frag, "Shader Module: grass depth (frag)");
  // the dry-stone walls (see codeWallCommon)
  lvk::Holder<lvk::ShaderModuleHandle> smWallTask = createShader(codeWallTask, lvk::Stage_Task, "Shader Module: wall (task)");
  lvk::Holder<lvk::ShaderModuleHandle> smWallMesh = createShader(codeWallMesh, lvk::Stage_Mesh, "Shader Module: wall (mesh)");
  lvk::Holder<lvk::ShaderModuleHandle> smWallMeshDepth =
      createShaderVariant("#define GRASS_DEPTH_ONLY\n", codeWallMesh, lvk::Stage_Mesh, "Shader Module: wall depth (mesh)");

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
  // a slowly moving sun (a fly-by's sunset) redraws them a band of rows a frame (all at once they take ~15 ms): towards
  // terrainShadowNext, band terrainShadowBand of kTerrainShadowBands next (-1: none under way)
  constexpr uint32_t kTerrainShadowBands = 16;
  vec3 terrainShadowNext(0.0f);
  int terrainShadowBand = -1;
  bool skyVisibilityReady = false;
  const ComputeProgram pipelineBloom = createComputeProgram(codeBloomCompute, "Pipeline: bloom");
  const ComputeProgram pipelineExposure = createComputeProgram(codeExposureCompute, "Pipeline: exposure");
  // the sky light and the exposure
  const vec4 initialSkyLight[10] = {{}, {}, {}, {}, {}, {}, {}, {}, {}, vec4(6.0f, 0.0f, 0.0f, 0.0f)};
  lvk::Holder<lvk::BufferHandle> bufSkyLight = createDeviceBuffer(sizeof(initialSkyLight), initialSkyLight, "Buffer: sky light");
  bool exposureReset = true;

  loadingStage("Generating the clouds");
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

  loadingStage("Compiling the shaders");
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
  lvk::Holder<lvk::RenderPipelineHandle> pipelineGrassNear = ctx->createRenderPipeline({
      .smTask = smGrassTaskNear,
      .smMesh = smGrassMeshNear,
      .smFrag = smGrassFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: grass near",
  });

  // the dry-stone walls: shaded as the grass's rocks are
  lvk::Holder<lvk::RenderPipelineHandle> pipelineWall = ctx->createRenderPipeline({
      .smTask = smWallTask,
      .smMesh = smWallMesh,
      .smFrag = smGrassFrag,
      .color = {{.format = kHDRFormat}},
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: wall",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthWall = ctx->createRenderPipeline({
      .smTask = smWallTask,
      .smMesh = smWallMeshDepth,
      .smFrag = smGrassDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: depth prepass wall",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowWall = ctx->createRenderPipeline({
      .smTask = smWallTask,
      .smMesh = smWallMeshDepth,
      .smFrag = smGrassDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow wall",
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
      .smFrag = smGrassDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow grass",
  });
  // (the near band's blades cast their shadows with the segments they are drawn with: they shadow themselves)
  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadowGrassNear = ctx->createRenderPipeline({
      .smTask = smGrassTaskNear,
      .smMesh = smGrassMeshNearDepth,
      .smFrag = smGrassDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow grass near",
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
      .smFrag = smGrassDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: depth prepass grass",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepthGrassNear = ctx->createRenderPipeline({
      .smTask = smGrassTaskNear,
      .smMesh = smGrassMeshNearDepth,
      .smFrag = smGrassDepthFrag,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .samplesCount = kMSAASamples,
      .debugName = "Pipeline: depth prepass grass near",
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
  // the sky visibility probes (see codeSkyProbeCompute): the crowns around, their extinction, the visibility
  const ComputeProgram pipelineProbeCrowns =
      createComputeProgram(codeSkyProbeCompute, "Pipeline: sky probe crowns", "#define PROBE_CROWNS\n");
  const ComputeProgram pipelineProbeDensity =
      createComputeProgram(codeSkyProbeCompute, "Pipeline: sky probe density", "#define PROBE_DENSITY\n");
  const ComputeProgram pipelineProbeTrace =
      createComputeProgram(codeSkyProbeCompute, "Pipeline: sky probe trace", "#define PROBE_TRACE\n");
  lvk::Holder<lvk::TextureHandle> texProbeDensity =
      createStorageTexture({kProbeGrid, kProbeGrid, kProbeLevels}, lvk::Format_R_F16, "Texture: sky probe density");
  lvk::Holder<lvk::TextureHandle> texProbeVis =
      createStorageTexture({kProbeGrid, kProbeGrid, kProbeLevels}, lvk::Format_RGBA_F16, "Texture: sky probes");
  lvk::Holder<lvk::SamplerHandle> probeSampler = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Repeat, // (the grid scrolls: a world column is the same texel, see codeSkyProbeCompute)
      .wrapV = lvk::SamplerWrap_Repeat,
      .wrapW = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: sky probes",
  });
  lvk::Holder<lvk::BufferHandle> bufProbeCrowns =
      createDeviceBuffer(16 + 32 * kProbeMaxCrowns, nullptr, "Buffer: sky probe crowns");
  lvk::Holder<lvk::BufferHandle> bufFieldCrowns =
      createDeviceBuffer(fieldCrowns.size() * sizeof(vec4), fieldCrowns.data(), "Buffer: field tree crowns");
  bool skyProbesEnabled = true;
  // the probes drawn: the world column of their grid's corner, the forest's density (none yet: all redrawn)
  bool probesDrawn = false;
  glm::ivec2 probeGridDrawn(0);
  float probeDensityDrawn = -1.0f;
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
  float grassFarBlades = 0.7f; // the fraction of the blades per pixel from 100 m on (see grassKeep())
  float grassRange = 600.0f;
  float grassShadowRange = 60.0f; // no grass in the shadow map beyond it (fading out from half of it)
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
  UniformFloat uniform01{0.0f, 1.0f};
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
#if defined(GRASS_NVPERF)
  std::unique_ptr<NvPerfCapture> nvperf;
  if (nvperfDir) {
    nvperf = std::make_unique<NvPerfCapture>();
    nvperf->triggerFrame = nvperfFrame;
    if (!nvperf->init(ctx, nvperfDir)) {
      LLOGW("Nsight Perf: the report generator cannot be initialized\n");
      nvperf.reset();
    }
  }
#endif // GRASS_NVPERF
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
    float sunElevation; // at the start; the sun stays put during a shot (a moving sun marches the terrain shadows every
                        // frame) unless it sets (sunSet)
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
    float sunSet = 0.0f; // degrees the sun sinks over the shot (as fast all along)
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
    // the lone tree: on the hill behind the summit, the old tree against an ocean of mountain ridges while the sun sinks
    // behind them; a slow push in from down the slope, drifting aside, the light shafts slanting through its crown
    {
      const float heading = glm::radians(-177.5f), pitch = glm::radians(4.7f);
      const vec3 dir(sinf(heading) * cosf(pitch), sinf(pitch), cosf(heading) * cosf(pitch));
      const vec3 fwd = glm::normalize(vec3(dir.x, 0.0f, dir.z)), right(-fwd.z, 0.0f, fwd.x);
      const vec3 b(1761.0f, 1271.0f, 5242.0f), a = b - fwd * 9.0f - right * 4.0f - vec3(0.0f, 1.0f, 0.0f);
      shot({.name = "Lone Tree", .duration = 18.0f, .fov = {46.0f, 44.0f}, .sunElevation = 3.5f, .sunAzimuth = -179.0f,
            .season = {2.0f, 2.0f}, .clouds = {0.4f, 0.4f}, .haze = 6.0f, .wind = 0.4f, .ev = 0.2f, .clearance = 3.0f,
            .mist = 0.0006f, .sunSet = 4.5f},
           line(a, b), line(a + dir * 3000.0f, b + dir * 3000.0f));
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
          // the fly-by: a large amber button, seen at once
          ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.0f);
          ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ImGui::GetFontSize(), 0.6f * ImGui::GetFontSize()));
          ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(1.00f, 0.72f, 0.15f, 0.95f));
          ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(1.00f, 0.82f, 0.35f, 1.00f));
          ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.95f, 0.60f, 0.08f, 1.00f));
          ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.08f, 0.05f, 0.02f, 1.00f));
          ImGui::SetWindowFontScale(1.4f);
          if (ImGui::Button("Play the Fly-by (F)"))
            startFlyby(0.0f);
          ImGui::SetWindowFontScale(1.0f);
          ImGui::PopStyleColor(4);
          ImGui::PopStyleVar(2);
          ImGui::Text("Camera");
          if (ImGui::Button("Record AVI (R)")) // an uncompressed AVI at 30 fps, without the UI; R again stops it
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
          ImGui::Checkbox("Sky Probes (the crowns' shade)", &skyProbesEnabled);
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
          ImGui::SliderFloat("Far Blades (100 m)", &grassFarBlades, 0.25f, 1.0f, "%.2f");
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

  loadingStage(pipelineCache.empty() ? "Compiling the pipelines (the first run only)" : "Baking the impostors");
  for (const auto& job : shaderJobs) { // (the unused ones too)
    job.second->done.wait();
    ctx->freeSPIRV(job.second->spirv);
  }
  LLOGL("Loading: %.2f s until the first frame; %u of %u shader modules compiled ahead\n", glfwGetTime(), numPrefetched, numModules);
  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    LVK_PROFILER_FUNCTION();
#if defined(GRASS_NVPERF)
    if (nvperf) {
      nvperf->frameStart();
      if (nvperf->collecting)
        deltaSeconds = 0.0f; // every replay renders the same frame
    }
#endif // GRASS_NVPERF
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
      sunElevation = shot.sunElevation - shot.sunSet * x;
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
    // its impostors are cached: the box stays where they were drawn until it is 3% of its size away from where it would be
    // (walking: every few seconds; at the far edge of the box the shadows end up to 16 m sooner or later). Then the next
    // cache is drawn around where it would be, a slice of it per frame (see shadowMapFarCaches), and takes over when done.
    // A new sun, box size or first frame: all of it at once
    const glm::dvec3 farCenter = shadowBoxCenter(farHalf, kShadowMapFarSize);
    const bool farShadowMoved = !farShadowCache.valid || farShadowCache.lightDir != lightDir || farShadowCache.halfSize != farHalf ||
                                (noShadowCache && farCenter != farShadowCache.center);
    if (farShadowMoved) {
      farShadowCache.center = farCenter;
      farShadowCache.lightDir = lightDir;
      farShadowCache.halfSize = farHalf;
      farShadowCache.slice = -1;
    } else if (farShadowCache.slice >= 0) {
      farShadowCache.slice++;
    } else if (glm::length(glm::dvec2(farCenter - farShadowCache.center)) > 0.03 * farHalf) {
      farShadowCache.slice = 0;
      farShadowCache.nextCenter = farCenter;
    }
    // the next cache's last slice: it takes over in this frame
    const bool farCacheSwap = farShadowCache.slice == int32_t(kFarCacheSlices) - 1;
    const glm::dvec3 farShownCenter = farCacheSwap ? farShadowCache.nextCenter : farShadowCache.center;
    const mat4 lightViewRelFar = shadowBoxView(farShownCenter);
    const mat4 lightViewRelFarNext = shadowBoxView(farShadowCache.nextCenter);
    // the fade box: where the box would be now, relative to the map (in its coordinates)
    const glm::dvec3 farFadeDelta = (farCenter - farShownCenter) / (2.0 * farHalf);
    const mat4 lightProjFar = shadowProj(farHalf);
    const glm::dmat4 nearToFar =
        glm::dmat4(scaleBias * lightProjFar * lightViewRelFar) * glm::inverse(glm::dmat4(scaleBias * lightProj * lightViewRel));
    const vec4 shadowFarScale(float(nearToFar[0][0]), float(nearToFar[1][1]), float(nearToFar[2][2]), 1.0f / (2.0f * kShadowDepth));
    const vec4 shadowFarOffset(float(nearToFar[3][0]), float(nearToFar[3][1]), float(nearToFar[3][2]), 0.0f);
    const glm::dmat4 nearToFarNext =
        glm::dmat4(scaleBias * lightProjFar * lightViewRelFarNext) * glm::inverse(glm::dmat4(scaleBias * lightProj * lightViewRel));
    // the dry-stone walls' cascade: their shadows past the near box, too small for the far one. Cached as the far one:
    // the box stays where they were drawn until it is 4% of its size away from where it would be
    const glm::dvec3 wallsCenter = shadowBoxCenter(kShadowWallHalf, kShadowMapWallSize);
    const double wallsDrift = glm::length(glm::dvec2(wallsCenter - wallShadowCache.center));
    const bool wallShadowMoved = !wallShadowCache.valid || wallShadowCache.lightDir != lightDir || wallShadowCache.walls != grassEnabled ||
                                 wallsDrift > (noShadowCache ? 0.0 : 0.04 * kShadowWallHalf);
    if (wallShadowMoved) {
      wallShadowCache.valid = true;
      wallShadowCache.walls = grassEnabled;
      wallShadowCache.center = wallsCenter;
      wallShadowCache.lightDir = lightDir;
    }
    const mat4 lightViewRelWalls = shadowBoxView(wallShadowCache.center);
    const mat4 lightProjWalls = shadowProj(kShadowWallHalf);
    const glm::dmat4 nearToWalls =
        glm::dmat4(scaleBias * lightProjWalls * lightViewRelWalls) * glm::inverse(glm::dmat4(scaleBias * lightProj * lightViewRel));

    // CDLOD node selection for the camera and the shadow map (same LOD ranges, so the terrain shadows itself correctly)
    quadtree.select(cameraPos, terrainLodBase, Frustum(viewProjRel), terrainNodes);
    quadtree.select(cameraPos, terrainLodBase, Frustum(lightProj * lightViewRel), terrainNodesShadow);

    // the sky visibility probes' grid around the camera (the world column of its corner), in steps; the regions of world
    // columns to redraw: those a step uncovered and kProbeMargin behind them, or all
    const int32_t probeStep = int32_t(kProbeStep / kProbeCell), probeGridSize = int32_t(kProbeGrid);
    const glm::ivec2 probeGrid =
        glm::ivec2(glm::floor(vec2(cameraPos.x, cameraPos.z) / kProbeStep)) * probeStep - probeGridSize / 2;
    glm::ivec4 probeRegions[2];
    uint32_t numProbeRegions = 0;
    const bool probesWanted = skyProbesEnabled && cameraPos.y - groundHeight(cameraPos.x, cameraPos.z) < kProbeMaxHeight;
    probesDrawn = probesDrawn && probesWanted && forestDensity == probeDensityDrawn;
    if (probesWanted && (!probesDrawn || probeGrid != probeGridDrawn)) {
      const glm::ivec2 d = probesDrawn ? probeGrid - probeGridDrawn : glm::ivec2(probeGridSize);
      // the columns along an axis the step uncovered (d of them), and kProbeMargin behind: the first, how many
      auto strip = [&](int32_t first, int32_t step) {
        return glm::ivec2(step > 0 ? first + probeGridSize - step - kProbeMargin : first, abs(step) + kProbeMargin);
      };
      if (std::max(abs(d.x), abs(d.y)) + kProbeMargin >= probeGridSize) {
        probeRegions[numProbeRegions++] = glm::ivec4(probeGrid, probeGridSize, probeGridSize);
      } else {
        if (d.x != 0) {
          const glm::ivec2 x = strip(probeGrid.x, d.x);
          probeRegions[numProbeRegions++] = glm::ivec4(x.x, probeGrid.y, x.y, probeGridSize);
        }
        if (d.y != 0) {
          const glm::ivec2 z = strip(probeGrid.y, d.y);
          probeRegions[numProbeRegions++] = glm::ivec4(probeGrid.x, z.x, probeGridSize, z.y);
        }
      }
      probesDrawn = true;
      probeGridDrawn = probeGrid;
      probeDensityDrawn = forestDensity;
    }
    const vec2 probeOrigin = vec2(probeGrid) * kProbeCell;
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
        .shadowWallScale = vec4(float(nearToWalls[0][0]), float(nearToWalls[1][1]), float(nearToWalls[2][2]), 0.0f),
        .shadowWallOffset = vec4(float(nearToWalls[3][0]), float(nearToWalls[3][1]), float(nearToWalls[3][2]), 0.0f),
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
        .texDetail = detailTexture.index(),
        .sampDetail = detailSampler.index(),
        .texCanopy = canopyTexture.index(),
        .texShadowWalls = shadowMapWalls.index(),
        .texProbeVis = probesWanted ? texProbeVis.index() : 0u,
        .sampProbe = probeSampler.index(),
        .probeOrigin = probeOrigin,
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
    const PerFrame perFrameShadowFarNext = perFrameFromLight(lightProjFar, lightViewRelFarNext, kShadowMapFarSize, -0.12f, mat4(0.0f));
    const PerFrame perFrameShadowWalls =
        perFrameFromLight(lightProjWalls, lightViewRelWalls, kShadowMapWallSize, perFrame.leafLodDist, mat4(0.0f));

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
#if defined(GRASS_NVPERF)
    if (nvperf)
      nvperf->beginCommands(buffer);
#endif // GRASS_NVPERF
    auto markPass = [&](const char* name) {
      if (profiling)
        profiler.mark(buffer, name);
#if defined(GRASS_NVPERF)
      if (nvperf)
        nvperf->mark(buffer, name);
#endif // GRASS_NVPERF
    };

    buffer.cmdUpdateBuffer(bufPerFrame, perFrame);
    buffer.cmdUpdateBuffer(bufPerFrameShadow, perFrameShadow);
    buffer.cmdUpdateBuffer(bufPerFrameShadowFar, perFrameShadowFar);
    buffer.cmdUpdateBuffer(bufPerFrameShadowFarNext, perFrameShadowFarNext);
    buffer.cmdUpdateBuffer(bufPerFrameShadowWalls, perFrameShadowWalls);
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
    // (blades and plants up to bladeRange, the rocks up to range)
    // band: the near tiles' blades (with pipelines of GRASS_NEAR), the mid range, the far tiles; 0 all of them
    auto drawGrass = [&](lvk::RenderPipelineHandle pipeline, lvk::BufferHandle perFrameBuffer, uint32_t pass, float range,
                         float bladeRange, uint32_t band) {
      if (!grassEnabled || range <= 0.0f)
        return;
      // the near and the mid bands: only the tiles around the camera that can be in them (their centers nearer than
      // kGrassFoldDist and grassLodDist), not all the tiles in range, each discarded by its task shader
      const float gridRange = std::min(range, band == 1 ? 6.0f : band == 2 ? grassLodDist : range);
      const uint32_t gridSize = 2 * uint32_t(ceilf(gridRange / grassTileSize)) + 1;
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
          .bladeRange = bladeRange,
          .farBlades = grassFarBlades,
          .band = band,
      };
      buffer.cmdBindRenderPipeline(pipeline);
      buffer.cmdPushConstants(pc);
      buffer.cmdDrawMeshTasks({(gridSize * gridSize + 31) / 32, 1, 1});
    };
    // the dry-stone walls around the fields (see codeWallCommon), within range of the camera
    auto drawWalls = [&](lvk::RenderPipelineHandle pipeline, lvk::BufferHandle perFrameBuffer) {
      if (!grassEnabled)
        return;
      const float range = 1500.0f;
      const uint32_t gridSize = 2 * uint32_t(ceilf(range / kFieldCell)) + 1;
      const struct {
        uint64_t perFrame;
        glm::ivec2 cellOrigin;
        uint32_t gridSize;
        float range;
        float pixelAngle;
      } pc = {
          .perFrame = ctx->gpuAddress(perFrameBuffer),
          .cellOrigin = glm::ivec2(glm::floor(vec2(cameraPos.x, cameraPos.z) / kFieldCell)) - glm::ivec2(gridSize / 2),
          .gridSize = gridSize,
          .range = range,
          .pixelAngle = 2.0f / (projMatrix[1][1] * float(height)),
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

    // 2. Compute pass: hierarchical tree animation (each segment bent with its ancestors), for all animation slots, and the
    // poses of the variants; the pose after them stays zero (the rest pose)
    if (!animRestCleared) {
      buffer.cmdFillBuffer(bufSegmentPoses, sizeof(SegmentPose) * totalSegments * kAnimVariants, sizeof(SegmentPose) * totalSegments, 0);
      animRestCleared = true;
    }
    {
      buffer.cmdBindComputePipeline(pipelineTreeAnim);
      // the levels 0-1, 2 and 3 in turn: the children of a dispatch start from its segments' chains (see codeTreeAnimCompute)
      const uint32_t ranges[][2] = {{0, animLevelFirst[2]}, {animLevelFirst[2], animLevelFirst[3]}, {animLevelFirst[3], totalSegments}};
      for (const uint32_t* range : ranges) {
        const uint32_t count = range[1] - range[0];
        const struct {
          uint64_t perFrame;
          uint64_t segs;
          uint64_t chains;
          uint64_t poses;
          uint32_t numSegments;
          float treeWind;
          uint32_t first, count;
        } pc = {
            .perFrame = ctx->gpuAddress(bufPerFrame),
            .segs = ctx->gpuAddress(bufTreeSegments),
            .chains = ctx->gpuAddress(bufSegmentChains),
            .poses = ctx->gpuAddress(bufSegmentPoses),
            .numSegments = totalSegments,
            .treeWind = treeWind * (1.0f + 1.5f * gusts),
            .first = range[0],
            .count = count,
        };
        if (count == 0)
          continue;
        buffer.cmdPushConstants(pc);
        // (the previous frame's trees have read it)
        buffer.cmdDispatch({(count + 63) / 64, 1, 1},
                           {.sampledImages = {lvk::TextureHandle(windTexture)},
                            .buffers = {lvk::BufferHandle(bufSegmentChains), lvk::BufferHandle(bufSegmentPoses)},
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
    // the far cascade's box in the forest scattering: the shown one redrawn at once, or the next cache's (see farCacheSwap)
    auto farCasterBox = [&](bool all) {
      return all ? vec4(shadowFarScale.x, shadowFarScale.y, shadowFarOffset.x, shadowFarOffset.y)
                 : vec4(float(nearToFarNext[0][0]), float(nearToFarNext[1][1]), float(nearToFarNext[3][0]), float(nearToFarNext[3][1]));
    };

    // (an impostor baked again in this frame: in the next one)
    const bool farCacheAll = farShadowMoved || farShadowCache.dirty || farShadowSettings != farShadowCache.settings;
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
        vec4 farBox;
        glm::ivec2 cellOrigin;
        uint32_t gridSize;
        float density;
        float leafLodDist;
        float nearRange, fadeBand, farRange, shadowSwitch, blockPad;
        uint32_t farCasters;
        uint32_t farSlice, farSlices;
      } forestPC = {
          .perFrame = ctx->gpuAddress(bufPerFrame),
          .inst = ctx->gpuAddress(bufTreeInstances),
          .counters = ctx->gpuAddress(bufForestCounters),
          .protos = ctx->gpuAddress(bufForestProtos),
          .occlusion = ctx->gpuAddress(bufOcclusion),
          .heights = ctx->gpuAddress(bufHeightBounds),
          .farBox = farCasterBox(farCacheAll),
          .cellOrigin = glm::ivec2(glm::floor(vec2(cameraPos.x, cameraPos.z) / kForestCell)) - glm::ivec2(gridSize / 2),
          .gridSize = gridSize,
          .density = forestDensity,
          .leafLodDist = L,
          .nearRange = forestNearRange,
          .fadeBand = forestFadeBand,
          .farRange = forestFarRange,
          .shadowSwitch = std::min(forestNearRange, shadowDistance) - 0.5f * forestFadeBand,
          .blockPad = forestBlockPad,
          .farCasters = farCacheAll || farShadowCache.slice >= 0 ? 1u : 0u,
          .farSlice = farCacheAll ? 0u : uint32_t(std::max(farShadowCache.slice, 0)),
          .farSlices = farCacheAll ? 1u : kFarCacheSlices,
      };
      // the sky visibility probes: the regions of their grid to redraw (see probeRegions); the crowns around all of it first
      if (numProbeRegions) {
        const float pad = 24.0f; // (the widest crowns reach this far from their cells)
        const glm::ivec2 cell0 = glm::ivec2(glm::floor((probeOrigin - pad) / kForestCell));
        const uint32_t cells = uint32_t(ceilf((kProbeCell * kProbeGrid + 2.0f * pad) / kForestCell)) + 1;
        struct {
          uint64_t perFrame, protos, crowns, fieldCrowns;
          vec2 origin;
          glm::ivec2 cellOrigin;
          glm::ivec4 region;
          uint32_t cells;
          float density;
          uint32_t texDensity, texVis, samp, fieldCount;
        } probePC = {
            .perFrame = ctx->gpuAddress(bufPerFrame),
            .protos = ctx->gpuAddress(bufForestProtos),
            .crowns = ctx->gpuAddress(bufProbeCrowns),
            .fieldCrowns = ctx->gpuAddress(bufFieldCrowns),
            .origin = probeOrigin,
            .cellOrigin = cell0,
            .region = probeRegions[0],
            .cells = cells,
            .density = forestDensity,
            .texDensity = texProbeDensity.index(),
            .texVis = texProbeVis.index(),
            .samp = probeSampler.index(),
            .fieldCount = uint32_t(fieldCrowns.size() / 2),
        };
        lvk::BufferHandle probeBuffers[] = {bufProbeCrowns, bufPerFrame, bufFieldCrowns};
        buffer.cmdFillBuffer(bufProbeCrowns, 0, 16, 0);
        buffer.cmdBindComputePipeline(pipelineProbeCrowns);
        buffer.cmdPushConstants(probePC);
        buffer.cmdDispatch(numGroups(cells, cells, 8),
                           {.sampledImages = terrainTextures,
                            .buffers = probeBuffers,
                            .buffersSrcStages = lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_Transfer});
        buffer.cmdBindComputePipeline(pipelineProbeDensity);
        for (uint32_t r = 0; r != numProbeRegions; r++) {
          probePC.region = probeRegions[r];
          buffer.cmdPushConstants(probePC);
          buffer.cmdDispatch({uint32_t(probeRegions[r].z) / 8, uint32_t(probeRegions[r].w) / 8, 1},
                             {.storageImages = {texProbeDensity}, .buffers = probeBuffers});
        }
        lvk::TextureHandle probeSampled[] = {texProbeDensity, texHeight, texHeightFar};
        buffer.cmdBindComputePipeline(pipelineProbeTrace);
        for (uint32_t r = 0; r != numProbeRegions; r++) {
          probePC.region = probeRegions[r];
          buffer.cmdPushConstants(probePC);
          buffer.cmdDispatch({uint32_t(probeRegions[r].z) / 4, uint32_t(probeRegions[r].w) / 4, kProbeLevels / 4},
                             {.sampledImages = probeSampled, .storageImages = {texProbeVis}});
        }
        markPass("Sky probes");
      }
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

    // 3a. Light on the landscape: the sky visibility once, the terrain shadows whenever the sun moves: a sun that drifts
    // (less than half a degree from them) a band a frame, one that jumps all at once (band kTerrainShadowBands)
    {
      const float kDrift = cosf(glm::radians(0.5f));
      if (terrainShadowBand < 0 && terrainShadowSun != lightDir) {
        terrainShadowNext = lightDir;
        terrainShadowBand = glm::dot(terrainShadowSun, lightDir) > kDrift ? 0 : (int)kTerrainShadowBands;
      } else if (terrainShadowBand >= 0 && glm::dot(terrainShadowNext, lightDir) < kDrift) {
        terrainShadowNext = lightDir;
        terrainShadowBand = (int)kTerrainShadowBands;
      }
    }
    if (!skyVisibilityReady || terrainShadowBand >= 0) {
      const vec3 sun = terrainShadowNext;
      const vec2 sunH = glm::length(vec2(sun.x, sun.z)) > 1e-4f ? glm::normalize(vec2(sun.x, sun.z)) : vec2(1.0f, 0.0f);
      const float tanElevation = sun.y / std::max(glm::length(vec2(sun.x, sun.z)), 1e-4f);
      struct {
        vec4 sun;
        uint32_t texHeight, texHeightFar, samp, texOut, size;
        float extent;
        uint32_t firstRow;
      } pc = {
          .sun = vec4(sunH, tanElevation, terrainMaxHeight),
          .texHeight = texHeight.index(),
          .texHeightFar = texHeightFar.index(),
          .samp = terrainSampler.index(),
      };
      lvk::TextureHandle heights[] = {texHeight, texHeightFar};
      auto dispatch = [&](lvk::TextureHandle out, uint32_t size, float extent, uint32_t firstRow = 0, uint32_t rows = 0) {
        pc.texOut = out.index();
        pc.size = size;
        pc.extent = extent;
        pc.firstRow = firstRow;
        buffer.cmdPushConstants(pc);
        buffer.cmdDispatch(numGroups(size, rows ? rows : size, 16), {.sampledImages = heights, .storageImages = {out}});
      };
      if (!skyVisibilityReady) {
        buffer.cmdBindComputePipeline(pipelineSkyVisibility);
        dispatch(texSkyVisibility, kTerrainLightSize, kWorldHalf);
        dispatch(texSkyVisibilityFar, kTerrainLightSizeFar, kFarHalf);
        skyVisibilityReady = true;
      }
      if (terrainShadowBand >= 0) {
        const bool all = terrainShadowBand == (int)kTerrainShadowBands;
        const uint32_t first = all ? 0 : terrainShadowBand, count = all ? kTerrainShadowBands : 1;
        auto rows = [&](lvk::TextureHandle out, uint32_t size, float extent) {
          dispatch(out, size, extent, first * size / kTerrainShadowBands, count * size / kTerrainShadowBands);
        };
        buffer.cmdBindComputePipeline(pipelineTerrainShadow);
        rows(texTerrainShadow, kTerrainLightSize, kWorldHalf);
        rows(texTerrainShadowFar, kTerrainLightSizeFar, kFarHalf);
        terrainShadowBand = all ? (int)kTerrainShadowBands : terrainShadowBand + 1;
        if (terrainShadowBand == (int)kTerrainShadowBands) {
          terrainShadowBand = -1;
          terrainShadowSun = terrainShadowNext;
        }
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
        drawGrass(pipelineShadowGrassNear, bufPerFrameShadow, 2, grassRange, std::min(grassRange, grassShadowRange), 1);
        drawGrass(pipelineShadowGrass, bufPerFrameShadow, 2, grassRange, std::min(grassRange, grassShadowRange), 2);
        drawGrass(pipelineShadowGrass, bufPerFrameShadow, 2, grassRange, std::min(grassRange, grassShadowRange), 3);
        drawWalls(pipelineShadowWall, bufPerFrameShadow);
        drawTrees(buffer, bufPerFrameShadow, pipelineShadowStem, pipelineShadowLeaf, 1);
        drawImpostors(buffer, pipelineShadowImpostor, bufPerFrameShadow, 1);
        drawAirplane(buffer, pipelineShadowAirplane, bufPerFrameShadow, false);
      }
      buffer.cmdEndRendering();
      buffer.cmdTransitionToShaderReadOnly({ shadowMap }, {});
      // the dry-stone walls past the near box (see texShadowWalls): only when its box moved
      if (wallShadowMoved) {
        lvk::Framebuffer wallsFramebuffer = {
            .depthStencil = {shadowMapWalls},
        };
        buffer.cmdBeginRendering(
            lvk::RenderPass{.color = {}, .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}},
            wallsFramebuffer,
            {.sampledImages = terrainTextures});
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
        drawWalls(pipelineShadowWall, bufPerFrameShadowWalls);
        buffer.cmdEndRendering();
        buffer.cmdTransitionToShaderReadOnly({ shadowMapWalls }, {});
      }
      markPass("Shadow near");

      // the far cascade: the trees only, every forest tree as its impostor (their crowns shade themselves through their
      // atlases), the field trees as geometry; and the airplane. The impostors stand still: they are drawn into the cache
      // only when its box moved or what they look like changed; every frame copies them, then draws what moves (the field
      // trees sway in the wind)
      // (all of it: into the shown cache; a slice of the next one: into the other, which takes over after its last slice)
      const bool farCacheSlice = !farCacheAll && farShadowCache.slice >= 0;
      if (farCacheAll || farCacheSlice) {
        lvk::Framebuffer cacheFramebuffer = {
            .depthStencil = {shadowMapFarCaches[farCacheAll ? farShadowCache.front : farShadowCache.front ^ 1u]},
        };
        const bool clear = farCacheAll || farShadowCache.slice == 0;
        buffer.cmdBeginRendering(lvk::RenderPass{.color = {},
                                                 .depth = {.loadOp = clear ? lvk::LoadOp_Clear : lvk::LoadOp_Load,
                                                           .storeOp = lvk::StoreOp_Store,
                                                           .clearDepth = 1.0f}},
                                 cacheFramebuffer,
                                 {.sampledImages = {shadowSampled.data(), shadowSampled.size()}, .buffers = treeBuffers});
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
        drawImpostors(buffer, pipelineShadowImpostor, farCacheAll ? bufPerFrameShadowFar : bufPerFrameShadowFarNext, 2);
        buffer.cmdEndRendering();
      }
      if (farCacheAll) {
        farShadowCache.valid = true;
        farShadowCache.dirty = false;
        farShadowCache.settings = farShadowSettings;
      }
      if (farCacheAll || farCacheSwap) {
        farShadowCache.front ^= farCacheSlice ? 1u : 0u;
        farShadowCache.center = farShownCenter;
        farShadowCache.slice = -1;
      }
      buffer.cmdCopyImage(shadowMapFarCaches[farShadowCache.front], shadowMapFar, {kShadowMapFarSize, kShadowMapFarSize, 1});
      lvk::Framebuffer shadowFarFramebuffer = {
          .depthStencil = {shadowMapFar},
      };
      buffer.cmdBeginRendering(lvk::RenderPass{.color = {}, .depth = {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}},
                               shadowFarFramebuffer,
                               {.sampledImages = {shadowSampled.data(), shadowSampled.size()}, .buffers = treeBuffers});
      {
        buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
        drawTrees(buffer, bufPerFrameShadowFar, pipelineShadowStem, pipelineShadowLeaf, 1, false);
        drawGrass(pipelineShadowGrass, bufPerFrameShadowFar, 2, grassRange, 0.0f, 0); // the boulders' shadows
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
        drawGrass(pipelineDepthGrassNear, bufPerFrame, 1, grassRange, grassRange, 1);
        drawGrass(pipelineDepthGrass, bufPerFrame, 1, grassRange, grassRange, 2);
        drawGrass(pipelineDepthGrass, bufPerFrame, 1, grassRange, grassRange, 3);
        drawWalls(pipelineDepthWall, bufPerFrame);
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
      } shaftsPC = {
          .perFrame = ctx->gpuAddress(bufPerFrame),
          .texDepth = ssaoDepthPrepass.index(),
          .sampDepth = ssaoSampler.index(),
          .texOut = shaftsTex.index(),
          .width = width,
          .height = height,
          .density = mistDensity,
          .groundHeight = groundHeight(cameraPos.x, cameraPos.z),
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
          texProbeVis,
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
        drawWalls(pipelineWall, bufPerFrame);
        // the grass and the terrain choose the rates of their primitives (COARSE_RATES)
        if (coarseShading)
          buffer.cmdSetFragmentShadingRate({1u, 1u, 1}, lvk::ShadingRateCombinerOp_Replace);
        drawGrass(pipelineGrassNear, bufPerFrame, 0, grassRange, grassRange, 1);
        drawGrass(pipelineGrass, bufPerFrame, 0, grassRange, grassRange, 2);
        drawGrass(pipelineGrass, bufPerFrame, 0, grassRange, grassRange, 3);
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
#if defined(GRASS_NVPERF)
    if (nvperf)
      nvperf->endCommands(buffer);
#endif // GRASS_NVPERF
    ctx->submit(buffer, swapchainTexture);
#if defined(GRASS_NVPERF)
    if (nvperf && nvperf->frameEnd())
      glfwSetWindowShouldClose(app.window_, GLFW_TRUE);
#endif // GRASS_NVPERF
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

  // the pipelines compiled in this run into the cache (written aside first: a file cut short would be worse than none)
  if (const size_t size = ctx->getPipelineCacheData(nullptr, 0); size && size != pipelineCache.size()) {
    std::vector<uint8_t> data(size);
    data.resize(ctx->getPipelineCacheData(data.data(), size));
    const std::string tmpFile = pipelineCacheFile + ".tmp";
    if (FILE* f = fopen(tmpFile.c_str(), "wb")) {
      const bool isWritten = fwrite(data.data(), 1, data.size(), f) == data.size();
      fclose(f);
      std::error_code ec;
      if (isWritten)
        std::filesystem::rename(tmpFile, pipelineCacheFile, ec);
      LLOGL("Pipeline cache: %zu bytes saved to %s\n", data.size(), isWritten && !ec ? pipelineCacheFile.c_str() : "nowhere");
    }
  }

  VULKAN_APP_EXIT();
}
