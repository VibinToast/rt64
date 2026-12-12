//
// RT64
//

#include "rt64_framebuffer_renderer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <fstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "stb/stb_image.h"

#include "../include/rt64_extended_gbi.h"
#include "shared/rt64_jfg_bloom.h"
#include <cfloat>

#include "common/rt64_elapsed_timer.h"
#include "common/rt64_math.h"
#include "hle/rt64_color_converter.h"
#include "gbi/rt64_f3d.h"
#include "shared/rt64_framebuffer_params.h"
#include "shared/rt64_raster_params.h"
#include "shared/rt64_blender.h"

#include "rt64_descriptor_sets.h"
#include "rt64_render_worker.h"

// TODO: Move to shared.

namespace interop {
    struct BicubicCB {
        uint2 InputResolution;
        uint2 OutputResolution;
    };

    struct HistogramAverageCB {
        uint pixelCount;
        float minLuminance;
        float luminanceRange;
        float timeDelta;
        float tau;
    };

    struct HistogramSetCB {
        float luminanceValue;
    };

    struct LuminanceHistogramCB {
        uint inputWidth;
        uint inputHeight;
        float minLuminance;
        float oneOverLuminanceRange;
    };

    struct TextureCB {
        uint2 TextureSize;
        float2 TexelSize;
    };
};

// JFG PORT: screen-space ambient occlusion settings, written by the port's options (src/jfg/jfg_options.cpp, push_render_options).
std::atomic<int> rt64_jfg_ssao{ 0 };
std::atomic<float> rt64_jfg_ssao_strength{ 1.0f };
std::atomic<float> rt64_jfg_ssao_radius{ 150.0f };
std::atomic<int> rt64_jfg_bloom{ 0 };
std::atomic<float> rt64_jfg_bloom_intensity{ 0.6f };
std::atomic<float> rt64_jfg_bloom_threshold{ 0.7f };
std::atomic<float> rt64_jfg_bloom_radius{ 6.0f };
std::atomic<int> rt64_jfg_paused{ 0 }; // 1 while the game's pause screen is up (set by the game side)
std::atomic<float> rt64_jfg_fov_tan{ 0.0f }; // tan(half the game's vertical field of view), 0 = not known yet (SsaoPS.hlsl)
std::atomic<int> rt64_jfg_fog{ 0 };            // depth-based fog (FogPS.hlsl), experimental
std::atomic<int> rt64_jfg_fog_blocked{ 0 };    // 1 while the game's own fog is within the far plane (set by the game side)
std::atomic<uint32_t> rt64_jfg_fog_drawn{ 0 };     // scenes the depth-based fog was drawn in (for the F9 menu's status line)
std::atomic<uint32_t> rt64_jfg_fog_game_scenes{ 0 }; // world scenes whose depth-writing draws blend with the game's fog colour
std::atomic<float> rt64_jfg_fog_start{ 1500.0f };
std::atomic<float> rt64_jfg_fog_end{ 9000.0f };
std::atomic<float> rt64_jfg_fog_density{ 0.5f };
std::atomic<uint32_t> rt64_jfg_fog_color{ 0xA0B4C8u }; // 0xRRGGBB
std::atomic<int> rt64_jfg_vignette{ 0 };       // vignette (VignettePS.hlsl)
std::atomic<int> rt64_jfg_pixel_lights{ 0 };   // the game's lights on the level per pixel (RasterPS, src/jfg/jfg_lighting.cpp)
std::atomic<int> rt64_jfg_debug_world{ 0 };    // show the world position as colour (RasterPS; F9 Lighting tab, RT64_JFG_DEBUG_WORLD)
std::atomic<int> rt64_jfg_debug_shadow{ 0 };   // paint the casters' shadows red (RasterPS; F9 Lighting tab)
std::atomic<int> rt64_jfg_debug_normal{ 0 };   // show the surface direction as colour (RasterPS; F9 Lighting tab)
// JFG PORT: High Fidelity: linear light in float targets, tone mapped right before the HUD (submitRasterScene).
extern std::atomic<int> rt64_jfg_float_target; // rt64_render_target.cpp
std::atomic<int> rt64_jfg_hifi{ 0 };
std::atomic<float> rt64_jfg_hifi_sun{ 2.0f };
std::atomic<float> rt64_jfg_hifi_grass[9] = { 1.0f, 1.0f, 0.0f, 1.0f, 1300.0f, 1.0f, 0.02f, 42.0f, 1.0f }; // on, density, on bare soil, height, reach, tint brightness, flowers, push radius, push strength
std::mutex rt64_jfg_grass_mutex;
std::unordered_set<uint64_t> rt64_jfg_grass_textures; // the textures grass grows on (the port reads them from a file)
std::unordered_set<uint64_t> rt64_jfg_grass_thick; // ... those where it grows thick whatever the ground's colours
// ... and each listed texture's own average colour (rt64_rdp_tmem.cpp works it out when the texture loads), so grass grows
// where the ground is painted green (its vertex colours times its texture), not where a red ground has a green tint.
std::mutex rt64_jfg_grass_colour_mutex;
std::unordered_set<uint64_t> rt64_jfg_grass_colour_wanted;
std::unordered_map<uint64_t, std::array<float, 3>> rt64_jfg_grass_colours;
void rt64_jfg_grass_set_textures(const std::vector<uint64_t> &hashes, const std::vector<uint64_t> &alwaysThick) {
    std::lock_guard<std::mutex> lock(rt64_jfg_grass_mutex);
    rt64_jfg_grass_textures = std::unordered_set<uint64_t>(hashes.begin(), hashes.end());
    rt64_jfg_grass_thick = std::unordered_set<uint64_t>(alwaysThick.begin(), alwaysThick.end());
    std::lock_guard<std::mutex> colourLock(rt64_jfg_grass_colour_mutex);
    rt64_jfg_grass_colour_wanted = rt64_jfg_grass_textures;
}

// High Fidelity's light shafts: the game's painted shaft textures (the port reads them from lighting/hifi_shafts.txt) and how
// opaque they are drawn (0-1, the Light shafts setting).
std::mutex rt64_jfg_shaft_mutex;
std::unordered_set<uint64_t> rt64_jfg_shaft_textures;
std::atomic<float> rt64_jfg_hifi_shaft_alpha{ 1.0f };
void rt64_jfg_shaft_set_textures(const std::vector<uint64_t> &hashes) {
    std::lock_guard<std::mutex> lock(rt64_jfg_shaft_mutex);
    rt64_jfg_shaft_textures = std::unordered_set<uint64_t>(hashes.begin(), hashes.end());
}

// High Fidelity's water: on, ripples, speed, clarity (units), deep colour (rgb), the game's colour, refraction, reflections, foam, caustics, glints,
// characters' rings.
std::atomic<float> rt64_jfg_hifi_water[16] = { 1.0f, 1.0f, 1.0f, 35.0f, 0.08f, 0.42f, 0.45f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f };
// ... how many scenes were drawn with it (while that keeps counting, the port leaves out the game's own ripple sprites: the
// water shows rings itself). A count, not a flag: a game frame's side tasks have no such scene and would clear a flag,
std::atomic<uint32_t> rt64_jfg_hifi_water_scenes{ 0 };
// The view from under water (HifiUnder.hlsl). RT64 can't ask the level where its water is, the game can: each frame's eye
// goes to the port, which asks the game for the water surface over it (its floor search) and answers with its height and
// the time (steady clock, milliseconds; 0 = no water there). An answer older than half a second counts for nothing.
std::atomic<float> rt64_jfg_hifi_eye[3] = { 0.0f, 0.0f, 0.0f };
std::atomic<float> rt64_jfg_hifi_under_y{ 0.0f };
std::atomic<int64_t> rt64_jfg_hifi_under_at{ 0 };
// ... and what disturbed it lately, from the port (the game's thread): something coming down into it or leaving it (a ring
// spreads from there) or moving through it (speed above 0: a piece of its wake, with the way it was going). The newest
// JFG_RIPPLES are kept; each frame takes those still young enough to show, with their age (setJfgLights' frame).
struct JfgRipple {
    float x, y, z, strength;
    float dirX, dirZ, speed; // a wake's: unit direction, units a second; a ring's: speed 0
    std::chrono::steady_clock::time_point born;
};
static std::mutex rt64_jfg_ripple_mutex;
static JfgRipple rt64_jfg_ripples[JFG_RIPPLES];
static uint32_t rt64_jfg_ripple_count = 0; // ever added

// How long one shows (seconds), as RasterPS's jfgWaterRings fades them: a ring longer the harder the water was hit, a
// wake's piece shorter the faster its maker went, so a wake is about as long at any speed.
static float jfgRippleLife(const JfgRipple &r) {
    return (r.speed > 0.0f) ? std::clamp(260.0f / std::max(r.speed, 20.0f), 0.8f, 2.2f) : std::clamp(2.6f + 0.5f * r.strength, 2.8f, 4.6f);
}

void rt64_jfg_hifi_ripple(float x, float y, float z, float strength, float dirX, float dirZ, float speed) {
    std::lock_guard<std::mutex> lock(rt64_jfg_ripple_mutex);
    rt64_jfg_ripples[rt64_jfg_ripple_count % JFG_RIPPLES] = { x, y, z, strength, dirX, dirZ, speed, std::chrono::steady_clock::now() };
    rt64_jfg_ripple_count++;
}
// High Fidelity's fire: on, flame glow, flame motion, soft edges, embers, smoke, heat haze, flicker; and the fires the port
// found (flickering warm lights): x, y, z, brightness against average.
// High Fidelity's air: on, amount, how fast it thins with height (units), sun shafts, forward lean (g), the fog grid's reach
// (units), dust. And the level's own fog, read from its draws: start, end (world units), colour (0-1), found (1).
// High Fidelity's weather (the port's jfg_frame_lights): on, rain (0-1), drift x and z (units a second), wetness (0-1), lightning
// flash (0-1), storm (0-1), and the Rain, Wetness and Puddles settings.
std::atomic<float> rt64_jfg_hifi_lens[5] = { 0.4f, 0.7f, 0.4f, 1.0f, 0.6f }; // JFG PORT: High Fidelity's sun shafts (strength, reach) and lens flare (strength, ghosts, streak)
std::atomic<float> rt64_jfg_hifi_taa[3] = { 1.0f, 0.1f, 0.3f }; // JFG PORT: High Fidelity's temporal anti-aliasing: on, how much of each new frame goes in, sharpening
std::atomic<float> rt64_jfg_hifi_rain[10] = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f };
std::atomic<float> rt64_jfg_hifi_air[7] = { 1.0f, 1.0f, 350.0f, 1.0f, 0.55f, 4000.0f, 0.3f };
std::atomic<float> rt64_jfg_hifi_horizon[3] = { 0.7f, 2000.0f, 10000.0f };
std::atomic<float> rt64_jfg_hifi_air_own[5] = { 0.0f, 0.78f, 0.78f, 0.82f, 0.0f }; // JFG PORT: High Fidelity's air: its own colour on, that colour (0-1), extra thickness (1: half the view gone at 1500 units) // JFG PORT: High Fidelity's horizon blend: how much, where it starts, where it's full
std::atomic<float> rt64_jfg_level_fog[6] = { 0.0f, 0.0f, 0.6f, 0.65f, 0.7f, 0.0f };
std::atomic<float> rt64_jfg_hifi_air_ground{ 0.0f };
std::atomic<float> rt64_jfg_hifi_fire[8] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
std::atomic<float> rt64_jfg_hifi_fires[32] = {};
std::atomic<int> rt64_jfg_hifi_indoor{ 0 }; // the level is indoors (a cave, a base): no sky light, no sun, whatever sky it draws
std::atomic<float> rt64_jfg_hifi_fire_speed{ 1.0f }; // how fast fires flicker (1 = High Fidelity's pace, under 3 swings a second)
std::atomic<int> rt64_jfg_hifi_fire_count{ 0 };
static std::atomic<int64_t> jfgFiresSeenAt{ 0 }; // JFG PORT: when a pass with the level last looked for fires (steady clock)
std::atomic<float> rt64_jfg_hifi_sky_params[11] = { 1.0f, 0.07f, 7000.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.3f, 1.0f, 1.0f, 1.0f };
// JFG PORT: the sky's look (Sky tab; JfgFrame skyAir to skyGlow, in that order, 4 floats each, colours linear).
std::atomic<float> rt64_jfg_hifi_sky_look[28] = {
    1.0f, 1.0f, 0.76f, 0.0f,  1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f, 1.0f, 0.15f,  0.12f, 0.18f, 0.27f, 0.5236f,
    0.38f, 0.39f, 0.41f, 0.15f,  0.035f, 0.024f, 0.014f, 0.0f,  1.0f, 1.0f, 1.0f, 0.0f };
std::atomic<int> rt64_jfg_hifi_sky_on{ 1 };
std::atomic<float> rt64_jfg_hifi_sky_layers[100] = {}; // JFG PORT: the sky's layers (JfgFrame skyLayers, 4 floats each)
std::atomic<float> rt64_jfg_hifi_clouds{ 0.45f };
std::atomic<float> rt64_jfg_hifi_cloud_thickness{ 2800.0f };
std::atomic<float> rt64_jfg_hifi_wind{ 60.0f };
std::atomic<float> rt64_jfg_hifi_wind_dir{ 0.6f };
std::atomic<float> rt64_jfg_hifi_cloud_shadows{ 0.7f };
std::atomic<float> rt64_jfg_hifi_detail{ 1.0f };
std::atomic<float> rt64_jfg_hifi_parallax{ 1.5f };
std::atomic<float> rt64_jfg_hifi_occlusion{ 0.5f };
std::atomic<float> rt64_jfg_hifi_shine{ 1.0f };
std::atomic<float> rt64_jfg_hifi_sky{ 0.6f };
std::atomic<float> rt64_jfg_hifi_ambient{ 0.6f };
std::atomic<float> rt64_jfg_hifi_exposure{ 1.0f };
std::atomic<float> rt64_jfg_hifi_auto_exposure{ 1.0f };
std::atomic<float> rt64_jfg_hifi_sky_tint{ 1.0f }; // JFG PORT: how much of the painted sky's colour the sky light takes (0-1) // JFG PORT: how much the view adapts to its brightness (0-1)
std::atomic<float> rt64_jfg_hifi_bloom{ 0.3f };
std::atomic<float> rt64_jfg_hifi_saturation{ 1.0f };
std::atomic<float> rt64_jfg_hifi_pbr{ 0.0f }; // High Fidelity: physically based shine on the material maps' surfaces (else as without it)
std::atomic<float> rt64_jfg_hifi_water_dark{ 0.2f }; // High Fidelity water: the least light its deep colour gets
std::atomic<float> rt64_jfg_hifi_air_glow{ 0.0f }; // the air's glow round the level's lights (1: as before 2026-12-10)
std::atomic<float> rt64_jfg_hifi_film{ 0.0f }; // the tone curve: 0 the game's colours with highlights rolled off, 1 ACES
std::atomic<float> rt64_jfg_hifi_gamma{ 1.0f };
std::atomic<float> rt64_jfg_hifi_lift[3];
std::atomic<float> rt64_jfg_hifi_gain[3] = { 1.0f, 1.0f, 1.0f };
std::atomic<int> rt64_jfg_ray_shadows{ 0 };    // ray tracing on, when the GPU can: the ray-traced ubershader and the scene's structure (recordJfgScene)
std::atomic<int> rt64_jfg_unlit_objects{ 0 };  // objects the game draws unlit are lit like the level (RASTER_JFG_UNLIT)
std::atomic<float> rt64_jfg_facing{ 0.0f };    // how much the level lighting depends on facing the light, 0-1 (RasterPS)
std::atomic<float> rt64_jfg_shadows{ 0.0f };   // how dark characters' and objects' shadows from the lights are, 0-1 (RasterPS)
std::atomic<int> rt64_jfg_shadow_lights{ 4 };  // how many of the nearest lights get a shadow map, 0-4 (recordJfgShadows)
std::atomic<int> rt64_jfg_shadow_size{ 512 };  // each shadow map face's size in texels
std::atomic<int> rt64_jfg_material_files{ 0 };  // material maps found in materials/ (for the port's lighting tool)
std::atomic<int> rt64_jfg_material_loaded{ 0 }; // ... and loaded so far

// JFG PORT: material maps decoded by their loading threads, waiting to be uploaded by the renderer that asked for them
// (RT64 has more than one renderer, each with its own slots and descriptor set: one shared queue let one renderer take
// the maps another asked for, which then never got them). Shared with the threads: one may finish after the renderer
// is gone.
namespace {
    struct JfgMaterialImage {
        uint64_t hash = 0;
        int kind = 0; // 0 normal, 1 specular, 2 emission
        std::vector<uint8_t> rgba;
        uint32_t width = 0, height = 0;
    };


    // JFG PORT: each emission map's average colour (0-1, black included), for the lights the port places where the
    // textures are (rt64_jfg_emission_colour).
    std::mutex jfgEmissionMutex;
    std::unordered_map<uint64_t, std::array<float, 3>> jfgEmissionColours;
}

// JFG PORT: which material maps each texture has (bit 0 normal, 1 specular, 2 emission), as last scanned, and a request
// to scan again (the lighting tool's Rescan button: new or changed files in materials/).
namespace {
    std::mutex jfgMaterialKindsMutex;
    std::unordered_map<uint64_t, uint32_t> jfgMaterialKinds;
    std::atomic<bool> jfgMaterialRescan{ false };
}

// JFG PORT: the texture the lighting tool's picker shows or has selected (its hash, 0 = none) and how bright its pulse
// is now (0-1), set by the port every tick.
std::atomic<uint64_t> rt64_jfg_highlight_hash{ 0 };
std::atomic<float> rt64_jfg_highlight_amount{ 0.0f };

void rt64_jfg_highlight(uint64_t hash, float amount) {
    rt64_jfg_highlight_hash.store(hash, std::memory_order_relaxed);
    rt64_jfg_highlight_amount.store(amount, std::memory_order_relaxed);
}

uint32_t rt64_jfg_material_kinds(uint64_t hash) {
    std::lock_guard<std::mutex> lock(jfgMaterialKindsMutex);
    const auto it = jfgMaterialKinds.find(hash);
    return (it != jfgMaterialKinds.end()) ? it->second : 0;
}

void rt64_jfg_material_rescan() {
    jfgMaterialRescan.store(true);
}

// JFG PORT: a small copy (at most 256 on a side) of every material map decoded, for the lighting tool's Textures tab
// (rt64_jfg_material_preview). At most 96 kept.
namespace {
    struct JfgMapPreview {
        uint32_t width = 0, height = 0;
        std::vector<uint8_t> rgba;
    };

    std::mutex jfgMapPreviewMutex;
    std::map<std::pair<uint64_t, int>, JfgMapPreview> jfgMapPreviews;

    void jfgKeepMapPreview(uint64_t hash, int kind, const uint8_t *rgba, uint32_t width, uint32_t height) {
        const uint32_t step = std::max(1U, (std::max(width, height) + 255) / 256);
        JfgMapPreview preview;
        preview.width = width / step;
        preview.height = height / step;
        preview.rgba.resize(size_t(preview.width) * preview.height * 4);
        for (uint32_t y = 0; y < preview.height; y++) {
            for (uint32_t x = 0; x < preview.width; x++) {
                memcpy(&preview.rgba[(size_t(y) * preview.width + x) * 4], &rgba[(size_t(y * step) * width + x * step) * 4], 4);
            }
        }

        std::lock_guard<std::mutex> lock(jfgMapPreviewMutex);
        if ((jfgMapPreviews.size() >= 96) && (jfgMapPreviews.find({ hash, kind }) == jfgMapPreviews.end())) {
            jfgMapPreviews.erase(jfgMapPreviews.begin());
        }

        jfgMapPreviews[{ hash, kind }] = std::move(preview);
    }
}

// A material map's small copy (kind 0 normal, 1 specular, 2 emission) once it has been decoded; false until then.
bool rt64_jfg_material_preview(uint64_t hash, int kind, uint32_t *width, uint32_t *height, std::vector<uint8_t> &rgba) {
    std::lock_guard<std::mutex> lock(jfgMapPreviewMutex);
    const auto it = jfgMapPreviews.find({ hash, kind });
    if (it == jfgMapPreviews.end()) {
        return false;
    }

    *width = it->second.width;
    *height = it->second.height;
    rgba = it->second.rgba;
    return true;
}

bool rt64_jfg_emission_colour(uint64_t hash, float *rgb) {
    std::lock_guard<std::mutex> lock(jfgEmissionMutex);
    const auto it = jfgEmissionColours.find(hash);
    if (it == jfgEmissionColours.end()) {
        return false;
    }

    rgb[0] = it->second[0];
    rgb[1] = it->second[1];
    rgb[2] = it->second[2];
    return true;
}

// JFG PORT: the lighting settings that go to the shaders each frame (src/jfg/jfg_lighting.cpp), as floats:
//   0-2 direction towards the directional light, 3 on (0/1), 4-6 its colour x intensity, 7 how much it lights
//   characters, 8 surface detail height, 9 shine strength, 10 shine sharpness, 11 how much a shadow takes from the
//   level's painted glow, 12 share of the surface detail on characters and objects, 13 the directional light casts
//   shadows (0/1), 14 the size of the area around the view it shadows, 15 how much authored material maps count,
//   16 the level's smooth surface directions on (0/1), 17 shine strength on characters, 18 its sharpness.
//   19 how much emission maps count, 20 how much specular maps count (15: normal maps).
static std::mutex jfgParamsMutex;
static float jfgParams[40] = { 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 16.0f, 0.75f };
void rt64_jfg_lighting_params(const float *params, uint32_t count) {
    std::lock_guard<std::mutex> lock(jfgParamsMutex);
    memcpy(jfgParams, params, sizeof(float) * std::min(count, 40U));
}
std::atomic<float> rt64_jfg_level_ambient{ 1.0f }; // a scale on the level's own colours, its ambient light (RasterPS)
std::atomic<float> rt64_jfg_vignette_strength{ 0.4f };
std::atomic<float> rt64_jfg_vignette_size{ 0.45f };

// JFG PORT: smooth random noise over time, -1 to 1: a random value at each whole t, eased from one to the next (quintic),
// so it has no jumps and nothing much faster than about half its rate a second. A fire's flicker is made of it.
static float jfgFlickerNoise(float t, uint32_t seed) {
    auto valueAt = [seed](int64_t k) {
        uint32_t x = uint32_t(k) * 747796405u + seed * 2891336453u + 0x9E3779B9u;
        x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
        return float(x) / 4294967295.0f * 2.0f - 1.0f;
    };
    const float whole = floorf(t);
    const float f = t - whole;
    const float u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    const int64_t k = int64_t(whole);
    return valueAt(k) + (valueAt(k + 1) - valueAt(k)) * u;
}

namespace RT64 {
    struct JfgMaterialQueue { // JFG PORT: see JfgMaterialImage
        std::mutex mutex;
        std::vector<JfgMaterialImage> images;
    };

    // Helper functions.
    
    RenderRect convertFixedRect(FixedRect rect, hlslpp::float2 resScale, int32_t fbWidth, float aspectRatioScale, float extOriginPercentage, int32_t horizontalMisalignment, uint16_t leftOrigin, uint16_t rightOrigin) {
        if (!rect.isNull()) {
            auto computeOrigin = [=](uint16_t origin) {
                if (origin < G_EX_ORIGIN_NONE) {
                    return std::lround(((fbWidth * origin) / G_EX_ORIGIN_RIGHT) * extOriginPercentage + (fbWidth / 2) * (1.0f - extOriginPercentage));
                }
                else {
                    return fbWidth / 2L;
                }
            };

            auto correctMisalignment = [=](int32_t coord, uint16_t origin) {
                if (origin < G_EX_ORIGIN_NONE) {
                    return int32_t(coord - (coord % std::lround(resScale[1]))) - horizontalMisalignment;
                }
                else {
                    return coord;
                }
            };

            int32_t left = static_cast<int32_t>(std::floor((computeOrigin(leftOrigin) + (rect.left(true) - computeOrigin(leftOrigin)) * aspectRatioScale) * resScale.x));
            int32_t right = static_cast<int32_t>(std::ceil((computeOrigin(rightOrigin) + (rect.right(true) - computeOrigin(rightOrigin)) * aspectRatioScale) * resScale.x));
            int32_t top = lround(rect.top(true) * resScale.y);
            int32_t bottom = lround(rect.bottom(true) * resScale.y);
            left = correctMisalignment(left, leftOrigin);
            right = correctMisalignment(right, rightOrigin);
            return RenderRect(left, top, right, bottom);
        }
        else {
            return RenderRect(0, 0, 0, 0);
        }
    }
    
    RenderViewport convertViewportRect(FixedRect rect, hlslpp::float2 resScale, int32_t fbWidth, float aspectRatioScale, float extOriginPercentage, float horizontalMisalignment, uint16_t leftOrigin, uint16_t rightOrigin) {
        auto computeOrigin = [=](uint16_t origin) {
            if (origin < G_EX_ORIGIN_NONE) {
                return ((fbWidth * origin) / G_EX_ORIGIN_RIGHT) * extOriginPercentage + (fbWidth / 2) * (1.0f - extOriginPercentage);
            }
            else {
                return float(fbWidth) / 2;
            }
        };
        
        auto correctMisalignment = [=](float coord, uint16_t origin) {
            if (origin < G_EX_ORIGIN_NONE) {
                return (coord - std::fmod(coord, resScale[1])) - horizontalMisalignment;
            }
            else {
                return coord;
            }
        };
        
        float left = std::round((computeOrigin(leftOrigin) + (rect.left(true) - computeOrigin(leftOrigin)) * aspectRatioScale) * resScale.x);
        float right = std::round((computeOrigin(rightOrigin) + (rect.right(true) - computeOrigin(rightOrigin)) * aspectRatioScale) * resScale.x);
        float top = std::round(rect.top(true) * resScale.y);
        float bottom = std::round(rect.bottom(true) * resScale.y);
        left = correctMisalignment(left, leftOrigin);
        right = correctMisalignment(right, rightOrigin);
        return RenderViewport(left, top, right - left, bottom - top);
    }

    hlslpp::float3 viewPositionFrom(hlslpp::float4x4 viewI) {
        return viewI[3].xyz;
    }

    hlslpp::float3 viewDirectionFrom(hlslpp::float4x4 viewI) {
        return hlslpp::normalize(viewI[2].xyz);
    }

    RenderColor toRenderColor(hlslpp::float4 v) {
        return { v.x, v.y, v.z, v.w };
    }

    static RenderRect viewportScissorIntersection(const RenderViewport &viewport, const RenderRect &scissor) {
        return RenderRect{
            std::max(static_cast<int32_t>(std::floor(viewport.x)), scissor.left),
            std::max(static_cast<int32_t>(std::floor(viewport.y)), scissor.top),
            std::min(static_cast<int32_t>(std::ceil(viewport.x + viewport.width)), scissor.right),
            std::min(static_cast<int32_t>(std::ceil(viewport.y + viewport.height)), scissor.bottom)
        };
    }

    // RasterScene

    RasterScene::RasterScene() { }

    // FramebufferRenderer
    
    FramebufferRenderer::FramebufferRenderer(RenderWorker *worker, bool rtSupport, UserConfiguration::GraphicsAPI graphicsAPI, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);
        jfgMaterialQueue = std::make_shared<JfgMaterialQueue>(); // JFG PORT

        this->shaderLibrary = shaderLibrary;

        frameParams.frameCount = 0;
        frameParams.viewUbershaders = false;
        frameParams.ditherNoiseStrength = 1.0f;

        shaderUploader = std::make_unique<BufferUploader>(worker->device);
        descCommonSet = std::make_unique<FramebufferRendererDescriptorCommonSet>(shaderLibrary->samplerLibrary, worker->device->getCapabilities().raytracing, worker->device);

#   if RT_ENABLED
        if (rtSupport) {
            this->rtSupport = rtSupport;
            rtResources = std::make_unique<RaytracingResources>(worker, graphicsAPI);
    }
#   endif
    }

    FramebufferRenderer::~FramebufferRenderer() {
        dummyColorTargetView.reset();
        dummyDepthTargetView.reset();
        dummyColorTarget.reset();
        dummyDepthTarget.reset();
    }
    
    void FramebufferRenderer::resetFramebuffers(RenderWorker *worker, bool ubershadersVisible, float ditherNoiseStrength, const RenderMultisampling &multisampling) {
        instanceDrawCallVector.clear();
        hitGroupVector.clear();
        bloomDescriptorSets.clear(); // JFG PORT: the previous workload has finished on the GPU by now
        bloomBuffersRetired.clear();
        bloomSnapshotRetired.clear();
        hifiWaterFramebufferRetired.clear();
        jfgShadowRetired.clear(); // JFG PORT
        jfgShadowRetiredViews.clear();
        jfgShadowRetiredFramebuffers.clear();
        jfgShadowIndices.clear();
        jfgShadowObjectIndices.clear(); // JFG PORT
        hifiGrassData.clear();
        jfgShadowCutIndices.clear();
        jfgShadowCutTiles.clear();
        jfgShadowTiles.clear();
        jfgShadowObjectTiles.clear();
        jfgFrame++;
        renderIndicesVector.clear();
        rspSmoothNormalVector.clear();
        frameParams.viewUbershaders = ubershadersVisible;
        frameParams.ditherNoiseStrength = ditherNoiseStrength;
        framebufferCount = 0;

        // Create dummy color target if it hasn't been created yet.
        if (dummyColorTarget == nullptr) {
            RenderTextureDesc dummyColorDesc = RenderTextureDesc::ColorTarget(4, 4, RenderTarget::colorBufferFormat(shaderLibrary->usesHDR), multisampling);
            dummyColorTarget = worker->device->createTexture(dummyColorDesc);
            dummyColorTarget->setName("Framebuffer Renderer Color Dummy");
            dummyColorTargetView = dummyColorTarget->createTextureView(RenderTextureViewDesc::Texture2D(dummyColorDesc.format));
            dummyColorTargetTransitioned = false;
        }

        // Create dummy depth target if it hasn't been created yet.
        if (dummyDepthTarget == nullptr) {
            RenderTextureDesc dummyDepthDesc = RenderTextureDesc::DepthTarget(4, 4, RenderFormat::D32_FLOAT, multisampling);
            dummyDepthTarget = worker->device->createTexture(dummyDepthDesc);
            dummyDepthTarget->setName("Framebuffer Renderer Depth Dummy");
            dummyDepthTargetView = dummyDepthTarget->createTextureView(RenderTextureViewDesc::Texture2D(dummyDepthDesc.format));
            dummyDepthTargetTransitioned = false;
        }
    }

#if RT_ENABLED
    void FramebufferRenderer::resetRaytracing(RaytracingShaderCache *rtShaderCache, const RenderTexture *blueNoiseTexture) {
        assert(rtResources != nullptr);
        assert(rtShaderCache != nullptr);
        assert(blueNoiseTexture != nullptr);

        const int32_t stateIndex = rtShaderCache->getActiveState();
        rtState = &rtShaderCache->states[stateIndex];
        rtPipelineLayout = rtShaderCache->pipelineLayout.get();
        rtResources->resetBottomLevelAS();

        this->blueNoiseTexture = blueNoiseTexture;
    }
#endif

    void FramebufferRenderer::updateTextureCache(TextureCache *textureCache) {
        const std::unique_lock<std::mutex> textureMapLock(textureCache->textureMapMutex);
        textureCacheVersions = textureCache->textureMap.versions;
        textureCacheTextures = textureCache->textureMap.textures;
        textureCacheTextureReplacements = textureCache->textureMap.textureReplacements;
        textureCacheFreeSpaces = textureCache->textureMap.freeSpaces;
        textureCacheSize = static_cast<uint32_t>(textureCacheTextures.size());
        textureCacheGlobalVersion = textureCache->textureMap.globalVersion;
        textureCacheReplacementMapEnabled = textureCache->textureMap.replacementMapEnabled;
        scanJfgMaterials(textureCache); // JFG PORT: first time, and when the packs change
        dynamicTextureViewVector.clear();
        dynamicTextureBarrierVector.clear();
    }

    void FramebufferRenderer::createGPUTiles(const DrawCallTile *callTiles, uint32_t callTileCount, interop::GPUTile *dstGPUTiles, const FramebufferManager *fbManager, 
        TextureCache *textureCache, uint64_t submissionFrame)
    {
        for (uint32_t i = 0; i < callTileCount; i++) {
            const DrawCallTile &callTile = callTiles[i];
            if (!callTile.valid) {
                continue;
            }
            
            interop::GPUTile &gpuTile = dstGPUTiles[i];
            if (callTile.tileCopyUsed) {
                const auto &it = fbManager->tileCopies.find(callTile.tmemHashOrID);
                if (it != fbManager->tileCopies.end()) {
                    const FramebufferManager::TileCopy &tileCopy = it->second;
                    gpuTile.tcScale.x = static_cast<float>(tileCopy.usedWidth) / static_cast<float>(callTile.tileCopyWidth);
                    gpuTile.tcScale.y = static_cast<float>(tileCopy.usedHeight) / static_cast<float>(callTile.tileCopyHeight);
                    gpuTile.ulScale.x = tileCopy.ulScaleS ? gpuTile.tcScale.x : 1.0f;
                    gpuTile.ulScale.y = tileCopy.ulScaleT ? gpuTile.tcScale.y : 1.0f;
                    gpuTile.texelShift = tileCopy.texelShift;
                    gpuTile.texelMask = tileCopy.texelMask;
                    gpuTile.textureIndex = getTextureIndex(tileCopy);
                    gpuTile.textureDimensions = interop::float3(float(tileCopy.textureWidth), float(tileCopy.textureHeight), 1.0f);
                    gpuTile.flags.alphaIsCvg = !callTile.reinterpretTile;
                    gpuTile.flags.highRes = true;
                    gpuTile.flags.fromCopy = true;
                    gpuTile.flags.rawTMEM = false;
                    gpuTile.flags.hasMipmaps = false;
                    gpuTile.flags.jfgSoft = tileCopy.jfgSmallSource; // JFG PORT
                    gpuTile.flags.jfgHighlight = false;
                    gpuTile.jfgMaterial = 0;
                }
            }
            else {
                // Retrieve the texture from the cache or use a blank texture if not found.
                uint32_t textureIndex = 0;
                bool textureReplaced = false;
                bool hasMipmaps = false;
                bool shiftedByHalf = false;
                textureCache->useTexture(callTile.tmemHashOrID, submissionFrame, textureIndex, gpuTile.tcScale, gpuTile.textureDimensions, textureReplaced, hasMipmaps, shiftedByHalf);

                // Describe the GPU tile for a regular texture.
                gpuTile.ulScale.x = gpuTile.tcScale.x;
                gpuTile.ulScale.y = gpuTile.tcScale.y;
                gpuTile.texelShift = { 0, 0 };
                gpuTile.texelMask = { UINT_MAX, UINT_MAX };
                gpuTile.textureIndex = textureIndex;
                gpuTile.flags.alphaIsCvg = false;
                gpuTile.flags.highRes = textureReplaced;
                gpuTile.flags.fromCopy = false;
                gpuTile.flags.rawTMEM = !textureReplaced && callTile.rawTMEM;
                gpuTile.flags.hasMipmaps = hasMipmaps;
                gpuTile.flags.shiftedByHalf = shiftedByHalf;
                gpuTile.flags.jfgSoft = false; // JFG PORT
                gpuTile.flags.jfgHighlight = (callTile.tmemHashOrID != 0) && (callTile.tmemHashOrID == rt64_jfg_highlight_hash.load(std::memory_order_relaxed));
                gpuTile.jfgMaterial = jfgMaterialFor(callTile.tmemHashOrID, textureCache);
            }
        }
    }

    uint32_t FramebufferRenderer::getDestinationIndex() {
        uint32_t dstIndex;
        if (textureCacheFreeSpaces.empty()) {
            dstIndex = textureCacheSize++;
        }
        else {
            dstIndex = textureCacheFreeSpaces.back();
            textureCacheFreeSpaces.pop_back();
        }

        return dstIndex;
    }
    
    uint32_t FramebufferRenderer::getTextureIndex(RenderTarget *renderTarget) {
        assert(renderTarget != nullptr);

        uint32_t dstIndex = getDestinationIndex();
        dynamicTextureViewVector.emplace_back(DynamicTextureView{ renderTarget->getResolvedTexture(), dstIndex, renderTarget->getResolvedTextureView()});
        return dstIndex;
    }
    
    uint32_t FramebufferRenderer::getTextureIndex(const FramebufferManager::TileCopy &tileCopy) {
        assert(tileCopy.texture != nullptr);

        uint32_t dstIndex = getDestinationIndex();
        dynamicTextureViewVector.emplace_back(DynamicTextureView{ tileCopy.texture.get(), dstIndex, nullptr });
        dynamicTextureBarrierVector.emplace_back(RenderTextureBarrier(tileCopy.texture.get(), RenderTextureLayout::SHADER_READ));
        return dstIndex;
    }
    
    void FramebufferRenderer::updateShaderDescriptorSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, const bool raytracingEnabled) {
        assert(worker != nullptr);
        assert(drawBuffers != nullptr);
        
        // JFG PORT: with material maps the set spans the whole array (they sit at its top, JFG_MATERIAL_BASE).
        const bool jfgMaterials = (rt64_jfg_material_files.load(std::memory_order_relaxed) > 0);
        const uint32_t jfgSetSize = jfgMaterials ? uint32_t(FramebufferRendererDescriptorTextureSet::UpperRange) : ((textureCacheSize + 1) * 3) / 2;
        const bool createSet = (descTextureSet == nullptr) || (descTextureSet->textureCacheSize < (textureCacheSize + 1)) ||
            (jfgMaterials && (descTextureSet->textureCacheSize < uint32_t(FramebufferRendererDescriptorTextureSet::UpperRange)));
        if (createSet) {
            descTextureSet = std::make_unique<FramebufferRendererDescriptorTextureSet>(worker->device, std::max(jfgSetSize, ((textureCacheSize + 1) * 3) / 2));
        }

        {
            std::lock_guard<std::mutex> lock(jfgMaterialMutex);
            if (createSet) {
                jfgMaterialPending.clear();
                for (uint32_t i = 0; i < uint32_t(jfgMaterialTextures.size()); i++) {
                    jfgMaterialPending.push_back(i);
                }
            }

            for (uint32_t slot : jfgMaterialPending) {
                if ((JFG_MATERIAL_BASE + slot) < descTextureSet->textureCacheSize) {
                    descTextureSet->setTexture(JFG_MATERIAL_BASE + slot, jfgMaterialTextures[slot]->texture.get(), RenderTextureLayout::SHADER_READ);
                }
            }

            jfgMaterialPending.clear();
        }

        if (createSet || (descriptorTextureReplacementMapEnabled != textureCacheReplacementMapEnabled)) {
            descriptorTextureVersions.clear();
            descriptorTextureGlobalVersion = 0;
            descriptorTextureReplacementMapEnabled = textureCacheReplacementMapEnabled;
        }

        // JFG PORT: the world position of every vertex for the raster shaders (RasterVS).
        descCommonSet->setBuffer(descCommonSet->jfgWorldPos, outputBuffers->jfgWorldPosBuffer.buffer.get(), outputBuffers->jfgWorldPosBuffer.allocatedSize);
        descCommonSet->setBuffer(descCommonSet->jfgLights, jfgLightsBuffer.get(), sizeof(interop::JfgLight) * jfgLights.size(), RenderBufferStructuredView(sizeof(interop::JfgLight)));
        descCommonSet->setBuffer(descCommonSet->jfgFrame, jfgFrameBuffer.get(), sizeof(interop::JfgFrame) * jfgFrameData.size(), RenderBufferStructuredView(sizeof(interop::JfgFrame)));
        descCommonSet->setBuffer(descCommonSet->jfgWorldNorm, outputBuffers->jfgWorldNormBuffer.buffer.get(), outputBuffers->jfgWorldNormBuffer.allocatedSize);
        descCommonSet->setBuffer(descCommonSet->jfgPrevWorldPos, outputBuffers->jfgPrevWorldPosBuffer.buffer.get(), outputBuffers->jfgPrevWorldPosBuffer.allocatedSize);
        descCommonSet->setBuffer(descCommonSet->jfgObjects, jfgObjectsBuffer.get(), sizeof(interop::JfgObjectLight) * jfgObjects.size(), RenderBufferStructuredView(sizeof(interop::JfgObjectLight)));
        descCommonSet->setBuffer(descCommonSet->jfgGrass, hifiGrassBuffer.get(), sizeof(hlslpp::float4) * hifiGrassData.size(), RenderBufferStructuredView(sizeof(hlslpp::float4)));
        descCommonSet->setBuffer(descCommonSet->jfgRipples, jfgRippleBuffer.get(), sizeof(hlslpp::float4) * jfgRippleData.size(), RenderBufferStructuredView(sizeof(hlslpp::float4)));
        // JFG PORT: High Fidelity's sky probe (HifiSkyPS's probe mode, the water's mirror): made, and bound, before anything reads it.
        if ((hifiSkyProbe == nullptr) && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0)) {
            const RenderFormat probeFormat = RasterShaderUber::BloomBufferFormat;
            RenderClearValue probeClear = RenderClearValue::Color(RenderColor(), probeFormat);
            hifiSkyProbe = worker->device->createTexture(RenderTextureDesc::ColorTarget(HifiSkyProbeWidth, HifiSkyProbeHeight, probeFormat, RenderMultisampling(), &probeClear));
            if (hifiSkyProbe != nullptr) {
                hifiSkyProbe->setName("JFG Sky Probe");
                hifiSkyProbeView = hifiSkyProbe->createTextureView(RenderTextureViewDesc::Texture2D(probeFormat));
                const RenderTexture *probeTexture = hifiSkyProbe.get();
                hifiSkyProbeFramebuffer = worker->device->createFramebuffer(RenderFramebufferDesc(&probeTexture, 1));
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiSkyProbe.get(), RenderTextureLayout::SHADER_READ));
                descCommonSet->setTexture(descCommonSet->jfgSkyProbe, hifiSkyProbe.get(), RenderTextureLayout::SHADER_READ, hifiSkyProbeView.get());
            }

            // The game's dome as drawn (Keep the game's sky): a small stand-in until a level keeps it.
            const RenderFormat gameSkyFormat = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
            RenderClearValue gameSkyClear = RenderClearValue::Color(RenderColor(), gameSkyFormat);
            hifiGameSkyPicture = worker->device->createTexture(RenderTextureDesc::ColorTarget(4, 4, gameSkyFormat, RenderMultisampling(), &gameSkyClear));
            if (hifiGameSkyPicture != nullptr) {
                hifiGameSkyPicture->setName("JFG Game Sky");
                hifiGameSkyWidth = 4;
                hifiGameSkyHeight = 4;
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiGameSkyPicture.get(), RenderTextureLayout::SHADER_READ));
                descCommonSet->setTexture(descCommonSet->jfgGameSky, hifiGameSkyPicture.get(), RenderTextureLayout::SHADER_READ);
            }

            // The brightness measurement (t91), for a sky shown as painted: the 1 x 1 target, bound again when it is made anew.
            if (BloomBuffers *measure = getBloomBuffers(worker, 1, 1)) {
                if (measure->texture[0].get() != hifiExposureBound) {
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(measure->texture[0].get(), RenderTextureLayout::SHADER_READ));
                    descCommonSet->setTexture(descCommonSet->jfgExposure, measure->texture[0].get(), RenderTextureLayout::SHADER_READ, measure->textureView[0].get());
                    hifiExposureBound = measure->texture[0].get();
                }
            }
        }

        if ((hifiAirBuffer == nullptr) && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (shaderLibrary->jfgFogPlain.pipeline != nullptr)) {
            hifiAirBuffer = worker->device->createBuffer(RenderBufferDesc::DefaultBuffer(uint64_t(sizeof(hlslpp::float4)) * HifiAirWidth * HifiAirHeight * HifiAirDepth,
                RenderBufferFlag::STORAGE | RenderBufferFlag::UNORDERED_ACCESS));
            if (shaderLibrary->jfgFog.pipeline != nullptr) {
                hifiAirSet = std::make_unique<JfgFogDescriptorSet>(worker->device);
            }

            hifiAirPlainSet = std::make_unique<JfgFogPlainDescriptorSet>(worker->device);
        }

        if (hifiAirBuffer != nullptr) {
            descCommonSet->setBuffer(descCommonSet->jfgFog, hifiAirBuffer.get(), RenderBufferStructuredView(sizeof(hlslpp::float4)));
        }
        if (jfgShadowAtlas != nullptr) {
            descCommonSet->setTexture(descCommonSet->jfgShadowMap, jfgShadowAtlas.get(), RenderTextureLayout::DEPTH_READ, jfgShadowAtlasView.get());
        }

#   if RT_ENABLED
        if (raytracingEnabled) {
            descCommonSet->setBuffer(descCommonSet->posBuffer, outputBuffers->worldPosBuffer.buffer.get(), outputBuffers->worldPosBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->normBuffer, outputBuffers->worldNormBuffer.buffer.get(), outputBuffers->worldNormBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->velBuffer, outputBuffers->worldVelBuffer.buffer.get(), outputBuffers->worldVelBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->genTexCoordBuffer, outputBuffers->genTexCoordBuffer.buffer.get(), outputBuffers->genTexCoordBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->shadedColBuffer, outputBuffers->shadedColBuffer.buffer.get(), outputBuffers->shadedColBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->srcFogIndices, drawBuffers->fogIndicesBuffer.get(), drawBuffers->fogIndicesBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->srcLightIndices, drawBuffers->lightIndicesBuffer.get(), drawBuffers->lightIndicesBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->srcLightCounts, drawBuffers->lightCountsBuffer.get(), drawBuffers->lightCountsBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->indexBuffer, drawBuffers->faceIndicesBuffer.get(), drawBuffers->faceIndicesBuffer.allocatedSize);
            descCommonSet->setBuffer(descCommonSet->RSPFogVector, drawBuffers->rspFogBuffer.get(), drawBuffers->rspFogBuffer.allocatedSize, RenderBufferStructuredView(sizeof(interop::RSPFog)));
            descCommonSet->setBuffer(descCommonSet->RSPLightVector, drawBuffers->rspLightsBuffer.get(), drawBuffers->rspLightsBuffer.allocatedSize, RenderBufferStructuredView(sizeof(interop::RSPLight)));
            descCommonSet->setTexture(descCommonSet->gViewDirection, rtResources->viewDirectionTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gShadingPosition, rtResources->shadingPositionTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gShadingNormal, rtResources->shadingNormalTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gShadingSpecular, rtResources->shadingSpecularTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gDiffuse, rtResources->diffuseTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gInstanceId, rtResources->instanceIdTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gDirectLightAccum, rtResources->directLightTexture[rtResources->swapBuffers ? 1 : 0].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gIndirectLightAccum, rtResources->indirectLightTexture[rtResources->swapBuffers ? 1 : 0].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gReflection, rtResources->reflectionTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gRefraction, rtResources->refractionTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gTransparent, rtResources->transparentTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gFlow, rtResources->flowTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gReactiveMask, rtResources->reactiveMaskTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gLockMask, rtResources->lockMaskTexture.get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gNormalRoughness, rtResources->normalRoughnessTexture[rtResources->swapBuffers ? 1 : 0].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gDepth, rtResources->depthTexture[rtResources->swapBuffers ? 1 : 0].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gPrevNormalRoughness, rtResources->normalRoughnessTexture[rtResources->swapBuffers ? 0 : 1].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gPrevDepth, rtResources->depthTexture[rtResources->swapBuffers ? 0 : 1].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gPrevDirectLightAccum, rtResources->directLightTexture[rtResources->swapBuffers ? 0 : 1].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gPrevIndirectLightAccum, rtResources->indirectLightTexture[rtResources->swapBuffers ? 0 : 1].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gFilteredDirectLight, rtResources->filteredDirectLightTexture[1].get(), RenderTextureLayout::GENERAL);
            descCommonSet->setTexture(descCommonSet->gFilteredIndirectLight, rtResources->filteredIndirectLightTexture[1].get(), RenderTextureLayout::GENERAL);

            const uint32_t hitBufferPixelCount = rtResources->textureWidth * rtResources->textureHeight * RaytracingResources::MaxHitQueries;
            descCommonSet->setBuffer(descCommonSet->gHitVelocityDistance, rtResources->hitVelocityDistanceBuffer.get(), hitBufferPixelCount * 16, rtResources->hitVelocityDistanceBufferView.get());
            descCommonSet->setBuffer(descCommonSet->gHitColor, rtResources->hitColorBuffer.get(), hitBufferPixelCount * 4, rtResources->hitColorBufferView.get());
            descCommonSet->setBuffer(descCommonSet->gHitNormalFog, rtResources->hitNormalFogBuffer.get(), hitBufferPixelCount * 8, rtResources->hitNormalFogBufferView.get());
            descCommonSet->setBuffer(descCommonSet->gHitInstanceId, rtResources->hitInstanceIdBuffer.get(), hitBufferPixelCount * 2, rtResources->hitInstanceIdBufferView.get());
            descCommonSet->setAccelerationStructure(descCommonSet->SceneBVH, rtResources->topLevelAS.get());
            descCommonSet->setBuffer(descCommonSet->SceneLights, rtResources->lightsBuffer.get(), sizeof(interop::PointLight) * std::max(rtResources->rtParams.lightsCount, 1U), RenderBufferStructuredView(sizeof(interop::PointLight)));
            descCommonSet->setBuffer(descCommonSet->interleavedRasters, interleavedRastersBuffer.get(), sizeof(interop::InterleavedRaster) * std::max(interleavedRastersCount, 1U), RenderBufferStructuredView(sizeof(interop::InterleavedRaster)));
            descCommonSet->setTexture(descCommonSet->gBlueNoise, blueNoiseTexture, RenderTextureLayout::SHADER_READ);
            descCommonSet->setBuffer(descCommonSet->instanceExtraParams, drawBuffers->extraParamsBuffer.get(), RenderBufferStructuredView(sizeof(interop::ExtraParams)));
            descCommonSet->setBuffer(descCommonSet->RtParams, rtResources->rtParamsBuffer.get(), sizeof(interop::RaytracingParams));
        }
#   endif

        descCommonSet->setBuffer(descCommonSet->FrParams, frameParamsBuffer.get(), sizeof(interop::FrameParams));
        descCommonSet->setBuffer(descCommonSet->instanceRenderIndices, renderIndicesBuffer.get(), RenderBufferStructuredView(sizeof(interop::RenderIndices)));
        descCommonSet->setBuffer(descCommonSet->instanceRDPParams, drawBuffers->rdpParamsBuffer.get(), RenderBufferStructuredView(sizeof(interop::RDPParams)));
        descCommonSet->setBuffer(descCommonSet->RDPTiles, drawBuffers->rdpTilesBuffer.get(), RenderBufferStructuredView(sizeof(interop::RDPTile)));
        descCommonSet->setBuffer(descCommonSet->GPUTiles, drawBuffers->gpuTilesBuffer.get(), RenderBufferStructuredView(sizeof(interop::GPUTile)));
        descCommonSet->setBuffer(descCommonSet->DynamicRenderParams, drawBuffers->renderParamsBuffer.get(), RenderBufferStructuredView(sizeof(interop::RenderParams)));

        // Make sure the versions vector matches the texture cache size.
        descriptorTextureVersions.resize(textureCacheSize, 0);

        // Update texture vector with static textures from the cache and dynamic resource views.
        if (descriptorTextureGlobalVersion != textureCacheGlobalVersion) {
            const uint32_t textureVersionSize = static_cast<uint32_t>(textureCacheVersions.size());
            for (uint32_t i = 0; i < textureVersionSize; i++) {
                if (textureCacheVersions[i] == descriptorTextureVersions[i]) {
                    continue;
                }

                descriptorTextureVersions[i] = textureCacheVersions[i];
                if (textureCacheTextures[i] == nullptr) {
                    continue;
                }

                if (textureCacheReplacementMapEnabled && (textureCacheTextureReplacements[i] != nullptr)) {
                    descTextureSet->setTexture(i, textureCacheTextureReplacements[i]->texture.get(), RenderTextureLayout::SHADER_READ);
                }
                else if (textureCacheTextures[i]->texture != nullptr) {
                    descTextureSet->setTexture(i, textureCacheTextures[i]->texture.get(), RenderTextureLayout::SHADER_READ);
                }
                else {
                    descTextureSet->setTexture(i, textureCacheTextures[i]->tmem.get(), RenderTextureLayout::SHADER_READ);
                }
            }

            descriptorTextureGlobalVersion = textureCacheGlobalVersion;
        }

        for (const DynamicTextureView &dynamicView : dynamicTextureViewVector) {
            descTextureSet->setTexture(dynamicView.dstIndex, dynamicView.texture, RenderTextureLayout::SHADER_READ, dynamicView.textureView);
            descriptorTextureVersions[dynamicView.dstIndex] = 0;
        }
    }

    void FramebufferRenderer::updateRSPSmoothNormalSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers) {
        assert(worker != nullptr);

        if (smoothDescSet == nullptr) {
            smoothDescSet = std::make_unique<RSPSmoothNormalDescriptorSet>(worker->device);
        }

        smoothDescSet->setBuffer(smoothDescSet->srcWorldPos, outputBuffers->worldPosBuffer.buffer.get(), outputBuffers->worldPosBuffer.allocatedSize, RenderBufferStructuredView(sizeof(float) * 4));
        smoothDescSet->setBuffer(smoothDescSet->srcCol, drawBuffers->normalColorBuffer.get(), drawBuffers->normalColorBuffer.allocatedSize, RenderBufferStructuredView(sizeof(uint8_t) * 4));
        smoothDescSet->setBuffer(smoothDescSet->srcFaceIndices, drawBuffers->faceIndicesBuffer.get(), drawBuffers->faceIndicesBuffer.allocatedSize, RenderBufferStructuredView(sizeof(uint32_t)));
        smoothDescSet->setBuffer(smoothDescSet->dstWorldNorm, outputBuffers->worldNormBuffer.buffer.get(), outputBuffers->worldNormBuffer.allocatedSize, RenderBufferStructuredView(sizeof(float) * 4));
    }

    void FramebufferRenderer::updateRSPVertexTestZSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers) {
        assert(worker != nullptr);

        if (vertexTestZSet == nullptr) {
            vertexTestZSet = std::make_unique<RSPVertexTestZDescriptorSet>(worker->device);
        }
        
        vertexTestZSet->setBuffer(vertexTestZSet->screenPos, outputBuffers->screenPosBuffer.buffer.get(), RenderBufferStructuredView(sizeof(float) * 4));
        vertexTestZSet->setBuffer(vertexTestZSet->srcFaceIndices, drawBuffers->faceIndicesBuffer.get(), drawBuffers->faceIndicesBuffer.allocatedSize, RenderBufferStructuredView(sizeof(uint32_t)));
        vertexTestZSet->setBuffer(vertexTestZSet->dstFaceIndices, outputBuffers->testZIndexBuffer.buffer.get(), outputBuffers->testZIndexBuffer.allocatedSize, RenderBufferStructuredView(sizeof(uint32_t)));
    }

    void FramebufferRenderer::updateShaderViews(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, const bool raytracingEnabled) {
        updateShaderDescriptorSet(worker, drawBuffers, outputBuffers, raytracingEnabled);
        updateRSPVertexTestZSet(worker, drawBuffers, outputBuffers);

#   if RT_ENABLED
        if (raytracingEnabled) {
            updateRSPSmoothNormalSet(worker, drawBuffers, outputBuffers);
            rtResources->updateShaderSets(worker, shaderLibrary);
        }
#   endif
    }

    bool FramebufferRenderer::submitDepthAccess(RenderWorker *worker, RenderFramebufferStorage *fbStorage, bool readOnly, bool &depthState) {
        if (depthState == readOnly) {
            return false;
        }
        
        RenderFramebuffer *renderFramebuffer = readOnly ? fbStorage->colorWriteDepthRead.get() : fbStorage->colorDepthWrite.get();
        const RenderTextureLayout depthReadState = RenderTextureLayout::DEPTH_READ;
        const RenderTextureLayout depthWriteState = RenderTextureLayout::DEPTH_WRITE;
        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(fbStorage->depthTarget->texture.get(), readOnly ? depthReadState : RenderTextureLayout::DEPTH_WRITE));
        worker->commandList->setFramebuffer(renderFramebuffer);
        depthState = readOnly;
        return true;
    }
    
    // JFG PORT: an sRGB colour channel as linear light (High Fidelity).
    static float hifiToLinear(float c) {
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }

    void FramebufferRenderer::submitRasterScene(RenderWorker *worker, const Framebuffer &framebuffer, RenderFramebufferStorage *fbStorage, const RasterScene &rasterScene, bool &depthState) {
        InstanceDrawCall::Type previousCallType = InstanceDrawCall::Type::Unknown;
        bool previousVertexTestZ = false;
        const RenderPipeline *previousPipeline = nullptr;
        RenderRect previousScissor;
        interop::RasterParams rasterParams = {};
        const bool jfgDebugWorld = rt64_jfg_debug_world.load(std::memory_order_relaxed) != 0; // JFG PORT: see RasterPS
        const bool jfgDebugNormal = rt64_jfg_debug_normal.load(std::memory_order_relaxed) != 0;
        const bool jfgDebugShadow = rt64_jfg_debug_shadow.load(std::memory_order_relaxed) != 0;
        const float jfgFacing = rt64_jfg_facing.load(std::memory_order_relaxed);
        const uint32_t jfgShadows = uint32_t(std::clamp(rt64_jfg_shadows.load(std::memory_order_relaxed), 0.0f, 1.0f) * 255.0f + 0.5f);
        // High Fidelity: five eighths as dark. Its light curve and tone map make a shadow much darker than with it off: at
        // the default 80% a torch's shadow kept a quarter of the floor's brightness (High Fidelity off: a third to a half),
        // nearly black (owner, 2026-12-11, level 168: "the shadows by default are too strong").
        const uint32_t jfgShadowsHifi = (jfgShadows * 5U + 4U) / 8U;
        const uint32_t jfgAmbient = uint32_t(std::clamp(rt64_jfg_level_ambient.load(std::memory_order_relaxed), 0.0f, 1.99f) * 128.0f + 0.5f);
        const bool jfgPixelLights = (rt64_jfg_pixel_lights.load(std::memory_order_relaxed) != 0) && ((jfgLightCount + jfgRemoverCount) > 0);
        RenderDescriptorSet *descRealFbSet = framebuffer.descRealFbSet->get();
        RenderDescriptorSet *descDummyFbSet = framebuffer.descDummyFbSet->get();

        auto switchToGraphicsPipeline = [&]() {
            previousCallType = InstanceDrawCall::Type::Unknown;
            previousVertexTestZ = false;
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            worker->commandList->setGraphicsPipelineLayout(rendererPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(descCommonSet->get(), 0);
            worker->commandList->setGraphicsDescriptorSet(descTextureSet->get(), 1);
            worker->commandList->setGraphicsDescriptorSet(descTextureSet->get(), 2);
            worker->commandList->setGraphicsDescriptorSet(depthState ? descRealFbSet : descDummyFbSet, 3);
            worker->commandList->setViewports(framebuffer.viewport);
        };

        auto switchToDepthRead = [&]() {
            if (submitDepthAccess(worker, fbStorage, true, depthState)) {
                worker->commandList->setGraphicsDescriptorSet(descRealFbSet, 3);
            }
        };

        auto switchToDepthWrite = [&]() {
            if (submitDepthAccess(worker, fbStorage, false, depthState)) {
                worker->commandList->setGraphicsDescriptorSet(descDummyFbSet, 3);
            }
        };

        auto drawCallTriangles = [&](const InstanceDrawCall &drawCall) {
            if (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) {
                worker->commandList->drawIndexedInstanced(drawCall.triangles.faceCount * 3, 1, drawCall.triangles.indexStart, 0, 0);
            }
            else {
                worker->commandList->drawInstanced(drawCall.triangles.faceCount * 3, 1, drawCall.triangles.indexStart, 0);
            }
        };

        if (fbStorage->colorTarget != nullptr) {
            switchToGraphicsPipeline();
        }

        // JFG PORT: ambient occlusion and bloom, once per scene. The scene is scanned first for the HUD: the first draw
        // without any depth test after the 3D world (>= SsaoMinDepthWrites depth-writing draws), or the scene's end.
        // Bloom goes right before the HUD. Ambient occlusion goes right after the last depth-writing draw before it, so
        // what is drawn over the world without writing depth (gem and pickup sprites, particles, shots, water,
        // lens flares) is not darkened by the occlusion of the surfaces behind it. Such depth-tested, non-writing draws
        // that come earlier, between depth-writing ones, are moved to just after the occlusion pass (in their order);
        // the depth test still hides them behind anything in front, so only their blending over later opaque draws
        // behind them changes. Nothing is moved across a fill (clear) or a draw without depth test.
        const bool targetsPresent = (fbStorage->colorTarget != nullptr) && (fbStorage->depthTarget != nullptr);
        // JFG PORT: ray-traced ambient occlusion goes through the same pass (SsaoPS with JFG_RAY_QUERY), in place of the screen-space one.
        const bool jfgRayReflect = jfgRayFrame && !jfgFrameData.empty() &&
            ((float(jfgFrameData[0].reflect.x) > 0.0f) || (float(jfgFrameData[0].reflect.y) > 0.0f));
        const bool jfgRayAO = jfgRayFrame && (ssaoRayPipeline != nullptr) && !jfgFrameData.empty() &&
            ((float(jfgFrameData[0].occlusion.x) > 0.0f) || (float(jfgFrameData[0].occlusion.z) > 0.0f));
        const bool ssaoOn = ((rt64_jfg_ssao.load(std::memory_order_relaxed) != 0) || jfgRayAO) && (ssaoPipeline != nullptr) && (ssaoBlurPipeline != nullptr) &&
            targetsPresent && (fbStorage->colorWriteDepthRead != nullptr);
        const bool bloomOn = (rt64_jfg_bloom.load(std::memory_order_relaxed) != 0) && (bloomCompositePipeline != nullptr) &&
            targetsPresent && (fbStorage->colorWriteDepthRead != nullptr);
        // JFG PORT: fog and vignette only on the game's own picture during play: not on the pause screen (its backdrop is drawn
        // once and kept, so it would get them again every frame) and not on smaller 3D scenes (decided after the scan below).
        const bool jfgPausedAny = (rt64_jfg_paused.load(std::memory_order_relaxed) != 0);
        const bool fogWanted = (rt64_jfg_fog.load(std::memory_order_relaxed) != 0) &&
            (fogPipeline != nullptr) && targetsPresent && (fbStorage->colorWriteDepthRead != nullptr) && !jfgPausedAny;
        const bool vignetteWanted = (rt64_jfg_vignette.load(std::memory_order_relaxed) != 0) && (vignettePipeline != nullptr) &&
            targetsPresent && (fbStorage->colorWriteDepthRead != nullptr) && !jfgPausedAny;
        bool fogScene = false;
        bool vignetteScene = false;
        const bool hifiWanted = (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_float_target.load(std::memory_order_relaxed) != 0) &&
            (hifiMeasurePipeline != nullptr) && (hifiExposePipeline != nullptr) && (hifiTonemapPipeline != nullptr) && (bloomCompositePipeline != nullptr) &&
            targetsPresent && (fbStorage->colorWriteDepthRead != nullptr) && !jfgPausedAny;
        bool hifiScene = false; // JFG PORT: the game's picture during play, in linear light up to the HUD
        const bool hifiWaterWanted = hifiWanted && (hifiWaterDepthPipeline != nullptr) && (rt64_jfg_hifi_water[0].load(std::memory_order_relaxed) > 0.5f);
        // ... and the same copy for fire (soft edges, heat haze), when there is any.
        const bool hifiFireWanted = hifiWanted && (hifiWaterDepthPipeline != nullptr) && (rt64_jfg_hifi_fire[0].load(std::memory_order_relaxed) > 0.5f) &&
            (rt64_jfg_hifi_fire_count.load(std::memory_order_relaxed) > 0);
        // ... and for the air, whose fog grid needs each pixel's distance.
        const bool hifiAirWanted = hifiWanted && (hifiWaterDepthPipeline != nullptr) && (hifiAirPipeline != nullptr) && (hifiAirBuffer != nullptr) &&
            (rt64_jfg_hifi_air[0].load(std::memory_order_relaxed) > 0.5f);
        // ... and for the rain's splashes.
        const bool hifiRainWanted = hifiWanted && (hifiWaterDepthPipeline != nullptr) && (hifiRainPipeline != nullptr) &&
            (rt64_jfg_hifi_rain[0].load(std::memory_order_relaxed) > 0.5f) && (rt64_jfg_hifi_rain[1].load(std::memory_order_relaxed) > 0.001f);
        const bool hifiPictureWanted = hifiWaterWanted || hifiFireWanted || hifiAirWanted || hifiRainWanted;
        // ... and the anti-aliasing, which takes its own copy right before it blends.
        // Only on the biggest picture of the frame: the game also draws the scene into a small one of its own (the N64's
        // size), which would take the history's place every frame.
        const uint64_t hifiTaaArea = targetsPresent ? (uint64_t(fbStorage->colorTarget->width) * fbStorage->colorTarget->height) : 0;
        if (hifiWanted) {
            hifiTaaAreaSeen = std::max(hifiTaaAreaSeen, hifiTaaArea);
        }

        const bool hifiTaaWanted = hifiWanted && hifiTaaActive && (hifiTaaPipeline != nullptr) && (hifiWaterDepthPipeline != nullptr) &&
            (hifiTaaArea >= hifiTaaMainArea);
        const uint32_t SsaoMinDepthWrites = 12;
        const uint32_t sceneDrawCount = uint32_t(rasterScene.instanceIndices.size());
        uint32_t ssaoPosition = UINT32_MAX;
        uint32_t bloomPosition = UINT32_MAX;
        // JFG PORT: where fog, bloom and vignette go (right before the HUD), and the scene's picture is saved first (see
        // bloomSnapshots); UINT32_MAX when the scene gets none of them.
        uint32_t effectsPosition = UINT32_MAX;
        const uint32_t SsaoMarker = UINT32_MAX;
        const uint32_t EffectsMarker = UINT32_MAX - 1;
        // JFG PORT: on a draw's place in the order: its turn before High Fidelity's water (all of it, its solid part or its
        // faint part), or after it (see below).
        const uint32_t JfgUnderWaterDraw = 0x40000000U;
        const uint32_t JfgOverWaterDraw = 0x20000000U;
        const uint32_t JfgSolidPartDraw = 0x10000000U;
        const uint32_t JfgFaintPartDraw = 0x08000000U;
        const uint32_t JfgWaterSideMask = JfgUnderWaterDraw | JfgOverWaterDraw | JfgSolidPartDraw | JfgFaintPartDraw;
        thread_local std::vector<uint32_t> drawOrder;
        thread_local std::vector<uint32_t> deferredDraws;
        drawOrder.clear();
        deferredDraws.clear();
        // JFG PORT: in widescreen the colour buffer is wider than the game's 4:3 picture. The game only draws (and clears) its own
        // 4:3 area; what lies beyond is whatever was left from earlier frames, which showed up as old pictures at the sides of the
        // screen. The sides are cleared to black at the start of each 3D scene (below).
        const bool sidesWide = (fbStorage->colorTarget != nullptr) && (uint64_t(fbStorage->colorTarget->width) * 3ULL > uint64_t(fbStorage->colorTarget->height) * 4ULL + 6ULL);
        bool worldScene = false;
        const bool jfgPaused = sidesWide && (rt64_jfg_paused.load(std::memory_order_relaxed) != 0);
        int32_t sceneTop = INT32_MAX, sceneBottom = INT32_MIN; // vertical extent of the scene's depth-writing draws
        // The projection of the last perspective draw that wrote depth (the ambient occlusion pass rebuilds positions with it).
        float ssaoTanHalfFovY = 0.0f, ssaoNear = 0.0f, ssaoFar = 0.0f;
        float ssaoDepthScale = 0.5f, ssaoDepthOffset = 0.5f; // JFG PORT: ... and its viewport's depth range (the scene's copy)
        if (ssaoOn || bloomOn || sidesWide || fogWanted || vignetteWanted || hifiWanted) {
            uint32_t depthWrites = 0;
            uint32_t fogBlendWrites = 0; // depth-writing draws whose blender mixes in the fog colour (the game's own fog)
            uint32_t lastWritePosition = 0;
            uint32_t hudPosition = sceneDrawCount;
            for (uint32_t pos = 0; pos < sceneDrawCount; pos++) {
                const InstanceDrawCall &drawCall = instanceDrawCallVector[rasterScene.instanceIndices[pos]];
                const bool isTriangles = (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) ||
                    (drawCall.type == InstanceDrawCall::Type::RawTriangles) || (drawCall.type == InstanceDrawCall::Type::RegularRect);
                if (!isTriangles || drawCall.triangles.scissor.isEmpty()) {
                    continue;
                }

                const interop::OtherMode otherMode = drawCall.triangles.shaderDesc.otherMode;
                if (otherMode.zUpd()) {
                    depthWrites++;
                    // Blender inputs (bits 16-31 of the other mode, GBL_c1/GBL_c2): first cycle's P at 14-15 and M at 6-7 of
                    // blenderInputs(); 3 is G_BL_CLR_FOG.
                    const uint32_t blender = otherMode.blenderInputs();
                    if ((((blender >> 14) & 3U) == 3U) || (((blender >> 6) & 3U) == 3U)) {
                        fogBlendWrites++;
                    }
                    sceneTop = std::min(sceneTop, drawCall.triangles.scissor.top);
                    sceneBottom = std::max(sceneBottom, drawCall.triangles.scissor.bottom);
                    lastWritePosition = pos;
                    if (drawCall.triangles.jfgNear > 0.0f) {
                        ssaoTanHalfFovY = drawCall.triangles.jfgTanHalfFovY;
                        ssaoNear = drawCall.triangles.jfgNear;
                        ssaoFar = drawCall.triangles.jfgFar;
                        ssaoDepthScale = drawCall.triangles.jfgDepthScale;
                        ssaoDepthOffset = drawCall.triangles.jfgDepthOffset;
                    }
                }
                else if (!otherMode.zCmp() && (depthWrites >= SsaoMinDepthWrites)) {
                    hudPosition = pos;
                    break;
                }
            }

            worldScene = depthWrites >= SsaoMinDepthWrites;
            // Only a scene that fills the screen's height is the game's picture; the pause screen's character panel is a smaller
            // 3D scene whose edges must not be blacked out.
            if (worldScene && sidesWide && !jfgPaused && (uint64_t(std::max(sceneBottom - sceneTop, 0)) * 10ULL < uint64_t(fbStorage->colorTarget->height) * 9ULL)) {
                worldScene = false;
            }
            if (depthWrites >= SsaoMinDepthWrites) {
                ssaoPosition = (ssaoOn || hifiPictureWanted) ? (lastWritePosition + 1) : UINT32_MAX; // JFG PORT: water's copy of the scene goes there too
                const bool fullHeight = uint64_t(std::max(sceneBottom - sceneTop, 0)) * 10ULL >= uint64_t(fbStorage->colorTarget->height) * 9ULL;
                // The level's own fog shows when its scenery blends with the fog colour and the fog lies within the far plane.
                const bool gameFog = (fogBlendWrites > 0) && (rt64_jfg_fog_blocked.load(std::memory_order_relaxed) != 0);
                if (gameFog && fullHeight) {
                    rt64_jfg_fog_game_scenes.fetch_add(1, std::memory_order_relaxed);
                }

                hifiScene = hifiWanted && fullHeight;
                bloomPosition = (bloomOn || hifiScene) ? hudPosition : UINT32_MAX;
                fogScene = fogWanted && fullHeight && !gameFog;
                vignetteScene = vignetteWanted && fullHeight;
                if (bloomOn || fogScene || vignetteScene || jfgRayReflect || hifiScene) { // JFG PORT: reflections copy the picture there
                    effectsPosition = hudPosition;
                }
            }
        }

        if (ssaoPosition != UINT32_MAX) {
            // Draws that may move: from the last fill or no-depth-test draw before the occlusion pass onwards.
            uint32_t movableStart = 0;
            for (uint32_t pos = 0; pos < ssaoPosition; pos++) {
                const InstanceDrawCall &drawCall = instanceDrawCallVector[rasterScene.instanceIndices[pos]];
                const bool isTriangles = (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) ||
                    (drawCall.type == InstanceDrawCall::Type::RawTriangles) || (drawCall.type == InstanceDrawCall::Type::RegularRect);
                if (drawCall.type == InstanceDrawCall::Type::FillRect) {
                    movableStart = pos + 1;
                }
                else if (isTriangles && !drawCall.triangles.shaderDesc.otherMode.zCmp() && !drawCall.triangles.shaderDesc.otherMode.zUpd()) {
                    movableStart = pos + 1;
                }
            }

            for (uint32_t pos = 0; pos < sceneDrawCount; pos++) {
                if (pos == ssaoPosition) {
                    drawOrder.emplace_back(SsaoMarker);
                    drawOrder.insert(drawOrder.end(), deferredDraws.begin(), deferredDraws.end());
                }

                if (pos == effectsPosition) {
                    drawOrder.emplace_back(EffectsMarker);
                }

                const uint32_t index = rasterScene.instanceIndices[pos];
                const InstanceDrawCall &drawCall = instanceDrawCallVector[index];
                const bool isTriangles = (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) ||
                    (drawCall.type == InstanceDrawCall::Type::RawTriangles) || (drawCall.type == InstanceDrawCall::Type::RegularRect);
                if ((pos >= movableStart) && (pos < ssaoPosition) && isTriangles &&
                    drawCall.triangles.shaderDesc.otherMode.zCmp() && !drawCall.triangles.shaderDesc.otherMode.zUpd())
                {
                    deferredDraws.emplace_back(index);
                }
                else {
                    drawOrder.emplace_back(index);
                }
            }

            if (ssaoPosition == sceneDrawCount) {
                drawOrder.emplace_back(SsaoMarker);
                drawOrder.insert(drawOrder.end(), deferredDraws.begin(), deferredDraws.end());
            }

            if (effectsPosition == sceneDrawCount) {
                drawOrder.emplace_back(EffectsMarker);
            }
        }
        else {
            drawOrder.assign(rasterScene.instanceIndices.begin(), rasterScene.instanceIndices.end());
            if (effectsPosition != UINT32_MAX) {
                drawOrder.insert(drawOrder.begin() + effectsPosition, EffectsMarker);
            }
        }
        // JFG PORT: High Fidelity's water covers what is behind it with its copy of the scene, which has only solid things in it. So
        // right after that copy: the see-through draws drawn before the water (a fish's fins, shots) would be painted over.
        if (hifiScene && hifiWaterWanted) {
            rt64_jfg_hifi_water_scenes.fetch_add(1, std::memory_order_relaxed);
            auto markerAt = std::find(drawOrder.begin(), drawOrder.end(), SsaoMarker);
            if (markerAt != drawOrder.end()) {
                auto rangeEnd = std::find(markerAt, drawOrder.end(), EffectsMarker);
                auto waterEnd = std::stable_partition(markerAt + 1, rangeEnd, [&](uint32_t index) {
                    const InstanceDrawCall &drawCall = instanceDrawCallVector[index];
                    return (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) && drawCall.triangles.jfgLevel &&
                        (drawCall.triangles.shaderDesc.otherMode.zMode() == ZMODE_XLU) && !drawCall.triangles.shaderDesc.otherMode.zUpd();
                });

                // With water in the scene, what lies under it has to be in that copy, or the water covers it, or it is drawn over
                // the water as if it floated on it:
                // - Decals lie on something solid (the moss layer on a pool's wall): they go before the copy. They were held back
                //   with the other draws that write no depth, and went over the water unbent.
                // - Other see-through draws (a fish's fins, shots) are drawn twice: before the copy only what the water lies over
                //   (RASTER_JFG_UNDER, a ray tells per pixel), after the water only the rest (RASTER_JFG_OVER). The fins were
                //   drawn straight over the water while the fish they belong to was seen bent through it, a little off.
                //   The turn before is two draws: what is at least half there writes depth (RASTER_JFG_SOLID), or the water
                //   would take from the fin as much as from the bed far behind it; the rest (RASTER_JFG_FAINT) writes none.
                //   Only for the level's own pieces and for what lies wholly under the water (jfgUnderSheet): a blast or smoke
                //   that reaches out of it is drawn once, after the water.
                if (waterEnd != (markerAt + 1)) {
                    thread_local std::vector<uint32_t> jfgBeforeWater;
                    thread_local std::vector<uint32_t> jfgUnderWater;
                    thread_local std::vector<uint32_t> jfgAfterWater;
                    jfgBeforeWater.clear();
                    jfgUnderWater.clear();
                    jfgAfterWater.clear();
                    for (auto it = waterEnd; it != rangeEnd; it++) {
                        const InstanceDrawCall &drawCall = instanceDrawCallVector[*it];
                        const bool isTriangles = (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) ||
                            (drawCall.type == InstanceDrawCall::Type::RawTriangles) || (drawCall.type == InstanceDrawCall::Type::RegularRect);
                        const bool seeThrough = isTriangles && drawCall.triangles.shaderDesc.otherMode.zCmp() && !drawCall.triangles.shaderDesc.otherMode.zUpd();
                        if (seeThrough && (drawCall.triangles.shaderDesc.otherMode.zMode() == ZMODE_DEC)) {
                            jfgBeforeWater.emplace_back(*it);
                        }
                        else if (seeThrough && jfgRayFrame && (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) && drawCall.triangles.jfgUnderSheet) {
                            if (drawCall.triangles.jfgDepthPipeline != nullptr) {
                                jfgUnderWater.emplace_back(*it | JfgUnderWaterDraw | JfgSolidPartDraw);
                                jfgUnderWater.emplace_back(*it | JfgUnderWaterDraw | JfgFaintPartDraw);
                            }
                            else {
                                jfgUnderWater.emplace_back(*it | JfgUnderWaterDraw);
                            }

                            jfgAfterWater.emplace_back(*it | JfgOverWaterDraw);
                        }
                        else {
                            jfgAfterWater.emplace_back(*it);
                        }
                    }

                    drawOrder.erase(std::copy(jfgAfterWater.begin(), jfgAfterWater.end(), waterEnd), rangeEnd); // the decals left
                    jfgBeforeWater.insert(jfgBeforeWater.end(), jfgUnderWater.begin(), jfgUnderWater.end());
                    drawOrder.insert(markerAt, jfgBeforeWater.begin(), jfgBeforeWater.end());
                }
            }
        }

        // JFG PORT: ray-traced reflections (RasterPS, t76) take their colour from the 3D picture as it is here, before fog,
        // glow, vignette and the HUD, the frame after: copied (resolved when multisampled) into a texture of its own.
        auto copyReflectPicture = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            if ((jfgReflectPicture == nullptr) || (jfgReflectWidth != width) || (jfgReflectHeight != height) || (jfgReflectFormat != colorTarget->format)) {
                if (jfgReflectPicture != nullptr) {
                    bloomSnapshotRetired.emplace_back(std::move(jfgReflectPicture));
                }

                RenderClearValue clear = RenderClearValue::Color(RenderColor(), colorTarget->format);
                jfgReflectPicture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, colorTarget->format, RenderMultisampling(), &clear));
                if (jfgReflectPicture == nullptr) {
                    return;
                }

                jfgReflectPicture->setName("JFG Reflection Picture");
                jfgReflectWidth = width;
                jfgReflectHeight = height;
                jfgReflectFormat = colorTarget->format;
                descCommonSet->setTexture(descCommonSet->jfgPicture, jfgReflectPicture.get(), RenderTextureLayout::SHADER_READ);
            }

            if (colorTarget->multisampling.sampleCount > 1) {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::RESOLVE_SOURCE),
                    RenderTextureBarrier(jfgReflectPicture.get(), RenderTextureLayout::RESOLVE_DEST)
                });
                worker->commandList->resolveTexture(jfgReflectPicture.get(), colorTarget->texture.get());
            }
            else {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_SOURCE),
                    RenderTextureBarrier(jfgReflectPicture.get(), RenderTextureLayout::COPY_DEST)
                });
                worker->commandList->copyTexture(jfgReflectPicture.get(), colorTarget->texture.get());
            }

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(jfgReflectPicture.get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
        };

        // JFG PORT: keep the scene as it is now, before fog, glow and vignette go on (see bloomSnapshots): the next scene for this
        // colour buffer starts from it, so the parts the game does not draw again do not get the effects added again and again.
        auto takeSnapshot = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            {
                const RenderFormat snapshotFormat = colorTarget->format;
                const uint32_t snapshotSamples = colorTarget->multisampling.sampleCount;
                BloomSnapshot *snapshot = nullptr;
                for (const std::unique_ptr<BloomSnapshot> &entry : bloomSnapshots) {
                    if (entry->target == colorTarget) {
                        snapshot = entry.get();
                        break;
                    }
                }

                if (snapshot == nullptr) {
                    if (bloomSnapshots.size() >= 6) {
                        for (std::unique_ptr<BloomSnapshot> &entry : bloomSnapshots) {
                            bloomSnapshotRetired.emplace_back(std::move(entry->texture));
                        }

                        bloomSnapshots.clear();
                    }

                    bloomSnapshots.emplace_back(std::make_unique<BloomSnapshot>());
                    snapshot = bloomSnapshots.back().get();
                    snapshot->target = colorTarget;
                }

                if (snapshot->targetTexture != colorTarget->texture.get()) {
                    snapshot->targetTexture = colorTarget->texture.get();
                    snapshot->valid = false;
                }

                if ((snapshot->texture == nullptr) || (snapshot->width != width) || (snapshot->height != height) ||
                    (snapshot->format != snapshotFormat) || (snapshot->samples != snapshotSamples))
                {
                    if (snapshot->texture != nullptr) {
                        bloomSnapshotRetired.emplace_back(std::move(snapshot->texture));
                    }

                    snapshot->valid = false;
                    RenderClearValue snapshotClear = RenderClearValue::Color(RenderColor(), snapshotFormat);
                    snapshot->texture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, snapshotFormat, colorTarget->multisampling, &snapshotClear));
                    if (snapshot->texture != nullptr) {
                        snapshot->texture->setName("JFG Bloom Snapshot");
                        snapshot->width = width;
                        snapshot->height = height;
                        snapshot->format = snapshotFormat;
                        snapshot->samples = snapshotSamples;
                    }
                }

                if (snapshot->texture != nullptr) {
                    worker->commandList->barriers(RenderBarrierStage::COPY, {
                        RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_SOURCE),
                        RenderTextureBarrier(snapshot->texture.get(), RenderTextureLayout::COPY_DEST)
                    });
                    worker->commandList->copyTexture(snapshot->texture.get(), colorTarget->texture.get());
                    snapshot->valid = true;
                    snapshot->frame = jfgFrame;
                }
            }

            // Back to drawing into the scene target (depth stays read-only).
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE));
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            switchToGraphicsPipeline();
        };
        auto submitBloom = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            const uint32_t scale = std::max(1U, uint32_t(std::lround(height / 270.0)));
            BloomBuffers *buffers = getBloomBuffers(worker, (width + scale - 1) / scale, (height + scale - 1) / scale);
            if (buffers == nullptr) {
                return;
            }

            interop::BloomCB cb = {};
            cb.threshold = hifiScene ? 1.0f : rt64_jfg_bloom_threshold.load(std::memory_order_relaxed);
            cb.knee = hifiScene ? 0.5f : 0.1f;
            cb.intensity = hifiScene ? rt64_jfg_hifi_bloom.load(std::memory_order_relaxed) : rt64_jfg_bloom_intensity.load(std::memory_order_relaxed);
            cb.sigma = rt64_jfg_bloom_radius.load(std::memory_order_relaxed);
            cb.scale = scale;
            // High Fidelity's sun shafts and lens flare: where the sun is on the screen (through the view the water uses), fading
            // out as it goes off the screen's edge or round to the side.
            if (hifiScene && !jfgFrameData.empty()) {
                const interop::JfgFrame &fr = jfgFrameData[0];
                const float sx = float(fr.sunDir.x), sy = float(fr.sunDir.y), sz = float(fr.sunDir.z);
                const float vx = float(fr.worldToView[0].x) * sx + float(fr.worldToView[1].x) * sy + float(fr.worldToView[2].x) * sz;
                const float vy = float(fr.worldToView[0].y) * sx + float(fr.worldToView[1].y) * sy + float(fr.worldToView[2].y) * sz;
                const float vz = float(fr.worldToView[0].z) * sx + float(fr.worldToView[1].z) * sy + float(fr.worldToView[2].z) * sz;
                const float ahead = -vz;
                const float tanHalf = float(fr.reflect.z);
                const float aspect = float(width) / float(std::max(height, 1U));
                const float lens[5] = { rt64_jfg_hifi_lens[0].load(std::memory_order_relaxed), rt64_jfg_hifi_lens[1].load(std::memory_order_relaxed),
                    rt64_jfg_hifi_lens[2].load(std::memory_order_relaxed), rt64_jfg_hifi_lens[3].load(std::memory_order_relaxed), rt64_jfg_hifi_lens[4].load(std::memory_order_relaxed) };
                static const bool lensLog = std::getenv("JFG_HIFI_LENS_LOG") != nullptr;
                static uint32_t lensLogTick = 0;
                if (lensLog && ((++lensLogTick % 120) == 1)) {
                    fprintf(stderr, "[lens] sun %.2f %.2f %.2f on %.0f ahead %.3f tan %.3f view %.2f %.2f lens %.2f %.2f %.2f\n", sx, sy, sz, float(fr.sunDir.w), ahead, tanHalf, vx, vy, lens[0], lens[1], lens[2]);
                }

                // The sun High Fidelity's sky draws (hifi5.z), there even with the level's directional light off.
                const bool sunShows = (float(fr.sunDir.w) > 0.5f) || (float(fr.hifi5.z) > 0.5f);
                if (sunShows && (ahead > 0.05f) && (tanHalf > 0.0f) && ((lens[0] > 0.0f) || (lens[2] > 0.0f))) {
                    cb.sunU = vx / (ahead * aspect * tanHalf) * 0.5f + 0.5f;
                    cb.sunV = 0.5f - vy / (ahead * tanHalf) * 0.5f;
                    const float outside = std::max(std::max(-cb.sunU, cb.sunU - 1.0f), std::max(-cb.sunV, cb.sunV - 1.0f));
                    cb.sunFade = std::clamp(1.0f - outside / 0.35f, 0.0f, 1.0f) * std::clamp((ahead - 0.05f) / 0.25f, 0.0f, 1.0f);
                    cb.aspect = aspect;
                    cb.shafts = lens[0];
                    cb.shaftLength = std::clamp(lens[1], 0.05f, 1.0f);
                    cb.flare = lens[2];
                    cb.flareGhosts = lens[3];
                    cb.flareStreak = lens[4];
                    const float peak = std::max(float(fr.sunColor.x), std::max(float(fr.sunColor.y), float(fr.sunColor.z)));
                    cb.sunR = powf(std::max(float(fr.sunColor.x), 0.0f) / std::max(peak, 1e-3f), 2.2f);
                    cb.sunG = powf(std::max(float(fr.sunColor.y), 0.0f) / std::max(peak, 1e-3f), 2.2f);
                    cb.sunB = powf(std::max(float(fr.sunColor.z), 0.0f) / std::max(peak, 1e-3f), 2.2f);
                    if (peak < 1e-3f) {
                        cb.sunR = cb.sunG = cb.sunB = 1.0f; // no colour set: white
                    }
                }
            }
            RenderDescriptorSet *sceneSet = makeBloomDescriptorSet(worker, colorTarget->texture.get(), colorTarget->textureView.get());
            RenderDescriptorSet *bufferSet[2] = {
                makeBloomDescriptorSet(worker, buffers->texture[0].get(), buffers->textureView[0].get()),
                makeBloomDescriptorSet(worker, buffers->texture[1].get(), buffers->textureView[1].get())
            };

            const RenderViewport smallViewport(0.0f, 0.0f, float(buffers->width), float(buffers->height));
            const RenderRect smallRect(0, 0, int32_t(buffers->width), int32_t(buffers->height));
            auto bloomPass = [&](RenderPipeline *pipeline, RenderTexture *input, RenderTextureLayout inputLayout, uint32_t output, RenderDescriptorSet *set) {
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                    RenderTextureBarrier(input, inputLayout),
                    RenderTextureBarrier(buffers->texture[output].get(), RenderTextureLayout::COLOR_WRITE)
                });
                worker->commandList->setFramebuffer(buffers->framebuffer[output].get());
                worker->commandList->setPipeline(pipeline);
                worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
                worker->commandList->setGraphicsDescriptorSet(set, 0);
                worker->commandList->setViewports(smallViewport);
                worker->commandList->setScissors(smallRect);
                worker->commandList->setGraphicsPushConstants(0, &cb);
                worker->commandList->drawInstanced(3, 1, 0, 0);
            };

            // Bright parts of the scene, downsampled into buffer 0; blurred across into 1 and down back into 0.
            bloomPass(bloomExtractPipeline, colorTarget->texture.get(), RenderTextureLayout::SHADER_READ, 0, sceneSet);
            cb.directionX = 1; cb.directionY = 0;
            bloomPass(bloomBlurPipeline, buffers->texture[0].get(), RenderTextureLayout::SHADER_READ, 1, bufferSet[0]);
            cb.directionX = 0; cb.directionY = 1;
            bloomPass(bloomBlurPipeline, buffers->texture[1].get(), RenderTextureLayout::SHADER_READ, 0, bufferSet[1]);

            // Back to the scene target (depth stays read-only), add the bloom.
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            worker->commandList->setPipeline(bloomCompositePipeline);
            worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(bufferSet[0], 0);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(width), float(height)));
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(width), int32_t(height)));
            worker->commandList->setGraphicsPushConstants(0, &cb);
            worker->commandList->drawInstanced(3, 1, 0, 0);

            // Restore everything the scene's draws expect.
            switchToGraphicsPipeline();
        };
        // JFG PORT: ambient occlusion in two passes (see SsaoPS.hlsl): from the depth into the occlusion buffer, then blurred
        // (keeping edges) and multiplied into the scene.
        auto submitSsao = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            BloomBuffers *buffers = getBloomBuffers(worker, width, height, true);
            if (buffers == nullptr) {
                return;
            }

            switchToDepthRead();
            const RenderViewport fullViewport(0.0f, 0.0f, float(width), float(height));
            const RenderRect fullRect(0, 0, int32_t(width), int32_t(height));
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::COLOR_WRITE));
            worker->commandList->setFramebuffer(buffers->framebuffer[0].get());
            worker->commandList->setPipeline(jfgRayAO ? ssaoRayPipeline : ssaoPipeline);
            worker->commandList->setViewports(fullViewport);
            worker->commandList->setScissors(fullRect);
            interop::RasterParams ssaoParams = {};
            const float strength = jfgRayAO ? float(jfgFrameData[0].occlusion.y) : rt64_jfg_ssao_strength.load(std::memory_order_relaxed);
            const float radius = jfgRayAO ? float(jfgFrameData[0].occlusion.x) : rt64_jfg_ssao_radius.load(std::memory_order_relaxed);
            memcpy(&ssaoParams.padding.x, &strength, sizeof(float));
            memcpy(&ssaoParams.padding.y, &radius, sizeof(float));
            // The scene's own projection; without one, the field of view the game last set (camSetFOV) and its usual planes.
            const float fovTan = (ssaoNear > 0.0f) ? ssaoTanHalfFovY : rt64_jfg_fov_tan.load(std::memory_order_relaxed);
            memcpy(&ssaoParams.padding.z, &fovTan, sizeof(float));
            ssaoParams.screenScale.x = ssaoNear;
            ssaoParams.screenScale.y = ssaoFar;
            worker->commandList->setGraphicsPushConstants(0, &ssaoParams);
            worker->commandList->drawInstanced(3, 1, 0, 0);

            // Back to the scene target (depth stays read-only), blur the occlusion onto it.
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            worker->commandList->setPipeline(ssaoBlurPipeline);
            worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(makeBloomDescriptorSet(worker, buffers->texture[0].get(), buffers->textureView[0].get()), 0);
            worker->commandList->setViewports(fullViewport);
            worker->commandList->setScissors(fullRect);
            interop::BloomCB blurParams = {};
            worker->commandList->setGraphicsPushConstants(0, &blurParams);
            worker->commandList->drawInstanced(3, 1, 0, 0);

            // Restore everything the scene's draws expect.
            switchToGraphicsPipeline();
        };
        // JFG PORT: High Fidelity's water sees the scene as it is here, every solid thing drawn and nothing see-through yet:
        // copied (resolved when multisampled) into a texture of its own, with each pixel's distance in its alpha.
        auto submitHifiWaterPicture = [&](bool farthest = false) {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            if ((ssaoNear <= 0.0f) || (colorTarget->format != RenderTarget::colorBufferFormat(shaderLibrary->usesHDR))) {
                return;
            }

            if ((hifiWaterPicture == nullptr) || (hifiWaterWidth != width) || (hifiWaterHeight != height)) {
                if (hifiWaterPicture != nullptr) {
                    hifiWaterFramebufferRetired.emplace_back(std::move(hifiWaterFramebuffer));
                    bloomSnapshotRetired.emplace_back(std::move(hifiWaterPicture));
                }

                RenderClearValue clear = RenderClearValue::Color(RenderColor(), colorTarget->format);
                hifiWaterPicture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, colorTarget->format, RenderMultisampling(), &clear));
                if (hifiWaterPicture == nullptr) {
                    return;
                }

                hifiWaterPicture->setName("JFG Water Picture");
                const RenderTexture *colorTexture = hifiWaterPicture.get();
                hifiWaterFramebuffer = worker->device->createFramebuffer(RenderFramebufferDesc(&colorTexture, 1));
                hifiWaterWidth = width;
                hifiWaterHeight = height;
                descCommonSet->setTexture(descCommonSet->jfgWaterPicture, hifiWaterPicture.get(), RenderTextureLayout::SHADER_READ);
            }

            switchToDepthRead();
            if (colorTarget->multisampling.sampleCount > 1) {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::RESOLVE_SOURCE),
                    RenderTextureBarrier(hifiWaterPicture.get(), RenderTextureLayout::RESOLVE_DEST)
                });
                worker->commandList->resolveTexture(hifiWaterPicture.get(), colorTarget->texture.get());
            }
            else {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_SOURCE),
                    RenderTextureBarrier(hifiWaterPicture.get(), RenderTextureLayout::COPY_DEST)
                });
                worker->commandList->copyTexture(hifiWaterPicture.get(), colorTarget->texture.get());
            }

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiWaterPicture.get(), RenderTextureLayout::COLOR_WRITE));
            worker->commandList->setFramebuffer(hifiWaterFramebuffer.get());
            worker->commandList->setPipeline(hifiWaterDepthPipeline);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(width), float(height)));
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(width), int32_t(height)));
            interop::RasterParams waterParams = {};
            waterParams.screenScale.x = ssaoNear;
            waterParams.screenScale.y = ssaoFar;
            waterParams.screenOffset = { ssaoDepthScale, ssaoDepthOffset }; // the viewport's depth range
            waterParams.padding.x = farthest ? 1U : 0U; // each pixel's farthest sample (HifiWaterDepthPS)
            worker->commandList->setGraphicsPushConstants(0, &waterParams);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(hifiWaterPicture.get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            switchToGraphicsPipeline();
        };
        // JFG PORT: full-screen passes in the scene's own pipeline layout (see FogPS.hlsl / VignettePS.hlsl).
        auto submitFullScreen = [&](RenderPipeline *pipeline, const interop::RasterParams &params) {
            worker->commandList->setPipeline(pipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &params);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        auto submitFog = [&]() {
            interop::RasterParams fogParams = {};
            const float start = rt64_jfg_fog_start.load(std::memory_order_relaxed);
            const float end = rt64_jfg_fog_end.load(std::memory_order_relaxed);
            const float density = rt64_jfg_fog_density.load(std::memory_order_relaxed);
            const uint32_t color = rt64_jfg_fog_color.load(std::memory_order_relaxed);
            memcpy(&fogParams.padding.x, &start, sizeof(float));
            memcpy(&fogParams.padding.y, &end, sizeof(float));
            memcpy(&fogParams.padding.z, &density, sizeof(float));
            auto fogChannel = [&](uint32_t v) { return hifiScene ? hifiToLinear(float(v) / 255.0f) : (float(v) / 255.0f); };
            fogParams.screenScale.x = fogChannel((color >> 16) & 0xFF);
            fogParams.screenScale.y = fogChannel((color >> 8) & 0xFF);
            fogParams.screenOffset.x = fogChannel(color & 0xFF);
            submitFullScreen(fogPipeline, fogParams);
        };
        auto submitVignette = [&]() {
            interop::RasterParams vignetteParams = {};
            const float strength = rt64_jfg_vignette_strength.load(std::memory_order_relaxed);
            const float size = rt64_jfg_vignette_size.load(std::memory_order_relaxed);
            const float aspect = float(fbStorage->colorTarget->width) / float(std::max(fbStorage->colorTarget->height, 1U));
            memcpy(&vignetteParams.padding.x, &strength, sizeof(float));
            memcpy(&vignetteParams.padding.y, &size, sizeof(float));
            memcpy(&vignetteParams.padding.z, &aspect, sizeof(float));
            submitFullScreen(vignettePipeline, vignetteParams);
        };
        // JFG PORT: High Fidelity: its sky, once, in place of the game's dome: at half size into a float buffer, then scaled
        // onto the picture (the widescreen sides included), for the level to be drawn over.
        // With the game's sky kept (Keep the game's sky), the sky is made from its dome as drawn instead (game, below): the
        // dome is copied once drawn, then the same pass draws it at High Fidelity's brightness with the sun's glow and disc
        // on it, and fills the probe from it where this view sees it (a guess from the same height elsewhere until seen).
        bool hifiSkyDone = false;
        bool hifiGameSkyPending = false;  // the dome's draws came; the sky is made at the first draw after them
        float hifiGameSkyTanHalf = 0.0f;
        auto submitHifiSky = [&](float projTanHalf, bool game) {
            // The brightness measurement (t91), for a sky shown as painted: the 1 x 1 target, bound again when it is made anew.
            if (BloomBuffers *measure = getBloomBuffers(worker, 1, 1)) {
                if (measure->texture[0].get() != hifiExposureBound) {
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(measure->texture[0].get(), RenderTextureLayout::SHADER_READ));
                    descCommonSet->setTexture(descCommonSet->jfgExposure, measure->texture[0].get(), RenderTextureLayout::SHADER_READ, measure->textureView[0].get());
                    hifiExposureBound = measure->texture[0].get();
                }
            }
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            BloomBuffers *buffers = getBloomBuffers(worker, (width + 1) / 2, (height + 1) / 2);
            if (buffers == nullptr) {
                return;
            }

            switchToDepthRead();
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::COLOR_WRITE));
            worker->commandList->setFramebuffer(buffers->framebuffer[0].get());
            worker->commandList->setPipeline(hifiSkyPipeline);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(buffers->width), float(buffers->height)));
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(buffers->width), int32_t(buffers->height)));
            interop::RasterParams skyParams = {};
            const float aspect = float(width) / float(std::max(height, 1U));
            const float tanHalf = (projTanHalf > 0.0f) ? projTanHalf : 0.57735f;
            memcpy(&skyParams.padding.x, &aspect, sizeof(float));
            memcpy(&skyParams.padding.z, &tanHalf, sizeof(float));
            skyParams.padding.y = game ? 0x10U : 0U;
            skyParams.screenScale.x = float(buffers->width);
            skyParams.screenScale.y = float(buffers->height);
            worker->commandList->setGraphicsPushConstants(0, &skyParams);
            worker->commandList->drawInstanced(3, 1, 0, 0);

            // The same sky all round the camera into the probe, for the water's mirror (padding.y 1).
            if (hifiSkyProbeFramebuffer != nullptr) {
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiSkyProbe.get(), RenderTextureLayout::COLOR_WRITE));
                worker->commandList->setFramebuffer(hifiSkyProbeFramebuffer.get());
                worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(HifiSkyProbeWidth), float(HifiSkyProbeHeight)));
                worker->commandList->setScissors(RenderRect(0, 0, int32_t(HifiSkyProbeWidth), int32_t(HifiSkyProbeHeight)));
                interop::RasterParams probeParams = skyParams;
                probeParams.padding.y = 1U | (game ? 0x10U : 0U);
                probeParams.screenScale.x = float(HifiSkyProbeWidth);
                probeParams.screenScale.y = float(HifiSkyProbeHeight);
                if (game) {
                    // A new level (the dome not drawn for a while) or the sky before it High Fidelity's own: nothing seen yet.
                    if ((hifiGameSkyFrame == 0) || ((jfgFrame - hifiGameSkyFrame) > 20U)) {
                        worker->commandList->clearColor(0, RenderColor(0.0f, 0.0f, 0.0f, 0.0f));
                    }

                    if (hifiSkyFillPipeline != nullptr) {
                        interop::RasterParams fillParams = probeParams;
                        fillParams.padding.y = 2U | 0x10U;
                        worker->commandList->setPipeline(hifiSkyFillPipeline);
                        worker->commandList->setGraphicsPushConstants(0, &fillParams);
                        worker->commandList->drawInstanced(3, 1, 0, 0);
                        worker->commandList->setPipeline(hifiSkyPipeline);
                    }

                    hifiGameSkyFrame = jfgFrame;
                }
                else {
                    hifiGameSkyFrame = 0;
                }

                worker->commandList->setGraphicsPushConstants(0, &probeParams);
                worker->commandList->drawInstanced(3, 1, 0, 0);
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiSkyProbe.get(), RenderTextureLayout::SHADER_READ));
                hifiSkyProbeFrame = jfgFrame;
            }

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            worker->commandList->setPipeline(hifiSkyCompositePipeline);
            worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(makeBloomDescriptorSet(worker, buffers->texture[0].get(), buffers->textureView[0].get()), 0);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(width), float(height)));
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(width), int32_t(height)));
            interop::BloomCB cb = {};
            cb.intensity = 1.0f;
            cb.scale = 2;
            worker->commandList->setGraphicsPushConstants(0, &cb);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            switchToGraphicsPipeline();
        };
        // JFG PORT: High Fidelity with the game's sky kept: the dome as drawn so far copied (t90), then the sky made from it.
        auto submitHifiGameSky = [&](float projTanHalf) {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            if ((hifiGameSkyPicture == nullptr) || (hifiGameSkyWidth != width) || (hifiGameSkyHeight != height)) {
                if (hifiGameSkyPicture != nullptr) {
                    bloomSnapshotRetired.emplace_back(std::move(hifiGameSkyPicture));
                }

                RenderClearValue clear = RenderClearValue::Color(RenderColor(), colorTarget->format);
                hifiGameSkyPicture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, colorTarget->format, RenderMultisampling(), &clear));
                if (hifiGameSkyPicture == nullptr) {
                    return;
                }

                hifiGameSkyPicture->setName("JFG Game Sky");
                hifiGameSkyWidth = width;
                hifiGameSkyHeight = height;
                descCommonSet->setTexture(descCommonSet->jfgGameSky, hifiGameSkyPicture.get(), RenderTextureLayout::SHADER_READ);
            }

            switchToDepthRead();
            if (colorTarget->multisampling.sampleCount > 1) {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::RESOLVE_SOURCE),
                    RenderTextureBarrier(hifiGameSkyPicture.get(), RenderTextureLayout::RESOLVE_DEST)
                });
                worker->commandList->resolveTexture(hifiGameSkyPicture.get(), colorTarget->texture.get());
            }
            else {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_SOURCE),
                    RenderTextureBarrier(hifiGameSkyPicture.get(), RenderTextureLayout::COPY_DEST)
                });
                worker->commandList->copyTexture(hifiGameSkyPicture.get(), colorTarget->texture.get());
            }

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiGameSkyPicture.get(), RenderTextureLayout::SHADER_READ));
            submitHifiSky(projTanHalf, true);
        };
        // JFG PORT: High Fidelity: the picture's light multiplied by the exposure the eye has adapted to.
        auto submitHifiExposure = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            BloomBuffers *buffers = getBloomBuffers(worker, 1, 1);
            if (buffers == nullptr) {
                return;
            }

            interop::BloomCB cb = {};
            const bool first = (hifiMeasured != buffers->texture[0].get());
            hifiMeasured = buffers->texture[0].get();
            cb.intensity = first ? 1.0f : 0.02f; // about two seconds to adapt at 60 pictures a second
            cb.exposureBias = rt64_jfg_hifi_exposure.load(std::memory_order_relaxed);
            cb.autoExposure = rt64_jfg_hifi_auto_exposure.load(std::memory_order_relaxed);
            // How far it may brighten a dark view (BLOOM_EXPOSE, in threshold, which that pass has no other use for): 2.5 times
            // at the level's own ambient, none with the ambient at 0, so a level made dark in the lighting tool stays dark
            // (2026-12-10: level 168 at 1 % ambient was lifted three times, its last faint teal with it).
            cb.threshold = 1.0f + 1.5f * std::clamp(rt64_jfg_level_ambient.load(std::memory_order_relaxed), 0.0f, 1.0f);
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(buffers->framebuffer[0].get());
            worker->commandList->setPipeline(hifiMeasurePipeline);
            worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(makeBloomDescriptorSet(worker, colorTarget->texture.get(), colorTarget->textureView.get()), 0);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, 1.0f, 1.0f));
            worker->commandList->setScissors(RenderRect(0, 0, 1, 1));
            worker->commandList->setGraphicsPushConstants(0, &cb);
            worker->commandList->drawInstanced(3, 1, 0, 0);

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(buffers->texture[0].get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            worker->commandList->setPipeline(hifiExposePipeline);
            worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(makeBloomDescriptorSet(worker, buffers->texture[0].get(), buffers->textureView[0].get()), 0);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(colorTarget->width), float(colorTarget->height)));
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(colorTarget->width), int32_t(colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &cb);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            switchToGraphicsPipeline();
        };
        // JFG PORT: High Fidelity: light -> display colours, read from a resolved copy of the picture.
        auto submitHifiTonemap = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            if ((hifiPicture == nullptr) || (hifiPictureWidth != width) || (hifiPictureHeight != height)) {
                if (hifiPicture != nullptr) {
                    bloomSnapshotRetired.emplace_back(std::move(hifiPicture));
                }

                RenderClearValue clear = RenderClearValue::Color(RenderColor(), colorTarget->format);
                hifiPicture = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, colorTarget->format, RenderMultisampling(), &clear));
                if (hifiPicture == nullptr) {
                    return;
                }

                hifiPicture->setName("JFG High Fidelity Picture");
                hifiPictureWidth = width;
                hifiPictureHeight = height;
            }

            if (colorTarget->multisampling.sampleCount > 1) {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::RESOLVE_SOURCE),
                    RenderTextureBarrier(hifiPicture.get(), RenderTextureLayout::RESOLVE_DEST)
                });
                worker->commandList->resolveTexture(hifiPicture.get(), colorTarget->texture.get());
            }
            else {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_SOURCE),
                    RenderTextureBarrier(hifiPicture.get(), RenderTextureLayout::COPY_DEST)
                });
                worker->commandList->copyTexture(hifiPicture.get(), colorTarget->texture.get());
            }

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(hifiPicture.get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            interop::BloomCB cb = {};
            cb.saturation = rt64_jfg_hifi_saturation.load(std::memory_order_relaxed);
            cb.gamma = rt64_jfg_hifi_gamma.load(std::memory_order_relaxed);
            cb.padding4 = std::clamp(rt64_jfg_hifi_film.load(std::memory_order_relaxed), 0.0f, 1.0f); // Film look
            cb.liftR = rt64_jfg_hifi_lift[0].load(std::memory_order_relaxed);
            cb.liftG = rt64_jfg_hifi_lift[1].load(std::memory_order_relaxed);
            cb.liftB = rt64_jfg_hifi_lift[2].load(std::memory_order_relaxed);
            cb.gainR = rt64_jfg_hifi_gain[0].load(std::memory_order_relaxed);
            cb.gainG = rt64_jfg_hifi_gain[1].load(std::memory_order_relaxed);
            cb.gainB = rt64_jfg_hifi_gain[2].load(std::memory_order_relaxed);
            cb.padding2 = hifiTaaWanted ? std::clamp(rt64_jfg_hifi_taa[2].load(std::memory_order_relaxed), 0.0f, 1.0f) : 0.0f;
            // HDR output: how much brighter than paper white the highlights may go (the display's peak over it).
            cb.padding3 = (rt64_jfg_hdr_active.load(std::memory_order_relaxed) != 0) ?
                std::max(rt64_jfg_hdr_peak.load(std::memory_order_relaxed) / std::max(rt64_jfg_hdr_paper_white.load(std::memory_order_relaxed), 1.0f), 1.0f) : 0.0f;
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            worker->commandList->setPipeline(hifiTonemapPipeline);
            worker->commandList->setGraphicsPipelineLayout(bloomPipelineLayout);
            worker->commandList->setGraphicsDescriptorSet(makeBloomDescriptorSet(worker, hifiPicture.get(), nullptr), 0);
            worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(width), float(height)));
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(width), int32_t(height)));
            worker->commandList->setGraphicsPushConstants(0, &cb);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            switchToGraphicsPipeline();
        };
        // Right before the HUD: save the clean picture, then fog (so bloom glows over the fogged scene), bloom, vignette.
        // JFG PORT: High Fidelity's grass, tested against the world's depth and writing it: right after the solid scene, before the
        // see-through draws (flames, glows, water), which would otherwise be painted over by the grass behind them (it was drawn
        // over a campfire's flames, owner 2026-12-09); before the effects only when the scene has no such place.
        bool hifiGrassDrawn = false;
        auto submitHifiGrass = [&]() {
            RenderPipeline *pipeline = (jfgRayFrame && (hifiGrassRayPipeline != nullptr)) ? hifiGrassRayPipeline : hifiGrassPipeline;
            if (hifiGrassDrawn || (pipeline == nullptr) || (hifiGrassCount == 0) || (ssaoNear <= 0.0f)) {
                return;
            }

            hifiGrassDrawn = true;

            switchToDepthWrite();
            interop::RasterParams grassParams = {};
            const float aspect = float(fbStorage->colorTarget->width) / float(std::max(fbStorage->colorTarget->height, 1U));
            memcpy(&grassParams.padding.x, &aspect, sizeof(float));
            memcpy(&grassParams.padding.z, &ssaoTanHalfFovY, sizeof(float));
            // The view's height in pixels and its samples a pixel, so far blades keep about a pixel and a half of width
            // and give back what they don't cover through alpha to coverage (multisampled only).
            grassParams.padding.y = (std::min(fbStorage->colorTarget->multisampling.sampleCount, 255U) << 16) | std::min(fbStorage->colorTarget->height, 65535U);
            grassParams.screenScale.x = ssaoNear;
            grassParams.screenScale.y = ssaoFar;
            grassParams.screenOffset = { ssaoDepthScale, ssaoDepthOffset }; // the viewport's depth range
            worker->commandList->setPipeline(pipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &grassParams);
            worker->commandList->drawInstanced(hifiGrassCount * 15, 1, 0, 0);
            switchToDepthRead();
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        // JFG PORT: High Fidelity's embers, smoke and heat haze over the fires (HifiFire.hlsl), tested against the depth, not writing it.
        auto submitHifiFire = [&]() {
            const uint32_t fires = uint32_t(std::clamp(rt64_jfg_hifi_fire_count.load(std::memory_order_relaxed), 0, 8));
            if ((hifiFirePipeline == nullptr) || !hifiFireWanted || (fires == 0) || (ssaoNear <= 0.0f)) {
                return;
            }

            // Its heat haze adds the picture shifted by a few pixels less the picture as it is, read from the scene's copy.
            // With water in the scene that copy is from before the water was drawn: over water the haze of a blast or a
            // rocket's flame stamped an embossed image of the bed under the water onto its surface, seams of the bed's mesh and
            // all. So the copy is taken again here, of the scene as it stands.
            if (hifiWaterWanted) {
                submitHifiWaterPicture();
            }

            interop::RasterParams fireParams = {};
            const float aspect = float(fbStorage->colorTarget->width) / float(std::max(fbStorage->colorTarget->height, 1U));
            memcpy(&fireParams.padding.x, &aspect, sizeof(float));
            memcpy(&fireParams.padding.z, &ssaoTanHalfFovY, sizeof(float));
            fireParams.screenScale.x = ssaoNear;
            fireParams.screenScale.y = ssaoFar;
            fireParams.screenOffset = { ssaoDepthScale, ssaoDepthOffset }; // the viewport's depth range
            worker->commandList->setPipeline(hifiFirePipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &fireParams);
            worker->commandList->drawInstanced(fires * HifiFireQuadsPerFire * 6, 1, 0, 0);
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        // JFG PORT: High Fidelity's spray over the water (HifiSpray.hlsl): drops and mist where something disturbed it.
        auto submitHifiSpray = [&]() {
            if ((hifiSprayPipeline == nullptr) || !hifiWaterWanted || (hifiSprayRings == 0) || (ssaoNear <= 0.0f)) {
                return;
            }

            // A drop shows what's behind it, the water included: the scene's copy is taken again, as it stands.
            submitHifiWaterPicture();
            interop::RasterParams sprayParams = {};
            const float aspect = float(fbStorage->colorTarget->width) / float(std::max(fbStorage->colorTarget->height, 1U));
            memcpy(&sprayParams.padding.x, &aspect, sizeof(float));
            memcpy(&sprayParams.padding.z, &ssaoTanHalfFovY, sizeof(float));
            sprayParams.screenScale.x = ssaoNear;
            sprayParams.screenScale.y = ssaoFar;
            sprayParams.screenOffset = { ssaoDepthScale, ssaoDepthOffset }; // the viewport's depth range
            worker->commandList->setPipeline(hifiSprayPipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &sprayParams);
            worker->commandList->drawInstanced(hifiSprayRings * HifiSprayQuadsPerRing * 6, 1, 0, 0);
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        // JFG PORT: High Fidelity's air over the picture (HifiAir.hlsl), from the fog grid JfgFogCS.hlsl made before the frame.
        // JFG PORT: High Fidelity's view from under water (HifiUnder.hlsl), while the eye is under it.
        auto submitHifiUnder = [&]() {
            if (!hifiUnderWater || !hifiWaterWanted || (hifiUnderPipeline == nullptr) || (ssaoNear <= 0.0f)) {
                return;
            }

            // It writes the picture anew from the scene as it stands now, see-through draws and effects included: copied again,
            // with each pixel's farthest distance.
            submitHifiWaterPicture(true);
            interop::RasterParams underParams = {};
            worker->commandList->setPipeline(hifiUnderPipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &underParams);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        // JFG PORT: High Fidelity's temporal anti-aliasing (HifiTaa.hlsl): the scene as it stands copied with its distances,
        // blended with last frame's result where each point was, and the result kept for the next frame (t86).
        auto submitHifiTaa = [&]() {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            if (!hifiTaaWanted || (ssaoNear <= 0.0f) || (colorTarget->format != RenderTarget::colorBufferFormat(shaderLibrary->usesHDR))) {
                return;
            }

            const uint32_t width = colorTarget->width;
            const uint32_t height = colorTarget->height;
            bool fresh = false;
            if ((hifiTaaHistory == nullptr) || (hifiTaaWidth != width) || (hifiTaaHeight != height)) {
                if (hifiTaaHistory != nullptr) {
                    bloomSnapshotRetired.emplace_back(std::move(hifiTaaHistory));
                }

                RenderClearValue clear = RenderClearValue::Color(RenderColor(), colorTarget->format);
                hifiTaaHistory = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, colorTarget->format, RenderMultisampling(), &clear));
                if (hifiTaaHistory == nullptr) {
                    return;
                }

                hifiTaaHistory->setName("JFG TAA History");
                hifiTaaWidth = width;
                hifiTaaHeight = height;
                descCommonSet->setTexture(descCommonSet->jfgTaaHistory, hifiTaaHistory.get(), RenderTextureLayout::SHADER_READ);
                if (hifiTaaMotion != nullptr) {
                    bloomSnapshotRetired.emplace_back(std::move(hifiTaaMotion));
                }

                hifiTaaMotion = worker->device->createTexture(RenderTextureDesc::Texture2D(width, height, 1, RenderFormat::R16G16B16A16_FLOAT, RenderTextureFlag::STORAGE | RenderTextureFlag::UNORDERED_ACCESS));
                if (hifiTaaMotion != nullptr) {
                    hifiTaaMotion->setName("JFG TAA Motion");
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiTaaMotion.get(), RenderTextureLayout::GENERAL));
                    descCommonSet->setTexture(descCommonSet->jfgMotion, hifiTaaMotion.get(), RenderTextureLayout::GENERAL);
                }

                fresh = true;
            }

            hifiTaaAspect = float(width) / float(std::max(height, 1U));

            if (!fresh) {
                submitHifiWaterPicture(false);
                const float aspect = float(width) / float(std::max(height, 1U));
                interop::RasterParams taaParams = {};
                memcpy(&taaParams.padding.x, &aspect, sizeof(float));
                taaParams.screenScale.x = ssaoNear;
                taaParams.screenScale.y = ssaoFar;
                taaParams.screenOffset = { ssaoDepthScale, ssaoDepthOffset }; // the viewport's depth range
                if (hifiTaaMotion != nullptr) {
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiTaaMotion.get(), RenderTextureLayout::GENERAL)); // the scene's writes first
                }

                worker->commandList->setPipeline(hifiTaaPipeline);
                worker->commandList->setScissors(RenderRect(0, 0, int32_t(width), int32_t(height)));
                worker->commandList->setGraphicsPushConstants(0, &taaParams);
                worker->commandList->drawInstanced(3, 1, 0, 0);
                if (hifiTaaMotion != nullptr) {
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(hifiTaaMotion.get(), RenderTextureLayout::GENERAL)); // cleared before the next frame writes
                }
                previousPipeline = nullptr;
                previousScissor = RenderRect();
                previousCallType = InstanceDrawCall::Type::Unknown;
            }

            // The result, kept for the next frame.
            if (colorTarget->multisampling.sampleCount > 1) {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::RESOLVE_SOURCE),
                    RenderTextureBarrier(hifiTaaHistory.get(), RenderTextureLayout::RESOLVE_DEST)
                });
                worker->commandList->resolveTexture(hifiTaaHistory.get(), colorTarget->texture.get());
            }
            else {
                worker->commandList->barriers(RenderBarrierStage::COPY, {
                    RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_SOURCE),
                    RenderTextureBarrier(hifiTaaHistory.get(), RenderTextureLayout::COPY_DEST)
                });
                worker->commandList->copyTexture(hifiTaaHistory.get(), colorTarget->texture.get());
            }

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                RenderTextureBarrier(hifiTaaHistory.get(), RenderTextureLayout::SHADER_READ),
                RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE)
            });
            worker->commandList->setFramebuffer(fbStorage->colorWriteDepthRead.get());
            hifiTaaWritten = true;
        };
        auto submitHifiAir = [&]() {
            if (!hifiAirWanted || (ssaoNear <= 0.0f)) {
                return;
            }

            hifiAirAspect = float(fbStorage->colorTarget->width) / float(std::max(fbStorage->colorTarget->height, 1U));
            interop::RasterParams airParams = {};
            memcpy(&airParams.padding.x, &hifiAirAspect, sizeof(float));
            worker->commandList->setPipeline(hifiAirPipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &airParams);
            worker->commandList->drawInstanced(3, 1, 0, 0);
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        // JFG PORT: High Fidelity's rain (HifiRain.hlsl): drops around the camera and splashes where they land.
        auto submitHifiRain = [&]() {
            RenderPipeline *pipeline = (jfgRayFrame && (hifiRainRayPipeline != nullptr)) ? hifiRainRayPipeline : hifiRainPipeline;
            // Nor with the eye under water: the drops fell through the water as if it weren't there, and what falls on its
            // surface is lost in the view up through it anyway (HifiUnder.hlsl).
            if (!hifiRainWanted || (pipeline == nullptr) || (ssaoNear <= 0.0f) || hifiUnderWater) {
                return;
            }

            interop::RasterParams rainParams = {};
            const float aspect = float(fbStorage->colorTarget->width) / float(std::max(fbStorage->colorTarget->height, 1U));
            memcpy(&rainParams.padding.x, &aspect, sizeof(float));
            memcpy(&rainParams.padding.z, &ssaoTanHalfFovY, sizeof(float));
            rainParams.screenScale.x = ssaoNear;
            rainParams.screenScale.y = ssaoFar;
            rainParams.screenOffset = { ssaoDepthScale, ssaoDepthOffset }; // the viewport's depth range
            worker->commandList->setPipeline(pipeline);
            worker->commandList->setScissors(RenderRect(0, 0, int32_t(fbStorage->colorTarget->width), int32_t(fbStorage->colorTarget->height)));
            worker->commandList->setGraphicsPushConstants(0, &rainParams);
            worker->commandList->drawInstanced(HifiRainQuads * 6, 1, 0, 0);
            previousPipeline = nullptr;
            previousScissor = RenderRect();
            previousCallType = InstanceDrawCall::Type::Unknown;
        };
        auto submitEffects = [&]() {
            if (hifiScene) {
                submitHifiGrass();
                submitHifiFire();
                submitHifiSpray();
                submitHifiRain();
                submitHifiUnder();
                submitHifiTaa();
            }

            if (jfgRayReflect) {
                copyReflectPicture(); // JFG PORT
            }

            takeSnapshot();
            if (fogScene) {
                submitFog();
                rt64_jfg_fog_drawn.fetch_add(1, std::memory_order_relaxed);
            }

            if (hifiScene) {
                submitHifiExposure();
            }

            if (bloomPosition != UINT32_MAX) {
                submitBloom();
            }

            if (hifiScene) {
                submitHifiTonemap();
            }

            if (vignetteScene) {
                submitVignette();
            }
        };
        
        // JFG PORT: is this the first scene to draw into this colour buffer in this frame? Restoring the saved picture over the
        // buffer is only right then; later it would wipe what the earlier scenes of the frame (a backdrop, say) have drawn.
        bool firstSceneOnTarget = true;
        if (fbStorage->colorTarget != nullptr) {
            bool found = false;
            for (std::pair<const RenderTarget *, uint32_t> &touched : jfgTargetsTouched) {
                if (touched.first == fbStorage->colorTarget) {
                    firstSceneOnTarget = (touched.second != jfgFrame);
                    touched.second = jfgFrame;
                    found = true;
                    break;
                }
            }
            if (!found) {
                jfgTargetsTouched.emplace_back(fbStorage->colorTarget, jfgFrame);
            }
        }

        // JFG PORT: a scene without bloom (or fog / vignette) that draws into a colour buffer changes what the saved picture of that buffer was
        // made from (a fade to black, another screen), so the picture is dropped: restoring it later would bring back an old image.
        if ((effectsPosition == UINT32_MAX) && (sceneDrawCount > 0) && (fbStorage->colorTarget != nullptr)) {
            for (const std::unique_ptr<BloomSnapshot> &entry : bloomSnapshots) {
                if ((entry->target == fbStorage->colorTarget) && (entry->frame != jfgFrame)) {
                    entry->valid = false;
                }
            }
        }

        // JFG PORT: a scene that gets bloom (or fog / vignette) starts from the clean picture saved when the last one for this colour buffer was
        // made, so the parts the game does not draw again do not get the glow added to the old glow (see bloomSnapshots).
        if ((effectsPosition != UINT32_MAX) && firstSceneOnTarget) {
            RenderTarget *colorTarget = fbStorage->colorTarget;
            for (const std::unique_ptr<BloomSnapshot> &entry : bloomSnapshots) {
                if ((entry->target != colorTarget) || !entry->valid || (entry->texture == nullptr) || (entry->frame == jfgFrame) ||
                    (entry->targetTexture != colorTarget->texture.get()))
                {
                    continue;
                }

                if ((entry->width == colorTarget->width) && (entry->height == colorTarget->height) &&
                    (entry->format == colorTarget->format) && (entry->samples == colorTarget->multisampling.sampleCount))
                {
                    worker->commandList->barriers(RenderBarrierStage::COPY, {
                        RenderTextureBarrier(entry->texture.get(), RenderTextureLayout::COPY_SOURCE),
                        RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COPY_DEST)
                    });
                    worker->commandList->copyTexture(colorTarget->texture.get(), entry->texture.get());
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE));
                    worker->commandList->setFramebuffer(depthState ? fbStorage->colorWriteDepthRead.get() : fbStorage->colorDepthWrite.get());
                    switchToGraphicsPipeline();
                }

                entry->valid = false;
                break;
            }
        }

        if (sidesWide && (worldScene || jfgPaused) && ((jfgSidesClearedTarget != fbStorage->colorTarget) || (jfgSidesClearedFrame != jfgFrame))) {
            const RenderTarget *target = fbStorage->colorTarget;
            const int32_t fullWidth = int32_t(target->width);
            const int32_t sideWidth = (fullWidth - int32_t((uint64_t(target->height) * 4ULL) / 3ULL)) / 2;
            if (sideWidth > 0) {
                const RenderRect sides[2] = {
                    RenderRect(0, 0, sideWidth, int32_t(target->height)),
                    RenderRect(fullWidth - sideWidth, 0, fullWidth, int32_t(target->height))
                };
                worker->commandList->clearColor(0, RenderColor(0.0f, 0.0f, 0.0f, 1.0f), sides, 2);
            }

            jfgSidesClearedTarget = target;
            jfgSidesClearedFrame = jfgFrame;
        }

        bool hifiLinear = hifiScene; // JFG PORT: up to the tone map; the HUD after it draws as it always did
        bool hifiAirAfter = false; // JFG PORT: past the air over the solid scene: later draws take their own
        for (uint32_t order : drawOrder) {
            const bool orderMarker = (order == SsaoMarker) || (order == EffectsMarker);
            const uint32_t jfgWaterSide = orderMarker ? 0U : (order & JfgWaterSideMask);
            const uint32_t i = order & ~jfgWaterSide;
            if (i == SsaoMarker) {
                if (ssaoOn) {
                    submitSsao();
                }

                if (hifiScene) {
                    submitHifiGrass();
                }

                if (hifiScene && hifiPictureWanted) {
                    submitHifiWaterPicture();
                }

                if (hifiScene && hifiAirWanted && !(hifiUnderWater && hifiWaterWanted)) { // from under water, the water is what lies between
                    switchToDepthRead();
                    submitHifiAir();
                    hifiAirAfter = true;
                }

                continue;
            }
            else if (i == EffectsMarker) {
                switchToDepthRead();
                submitEffects();
                hifiLinear = false;
                hifiAirAfter = false;
                continue;
            }

            const InstanceDrawCall &drawCall = instanceDrawCallVector[i];
            switch (drawCall.type) {
            case InstanceDrawCall::Type::IndexedTriangles: 
            case InstanceDrawCall::Type::RawTriangles:
            case InstanceDrawCall::Type::RegularRect: {
                assert(fbStorage->colorTarget != nullptr);

                const bool typeDifferent = (drawCall.type != previousCallType);

                // JFG PORT: High Fidelity with the game's sky kept: its dome's draws go in as the game has them; at the first
                // draw after them, the sky is made from what they drew.
                if (hifiWanted && drawCall.triangles.jfgGameSky) {
                    hifiGameSkyPending = true;
                    hifiGameSkyTanHalf = drawCall.triangles.jfgTanHalfFovY;
                }
                else if (hifiWanted && hifiGameSkyPending && !hifiSkyDone && (hifiSkyPipeline != nullptr) && (hifiSkyCompositePipeline != nullptr)) {
                    hifiGameSkyPending = false;
                    hifiSkyDone = true;
                    submitHifiGameSky(hifiGameSkyTanHalf);
                }
                const bool testZDifferent = (drawCall.type == InstanceDrawCall::Type::IndexedTriangles) && (drawCall.triangles.vertexTestZ != previousVertexTestZ);
                if (typeDifferent || testZDifferent) {
                    switch (drawCall.type) {
                    case InstanceDrawCall::Type::IndexedTriangles:
                        worker->commandList->setVertexBuffers(0, indexedVertexViews.data(), uint32_t(indexedVertexViews.size()), vertexInputSlots.data());
                        worker->commandList->setIndexBuffer(drawCall.triangles.vertexTestZ ? &testZIndexBufferView : &indexBufferView);
                        previousVertexTestZ = drawCall.triangles.vertexTestZ;
                        break;
                    case InstanceDrawCall::Type::RawTriangles:
                    case InstanceDrawCall::Type::RegularRect:
                        worker->commandList->setVertexBuffers(0, rawVertexViews.data(), uint32_t(rawVertexViews.size()), vertexInputSlots.data());
                        worker->commandList->setIndexBuffer(nullptr);
                        break;
                    default:
                        assert(false && "Unknown draw call type.");
                        break;
                    };

                    previousCallType = drawCall.type;
                }

                const auto &triangles = drawCall.triangles;
                assert(triangles.pipeline != nullptr);

                // JFG PORT: High Fidelity's sky instead of the game's dome.
                // (Its draws can be a scene of their own, before the one with the world: not a hifiScene, as they write little depth.)
                if (hifiWanted && triangles.jfgSky && (hifiSkyPipeline != nullptr) && (hifiSkyCompositePipeline != nullptr)) {
                    if (!hifiSkyDone) {
                        hifiSkyDone = true;
                        submitHifiSky(triangles.jfgTanHalfFovY, false);
                    }

                    continue;
                }

                // Draw calls can sometimes end up with empty scissors and cause validation errors. We just skip them.
                if (triangles.scissor.isEmpty()) {
                    continue;
                }

                // A new pass must be started if decals are required and something wrote to the depth buffer before this call.
                const interop::OtherMode otherMode = triangles.shaderDesc.otherMode;
                bool depthDecal = (otherMode.zMode() == ZMODE_DEC);
                const bool jfgSolidPart = ((jfgWaterSide & JfgSolidPartDraw) != 0) && (triangles.jfgDepthPipeline != nullptr); // JFG PORT
                bool depthWrite = otherMode.zUpd() || jfgSolidPart;
                if (depthDecal) {
                    switchToDepthRead();
                }
                else if (!depthDecal && depthWrite) {
                    switchToDepthWrite();
                }

                // JFG PORT: the pause screens are 4:3 pictures. Their 3D objects (the planets of the map) reach beyond the picture,
                // which in widescreen would show in the sides, so nothing is drawn there while paused.
                RenderRect drawScissor = triangles.scissor;
                if (jfgPaused) {
                    const int32_t pictureWidth = int32_t((uint64_t(fbStorage->colorTarget->height) * 4ULL) / 3ULL);
                    const int32_t sideWidth = (int32_t(fbStorage->colorTarget->width) - pictureWidth) / 2;
                    drawScissor.left = std::max(drawScissor.left, sideWidth);
                    drawScissor.right = std::min(drawScissor.right, sideWidth + pictureWidth);
                    if (drawScissor.isEmpty()) {
                        continue;
                    }
                }

                if (previousScissor != drawScissor) {
                    worker->commandList->setScissors(drawScissor);
                    previousScissor = drawScissor;
                }

                const RenderPipeline *drawPipeline = jfgSolidPart ? triangles.jfgDepthPipeline : triangles.pipeline;
                if (previousPipeline != drawPipeline) {
                    worker->commandList->setPipeline(drawPipeline);
                    previousPipeline = drawPipeline;
                }
                
                rasterParams.renderIndex = i;
                rasterParams.screenScale = triangles.screenScale;
                rasterParams.screenOffset = triangles.screenOffset;
                // JFG PORT: High Fidelity's anti-aliasing moves the scene's 3D draws by this frame's fraction of a pixel.
                if (hifiTaaWanted && hifiScene && hifiLinear && (drawCall.type != InstanceDrawCall::Type::RegularRect)) {
                    rasterParams.screenOffset.x += hifiTaaJitter[0] * 2.0f / float(std::max(fbStorage->colorTarget->width, 1U));
                    rasterParams.screenOffset.y -= hifiTaaJitter[1] * 2.0f / float(std::max(fbStorage->colorTarget->height, 1U));
                }
                rasterParams.padding.x = ((drawCall.type == InstanceDrawCall::Type::IndexedTriangles) ? RASTER_JFG_INDEXED : 0) |
                    (jfgDebugWorld ? RASTER_JFG_DEBUG_WORLD : 0) | (triangles.jfgLevel ? RASTER_JFG_LEVEL : 0) | (triangles.jfgUnlit ? RASTER_JFG_UNLIT : 0) |
                    (jfgDebugNormal ? RASTER_JFG_DEBUG_NORMAL : 0) | (hifiLinear ? RASTER_JFG_LINEAR : 0) | (hifiAirAfter ? RASTER_JFG_AIR : 0) |
                    (jfgDebugShadow ? RASTER_JFG_DEBUG_SHADOW : 0) | ((jfgWaterSide & JfgUnderWaterDraw) ? RASTER_JFG_UNDER : 0) |
                    ((jfgWaterSide & JfgOverWaterDraw) ? RASTER_JFG_OVER : 0) | ((jfgWaterSide & JfgSolidPartDraw) ? RASTER_JFG_SOLID : 0) |
                    ((jfgWaterSide & JfgFaintPartDraw) ? RASTER_JFG_FAINT : 0) | ((hifiLinear ? jfgShadowsHifi : jfgShadows) << 16) | (jfgAmbient << 24); // JFG PORT: see RasterVS, RasterPS
                // JFG PORT: High Fidelity's anti-aliasing: characters and objects (not the level) that write depth say how they moved.
                if (hifiTaaWanted && hifiScene && hifiLinear && (hifiTaaMotion != nullptr) && depthWrite && !triangles.jfgLevel &&
                    (drawCall.type == InstanceDrawCall::Type::IndexedTriangles)) {
                    rasterParams.padding.x |= RASTER_JFG_MOTION;
                }
                if (hifiLinear && triangles.jfgShaft) {
                    rasterParams.padding.x |= RASTER_JFG_SHAFT;
                }
                rasterParams.padding.y = jfgPixelLights ? (jfgLightCount | (jfgRemoverCount << 16)) : 0; // JFG PORT: lights, then switched-off ones
                memcpy(&rasterParams.padding.z, &jfgFacing, sizeof(float));
                worker->commandList->setGraphicsPushConstants(0, &rasterParams);

                drawCallTriangles(drawCall);

                // Simulate dither noise.
                if (triangles.postBlendDitherNoise) {
                    if (triangles.postBlendDitherNoiseNegative) {
                        worker->commandList->setPipeline(postBlendDitherNoiseSubNegativePipeline);
                    }
                    else {
                        worker->commandList->setPipeline(postBlendDitherNoiseAddPipeline);
                        drawCallTriangles(drawCall);

                        worker->commandList->setPipeline(postBlendDitherNoiseSubPipeline);
                    }

                    drawCallTriangles(drawCall);
                    previousPipeline = nullptr;
                }

                break;
            };
            case InstanceDrawCall::Type::FillRect: {
                const auto &clearRect = drawCall.clearRect;
                RenderTarget *chosenTarget = (fbStorage->colorTarget != nullptr) ? fbStorage->colorTarget : fbStorage->depthTarget;
                bool rectCoversWholeTarget = (clearRect.rect.left == 0) && (clearRect.rect.top == 0) && (uint32_t(clearRect.rect.right) == chosenTarget->width) && (uint32_t(clearRect.rect.bottom) == chosenTarget->height);
                const RenderRect *clearRects = rectCoversWholeTarget ? nullptr : &clearRect.rect;
                uint32_t clearRectCount = rectCoversWholeTarget ? 0 : 1;
                if (fbStorage->colorTarget != nullptr) {
                    RenderColor fillColor = clearRect.color;
                    if (hifiLinear) { // JFG PORT
                        fillColor.r = hifiToLinear(fillColor.r);
                        fillColor.g = hifiToLinear(fillColor.g);
                        fillColor.b = hifiToLinear(fillColor.b);
                    }

                    worker->commandList->clearColor(0, fillColor, clearRects, clearRectCount);
                }
                else {
                    worker->commandList->clearDepth(true, clearRect.depth, clearRects, clearRectCount);
                }

                break;
            };
            case InstanceDrawCall::Type::VertexTestZ: {
                assert(testZIndexBuffer != nullptr);
                assert(fbStorage->colorTarget != nullptr);

                const interop::RSPVertexTestZCB &testZCB = drawCall.vertexTestZ;
                switchToDepthRead();

                const bool useMSAA = (fbStorage->colorTarget->multisampling.sampleCount > 0);
                const auto &rspVertexTestZ = useMSAA ? shaderLibrary->rspVertexTestZMS : shaderLibrary->rspVertexTestZ;
                worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderBufferBarrier(testZIndexBuffer, RenderBufferAccess::WRITE));
                worker->commandList->setPipeline(rspVertexTestZ.pipeline.get());
                worker->commandList->setComputePipelineLayout(rspVertexTestZ.pipelineLayout.get());
                worker->commandList->setComputePushConstants(0, &testZCB);
                worker->commandList->setComputeDescriptorSet(vertexTestZSet->get(), 0);
                worker->commandList->setComputeDescriptorSet(descRealFbSet, 1);
                worker->commandList->dispatch(1, 1, 1);
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderBufferBarrier(testZIndexBuffer, RenderBufferAccess::READ));

                switchToGraphicsPipeline();
                break;
            };
            default:
                // Do nothing.
                break;
            }
        }


        // Mark targets for resolve.
        if (fbStorage->colorTarget != nullptr) {
            fbStorage->colorTarget->markForResolve();
        }

        if (fbStorage->depthTarget != nullptr) {
            fbStorage->depthTarget->markForResolve();
        }
    }

    // JFG PORT: bloom buffers for one size (see submitRasterScene); with ssao, the ambient occlusion buffer (one texture).
    FramebufferRenderer::BloomBuffers *FramebufferRenderer::getBloomBuffers(RenderWorker *worker, uint32_t width, uint32_t height, bool ssao) {
        std::vector<std::unique_ptr<BloomBuffers>> &bloomBuffers = ssao ? this->ssaoBuffers : this->bloomBuffers;
        for (const std::unique_ptr<BloomBuffers> &buffers : bloomBuffers) {
            if ((buffers->width == width) && (buffers->height == height)) {
                return buffers.get();
            }
        }

        // Window resized many times: retire the old sizes; they are freed once this workload has finished.
        if (bloomBuffers.size() >= 4) {
            for (std::unique_ptr<BloomBuffers> &buffers : bloomBuffers) {
                bloomBuffersRetired.emplace_back(std::move(buffers));
            }

            bloomBuffers.clear();
        }

        std::unique_ptr<BloomBuffers> buffers = std::make_unique<BloomBuffers>();
        buffers->width = width;
        buffers->height = height;
        const RenderFormat format = RasterShaderUber::BloomBufferFormat;
        RenderClearValue clearValue = RenderClearValue::Color(RenderColor(), format);
        for (uint32_t i = 0; i < (ssao ? 1U : 2U); i++) {
            buffers->texture[i] = worker->device->createTexture(RenderTextureDesc::ColorTarget(width, height, format, RenderMultisampling(), &clearValue));
            if (buffers->texture[i] == nullptr) {
                return nullptr;
            }

            buffers->texture[i]->setName(ssao ? std::string("JFG Ambient Occlusion") : ("JFG Bloom #" + std::to_string(i)));
            buffers->textureView[i] = buffers->texture[i]->createTextureView(RenderTextureViewDesc::Texture2D(format));
            const RenderTexture *colorTexture = buffers->texture[i].get();
            buffers->framebuffer[i] = worker->device->createFramebuffer(RenderFramebufferDesc(&colorTexture, 1));
        }

        bloomBuffers.emplace_back(std::move(buffers));
        return bloomBuffers.back().get();
    }

    RenderDescriptorSet *FramebufferRenderer::makeBloomDescriptorSet(RenderWorker *worker, RenderTexture *texture, RenderTextureView *textureView) {
        std::unique_ptr<RenderTargetCopyDescriptorSet> set = std::make_unique<RenderTargetCopyDescriptorSet>(worker->device);
        set->setTexture(set->gInput, texture, RenderTextureLayout::SHADER_READ, textureView);
        bloomDescriptorSets.emplace_back(std::move(set));
        return bloomDescriptorSets.back()->get();
    }

    void FramebufferRenderer::updateMultisampling() {
        dummyColorTargetView.reset();
        dummyDepthTargetView.reset();
        dummyColorTarget.reset();
        dummyDepthTarget.reset();
#   if RT_ENABLED
        if (rtResources != nullptr) {
            rtResources->updateMultisampling();
        }
#   endif
    }

#if RT_ENABLED
    void FramebufferRenderer::updateRaytracingScene(RenderWorker *worker, const RaytracingScene &rtScene) {
        auto &rtParams = rtResources->rtParams;
        const bool lumaActive = rtScene.presetScene.luminanceRange > 0.0f;

        // Only use jitter when an upscaler is active.
        Upscaler *upscaler = rtResources->getUpscaler(rtResources->upscalerMode);
        bool jitterActive = rtResources->upscaleActive && (upscaler != nullptr);
        if (jitterActive) {
            const int phaseCount = upscaler->getJitterPhaseCount(rtResources->textureWidth, rtScene.screenWidth);
            rtParams.pixelJitter = HaltonJitter(frameParams.frameCount, phaseCount);
        }
        else {
            rtParams.pixelJitter = { 0.0f, 0.0f };
        }

        rtParams.viewport.x = rtScene.viewport.x;
        rtParams.viewport.y = rtScene.viewport.y;
        rtParams.viewport.z = rtScene.viewport.width;
        rtParams.viewport.w = rtScene.viewport.height;

        const auto &preset = rtScene.presetScene;
        rtParams.ambientBaseColor = hlslpp::float4(preset.ambientBaseColor, 0.0f);
        rtParams.ambientNoGIColor = hlslpp::float4(preset.ambientNoGIColor, 0.0f);
        rtParams.eyeLightDiffuseColor = hlslpp::float4(preset.eyeLightDiffuseColor, 0.0f);
        rtParams.eyeLightSpecularColor = hlslpp::float4(preset.eyeLightSpecularColor, 0.0f);
        rtParams.giDiffuseStrength = preset.giDiffuseStrength;
        rtParams.giBackgroundStrength = preset.giBackgroundStrength;
        rtParams.tonemapExposure = preset.tonemapExposure;
        rtParams.tonemapWhite = preset.tonemapWhite;
        rtParams.tonemapBlack = preset.tonemapBlack;

        const auto &proj = rtScene.curProjMatrix;
        rtParams.fovRadians = fovFromProj(proj);
        rtParams.nearDist = nearPlaneFromProj(proj);
        rtParams.farDist = farPlaneFromProj(proj);

        if (isnan(rtParams.fovRadians)) {
            rtParams.fovRadians = 0.75f;
        }

        if (isnan(rtParams.nearDist)) {
            rtParams.nearDist = 1.0f;
        }

        if (isnan(rtParams.farDist)) {
            rtParams.farDist = 1000.0f;
        }

        rtParams.view = rtScene.curViewMatrix;
        rtParams.projection = rtScene.curProjMatrix;

        rtParams.viewI = hlslpp::inverse(rtParams.view);
        rtParams.projectionI = hlslpp::inverse(rtParams.projection);
        rtParams.viewProj = hlslpp::mul(rtParams.view, rtParams.projection);
        rtParams.prevViewProj = hlslpp::mul(rtScene.prevViewMatrix, rtScene.prevProjMatrix);

        // TODO: There's probably a way to compute this without calculating the FOV/Near/Far values.
        // Pinhole camera vectors to generate non-normalized ray direction.
        // TODO: Make a fake target and focal distance at the midpoint of the near/far planes
        // until the game sends that data in some way in the future.
        const float FocalDistance = (rtParams.nearDist + rtParams.farDist) / 2.0f;
        const hlslpp::float3 Up(0.0f, 1.0f, 0.0f);
        const hlslpp::float3 Pos = viewPositionFrom(rtParams.viewI);
        const hlslpp::float3 Target = Pos + viewDirectionFrom(rtParams.viewI) * FocalDistance;
        hlslpp::float3 cameraW = hlslpp::normalize(Target - Pos) * FocalDistance;
        hlslpp::float3 cameraU = hlslpp::normalize(hlslpp::cross(cameraW, Up));
        hlslpp::float3 cameraV = hlslpp::normalize(hlslpp::cross(cameraU, cameraW));
        const float ulen = FocalDistance * std::tan(rtParams.fovRadians * 0.5f);// * rtParams.aspectRatio;
        const float vlen = FocalDistance * std::tan(rtParams.fovRadians * 0.5f);
        cameraU = cameraU * ulen;
        cameraV = cameraV * vlen;
        rtParams.cameraU = hlslpp::float4(cameraU, 0.0f);
        rtParams.cameraV = hlslpp::float4(cameraV, 0.0f);
        rtParams.cameraW = hlslpp::float4(cameraW, 0.0f);

        // Enable light reprojection if denoising is enabled.
#   ifdef DI_REPROJECTION_SUPPORT
        globalParamsBufferData.diReproject = !rtResources->skipReprojection && denoiserEnabled && (globalParamsBufferData.diSamples > 0) && (rtResources->upscalerMode != UpscaleMode::DLSS) ? 1 : 0;
#   else
        rtParams.diReproject = 0;
#   endif

        rtParams.giReproject = !rtResources->skipReprojection && rtResources->denoiserEnabled && (rtParams.giSamples > 0) && (rtResources->upscalerMode != UpscaleMode::DLSS) ? 1 : 0;
        rtParams.binaryLockMask = (rtResources->upscalerMode != UpscaleMode::FSR);
        rtParams.interleavedRastersCount = interleavedRastersCount;
        
        Framebuffer &framebuffer = framebufferVector[framebufferCount - 1];
        RenderDescriptorSet *descRealDepthSet = framebuffer.descRealFbSet->get();
        RenderDescriptorSet *descriptorSets[] = { descCommonSet->get(), descTextureSet->get(), descTextureSet->get(), descRealDepthSet };
        rtResources->updateTopLevelASResources(worker, instanceDrawCallVector, rtScene.instanceIndices);
        rtResources->createShaderBindingTable(worker, rtState, descriptorSets, uint32_t(std::size(descriptorSets)), hitGroupVector);
        rtResources->updateLightsBuffer(worker, rtScene);
    }
    
    void FramebufferRenderer::submitRaytracingScene(RenderWorker *worker, RenderTarget *colorTarget, const RaytracingScene &rtScene) {
        // Unbind any render targets.
        worker->commandList->setFramebuffer(nullptr);

        // Resolve the color target if necessary before using it as the RT scene background.
        colorTarget->resolveTarget(worker, shaderLibrary);
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(colorTarget->getResolvedTexture(), RenderTextureLayout::SHADER_READ));

        if (rtResources->transitionOutputBuffers) {
            RenderTextureBarrier afterCreationBarriers[] = {
                RenderTextureBarrier(rtResources->viewDirectionTexture.get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->shadingPositionTexture.get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->shadingNormalTexture.get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->shadingSpecularTexture.get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->instanceIdTexture.get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->directLightTexture[0].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->directLightTexture[1].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->indirectLightTexture[0].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->indirectLightTexture[1].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->normalRoughnessTexture[0].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->normalRoughnessTexture[1].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->filteredDirectLightTexture[0].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->filteredDirectLightTexture[1].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->filteredIndirectLightTexture[0].get(), RenderTextureLayout::GENERAL),
                RenderTextureBarrier(rtResources->filteredIndirectLightTexture[1].get(), RenderTextureLayout::GENERAL)
            };

            worker->commandList->barriers(RenderBarrierStage::COMPUTE, afterCreationBarriers, uint32_t(std::size(afterCreationBarriers)));
            rtResources->transitionOutputBuffers = false;
        }

        // Make sure all these buffers are usable as UAVs.
        RenderTextureBarrier preDispatchBarriers[] = {
            RenderTextureBarrier(rtResources->diffuseTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->reflectionTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->refractionTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->transparentTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->flowTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->reactiveMaskTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->lockMaskTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->depthTexture[0].get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->depthTexture[1].get(), RenderTextureLayout::GENERAL)
        };

        worker->commandList->barriers(RenderBarrierStage::COMPUTE, preDispatchBarriers, uint32_t(std::size(preDispatchBarriers)));
        
        // Bind pipeline and dispatch primary rays.
        RT64_LOG_PRINTF("Dispatching primary rays");
        Framebuffer &framebuffer = framebufferVector[framebufferCount - 1];
        RenderDescriptorSet *descRealFbSet = framebuffer.descRealFbSet->get();
        rtResources->shaderBindingTableInfo.groups.rayGen.startIndex = 0;
        worker->commandList->setPipeline(rtState->pipeline.get());
        worker->commandList->setRaytracingPipelineLayout(rtPipelineLayout);
        worker->commandList->setRaytracingDescriptorSet(descCommonSet->get(), 0);
        worker->commandList->setRaytracingDescriptorSet(descTextureSet->get(), 1);
        worker->commandList->setRaytracingDescriptorSet(descTextureSet->get(), 2);
        worker->commandList->setRaytracingDescriptorSet(descRealFbSet, 3);
        worker->commandList->traceRays(rtResources->textureWidth, rtResources->textureHeight, 1, rtResources->shaderBindingTableBuffer->at(0), rtResources->shaderBindingTableInfo.groups);

        // Barriers for shading buffers before dispatching secondary rays.
        RenderTextureBarrier shadingBarriers[] = {
            RenderTextureBarrier(rtResources->instanceIdTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->shadingPositionTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->viewDirectionTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->shadingNormalTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->shadingSpecularTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->reflectionTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->refractionTexture.get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->normalRoughnessTexture[rtResources->swapBuffers ? 1 : 0].get(), RenderTextureLayout::GENERAL),
        };

        worker->commandList->barriers(RenderBarrierStage::COMPUTE, shadingBarriers, uint32_t(std::size(shadingBarriers)));

        // Dispatch rays for direct light.
        RT64_LOG_PRINTF("Dispatching direct light rays");
        rtResources->shaderBindingTableInfo.groups.rayGen.startIndex = 1;
        worker->commandList->traceRays(rtResources->textureWidth, rtResources->textureHeight, 1, rtResources->shaderBindingTableBuffer->at(0), rtResources->shaderBindingTableInfo.groups);

        // Dispatch rays for indirect light.
        RT64_LOG_PRINTF("Dispatching indirect light rays");
        rtResources->shaderBindingTableInfo.groups.rayGen.startIndex = 2;
        worker->commandList->traceRays(rtResources->textureWidth, rtResources->textureHeight, 1, rtResources->shaderBindingTableBuffer->at(0), rtResources->shaderBindingTableInfo.groups);

        // Wait until indirect light is done before dispatching reflection or refraction rays.
        // TODO: This is only required to prevent simultaneous usage of the anyhit buffers.
        // This barrier can be removed if this no longer happens, resulting in less serialization of the commands.
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->indirectLightTexture[rtResources->swapBuffers ? 1 : 0].get(), RenderTextureLayout::GENERAL));

        // Dispatch rays for refraction.
        RT64_LOG_PRINTF("Dispatching refraction rays");
        rtResources->shaderBindingTableInfo.groups.rayGen.startIndex = 4;
        worker->commandList->traceRays(rtResources->textureWidth, rtResources->textureHeight, 1, rtResources->shaderBindingTableBuffer->at(0), rtResources->shaderBindingTableInfo.groups);

        // Wait until refraction is done before dispatching reflection rays.
        // TODO: This is only required to prevent simultaneous usage of the anyhit buffers.
        // This barrier can be removed if this no longer happens, resulting in less serialization of the commands.
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->refractionTexture.get(), RenderTextureLayout::GENERAL));

        // Reflection passes.
        int reflections = rtResources->maxReflections;
        while (reflections > 0) {
            // Dispatch rays for reflection.
            RT64_LOG_PRINTF("Dispatching reflection rays");
            rtResources->shaderBindingTableInfo.groups.rayGen.startIndex = 3;
            worker->commandList->traceRays(rtResources->textureWidth, rtResources->textureHeight, 1, rtResources->shaderBindingTableBuffer->at(0), rtResources->shaderBindingTableInfo.groups);
            reflections--;

            // Add a barrier to wait for the input UAVs to be finished if there's more passes left to be done.
            if (reflections > 0) {
                RenderTextureBarrier newInputBarriers[] = {
                    RenderTextureBarrier(rtResources->viewDirectionTexture.get(), RenderTextureLayout::GENERAL),
                    RenderTextureBarrier(rtResources->shadingNormalTexture.get(), RenderTextureLayout::GENERAL),
                    RenderTextureBarrier(rtResources->instanceIdTexture.get(), RenderTextureLayout::GENERAL),
                    RenderTextureBarrier(rtResources->reflectionTexture.get(), RenderTextureLayout::GENERAL)
                };

                worker->commandList->barriers(RenderBarrierStage::COMPUTE, newInputBarriers, uint32_t(std::size(newInputBarriers)));
            }
        }

        // Copy direct light raw buffer to the first direct filtered buffer.
        {
            RenderTexture *source = rtResources->directLightTexture[rtResources->swapBuffers ? 1 : 0].get();
            RenderTexture *dest = rtResources->filteredDirectLightTexture[1].get();

            RenderTextureBarrier beforeCopyBarriers[] = {
                RenderTextureBarrier(source, RenderTextureLayout::COPY_SOURCE),
                RenderTextureBarrier(dest, RenderTextureLayout::COPY_DEST)
            };

            worker->commandList->barriers(RenderBarrierStage::COPY, beforeCopyBarriers, uint32_t(std::size(beforeCopyBarriers)));
            worker->commandList->copyTexture(dest, source);

            RenderTextureBarrier afterCopyBarriers[] = {
                RenderTextureBarrier(source, RenderTextureLayout::GENERAL),
                RenderTextureBarrier(dest, RenderTextureLayout::SHADER_READ)
            };

            worker->commandList->barriers(RenderBarrierStage::COMPUTE, afterCopyBarriers, uint32_t(std::size(afterCopyBarriers)));
        }

        // Copy indirect light raw buffer to the first indirect filtered buffer.
        bool denoiseGI = rtResources->denoiserEnabled && (rtResources->rtParams.giSamples > 0) && (rtResources->upscalerMode != UpscaleMode::DLSS);
        {
            RenderTexture *source = rtResources->indirectLightTexture[rtResources->swapBuffers ? 1 : 0].get();
            RenderTexture *dest = rtResources->filteredIndirectLightTexture[denoiseGI ? 0 : 1].get();

            RenderTextureBarrier beforeCopyBarriers[] = {
                RenderTextureBarrier(source, RenderTextureLayout::COPY_SOURCE),
                RenderTextureBarrier(dest, RenderTextureLayout::COPY_DEST)
            };

            worker->commandList->barriers(RenderBarrierStage::COPY, beforeCopyBarriers, uint32_t(std::size(beforeCopyBarriers)));
            worker->commandList->copyTexture(dest, source);

            RenderTextureBarrier afterCopyBarriers[] = {
                RenderTextureBarrier(source, RenderTextureLayout::GENERAL),
                RenderTextureBarrier(dest, RenderTextureLayout::SHADER_READ)
            };

            worker->commandList->barriers(RenderBarrierStage::COMPUTE, afterCopyBarriers, uint32_t(std::size(afterCopyBarriers)));
        }

        // Apply a gaussian filter to the indirect light with a compute shader.
        if (denoiseGI) {
            for (int i = 0; i < 5; i++) {
                const uint32_t ThreadGroupWorkCount = 8;
                uint32_t dispatchX = (rtResources->textureWidth + ThreadGroupWorkCount - 1) / ThreadGroupWorkCount;
                uint32_t dispatchY = (rtResources->textureHeight + ThreadGroupWorkCount - 1) / ThreadGroupWorkCount;
                const ShaderRecord &gaussianFilter = shaderLibrary->gaussianFilterRGB3x3;
                interop::TextureCB textureCB;
                textureCB.TextureSize = { rtResources->textureWidth, rtResources->textureHeight };
                textureCB.TexelSize = { 1.0f / rtResources->textureWidth, 1.0f / rtResources->textureHeight };

                worker->commandList->setPipeline(gaussianFilter.pipeline.get());
                worker->commandList->setComputePipelineLayout(gaussianFilter.pipelineLayout.get());
                worker->commandList->setComputePushConstants(0, &textureCB);
                worker->commandList->setComputeDescriptorSet(rtResources->indirectFilterSets[i % 2]->get(), 0);
                worker->commandList->dispatch(dispatchX, dispatchY, 1);

                RenderTextureBarrier afterBlurBarriers[] = {
                    RenderTextureBarrier(rtResources->filteredIndirectLightTexture[(i % 2) ? 1 : 0].get(), RenderTextureLayout::GENERAL),
                    RenderTextureBarrier(rtResources->filteredIndirectLightTexture[(i % 2) ? 0 : 1].get(), RenderTextureLayout::SHADER_READ)
                };

                worker->commandList->barriers(RenderBarrierStage::COMPUTE, afterBlurBarriers, uint32_t(std::size(afterBlurBarriers)));
            }
        }

        // Compose the output buffer.
        RenderTexture *rtOutputCur = rtResources->outputTexture[rtResources->swapBuffers ? 1 : 0].get();

        // Barriers for shading buffers after rays are finished.
        RenderTextureBarrier afterDispatchBarriers[] = {
            RenderTextureBarrier(rtOutputCur, RenderTextureLayout::COLOR_WRITE),
            RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE),
            RenderTextureBarrier(rtResources->diffuseTexture.get(), RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(rtResources->reflectionTexture.get(), RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(rtResources->refractionTexture.get(), RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(rtResources->transparentTexture.get(), RenderTextureLayout::SHADER_READ)
        };

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, afterDispatchBarriers, uint32_t(std::size(afterDispatchBarriers)));

        // Set the output as the current render target.
        worker->commandList->setFramebuffer(rtResources->outputFramebuffer[rtResources->swapBuffers ? 1 : 0].get());

        // Apply the scissor and viewport to the size of the output texture.
        worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(rtResources->textureWidth), float(rtResources->textureHeight)));
        worker->commandList->setScissors(RenderRect(0, 0, rtResources->textureWidth, rtResources->textureHeight));

        // Draw the raytracing output.
        RT64_LOG_PRINTF("Composing the raytracing output");
        const ShaderRecord &composeShader = shaderLibrary->compose;
        worker->commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        worker->commandList->setPipeline(composeShader.pipeline.get());
        worker->commandList->setGraphicsPipelineLayout(composeShader.pipelineLayout.get());
        worker->commandList->setGraphicsDescriptorSet(rtResources->composeSet->get(), 0);
        worker->commandList->drawInstanced(3, 1, 0, 0);

        // Switch resources to the correct states after composing the image
        RenderTextureBarrier afterComposeBarriers[] = {
            RenderTextureBarrier(rtOutputCur, RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(rtResources->filteredDirectLightTexture[1].get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->filteredIndirectLightTexture[1].get(), RenderTextureLayout::GENERAL),
            RenderTextureBarrier(rtResources->flowTexture.get(), RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(rtResources->reactiveMaskTexture.get(), RenderTextureLayout::SHADER_READ),
            RenderTextureBarrier(rtResources->lockMaskTexture.get(), RenderTextureLayout::SHADER_READ)
        };

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, afterComposeBarriers, uint32_t(std::size(afterComposeBarriers)));

        const bool lumaActive = rtScene.presetScene.luminanceRange > 0.0f;
        if (lumaActive) {
            const uint32_t ThreadGroupWorkRegionDim = 8;
            worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->downscaledOutputTexture.get(), RenderTextureLayout::GENERAL));

            RT64_LOG_PRINTF("Do the downscaling shader");
            {
                // Execute the compute shader for downscaling the image.
                const ShaderRecord &bicubicScaling = shaderLibrary->bicubicScaling;
                uint32_t dispatchX = ((rtResources->textureWidth / 8) + ThreadGroupWorkRegionDim - 1) / ThreadGroupWorkRegionDim;
                uint32_t dispatchY = ((rtResources->textureHeight / 8) + ThreadGroupWorkRegionDim - 1) / ThreadGroupWorkRegionDim;
                interop::BicubicCB bicubicCB;
                bicubicCB.InputResolution = { rtResources->textureWidth, rtResources->textureHeight };
                bicubicCB.OutputResolution = { rtResources->textureWidth / 8, rtResources->textureHeight / 8 };
                worker->commandList->setPipeline(bicubicScaling.pipeline.get());
                worker->commandList->setComputePipelineLayout(bicubicScaling.pipelineLayout.get());
                worker->commandList->setComputePushConstants(0, &bicubicCB);
                worker->commandList->setComputeDescriptorSet(rtResources->downscaleSet->get(), 0);
                worker->commandList->dispatch(dispatchX, dispatchY, 1);
            }


            worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->downscaledOutputTexture.get(), RenderTextureLayout::GENERAL));

            RT64_LOG_PRINTF("Do the luminance histogram shader");
            {
                // Execute the compute shader for the luminance histogram.
                const ShaderRecord &luminanceHistogram = shaderLibrary->luminanceHistogram;
                uint32_t dispatchX = ((rtResources->textureWidth / 8) + ThreadGroupWorkRegionDim - 1) / ThreadGroupWorkRegionDim;
                uint32_t dispatchY = ((rtResources->textureHeight / 8) + ThreadGroupWorkRegionDim - 1) / ThreadGroupWorkRegionDim;
                interop::LuminanceHistogramCB histogramCB;
                histogramCB.inputWidth = rtResources->textureWidth / 8;
                histogramCB.inputHeight = rtResources->textureHeight / 8;
                histogramCB.minLuminance = rtScene.presetScene.minLuminance;
                histogramCB.oneOverLuminanceRange = 1.0f / rtScene.presetScene.luminanceRange;
                worker->commandList->setPipeline(luminanceHistogram.pipeline.get());
                worker->commandList->setComputePipelineLayout(luminanceHistogram.pipelineLayout.get());
                worker->commandList->setComputePushConstants(0, &histogramCB);
                worker->commandList->setComputeDescriptorSet(rtResources->lumaSet->get(), 0);
                worker->commandList->dispatch(dispatchX, dispatchY, 1);
            }

            worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->downscaledOutputTexture.get(), RenderTextureLayout::SHADER_READ));

            RT64_LOG_PRINTF("Do the luminance average shader");
            {
                // Execute the compute shader for the luminance histogram average.
                const ShaderRecord &histogramAverage = shaderLibrary->histogramAverage;
                interop::HistogramAverageCB averageCB;
                averageCB.pixelCount = (rtResources->textureWidth / 8) * (rtResources->textureHeight / 8);
                averageCB.minLuminance = rtScene.presetScene.minLuminance;
                averageCB.luminanceRange = rtScene.presetScene.luminanceRange;
                averageCB.timeDelta = rtScene.deltaTime;
                averageCB.tau = rtScene.presetScene.lumaUpdateTime;
                worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->lumaAverageTexture.get(), RenderTextureLayout::GENERAL));
                worker->commandList->setPipeline(histogramAverage.pipeline.get());
                worker->commandList->setComputePipelineLayout(histogramAverage.pipelineLayout.get());
                worker->commandList->setComputePushConstants(0, &averageCB);
                worker->commandList->setComputeDescriptorSet(rtResources->lumaAvgSet->get(), 0);
                worker->commandList->dispatch(ThreadGroupWorkRegionDim, ThreadGroupWorkRegionDim, 1);
                worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->lumaAverageTexture.get(), RenderTextureLayout::SHADER_READ));
            }

            RT64_LOG_PRINTF("Do the histogram clear shader");
            {
                // Execute the compute shader for clearing the luminance histogram.
                const ShaderRecord &histogramClear = shaderLibrary->histogramClear;
                worker->commandList->setPipeline(histogramClear.pipeline.get());
                worker->commandList->setComputePipelineLayout(histogramClear.pipelineLayout.get());
                worker->commandList->setComputeDescriptorSet(rtResources->lumaClearSet->get(), 0);
                worker->commandList->dispatch(ThreadGroupWorkRegionDim, ThreadGroupWorkRegionDim, 1);
            }
        }
        else {
            RT64_LOG_PRINTF("Do the histogram set shader");
            {
                // Execute the compute shader for setting the luminance value.
                const ShaderRecord &histogramSet = shaderLibrary->histogramSet;
                interop::HistogramSetCB setCB;
                setCB.luminanceValue = rtScene.presetScene.minLuminance;
                worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderTextureBarrier(rtResources->lumaAverageTexture.get(), RenderTextureLayout::GENERAL));
                worker->commandList->setPipeline(histogramSet.pipeline.get());
                worker->commandList->setComputePipelineLayout(histogramSet.pipelineLayout.get());
                worker->commandList->setComputePushConstants(0, &setCB);
                worker->commandList->setComputeDescriptorSet(rtResources->lumaSetSet->get(), 0);
                worker->commandList->dispatch(1, 1, 1);
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, RenderTextureBarrier(rtResources->lumaAverageTexture.get(), RenderTextureLayout::SHADER_READ));
            }
        }

        Upscaler *upscaler = rtResources->getUpscaler(rtResources->upscalerMode);
        const bool upscalerActive = rtResources->upscaleActive && (upscaler != nullptr);
        if (upscalerActive) {
            thread_local std::vector<RenderTextureBarrier> beforeBarriers;
            thread_local std::vector<RenderTextureBarrier> afterBarriers;
            beforeBarriers.clear();
            afterBarriers.clear();

            beforeBarriers.push_back(RenderTextureBarrier(rtResources->upscaledOutputTexture.get(), RenderTextureLayout::GENERAL));
            afterBarriers.push_back(RenderTextureBarrier(rtResources->upscaledOutputTexture.get(), RenderTextureLayout::SHADER_READ));
            RenderTexture *rtDepthCur = rtResources->depthTexture[rtResources->swapBuffers ? 1 : 0].get();
            if (upscaler->requiresNonShaderResourceInputs()) {
                for (RenderTexture *res : { rtOutputCur, rtResources->flowTexture.get(), rtResources->reactiveMaskTexture.get(), rtResources->lockMaskTexture.get(), rtDepthCur }) {
                    beforeBarriers.push_back(RenderTextureBarrier(res, RenderTextureLayout::SHADER_READ));
                    afterBarriers.push_back(RenderTextureBarrier(res, RenderTextureLayout::SHADER_READ));
                }
            }

            worker->commandList->barriers(RenderBarrierStage::COMPUTE, beforeBarriers);

            Upscaler::UpscaleParameters params;
            params.inRect = { 0, 0, static_cast<int>(rtResources->textureWidth), static_cast<int>(rtResources->textureHeight) };
            params.inDiffuseAlbedo = rtResources->diffuseTexture.get();
            params.inSpecularAlbedo = rtResources->shadingSpecularTexture.get();
            params.inNormalRoughness = rtResources->normalRoughnessTexture[rtResources->swapBuffers ? 1 : 0].get();
            params.inColor = rtOutputCur;
            params.inFlow = rtResources->flowTexture.get();
            params.inReactiveMask = rtResources->upscalerReactiveMask ? rtResources->reactiveMaskTexture.get() : nullptr;
            params.inLockMask = rtResources->upscalerLockMask ? rtResources->lockMaskTexture.get() : nullptr;
            params.inDepth = rtDepthCur;
            params.outColor = rtResources->upscaledOutputTexture.get();
            params.jitterX = -rtResources->rtParams.pixelJitter.x;
            params.jitterY = -rtResources->rtParams.pixelJitter.y;
            params.deltaTime = rtScene.deltaTime * 1000.0f;
            params.nearPlane = rtResources->rtParams.nearDist;
            params.farPlane = rtResources->rtParams.farDist;
            params.fovY = rtResources->rtParams.fovRadians;
            params.resetAccumulation = false; // TODO: Make this configurable via the API.
            upscaler->upscale(worker, params);

            worker->commandList->barriers(RenderBarrierStage::GRAPHICS, afterBarriers);
        }

        // Set the final render target. Apply the same scissor and viewport that was determined for the raytracing step.
        worker->commandList->setFramebuffer(colorTarget->textureFramebuffer.get());
        worker->commandList->setViewports(rtScene.viewport);
        worker->commandList->setScissors(rtScene.scissor);
        worker->commandList->setVertexBuffers(0, nullptr, 0, nullptr);

        // Draw final output.
        const ShaderRecord &postProcess = shaderLibrary->postProcess;
        worker->commandList->setPipeline(postProcess.pipeline.get());
        worker->commandList->setGraphicsPipelineLayout(postProcess.pipelineLayout.get());
        worker->commandList->setGraphicsDescriptorSet(rtResources->postProcessSet->get(), 0);
        worker->commandList->drawInstanced(3, 1, 0, 0);

        // Draw debug view on top.
        if (rtResources->rtParams.visualizationMode != interop::VisualizationMode::Final) {
            const ShaderRecord &debugShader = shaderLibrary->debug;
            worker->commandList->setPipeline(debugShader.pipeline.get());
            worker->commandList->setGraphicsPipelineLayout(debugShader.pipelineLayout.get());
            worker->commandList->setGraphicsDescriptorSet(descCommonSet->get(), 0);
            worker->commandList->setGraphicsDescriptorSet(descTextureSet->get(), 1);
            worker->commandList->setGraphicsDescriptorSet(descTextureSet->get(), 2);
            worker->commandList->setGraphicsDescriptorSet(descRealFbSet, 3);
            worker->commandList->drawInstanced(3, 1, 0, 0);
        }

        // Mark targets for resolve.
        colorTarget->markForResolve();
    }
#endif

    void FramebufferRenderer::submitRSPSmoothNormalCompute(RenderWorker *worker, const OutputBuffers *outputBuffers) {
        if (rspSmoothNormalVector.empty()) {
            return;
        }
        
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderBufferBarrier(outputBuffers->worldNormBuffer.buffer.get(), RenderBufferAccess::WRITE));

        const int ThreadGroupSize = 64;
        const auto &rspSmoothNormal = shaderLibrary->rspSmoothNormal;
        for (const RSPSmoothNormalGenerationCB &cb : rspSmoothNormalVector) {
            const uint32_t triangleCount = cb.indexCount / 3;
            const uint32_t dispatchCount = (triangleCount + ThreadGroupSize - 1) / ThreadGroupSize;
            worker->commandList->setPipeline(rspSmoothNormal.pipeline.get());
            worker->commandList->setComputePipelineLayout(rspSmoothNormal.pipelineLayout.get());
            worker->commandList->setComputePushConstants(0, &cb);
            worker->commandList->setComputeDescriptorSet(smoothDescSet->get(), 0);
            worker->commandList->dispatch(dispatchCount, 1, 1);
        }
    }

    void FramebufferRenderer::recordSetup(RenderWorker *worker, std::vector<BufferUploader *> bufferUploaders, RSPProcessor *rspProcessor,
        VertexProcessor *vertexProcessor, const OutputBuffers *outputBuffers, bool rtEnabled) {
        if (!dummyColorTargetTransitioned) {
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, RenderTextureBarrier(dummyColorTarget.get(), RenderTextureLayout::SHADER_READ));
            dummyColorTargetTransitioned = true;
        }

        if (!dummyDepthTargetTransitioned) {
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, RenderTextureBarrier(dummyDepthTarget.get(), RenderTextureLayout::DEPTH_READ));
            dummyDepthTargetTransitioned = true;
        }

        for (BufferUploader *uploader : bufferUploaders) {
            uploader->commandListBeforeBarriers(worker);
        }

        shaderUploader->commandListBeforeBarriers(worker);

        for (BufferUploader *uploader : bufferUploaders) {
            uploader->commandListCopyResources(worker);
        }

        shaderUploader->commandListCopyResources(worker);

        for (BufferUploader *uploader : bufferUploaders) {
            uploader->commandListAfterBarriers(worker);
        }

        if (rspProcessor != nullptr) {
            rspProcessor->recordCommandList(worker, shaderLibrary, outputBuffers);
        }

        if (vertexProcessor != nullptr) {
            vertexProcessor->recordCommandList(worker, shaderLibrary, outputBuffers);
        }

#   if RT_ENABLED
        if (rtEnabled) {
            assert(rtResources != nullptr);
            if (!rtResources->bottomLevelASVector.empty()) {
                if (!rspSmoothNormalVector.empty()) {
                    submitRSPSmoothNormalCompute(worker, outputBuffers);
                }

                rtResources->submitBottomLevelASCreation(worker);
                rtResources->submitTopLevelASCreation(worker);
            }
        }
#   endif

        shaderUploader->commandListAfterBarriers(worker);
        pendingUploaders = bufferUploaders;
        recordJfgShadows(worker); // JFG PORT: after the world positions and the uploads
        recordJfgScene(worker, outputBuffers); // JFG PORT: ... and the shadow casters for ray-traced shadows
        recordJfgProbes(worker, outputBuffers); // JFG PORT: ... and the indirect light's probes
        recordJfgFog(worker); // JFG PORT: ... and High Fidelity's air

        if (!dynamicTextureBarrierVector.empty()) {
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, dynamicTextureBarrierVector);
        }
    }

    void FramebufferRenderer::recordFramebuffer(RenderWorker *worker, uint32_t framebufferIndex) {
        // Submit all transition barriers first.
        thread_local std::vector<RenderTextureBarrier> startBarriers;
        startBarriers.clear();

        const Framebuffer &framebuffer = framebufferVector[framebufferIndex];
        for (RenderTarget *target : framebuffer.transitionRenderTargetSet) {
            startBarriers.emplace_back(RenderTextureBarrier(target->getResolvedTexture(), RenderTextureLayout::SHADER_READ));
        }
        
        const RenderTargetDrawCall &targetDrawCall = framebuffer.renderTargetDrawCall;
        RenderTarget *colorTarget = targetDrawCall.fbStorage->colorTarget;
        RenderTarget *depthTarget = targetDrawCall.fbStorage->depthTarget;
        if (colorTarget != nullptr) {
            startBarriers.emplace_back(RenderTextureBarrier(colorTarget->texture.get(), RenderTextureLayout::COLOR_WRITE));
        }

        startBarriers.emplace_back(RenderTextureBarrier(depthTarget->texture.get(), RenderTextureLayout::DEPTH_WRITE));
        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, startBarriers);

        bool depthState = false;
        worker->commandList->setFramebuffer(targetDrawCall.fbStorage->colorDepthWrite.get());
        for (const auto &pair : targetDrawCall.sceneIndices) {
#       if RT_ENABLED
            if (pair.second) {
                const auto &rtScene = targetDrawCall.rtScenes[pair.first];

                // Draw all the interleaved rasterized buffers that will be used in the render target.
                thread_local std::vector<RenderTextureBarrier> interleavedBarriers;
                interleavedBarriers.clear();
                for (uint32_t i = 0; i < interleavedRastersCount; i++) {
                    bool interleavedDepthState = false;
                    const uint32_t sceneIndex = rtScene.interleavedRasters[i].rasterSceneIndex;
                    RenderTarget *colorRenderTarget = rtResources->interleavedColorTargetVector[i].get();
                    RenderTarget *depthRenderTarget = rtResources->interleavedDepthTargetVector[i].get();
                    worker->commandList->barriers(RenderBarrierStage::GRAPHICS, {
                        RenderTextureBarrier(colorRenderTarget->texture.get(), RenderTextureLayout::COLOR_WRITE),
                        RenderTextureBarrier(depthRenderTarget->texture.get(), RenderTextureLayout::DEPTH_WRITE)
                    });

                    RenderFramebufferStorage *fbStorage = rtResources->interleavedFramebufferStorageVector[i].get();
                    worker->commandList->setFramebuffer(fbStorage->colorDepthWrite.get());
                    worker->commandList->clearColor();
                    worker->commandList->clearDepth();

                    submitDepthAccess(worker, fbStorage, false, interleavedDepthState);
                    submitRasterScene(worker, framebuffer, fbStorage, targetDrawCall.rasterScenes[sceneIndex], interleavedDepthState);

                    // Resolve the interleaved scene.
                    // TODO: Depth textures need to be thrown into a separate view vector for multisampled textures.
                    fbStorage->colorTarget->resolveTarget(worker, shaderLibrary);

                    interleavedBarriers.emplace_back(RenderTextureBarrier(colorRenderTarget->texture.get(), RenderTextureLayout::SHADER_READ));
                    interleavedBarriers.emplace_back(RenderTextureBarrier(depthRenderTarget->texture.get(), RenderTextureLayout::DEPTH_READ));
                }

                if (!interleavedBarriers.empty()) {
                    worker->commandList->barriers(RenderBarrierStage::COMPUTE, interleavedBarriers);
                }

                submitDepthAccess(worker, targetDrawCall.fbStorage, true, depthState);
                submitRaytracingScene(worker, targetDrawCall.fbStorage->colorTarget, rtScene);
            }
            else
#       endif
            {
                const RasterScene &rasterScene = targetDrawCall.rasterScenes[pair.first];
                submitDepthAccess(worker, targetDrawCall.fbStorage, false, depthState);
                submitRasterScene(worker, framebuffer, targetDrawCall.fbStorage, rasterScene, depthState);
            }
        }
    }

    void FramebufferRenderer::waitForUploaders() {
        shaderUploader->wait();

        for (BufferUploader *uploader : pendingUploaders) {
            uploader->wait();
        }
    }

#if RT_ENABLED
    void FramebufferRenderer::setRaytracingConfig(const RaytracingConfiguration &rtConfig, bool resolutionChanged) {
        assert(rtResources != nullptr);
        rtResources->setRaytracingConfig(rtConfig, resolutionChanged);
    }
#endif

    void FramebufferRenderer::addFramebuffer(const DrawParams &p) {
        assert(p.fbStorage != nullptr);
        
        // Setup framebuffer pair data and descriptor set.
        const FramebufferPair &fbPair = p.curWorkload->fbPairs[p.fbPairIndex];
        interop::FramebufferParams fbParams;
        fbParams.resolution = { p.targetWidth / p.resolutionScale.x, p.targetHeight / p.resolutionScale.y };
        fbParams.resolutionScale = p.resolutionScale;
        fbParams.horizontalMisalignment = p.horizontalMisalignment;
        framebufferCount++;

        while (framebufferCount > framebufferVector.size()) {
            framebufferVector.emplace_back();
            framebufferVector.back().paramsBuffer = p.worker->device->createBuffer(RenderBufferDesc::UploadBuffer(256, RenderBufferFlag::CONSTANT));
            framebufferVector.back().descRealFbSet = std::make_unique<FramebufferRendererDescriptorFramebufferSet>(p.worker->device);
            framebufferVector.back().descDummyFbSet = std::make_unique<FramebufferRendererDescriptorFramebufferSet>(p.worker->device);
        }

        Framebuffer &framebuffer = framebufferVector[framebufferCount - 1];
        void *paramBufferBytes = framebuffer.paramsBuffer->map();
        memcpy(paramBufferBytes, &fbParams, sizeof(interop::FramebufferParams));
        framebuffer.paramsBuffer->unmap();

        RenderTexture *backgroundColorTexture = (p.fbStorage->colorTarget != nullptr) ? p.fbStorage->colorTarget->getResolvedTexture() : dummyColorTarget.get();
        RenderTextureView *backgroundColorTextureView = (p.fbStorage->colorTarget != nullptr) ? p.fbStorage->colorTarget->getResolvedTextureView() : dummyColorTargetView.get();
        framebuffer.descRealFbSet->setBuffer(framebuffer.descRealFbSet->FbParams, framebuffer.paramsBuffer.get(), sizeof(interop::FramebufferParams));
        framebuffer.descRealFbSet->setTexture(framebuffer.descRealFbSet->gBackgroundColor, backgroundColorTexture, RenderTextureLayout::SHADER_READ, backgroundColorTextureView);
        framebuffer.descRealFbSet->setTexture(framebuffer.descRealFbSet->gBackgroundDepth, p.fbStorage->depthTarget->texture.get(), RenderTextureLayout::DEPTH_READ, p.fbStorage->depthTarget->textureView.get());
        framebuffer.descDummyFbSet->setBuffer(framebuffer.descDummyFbSet->FbParams, framebuffer.paramsBuffer.get(), sizeof(interop::FramebufferParams));
        framebuffer.descDummyFbSet->setTexture(framebuffer.descDummyFbSet->gBackgroundColor, backgroundColorTexture, RenderTextureLayout::SHADER_READ, backgroundColorTextureView);
        framebuffer.descDummyFbSet->setTexture(framebuffer.descDummyFbSet->gBackgroundDepth, dummyDepthTarget.get(), RenderTextureLayout::DEPTH_READ, dummyDepthTargetView.get());

        // Store ubershader and other effect pipelines.
        const RasterShaderUber *rasterShaderUber = p.rasterShaderCache->getGPUShaderUber();
        rendererPipelineLayout = rasterShaderUber->pipelineLayout.get();
        postBlendDitherNoiseAddPipeline = rasterShaderUber->postBlendDitherNoiseAddPipeline.get();
        postBlendDitherNoiseSubPipeline = rasterShaderUber->postBlendDitherNoiseSubPipeline.get();
        postBlendDitherNoiseSubNegativePipeline = rasterShaderUber->postBlendDitherNoiseSubNegativePipeline.get();
        ssaoPipeline = rasterShaderUber->ssaoPipeline.get();
        ssaoRayPipeline = rasterShaderUber->ssaoRayPipeline.get(); // JFG PORT
        fogPipeline = rasterShaderUber->fogPipeline.get();
        vignettePipeline = rasterShaderUber->vignettePipeline.get();
        jfgShadowPipeline = rasterShaderUber->jfgShadowPipeline.get(); // JFG PORT
        jfgRayFrame = (rt64_jfg_ray_shadows.load(std::memory_order_relaxed) != 0) && rasterShaderUber->jfgRayAvailable(); // JFG PORT
        bloomPipelineLayout = rasterShaderUber->bloomPipelineLayout.get();
        bloomExtractPipeline = rasterShaderUber->bloomExtractPipeline.get();
        bloomBlurPipeline = rasterShaderUber->bloomBlurPipeline.get();
        bloomCompositePipeline = rasterShaderUber->bloomCompositePipeline.get();
        hifiGrassPipeline = rasterShaderUber->hifiGrassPipeline.get();
        hifiGrassRayPipeline = rasterShaderUber->hifiGrassRayPipeline.get();
        hifiSkyPipeline = rasterShaderUber->hifiSkyPipeline.get();
        hifiSkyCompositePipeline = rasterShaderUber->hifiSkyCompositePipeline.get();
        hifiSkyFillPipeline = rasterShaderUber->hifiSkyFillPipeline.get();
        hifiWaterDepthPipeline = rasterShaderUber->hifiWaterDepthPipeline.get();
        hifiFirePipeline = rasterShaderUber->hifiFirePipeline.get();
        hifiSprayPipeline = rasterShaderUber->hifiSprayPipeline.get();
        hifiUnderPipeline = rasterShaderUber->hifiUnderPipeline.get();
        hifiTaaPipeline = rasterShaderUber->hifiTaaPipeline.get();
        hifiAirPipeline = rasterShaderUber->hifiAirPipeline.get();
        hifiRainPipeline = rasterShaderUber->hifiRainPipeline.get();
        hifiRainRayPipeline = rasterShaderUber->hifiRainRayPipeline.get();
        hifiMeasurePipeline = rasterShaderUber->hifiMeasurePipeline.get();
        hifiExposePipeline = rasterShaderUber->hifiExposePipeline.get();
        hifiTonemapPipeline = rasterShaderUber->hifiTonemapPipeline.get();
        ssaoBlurPipeline = rasterShaderUber->ssaoBlurPipeline.get();

        // Make a new render target draw call.
        RenderTargetDrawCall &targetDrawCall = framebuffer.renderTargetDrawCall;
        const DrawData &drawData = p.curWorkload->drawData;
        const DrawBuffers &drawBuffers = p.curWorkload->drawBuffers;
        const OutputBuffers &outputBuffers = p.curWorkload->outputBuffers;
        const RenderBuffer *screenPosRes = outputBuffers.screenPosBuffer.buffer.get();
        const RenderBuffer *tcRes = outputBuffers.genTexCoordBuffer.buffer.get();
        const RenderBuffer *indexRes = drawBuffers.faceIndicesBuffer.get();
        const RenderBuffer *shadedColRes = outputBuffers.shadedColBuffer.buffer.get();
        const RenderBuffer *worldPosRes = outputBuffers.worldPosBuffer.buffer.get();
        const RenderBuffer *worldNormRes = outputBuffers.worldNormBuffer.buffer.get();
        const RenderBuffer *worldVelRes = outputBuffers.worldVelBuffer.buffer.get();
        const RenderBuffer *triPosRes = drawBuffers.triPosBuffer.get();
        const RenderBuffer *triTcRes = drawBuffers.triTcBuffer.get();
        const RenderBuffer *triColRes = drawBuffers.triColorBuffer.get();
        const uint32_t PosStride = sizeof(float) * 4;
        const uint32_t ColStride = sizeof(float) * 4;
        const uint32_t WorldNormStride = sizeof(float) * 4;
        const uint32_t WorldVelStride = sizeof(float) * 4;
        const uint32_t TcStride = sizeof(float) * 2;
        const uint32_t IndexStride = sizeof(uint32_t);
        const uint32_t vertexCount = drawData.vertexCount();
        const uint32_t indexCount = uint32_t(drawData.faceIndices.size());
        const uint32_t rawTriVertexCount = drawData.rawTriVertexCount();
        vertexInputSlots[0] = RenderInputSlot(0, PosStride);
        vertexInputSlots[1] = RenderInputSlot(1, TcStride);
        vertexInputSlots[2] = RenderInputSlot(2, ColStride);
        indexedVertexViews[0] = RenderVertexBufferView(RenderBufferReference(screenPosRes), PosStride * vertexCount);
        indexedVertexViews[1] = RenderVertexBufferView(RenderBufferReference(tcRes), TcStride * vertexCount);
        indexedVertexViews[2] = RenderVertexBufferView(RenderBufferReference(shadedColRes), ColStride * vertexCount);
        indexBufferView = RenderIndexBufferView(RenderBufferReference(indexRes), IndexStride * indexCount, RenderFormat::R32_UINT);
        rawVertexViews[0] = RenderVertexBufferView(RenderBufferReference(triPosRes), PosStride * rawTriVertexCount);
        rawVertexViews[1] = RenderVertexBufferView(RenderBufferReference(triTcRes), TcStride * rawTriVertexCount);
        rawVertexViews[2] = RenderVertexBufferView(RenderBufferReference(triColRes), ColStride * rawTriVertexCount);
        testZIndexBuffer = outputBuffers.testZIndexBuffer.buffer.get();
        testZIndexBufferView = RenderIndexBufferView(testZIndexBuffer, uint32_t(outputBuffers.testZIndexBuffer.allocatedSize), RenderFormat::R32_UINT);

        RasterScene rasterScene;
        auto checkRasterScene = [&](RasterScene &rasterScene) {
            if (!rasterScene.instanceIndices.empty()) {
                uint32_t sceneIndex = static_cast<uint32_t>(targetDrawCall.rasterScenes.size());
                targetDrawCall.rasterScenes.push_back(rasterScene);
                targetDrawCall.sceneIndices.push_back({ sceneIndex, false });
                rasterScene.instanceIndices.clear();

                return true;
            }
            else {
                return false;
            }
        };

        targetDrawCall.rasterScenes.clear();

#   if RT_ENABLED
        RaytracingScene rtScene;
        auto checkRtScene = [&](RaytracingScene &rtScene) {
            if (!rtScene.instanceIndices.empty()) {
                uint32_t sceneIndex = static_cast<uint32_t>(targetDrawCall.rtScenes.size());
                targetDrawCall.rtScenes.push_back(rtScene);
                targetDrawCall.sceneIndices.push_back({ sceneIndex, true });
                rtScene.instanceIndices.clear();

                return true;
            }
            else {
                return false;
            }
        };

        targetDrawCall.rtScenes.clear();
#   endif

        targetDrawCall.fbStorage = p.fbStorage;
        targetDrawCall.sceneIndices.clear();

        const float SimilarityPercentage = 0.1f; // TODO: Make more strict once VI ratios are in.
        const float scissorRatio = static_cast<float>(fbPair.scissorRect.width(false, true)) / static_cast<float>(fbPair.scissorRect.height(false, true));
        const bool adjustRatio = (abs((scissorRatio / p.aspectRatioSource) - 1.0f) < SimilarityPercentage);
        const float aspectRatioScale = adjustRatio ? (p.aspectRatioTarget / p.aspectRatioSource) : 1.0f;
        InstanceDrawCall instanceDrawCall;
        interop::RenderIndices renderIndices;
        uint32_t globalCallIndex = 0;
        const float wideWidth = p.fbWidth * p.resolutionScale.x;
        const float originalWidth = p.fbWidth * p.resolutionScale.y;
        const float commonHeight = float(p.targetHeight);
        framebuffer.viewport = RenderViewport(0.0f, 0.0f, wideWidth, commonHeight);
        
        const interop::float2 halfViewportSize = { framebuffer.viewport.width / 2.0f, framebuffer.viewport.height / 2.0f };
        const interop::float2 halfPixelOffset = { 1.0f / framebuffer.viewport.width, -1.0f / framebuffer.viewport.height };
        const float middleViewport = (wideWidth / 2.0f) - (originalWidth / 2.0f);
        const float extOriginPercentage = p.extAspectPercentage;
        uint32_t vertexTestZFaceIndicesStart = 0;
        int32_t vertexTestZCallIndex = -1;
        RenderViewport viewportClip;

        // JFG PORT: objects the game draws unlit, lit like the level (RASTER_JFG_UNLIT): 3D draws outside the level through
        // the level's camera (the HUD's 3D parts have a camera of their own). Solid ones (depth tested and written), and
        // see-through ones (a fish's fins) drawn with the matrix of a solid one, so an object is lit all alike; glows,
        // flames and smoke have no solid part and keep the game's look.
        std::vector<uint32_t> jfgLevelProjections;
        std::unordered_set<uint32_t> jfgSolidWorlds; // world matrices of the solid unlit draws
        auto jfgLevelCamera = [&](const Projection &proj) {
            if (proj.type != Projection::Type::Perspective) {
                return false;
            }

            for (uint32_t levelTransforms : jfgLevelProjections) {
                if ((levelTransforms == proj.transformsIndex) ||
                    (matrixDifference(drawData.projTransforms[levelTransforms], drawData.projTransforms[proj.transformsIndex]) < 1e-4f))
                {
                    return true;
                }
            }

            return false;
        };

        auto jfgCallWorld = [&](const GameCall &call) -> int64_t {
            const uint32_t f = call.meshDesc.faceIndicesStart;
            if ((call.callDesc.triangleCount == 0) || (f >= drawData.faceIndices.size())) {
                return -1;
            }

            const uint32_t v = drawData.faceIndices[f];
            return (v < drawData.worldIndices.size()) ? int64_t(drawData.worldIndices[v]) : -1;
        };

        if (rt64_jfg_unlit_objects.load(std::memory_order_relaxed) != 0) {
            for (uint32_t pr = 0; pr < fbPair.projectionCount; pr++) {
                const Projection &proj = fbPair.projections[pr];
                for (uint32_t d = 0; d < proj.gameCallCount; d++) {
                    if (proj.gameCalls[d].callDesc.jfgLevel) {
                        jfgLevelProjections.push_back(proj.transformsIndex);
                        break;
                    }
                }
            }

            for (uint32_t pr = 0; !jfgLevelProjections.empty() && (pr < fbPair.projectionCount); pr++) {
                const Projection &proj = fbPair.projections[pr];
                if (!jfgLevelCamera(proj)) {
                    continue;
                }

                for (uint32_t d = 0; d < proj.gameCallCount; d++) {
                    const GameCall &call = proj.gameCalls[d];
                    const int64_t world = jfgCallWorld(call);
                    if (!call.callDesc.jfgLevel && call.shaderDesc.otherMode.zCmp() && call.shaderDesc.otherMode.zUpd() && (world >= 0)) {
                        jfgSolidWorlds.insert(uint32_t(world));
                    }
                }
            }
        }

        // JFG PORT: does this framebuffer pair draw the level? (The sky's draws come before its first.)
        bool jfgPairHasLevel = false;
        bool jfgLevelDrawn = false;
        // Some levels paint their sky on panels in the level's own mesh, drawn without the depth buffer and far beyond what uses it.
        float jfgZMin[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
        float jfgZMax[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
        auto jfgCallBounds = [&](const GameCall &call, float *lo, float *hi) {
            const uint32_t start = call.meshDesc.faceIndicesStart;
            const uint32_t end = start + call.callDesc.triangleCount * 3;
            for (uint32_t f = start; (f < end) && (f < drawData.faceIndices.size()); f++) {
                const size_t v = size_t(drawData.faceIndices[f]) * 3;
                if ((v + 2) < drawData.posFloats.size()) {
                    for (int c = 0; c < 3; c++) {
                        lo[c] = std::min(lo[c], drawData.posFloats[v + c]);
                        hi[c] = std::max(hi[c], drawData.posFloats[v + c]);
                    }
                }
            }
        };

        for (uint32_t pr = 0; pr < fbPair.projectionCount; pr++) {
            const Projection &proj = fbPair.projections[pr];
            for (uint32_t d = 0; d < proj.gameCallCount; d++) {
                const GameCall &call = proj.gameCalls[d];
                if (call.callDesc.jfgLevel) {
                    jfgPairHasLevel = true;
                    if (call.shaderDesc.otherMode.zUpd()) {
                        jfgCallBounds(call, jfgZMin, jfgZMax);
                    }
                }
            }
        }

        // JFG PORT: the level's own fog, for High Fidelity's air: the first depth-writing level draw that the game fogs (its fog colour,
        // and the distances where its fog starts and is full, from the RSP's fog multiplier and offset with the game's near and far
        // planes, 10 and 15000, as RSPProcessCS applies them). Also the lowest ground, where the air starts thinning upwards.
        if (jfgPairHasLevel) {
            bool fogFound = false;
            for (uint32_t pr = 0; (pr < fbPair.projectionCount) && !fogFound; pr++) {
                const Projection &proj = fbPair.projections[pr];
                for (uint32_t d = 0; (d < proj.gameCallCount) && !fogFound; d++) {
                    const GameCall &call = proj.gameCalls[d];
                    if (!call.callDesc.jfgLevel || !call.shaderDesc.otherMode.zUpd() || (call.callDesc.triangleCount == 0)) {
                        continue;
                    }

                    const uint32_t f = call.meshDesc.faceIndicesStart;
                    if (f >= drawData.faceIndices.size()) {
                        continue;
                    }

                    const uint32_t v = drawData.faceIndices[f];
                    if ((v >= drawData.fogIndices.size()) || (drawData.fogIndices[v] == 0) || ((drawData.fogIndices[v] - 1U) >= drawData.rspFog.size())) {
                        continue;
                    }

                    const interop::RSPFog fog = drawData.rspFog[drawData.fogIndices[v] - 1U];
                    if (std::fabs(float(fog.mul)) < 1e-3f) {
                        continue;
                    }

                    const float n = 10.0f, farZ = 15000.0f;
                    auto distanceAt = [&](float zw) {
                        const float ndc = std::clamp(zw, -0.999f, 0.9999f);
                        return (2.0f * n * farZ) / ((farZ + n) - ndc * (farZ - n));
                    };

                    const float startZW = -float(fog.offset) / float(fog.mul), endZW = (255.0f - float(fog.offset)) / float(fog.mul);
                    rt64_jfg_level_fog[0].store(distanceAt(startZW), std::memory_order_relaxed);
                    rt64_jfg_level_fog[1].store(distanceAt(endZW), std::memory_order_relaxed);
                    rt64_jfg_level_fog[2].store(float(call.callDesc.rdpParams.fogColor.x), std::memory_order_relaxed);
                    rt64_jfg_level_fog[3].store(float(call.callDesc.rdpParams.fogColor.y), std::memory_order_relaxed);
                    rt64_jfg_level_fog[4].store(float(call.callDesc.rdpParams.fogColor.z), std::memory_order_relaxed);
                    rt64_jfg_level_fog[5].store(1.0f, std::memory_order_relaxed);
                    fogFound = true;
                    static const bool airLog = std::getenv("JFG_HIFI_AIR_LOG") != nullptr;
                    static uint32_t airLogTick = 0;
                    if (airLog && ((++airLogTick % 120) == 1)) {
                        fprintf(stderr, "[air] level fog mul %.1f offset %.1f: from %.0f to %.0f units, colour %.2f %.2f %.2f; lowest ground %.0f\n", float(fog.mul), float(fog.offset),
                            distanceAt(startZW), distanceAt(endZW), float(call.callDesc.rdpParams.fogColor.x), float(call.callDesc.rdpParams.fogColor.y), float(call.callDesc.rdpParams.fogColor.z), jfgZMin[1]);
                    }
                }
            }

            if (!fogFound) {
                rt64_jfg_level_fog[5].store(0.0f, std::memory_order_relaxed);
            }

            // JFG_HIFI_AIR_GROUND=<height>: the air's lowest ground fixed there (tests: a fly camera far from the hero sees other
            // segments, whose ground is far lower than what the hero's own view has).
            static const char *const airGroundEnv = getenv("JFG_HIFI_AIR_GROUND");
            if (airGroundEnv != nullptr) {
                rt64_jfg_hifi_air_ground.store(float(atof(airGroundEnv)), std::memory_order_relaxed);
            }
            else if (jfgZMin[1] < jfgZMax[1]) {
                rt64_jfg_hifi_air_ground.store(jfgZMin[1], std::memory_order_relaxed);
            }
        }

        // JFG PORT: High Fidelity's fires: something drawn see-through without writing depth (not the level), whose texture keeps
        // changing (the game animates flames by swapping pictures; a glow card keeps one), that has stayed put for a moment (an
        // explosion doesn't) next to a warm light (last frame's). Each is kept as the bottom of its flames (world) and their
        // height; JFG_HIFI_FIRE_LOG=1 prints them.
        if (jfgPairHasLevel && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_hifi_fire[0].load(std::memory_order_relaxed) > 0.5f)) {
            struct Candidate { float lo[3], hi[3]; uint32_t draws, triangles; uint64_t texture; };
            thread_local std::unordered_map<int64_t, Candidate> candidates;
            candidates.clear();
            for (uint32_t pr = 0; pr < fbPair.projectionCount; pr++) {
                const Projection &proj = fbPair.projections[pr];
                if (proj.type != Projection::Type::Perspective) {
                    continue;
                }

                for (uint32_t d = 0; d < proj.gameCallCount; d++) {
                    const GameCall &call = proj.gameCalls[d];
                    if (call.callDesc.jfgLevel || call.shaderDesc.otherMode.zUpd() || !interop::Blender::usesAlphaBlend(call.shaderDesc.otherMode)) {
                        continue;
                    }

                    const int64_t world = jfgCallWorld(call);
                    if ((world < 0) || (size_t(world) >= drawData.worldTransforms.size())) {
                        continue;
                    }

                    float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX }, hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
                    jfgCallBounds(call, lo, hi);
                    if (lo[0] > hi[0]) {
                        continue;
                    }

                    // The model's box into the world (rows: world = x r0 + y r1 + z r2 + r3).
                    const hlslpp::float4x4 m = drawData.worldTransforms[size_t(world)];
                    Candidate &c = candidates.try_emplace(world, Candidate{ { FLT_MAX, FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX, -FLT_MAX }, 0, 0, 0 }).first->second;
                    for (int corner = 0; corner < 8; corner++) {
                        const float x = (corner & 1) ? hi[0] : lo[0], y = (corner & 2) ? hi[1] : lo[1], z = (corner & 4) ? hi[2] : lo[2];
                        for (int axis = 0; axis < 3; axis++) {
                            const float w = x * float(m[0][axis]) + y * float(m[1][axis]) + z * float(m[2][axis]) + float(m[3][axis]);
                            c.lo[axis] = std::min(c.lo[axis], w);
                            c.hi[axis] = std::max(c.hi[axis], w);
                        }
                    }

                    c.draws++;
                    c.triangles += call.callDesc.triangleCount;
                    if ((c.texture == 0) && (call.callDesc.tileCount > 0) && (call.callDesc.tileIndex < drawData.callTiles.size())) {
                        c.texture = drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID;
                    }
                }
            }

            struct Seen { float x, y, z, height; uint32_t first, last; uint64_t textures[4]; uint32_t textureCount; };
            static std::vector<Seen> seen;
            static uint32_t tick = 0;
            static const bool fireLog = std::getenv("JFG_HIFI_FIRE_LOG") != nullptr;
            tick++;
            for (const auto &[world, c] : candidates) {
                const float sizeX = c.hi[0] - c.lo[0], sizeY = c.hi[1] - c.lo[1], sizeZ = c.hi[2] - c.lo[2];
                if (fireLog && ((tick % 90) == 0)) {
                    fprintf(stderr, "[fire] candidate %lld draws %u triangles %u texture %016llx lo %.0f %.0f %.0f hi %.0f %.0f %.0f\n", (long long)world, c.draws, c.triangles, (unsigned long long)c.texture,
                        c.lo[0], c.lo[1], c.lo[2], c.hi[0], c.hi[1], c.hi[2]);
                }

                if ((c.texture == 0) || (sizeY < 8.0f) || (sizeX > 300.0f) || (sizeY > 400.0f) || (sizeZ > 300.0f)) {
                    continue;
                }

                // Next to a warm light (red at least about as strong as green, both well above blue).
                const float cx = (c.lo[0] + c.hi[0]) * 0.5f, cy = (c.lo[1] + c.hi[1]) * 0.5f, cz = (c.lo[2] + c.hi[2]) * 0.5f;
                const float lightReach = std::max(sizeY, 60.0f) * 1.2f;
                bool warmLight = false;
                for (size_t l = 0; (l < jfgLightCount) && (l < jfgLights.size()) && !warmLight; l++) {
                    const interop::JfgLight &light = jfgLights[l];
                    const float r = float(light.colorInner.x), g = float(light.colorInner.y), b = float(light.colorInner.z);
                    const float dx = float(light.posRadius.x) - cx, dy = float(light.posRadius.y) - cy, dz = float(light.posRadius.z) - cz;
                    warmLight = (r > 0.02f) && (r >= g * 0.95f) && (b < r * 0.8f) && ((dx * dx + dy * dy + dz * dz) < (lightReach * lightReach));
                }

                if (!warmLight) {
                    continue;
                }

                const float x = (c.lo[0] + c.hi[0]) * 0.5f, z = (c.lo[2] + c.hi[2]) * 0.5f;
                Seen *match = nullptr;
                // As near as a third of the flames' height: they face the camera and don't turn about their middle, so their
                // middle moves as the camera goes round (level 168's campfire: 31 units; at a 30-unit limit the fire was lost
                // whenever the camera swung, 2026-12-10).
                const float matchReach = std::max(30.0f, sizeY * 0.35f);
                for (Seen &s : seen) {
                    if ((std::fabs(s.x - x) < matchReach) && (std::fabs(s.z - z) < matchReach) && (std::fabs(s.y - c.lo[1]) < 30.0f)) {
                        match = &s;
                        break;
                    }
                }

                if (match == nullptr) {
                    if (seen.size() >= 64) {
                        continue;
                    }

                    seen.push_back({ x, c.lo[1], z, sizeY, tick, tick, { 0, 0, 0, 0 }, 0 });
                    match = &seen.back();
                }
                else if ((tick - match->last) > 600) {
                    match->first = tick; // gone a long while: counts again from now
                }

                // Held steady: the flames' own animation makes their box breathe.
                match->x += (x - match->x) * 0.2f;
                match->y += (c.lo[1] - match->y) * 0.2f;
                match->z += (z - match->z) * 0.2f;
                match->height += (sizeY - match->height) * 0.2f;
                match->last = tick;
                bool known = false;
                for (uint32_t t = 0; t < std::min(match->textureCount, 4U); t++) {
                    known = known || (match->textures[t] == c.texture);
                }

                if (!known) {
                    match->textures[match->textureCount % 4] = c.texture;
                    match->textureCount++;
                }
            }

            // A fire found stays a while after its flames leave the view (or are hidden), so its smoke and embers above don't
            // vanish with them; the most recently seen come first.
            seen.erase(std::remove_if(seen.begin(), seen.end(), [&](const Seen &s) { return (tick - s.last) > 900; }), seen.end());
            std::stable_sort(seen.begin(), seen.end(), [](const Seen &a, const Seen &b) { return a.last > b.last; });
            int fires = 0;
            for (const Seen &s : seen) {
                if ((fires >= 8) || ((tick - s.last) > 300) || ((s.last - s.first) < 30) || (s.textureCount < 3)) {
                    continue;
                }

                rt64_jfg_hifi_fires[fires * 4 + 0].store(s.x, std::memory_order_relaxed);
                rt64_jfg_hifi_fires[fires * 4 + 1].store(s.y, std::memory_order_relaxed);
                rt64_jfg_hifi_fires[fires * 4 + 2].store(s.z, std::memory_order_relaxed);
                rt64_jfg_hifi_fires[fires * 4 + 3].store(s.height, std::memory_order_relaxed);
                if (fireLog && ((tick % 90) == 0)) {
                    fprintf(stderr, "[fire] %d at %.0f %.0f %.0f height %.0f\n", fires, s.x, s.y, s.z, s.height);
                }

                fires++;
            }

            static int searchLast = -1;
            static uint32_t searchChanges = 0;
            if (fireLog && (fires != searchLast) && (searchChanges++ < 300)) {
                fprintf(stderr, "[fire] search: %d (tick %lld)\n", fires, (long long)tick);
            }
            searchLast = fires;
            rt64_jfg_hifi_fire_count.store(fires, std::memory_order_relaxed);
            jfgFiresSeenAt.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
        }
        else if (!jfgPairHasLevel && ((std::chrono::steady_clock::now().time_since_epoch().count() - jfgFiresSeenAt.load(std::memory_order_relaxed)) < std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::milliseconds(500)).count())) {
            // A pass without the level (a character's shadow, the HUD) in the same frame: it has no say over the level's fires.
            // It cleared them, and the flames went from High Fidelity's to the game's and back from pass to pass (they blinked,
            // owner 2026-12-09).
        }
        else {
            rt64_jfg_hifi_fire_count.store(0, std::memory_order_relaxed);
        }

        // JFG PORT: High Fidelity's grass: on the textures listed for it, facing up, near the camera. A grid in the world and a
        // hash of each cell, so a blade stays put as the camera moves. Ground painted green (its vertex colours times its texture's)
        // grows it thick, bare soil only the dry clumps the setting asks for (none by default); what walks or stands there (each
        // object's position) bends it over.
        // The camera comes from this frame's own points: setJfgLights runs after this, and the renderers take turns.
        if (jfgPairHasLevel && !p.curWorkload->jfgPoints.empty() && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_hifi_grass[0].load(std::memory_order_relaxed) > 0.5f)) {
            std::lock_guard<std::mutex> grassLock(rt64_jfg_grass_mutex);
            const float density = rt64_jfg_hifi_grass[1].load(std::memory_order_relaxed);
            const float dry = rt64_jfg_hifi_grass[2].load(std::memory_order_relaxed);
            const float heightScale = rt64_jfg_hifi_grass[3].load(std::memory_order_relaxed);
            const float reach = rt64_jfg_hifi_grass[4].load(std::memory_order_relaxed);
            const float brightness = rt64_jfg_hifi_grass[5].load(std::memory_order_relaxed);
            const float flowers = rt64_jfg_hifi_grass[6].load(std::memory_order_relaxed);
            const float pushReach = rt64_jfg_hifi_grass[7].load(std::memory_order_relaxed);
            const float pushStrength = rt64_jfg_hifi_grass[8].load(std::memory_order_relaxed);
            const float camX = float(p.curWorkload->jfgPoints[0].position.x), camZ = float(p.curWorkload->jfgPoints[0].position.z);
            thread_local std::vector<hlslpp::float3> grassPushers;
            grassPushers.clear();
            for (uint32_t pr = 0; (pr < fbPair.projectionCount) && (grassPushers.size() < 96); pr++) {
                const Projection &proj = fbPair.projections[pr];
                for (uint32_t d = 0; (d < proj.gameCallCount) && (grassPushers.size() < 96); d++) {
                    const GameCall &call = proj.gameCalls[d];
                    if (!call.callDesc.jfgLevel && call.shaderDesc.otherMode.zUpd() && (proj.type == Projection::Type::Perspective)) {
                        const int64_t world = jfgCallWorld(call);
                        if ((world >= 0) && (size_t(world) < drawData.worldTransforms.size())) {
                            const hlslpp::float4x4 m = drawData.worldTransforms[size_t(world)];
                            grassPushers.emplace_back(float(m[3][0]), float(m[3][1]), float(m[3][2]));
                        }
                    }
                }
            }

            const float Cell = 3.5f;
            auto hashCell = [](int32_t x, int32_t z, uint32_t salt) {
                uint32_t h = uint32_t(x) * 73856093U ^ uint32_t(z) * 19349663U ^ salt * 83492791U;
                h ^= h >> 13; h *= 0x5bd1e995U; h ^= h >> 15;
                return float(h & 0xFFFFFF) / 16777216.0f;
            };
            auto colorAt = [&](size_t v, int c) { return float(drawData.normColBytes[v * 4 + size_t(c)]) / 255.0f; };
            for (uint32_t pr = 0; pr < fbPair.projectionCount; pr++) {
                const Projection &proj = fbPair.projections[pr];
                for (uint32_t d = 0; d < proj.gameCallCount; d++) {
                    const GameCall &call = proj.gameCalls[d];
                    if (!call.callDesc.jfgLevel || !call.shaderDesc.otherMode.zUpd() || (call.callDesc.tileCount == 0) || (call.callDesc.tileIndex >= drawData.callTiles.size())) {
                        continue;
                    }

                    if (rt64_jfg_grass_textures.count(drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID) == 0) {
                        continue;
                    }

                    const bool alwaysThick = rt64_jfg_grass_thick.count(drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID) != 0;
                    // The texture's own colour (white until it has been worked out: the vertex colours alone, as before).
                    std::array<float, 3> texColour = { 1.0f, 1.0f, 1.0f };
                    {
                        std::lock_guard<std::mutex> colourLock(rt64_jfg_grass_colour_mutex);
                        const auto known = rt64_jfg_grass_colours.find(drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID);
                        if (known != rt64_jfg_grass_colours.end()) {
                            texColour = known->second;
                        }
                    }

                    const uint32_t first = call.meshDesc.faceIndicesStart;
                    for (uint32_t t = 0; t < call.callDesc.triangleCount; t++) {
                        if ((first + t * 3 + 2) >= drawData.faceIndices.size()) {
                            break;
                        }

                        const size_t i0 = drawData.faceIndices[first + t * 3], i1 = drawData.faceIndices[first + t * 3 + 1], i2 = drawData.faceIndices[first + t * 3 + 2];
                        const float *pos = drawData.posFloats.data();
                        if ((i0 * 3 + 2 >= drawData.posFloats.size()) || (i1 * 3 + 2 >= drawData.posFloats.size()) || (i2 * 3 + 2 >= drawData.posFloats.size())) {
                            continue;
                        }

                        const float ax = pos[i0 * 3], ay = pos[i0 * 3 + 1], az = pos[i0 * 3 + 2];
                        const float e1x = pos[i1 * 3] - ax, e1y = pos[i1 * 3 + 1] - ay, e1z = pos[i1 * 3 + 2] - az;
                        const float e2x = pos[i2 * 3] - ax, e2y = pos[i2 * 3 + 1] - ay, e2z = pos[i2 * 3 + 2] - az;
                        const float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
                        const float nLength = std::sqrt(nx * nx + ny * ny + nz * nz);
                        const float det = e1x * e2z - e1z * e2x;
                        if ((nLength < 1e-3f) || (std::fabs(ny) < 0.75f * nLength) || (std::fabs(det) < 1e-3f)) {
                            continue; // walls and steep slopes grow none
                        }

                        const float minX = std::max(std::min({ ax, ax + e1x, ax + e2x }), camX - reach), maxX = std::min(std::max({ ax, ax + e1x, ax + e2x }), camX + reach);
                        const float minZ = std::max(std::min({ az, az + e1z, az + e2z }), camZ - reach), maxZ = std::min(std::max({ az, az + e1z, az + e2z }), camZ + reach);
                        for (int32_t cz = int32_t(std::floor(minZ / Cell)); cz <= int32_t(std::floor(maxZ / Cell)); cz++) {
                            for (int32_t cx = int32_t(std::floor(minX / Cell)); cx <= int32_t(std::floor(maxX / Cell)); cx++) {
                                const float px = (float(cx) + hashCell(cx, cz, 1)) * Cell, pz = (float(cz) + hashCell(cx, cz, 2)) * Cell;
                                const float dist2 = (px - camX) * (px - camX) + (pz - camZ) * (pz - camZ);
                                if (dist2 > reach * reach) {
                                    continue;
                                }

                                const float rx = px - ax, rz = pz - az;
                                const float u = (rx * e2z - rz * e2x) / det, v = (e1x * rz - e1z * rx) / det;
                                if ((u < 0.0f) || (v < 0.0f) || (u + v > 1.0f)) {
                                    continue;
                                }

                                // Fewer far off: whole cells drop out in a pattern, the same ones as the camera moves.
                                const float dist = std::sqrt(dist2);
                                const float nearShare = std::clamp(1.15f - dist / reach * 1.1f, 0.12f, 1.0f);
                                const float w = 1.0f - u - v;
                                const float r = colorAt(i0, 0) * w + colorAt(i1, 0) * u + colorAt(i2, 0) * v;
                                const float g = colorAt(i0, 1) * w + colorAt(i1, 1) * u + colorAt(i2, 1) * v;
                                const float b = colorAt(i0, 2) * w + colorAt(i1, 2) * u + colorAt(i2, 2) * v;
                                // Green where the ground shows green: its vertex colours times its texture's (a red ground with a
                                // green tint is still red, owner 2026-12-09), green over red and over blue.
                                const float paintedR = r * texColour[0], paintedG = g * texColour[1], paintedB = b * texColour[2];
                                const float green = alwaysThick ? 1.0f : std::clamp((paintedG / std::max(std::max(paintedR, paintedB), 0.02f) - 1.0f) / 0.4f, 0.0f, 1.0f);
                                // Clumps: a smooth variation over a few metres, so thick and thin patches show.
                                const float clump = (hashCell(cx >> 3, cz >> 3, 3) + hashCell((cx + 4) >> 4, (cz + 4) >> 4, 4)) * 0.5f;
                                const float wanted = (green * density * (0.55f + clump * 0.7f) + (1.0f - green) * dry * density * (clump > 0.6f ? 6.0f : 0.15f)) * nearShare;
                                if (hashCell(cx, cz, 5) >= wanted) {
                                    continue;
                                }

                                const float py = ay + (e1y * u + e2y * v);
                                // Shorter towards the edge of the reach, down to nothing, so the grass melts into the ground's colour.
                                float height = (green > 0.3f ? (11.0f + 15.0f * clump) : (5.0f + 6.0f * clump)) * (0.7f + 0.6f * hashCell(cx, cz, 6)) * heightScale * std::clamp((reach - dist) / (reach * 0.3f), 0.0f, 1.0f);
                                // Pushed away from the nearest of what stands there (HifiGrass.hlsl bends it over).
                                float pushX = 0.0f, pushZ = 0.0f, pushMost = 0.0f;
                                for (const hlslpp::float3 &o : grassPushers) {
                                    const float ox = px - float(o.x), oz = pz - float(o.z);
                                    const float od2 = ox * ox + oz * oz;
                                    if ((od2 >= pushReach * pushReach) || (std::fabs(py - float(o.y)) > 70.0f)) {
                                        continue;
                                    }

                                    const float od = std::max(std::sqrt(od2), 0.01f);
                                    const float push = 1.0f - od / pushReach;
                                    if (push > pushMost) {
                                        pushMost = push;
                                        pushX = ox / od * push * pushStrength;
                                        pushZ = oz / od * push * pushStrength;
                                    }
                                }

                                if (hifiGrassData.size() >= 1200000) {
                                    break;
                                }

                                const float vary = 0.8f + 0.4f * hashCell(cx, cz, 7);
                                float cr = (0.10f + 0.12f * (1.0f - green)) * vary * brightness;
                                float cg = (0.26f - 0.08f * (1.0f - green)) * vary * brightness;
                                float cb = (0.05f) * vary * brightness;
                                if (green <= 0.3f) {
                                    cr = 0.34f * vary * brightness; cg = 0.25f * vary * brightness; cb = 0.09f * vary * brightness; // dry
                                }
                                else if (hashCell(cx, cz, 8) < flowers) {
                                    const float kind = hashCell(cx, cz, 9); // small bright heads in a few colours
                                    cr = (kind < 0.4f) ? 0.9f : ((kind < 0.7f) ? 0.85f : 0.55f);
                                    cg = (kind < 0.4f) ? 0.85f : ((kind < 0.7f) ? 0.3f : 0.4f);
                                    cb = (kind < 0.4f) ? 0.3f : ((kind < 0.7f) ? 0.35f : 0.9f);
                                    height *= 1.25f;
                                }

                                hifiGrassData.emplace_back(px, py, pz, height);
                                hifiGrassData.emplace_back(cr, cg, cb, hashCell(cx, cz, 10));
                                hifiGrassData.emplace_back(pushX, 0.0f, pushZ, 0.0f);
                            }
                        }
                    }
                }
            }
        }

        // JFG PORT: High Fidelity's water as it lies in this scene: the level's see-through triangles that face up or down (what
        // RasterPS takes for water), for jfgUnderSheet below.
        struct JfgWaterTriangle { float x[3], y[3], z[3]; };
        thread_local std::vector<JfgWaterTriangle> jfgWaterTriangles;
        jfgWaterTriangles.clear();
        if (jfgPairHasLevel && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_hifi_water[0].load(std::memory_order_relaxed) > 0.5f)) {
            for (uint32_t pr = 0; pr < fbPair.projectionCount; pr++) {
                const Projection &proj = fbPair.projections[pr];
                for (uint32_t d = 0; d < proj.gameCallCount; d++) {
                    const GameCall &call = proj.gameCalls[d];
                    if (!call.callDesc.jfgLevel || (call.shaderDesc.otherMode.zMode() != ZMODE_XLU) || call.shaderDesc.otherMode.zUpd()) {
                        continue;
                    }

                    const size_t start = call.meshDesc.faceIndicesStart;
                    for (size_t f = start; ((f + 2) < (start + size_t(call.callDesc.triangleCount) * 3)) && ((f + 2) < drawData.faceIndices.size()); f += 3) {
                        JfgWaterTriangle t;
                        bool whole = true;
                        for (int k = 0; k < 3; k++) {
                            const size_t v = size_t(drawData.faceIndices[f + k]) * 3;
                            whole = whole && ((v + 2) < drawData.posFloats.size());
                            if (whole) {
                                t.x[k] = drawData.posFloats[v];
                                t.y[k] = drawData.posFloats[v + 1];
                                t.z[k] = drawData.posFloats[v + 2];
                            }
                        }

                        if (whole) {
                            const float ax = t.x[1] - t.x[0], ay = t.y[1] - t.y[0], az = t.z[1] - t.z[0];
                            const float bx = t.x[2] - t.x[0], by = t.y[2] - t.y[0], bz = t.z[2] - t.z[0];
                            const float nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
                            if ((ny * ny) > (0.9025f * (nx * nx + ny * ny + nz * nz))) { // RasterPS JfgWaterUp, 0.95 squared
                                jfgWaterTriangles.emplace_back(t);
                                static const bool logTilt = getenv("RT64_JFG_DEBUG_WATERTILT") != nullptr; // how far up each kind of sheet taken for water faces
                                if (logTilt) {
                                    static std::unordered_set<uint64_t> loggedTilt;
                                    const float up = std::abs(ny) / std::sqrt(nx * nx + ny * ny + nz * nz);
                                    const uint64_t k = (uint64_t(call.callDesc.triangleCount) << 40) ^ (uint64_t(call.shaderDesc.colorCombiner.L) << 8) ^ uint64_t(up * 100.0f);
                                    if (loggedTilt.insert(k).second) {
                                        fprintf(stderr, "[RT64 JFG] water tilt: up %.3f, %u tris, blender %04X, cc %08X %08X, y %.0f\n", up, call.callDesc.triangleCount,
                                            call.shaderDesc.otherMode.blenderInputs(), call.shaderDesc.colorCombiner.L, call.shaderDesc.colorCombiner.H, t.y[0]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Whether a see-through draw that is not the level's lies wholly under that water: its middle has water over it, and its
        // top is under that water (two units to spare, for a fin that just breaks the surface). Only such a draw gets the
        // two turns of drawOrder, which cut it along the surface pixel by pixel. That cut is right for a fin or a weed. It is
        // wrong for the flat pictures a blast, smoke or a glow are made of, which stand for a cloud of it and reach under
        // the surface only as pictures: a rocket's blast on the sea came out cut in two along a line across the screen, the
        // lower part a hard bright patch (its stronger half written as if solid, so the water over it took nothing from it).
        // jfgWaterOverCall: the water's height over a draw's middle (-FLT_MAX where there is none), and the draw's lowest and
        // highest point in the world.
        auto jfgWaterOverCall = [&](const GameCall &call, float &bottom, float &top) -> float {
            float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX }, hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
            const size_t start = call.meshDesc.faceIndicesStart;
            for (size_t f = start; (f < (start + size_t(call.callDesc.triangleCount) * 3)) && (f < drawData.faceIndices.size()); f++) {
                const size_t index = drawData.faceIndices[f];
                if (((index * 3 + 2) >= drawData.posFloats.size()) || (index >= drawData.worldIndices.size()) || (drawData.worldIndices[index] >= drawData.worldTransforms.size())) {
                    return -FLT_MAX;
                }

                // Into the world (rows: world = x r0 + y r1 + z r2 + r3).
                const hlslpp::float4x4 m = drawData.worldTransforms[drawData.worldIndices[index]];
                const float x = drawData.posFloats[index * 3], y = drawData.posFloats[index * 3 + 1], z = drawData.posFloats[index * 3 + 2];
                for (int axis = 0; axis < 3; axis++) {
                    const float w = x * float(m[0][axis]) + y * float(m[1][axis]) + z * float(m[2][axis]) + float(m[3][axis]);
                    lo[axis] = std::min(lo[axis], w);
                    hi[axis] = std::max(hi[axis], w);
                }
            }

            if (lo[0] > hi[0]) {
                return -FLT_MAX;
            }

            const float px = (lo[0] + hi[0]) * 0.5f, pz = (lo[2] + hi[2]) * 0.5f;
            float waterY = -FLT_MAX;
            for (const JfgWaterTriangle &t : jfgWaterTriangles) {
                const float det = (t.z[1] - t.z[2]) * (t.x[0] - t.x[2]) + (t.x[2] - t.x[1]) * (t.z[0] - t.z[2]);
                if (std::abs(det) < 1e-6f) {
                    continue;
                }

                const float a = ((t.z[1] - t.z[2]) * (px - t.x[2]) + (t.x[2] - t.x[1]) * (pz - t.z[2])) / det;
                const float b = ((t.z[2] - t.z[0]) * (px - t.x[2]) + (t.x[0] - t.x[2]) * (pz - t.z[2])) / det;
                if ((a >= 0.0f) && (b >= 0.0f) && ((a + b) <= 1.0f)) {
                    waterY = std::max(waterY, a * t.y[0] + b * t.y[1] + (1.0f - a - b) * t.y[2]);
                }
            }

            bottom = lo[1];
            top = hi[1];
            return waterY;
        };

        auto jfgUnderSheet = [&](const GameCall &call) {
            float bottom = 0.0f, top = 0.0f;
            const float waterY = jfgWaterOverCall(call, bottom, top);
            return (waterY > -FLT_MAX) && (top < (waterY + 2.0f));
        };

        auto jfgPanelSky = [&](const GameCall &call) {
            if (!call.callDesc.jfgLevel || call.shaderDesc.otherMode.zUpd() || call.shaderDesc.otherMode.zCmp() || (jfgZMax[0] < jfgZMin[0])) {
                return false;
            }

            float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
            float hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
            jfgCallBounds(call, lo, hi);
            const float cx = (lo[0] + hi[0]) * 0.5f, cy = (lo[1] + hi[1]) * 0.5f, cz = (lo[2] + hi[2]) * 0.5f;
            // A shell around the level: reaching far beyond it (level 47's is 18000 units across, the level 5000).
            const float SkyOverhang = 2000.0f;
            // Or a wall of the shell by its own size, tall and wide: level 229 (open sea) reaches as far out as its shell on
            // two sides, so the shell's lowest panels there passed as level and stood in the new sky as a painted rectangle.
            const float SkyPanel = 1500.0f;
            const bool outside = (hi[0] > jfgZMax[0] + SkyOverhang) || (lo[0] < jfgZMin[0] - SkyOverhang) || (hi[2] > jfgZMax[2] + SkyOverhang) || (lo[2] < jfgZMin[2] - SkyOverhang) || (cy > jfgZMax[1] + SkyOverhang) ||
                (((hi[1] - lo[1]) > SkyPanel) && (std::max(hi[0] - lo[0], hi[2] - lo[2]) > SkyPanel));
            static const bool logPanels = getenv("RT64_JFG_DEBUG_SKY") != nullptr;
            static uint32_t logged = 0;
            if (logPanels && ((logged++ % 6000) < 60)) {
                fprintf(stderr, "[RT64 JFG] no-depth level draw: %u tris centre %.0f %.0f %.0f size %.0f %.0f %.0f level %.0f..%.0f %.0f..%.0f %.0f..%.0f outside %d\n", call.callDesc.triangleCount, cx, cy, cz, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], jfgZMin[0], jfgZMax[0], jfgZMin[1], jfgZMax[1], jfgZMin[2], jfgZMax[2], outside ? 1 : 0);
            }

            return outside;
        };

        for (uint32_t pr = 0; (pr < fbPair.projectionCount) && (globalCallIndex < p.maxGameCall); pr++) {
            const Projection &proj = fbPair.projections[pr];
            if (proj.scissorRect.isNull()) {
                continue;
            }

#       if RT_ENABLED
            // TODO: Move heuristics of RT proj elsewhere?
            // TODO: Use detected scenes logic instead.
            const bool perspProj = (proj.type == Projection::Type::Perspective);
            bool rtProj = p.rtEnabled && perspProj && fbPair.depthWrite && targetDrawCall.rtScenes.empty(); // TODO: Remove the last condition once multiple heaps per RT scene are supported.

            // Make sure the matrices are compatible if we're switching to a new projection.
            bool rtProjCompatible = true;
            if (rtProj && (!rtScene.instanceIndices.empty())) {
                const float Threshold = 1e-6f;
                const float viewMatrixDiff = matrixDifference(drawData.modViewTransforms[proj.transformsIndex], rtScene.curViewMatrix);
                const float projMatrixDiff = matrixDifference(drawData.modProjTransforms[proj.transformsIndex], rtScene.curProjMatrix);
                rtProjCompatible = (viewMatrixDiff < Threshold) && (projMatrixDiff < Threshold);
            }

            // TODO: Remove this condition once multiple heaps per RT scene are supported.
            if (rtProj && !rtProjCompatible) {
                rtProj = false;
            }
#       endif
            
            auto &triangles = instanceDrawCall.triangles;
            triangles.screenScale = { 1.0f, 1.0f };
            triangles.screenOffset = halfPixelOffset;

            // JFG PORT: field of view and depth range of this projection, for the ambient occlusion pass. From a guPerspective
            // matrix (all elements times its scale): m[1][1] = s / tan(fovy / 2), m[2][3] = -s, m[2][2] = s (n + f) / (n - f),
            // m[3][2] = s 2nf / (n - f).
            float projTanHalfFovY = 0.0f, projNear = 0.0f, projFar = 0.0f;
            if ((proj.type == Projection::Type::Perspective) && (proj.transformsIndex < drawData.projTransforms.size())) {
                const interop::float4x4 &m = drawData.projTransforms[proj.transformsIndex];
                const float s = -m[2][3];
                if ((s > 1e-6f) && (fabsf(m[1][1]) > 1e-6f)) {
                    const float m22 = m[2][2] / s, m32 = m[3][2] / s;
                    const float n = m32 / (m22 - 1.0f), f = m32 / (m22 + 1.0f);
                    if ((n > 0.0f) && (f > n) && std::isfinite(f)) {
                        projTanHalfFovY = s / fabsf(m[1][1]);
                        projNear = n;
                        projFar = f;
                    }
                }
            }

            // JFG PORT: ... and how the viewport lays depth over that range: depth = z / w x scale + offset. The game's is 511 of
            // 1024 for both, a little short of the whole range, which matters to whatever turns depth back into distance.
            float projDepthScale = 0.5f, projDepthOffset = 0.5f;
            if (proj.usesViewport() && (proj.transformsIndex < drawData.rspViewports.size()) && (drawData.rspViewports[proj.transformsIndex].scale.z > 1e-6f)) {
                projDepthScale = drawData.rspViewports[proj.transformsIndex].scale.z;
                projDepthOffset = drawData.rspViewports[proj.transformsIndex].translate.z;
            }

            float projInvRatioScale = 1.0f / aspectRatioScale;
            const int16_t *viewportClipRatios = &drawData.viewportClipRatios[proj.transformsIndex * 4];
            const uint16_t viewportOrigin = drawData.viewportOrigins[proj.transformsIndex];
            if (proj.usesViewport()) {
                // The call's scissor spans the whole width of the framebuffer pair scissor. Custom origin must not be in use to be able to use the stretched viewport.
                const auto &viewport = drawData.rspViewports[proj.transformsIndex];
                FixedRect intersectionRect = proj.scissorRect.intersection(viewport.rect(viewportClipRatios));
                bool coversWholeWidth = !intersectionRect.isEmpty() && (intersectionRect.ulx <= fbPair.scissorRect.ulx) && (intersectionRect.lrx + 4 >= fbPair.scissorRect.lrx); // JFG PORT: see rt64_projection_processor.cpp
                bool horizontalRatio = !intersectionRect.isEmpty() && (intersectionRect.width(true, true) > intersectionRect.height(true, true));
                bool useWideViewport = (viewportOrigin == G_EX_ORIGIN_NONE) && coversWholeWidth && horizontalRatio;
                // JFG PORT: a narrow projection whose shared matrix the projection processor already widened would be
                // squeezed twice (the Tribal counter's heads landed on their numbers). Its matrix already keeps 4:3.
                const bool sharedWideMatrix = (proj.transformsIndex < drawData.jfgProjAdjusted.size()) && (drawData.jfgProjAdjusted[proj.transformsIndex] != 0);
                if (useWideViewport) {
                    projInvRatioScale = 1.0f;
                }
                else if (!sharedWideMatrix) {
                    triangles.screenScale.x = originalWidth / wideWidth;

                    if (viewportOrigin < G_EX_ORIGIN_NONE) {
                        const float centerOffset = ((middleViewport * viewportOrigin) / G_EX_ORIGIN_CENTER) * extOriginPercentage + middleViewport * (1.0f - extOriginPercentage);
                        triangles.screenOffset.x = halfPixelOffset.x + ((centerOffset - middleViewport) / halfViewportSize.x);
                    }
                }

                viewportClip = convertViewportRect(viewport.rect(viewportClipRatios), p.resolutionScale, p.fbWidth, projInvRatioScale, extOriginPercentage, 0.0f, viewportOrigin, viewportOrigin);
            }

            for (uint32_t d = 0; (d < proj.gameCallCount) && (globalCallIndex < p.maxGameCall); d++) {
                const GameCall &call = proj.gameCalls[d];
                renderIndices.instanceIndex = call.callDesc.callIndex;
                renderIndices.faceIndicesStart = call.meshDesc.faceIndicesStart;
                renderIndices.rdpTileIndex = call.callDesc.tileIndex;
                renderIndices.rdpTileCount = call.callDesc.tileCount;
                renderIndices.highlightColor = call.debuggerDesc.highlightColor;
                renderIndicesVector.push_back(renderIndices);

                uint32_t cycleType = call.callDesc.otherMode.cycleType();
                if (cycleType == G_CYC_FILL) {
                    instanceDrawCall.type = InstanceDrawCall::Type::FillRect;

                    auto &clearRect = instanceDrawCall.clearRect;
                    if (call.debuggerDesc.highlightColor > 0) {
                        clearRect.color = toRenderColor(ColorConverter::RGBA32::toRGBAF(call.debuggerDesc.highlightColor));
                    }
                    else {
                        if (p.fbStorage->colorTarget == nullptr) {
                            clearRect.depth = ColorConverter::D16::toF(call.callDesc.fillColor & 0xFFFF);
                        }
                        else if (fbPair.colorImage.siz == G_IM_SIZ_32b) {
                            clearRect.color = toRenderColor(ColorConverter::RGBA32::toRGBAF(call.callDesc.fillColor));
                        }
                        else {
                            clearRect.color = toRenderColor(ColorConverter::RGBA16::toRGBCVGF(call.callDesc.fillColor & 0xFFFF, shaderLibrary->usesHDR));
                        }
                    }

                    float invRatioScale = 1.0f / aspectRatioScale;
                    int32_t horizontalMisalignment = 0;

                    // A rect that spans the whole width of the scissor.
                    // JFG PORT: one pixel short counts too (see rt64_projection_processor.cpp). The reflective floors' picture is cleared
                    // with a fill to 319 under a scissor to 320; kept at 4:3, its sides were never cleared and the floors showed a 4:3 box.
                    if ((call.callDesc.rect.ulx <= fbPair.scissorRect.ulx) && (call.callDesc.rect.lrx + 4 >= fbPair.scissorRect.lrx)) {
                        invRatioScale = 1.0f;
                    }
                    // A regular rectangle that should correct its misalignment.
                    else {
                        horizontalMisalignment = int32_t(p.horizontalMisalignment);
                    }

                    clearRect.rect = convertFixedRect(call.callDesc.rect, p.resolutionScale, p.fbWidth, invRatioScale, extOriginPercentage, horizontalMisalignment, call.callDesc.rectLeftOrigin, call.callDesc.rectRightOrigin);
                }
                else if (call.callDesc.extendedType != DrawExtendedType::None) {
                    switch (call.callDesc.extendedType) {
                    case DrawExtendedType::VertexTestZ:
                        instanceDrawCall.type = InstanceDrawCall::Type::VertexTestZ;
                        instanceDrawCall.vertexTestZ.vertexIndex = call.callDesc.extendedData.vertexTestZ.vertexIndex;
                        instanceDrawCall.vertexTestZ.resolutionScale = p.resolutionScale;
                        instanceDrawCall.vertexTestZ.srcIndexStart = call.meshDesc.faceIndicesStart + 3;
                        instanceDrawCall.vertexTestZ.dstIndexStart = vertexTestZFaceIndicesStart;
                        instanceDrawCall.vertexTestZ.indexCount = 0;
                        vertexTestZCallIndex = int32_t(instanceDrawCallVector.size());
                        break;
                    case DrawExtendedType::EndVertexTestZ:
                        instanceDrawCall.type = InstanceDrawCall::Type::Unknown;
                        vertexTestZCallIndex = -1;
                        break;
                    default:
                        assert(false && "Unknown extended type.");
                        break;
                    }
                }
                else {
#               if RT_ENABLED
                    if (rtProj) {
                        instanceDrawCall.type = InstanceDrawCall::Type::Raytracing;

                        if (hitGroupVector.empty()) {
                            // TODO: Support specialized shaders.
                            //const RaytracingShaderPrograms &shaderPrograms = p.ubershadersOnly ? rtState->shaderProgramsMap.find(UberShaderHash)->second : rtState->getShaderPrograms(call.shaderDesc);
                            const RaytracingShaderPrograms &shaderPrograms = rtState->shaderProgramsMap.find(UberShaderHash)->second;
                            hitGroupVector.emplace_back(shaderPrograms.surface);
                            hitGroupVector.emplace_back(shaderPrograms.shadow);
                        }

                        auto &raytracing = instanceDrawCall.raytracing;
                        raytracing.hitGroupIndex = 0;
                        raytracing.cullDisable = !call.shaderDesc.flags.culling;

                        const interop::OtherMode &otherMode = call.callDesc.otherMode;
                        raytracing.queryMask = (otherMode.zCmp() || otherMode.zUpd()) ? DepthRayQueryMask : NoDepthRayQueryMask;
                        if (drawData.extraParams[call.callDesc.callIndex].shadowCatcherFactor > 0.0f) {
                            raytracing.queryMask |= ShadowCatcherRayQueryMask;
                        }

                        const RenderBottomLevelASMesh asMesh(indexRes->at(call.meshDesc.faceIndicesStart *IndexStride), worldPosRes->at(0), RenderFormat::R32_UINT, RenderFormat::R32G32B32_FLOAT, call.callDesc.triangleCount * 3, vertexCount, PosStride, false);
                        rtResources->addBottomLevelASMesh(asMesh);

                        if (false) { // TODO: call.shaderDesc.flags.smoothNormal
                            RSPSmoothNormalGenerationCB rspSmoothNormal;
                            rspSmoothNormal.indexStart = call.meshDesc.faceIndicesStart;
                            rspSmoothNormal.indexCount = call.callDesc.triangleCount * 3;
                            rspSmoothNormalVector.push_back(rspSmoothNormal);
                        }
                    }
                    else 
#               endif
                    {
                        triangles.shaderDesc = call.shaderDesc;

                        // JFG PORT: with ray-traced shadows every draw uses the ubershader that traces them.
                        RasterShader *gpuShader = (p.ubershadersOnly || jfgRayFrame) ? nullptr : p.rasterShaderCache->getGPUShader(call.shaderDesc);
                        if (gpuShader != nullptr) {
                            triangles.pipeline = gpuShader->pipeline.get();
                        }
                        else {
                            const bool copyMode = (call.shaderDesc.otherMode.cycleType() == G_CYC_COPY);
                            const bool zCmp = !copyMode && call.shaderDesc.otherMode.zCmp() && (call.shaderDesc.otherMode.zMode() != ZMODE_DEC);
                            const bool zUpd = !copyMode && call.shaderDesc.otherMode.zUpd();
                            const bool cvgAdd = (call.shaderDesc.otherMode.cvgDst() == CVG_DST_WRAP) || (call.shaderDesc.otherMode.cvgDst() == CVG_DST_SAVE);
                            triangles.pipeline = jfgRayFrame ? rasterShaderUber->getJfgRayPipeline(zCmp, zUpd, cvgAdd) : rasterShaderUber->getPipeline(zCmp, zUpd, cvgAdd);
                        }

                        // JFG PORT: for a see-through draw's solid part under High Fidelity's water (see drawOrder).
                        triangles.jfgDepthPipeline = nullptr;
                        if (jfgRayFrame && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (call.shaderDesc.otherMode.cycleType() != G_CYC_COPY) &&
                            call.shaderDesc.otherMode.zCmp() && !call.shaderDesc.otherMode.zUpd() && (call.shaderDesc.otherMode.zMode() != ZMODE_DEC))
                        {
                            const bool cvgAdd = (call.shaderDesc.otherMode.cvgDst() == CVG_DST_WRAP) || (call.shaderDesc.otherMode.cvgDst() == CVG_DST_SAVE);
                            triangles.jfgDepthPipeline = rasterShaderUber->getJfgRayPipeline(true, true, cvgAdd);
                        }

                        // The level's own see-through pieces always may lie under the water; anything else only where it does.
                        triangles.jfgUnderSheet = call.callDesc.jfgLevel;
                        if (!call.callDesc.jfgLevel && !jfgWaterTriangles.empty() && (proj.type == Projection::Type::Perspective) && (call.shaderDesc.otherMode.cycleType() != G_CYC_COPY) &&
                            call.shaderDesc.otherMode.zCmp() && !call.shaderDesc.otherMode.zUpd() && (call.shaderDesc.otherMode.zMode() != ZMODE_DEC))
                        {
                            triangles.jfgUnderSheet = jfgUnderSheet(call);
                        }
                        
                        triangles.faceCount = call.callDesc.triangleCount;
                        triangles.vertexTestZ = (vertexTestZCallIndex >= 0);
                        triangles.postBlendDitherNoise = false;
                        triangles.jfgTanHalfFovY = projTanHalfFovY;
                        triangles.jfgNear = projNear;
                        triangles.jfgFar = projFar;
                        triangles.jfgDepthScale = projDepthScale;
                        triangles.jfgDepthOffset = projDepthOffset;
                        triangles.jfgLevel = call.callDesc.jfgLevel; // JFG PORT
                        if (call.callDesc.jfgLevel && (proj.type == Projection::Type::Perspective)) {
                            jfgViewTransforms = proj.transformsIndex; // JFG PORT: the level's camera (endFramebuffers)
                            jfgViewDrawData = &drawData;
                            jfgViewTanHalfFovY = projTanHalfFovY;
                        }

                        // JFG PORT: an object the game draws unlit (see jfgSolidWorlds); lit models are told apart in
                        // RasterPS by their normals.
                        triangles.jfgUnlit = false;
                        triangles.jfgShaft = false;
                        if ((rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (call.callDesc.tileCount > 0) && (call.callDesc.tileIndex < drawData.callTiles.size())) {
                            std::lock_guard<std::mutex> shaftLock(rt64_jfg_shaft_mutex);
                            triangles.jfgShaft = rt64_jfg_shaft_textures.count(drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID) > 0;
                            // RT64_JFG_DEBUG_SHAFTS: each see-through texture drawn, once, for finding shafts (=2: every one counts
                            // as a shaft).
                            static const bool logShafts = getenv("RT64_JFG_DEBUG_SHAFTS") != nullptr;
                            static const bool allShafts = logShafts && (atoi(getenv("RT64_JFG_DEBUG_SHAFTS")) == 2);
                            if (allShafts && interop::Blender::usesAlphaBlend(call.shaderDesc.otherMode)) {
                                triangles.jfgShaft = true;
                            }
                            static std::unordered_set<uint64_t> loggedShafts;
                            if (logShafts && interop::Blender::usesAlphaBlend(call.shaderDesc.otherMode) &&
                                loggedShafts.insert(drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID).second) {
                                float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
                                float hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
                                jfgCallBounds(call, lo, hi);
                                fprintf(stderr, "[RT64 JFG] see-through texture %016llx level %d zupd %d tris %u size %.0f %.0f %.0f at %.0f %.0f %.0f%s\n",
                                    (unsigned long long)drawData.callTiles[call.callDesc.tileIndex].tmemHashOrID, call.callDesc.jfgLevel ? 1 : 0,
                                    call.shaderDesc.otherMode.zUpd() ? 1 : 0, call.callDesc.triangleCount, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], (lo[0] + hi[0]) * 0.5f, (lo[1] + hi[1]) * 0.5f, (lo[2] + hi[2]) * 0.5f,
                                    triangles.jfgShaft ? " (listed)" : "");
                            }
                        }
                        triangles.jfgSky = false;
                        triangles.jfgGameSky = false;
                        if (!call.callDesc.jfgLevel && call.shaderDesc.otherMode.zCmp() && !jfgSolidWorlds.empty() && jfgLevelCamera(proj)) {
                            const int64_t world = jfgCallWorld(call);
                            triangles.jfgUnlit = call.shaderDesc.otherMode.zUpd() || ((world >= 0) && (jfgSolidWorlds.count(uint32_t(world)) > 0));
                        }

                        float invRatioScale = 1.0f / aspectRatioScale;
                        float horizontalMisalignment = 0.0f;
                        switch (proj.type) {
                        case Projection::Type::Perspective:
                        case Projection::Type::Orthographic: {
                            instanceDrawCall.type = InstanceDrawCall::Type::IndexedTriangles;
                            triangles.indexStart = triangles.vertexTestZ ? vertexTestZFaceIndicesStart : call.meshDesc.faceIndicesStart;
                            invRatioScale = projInvRatioScale;

                            // JFG PORT: what may go into the lights' shadow maps: the level, and 3D draws that write
                            // depth (characters, objects; not glows, flames or smoke), kept if they turn out to be seen
                            // through the level's camera (the HUD's 3D parts have their own).
                            const uint32_t shadowStart = call.meshDesc.faceIndicesStart;
                            const uint32_t shadowEnd = shadowStart + call.callDesc.triangleCount * 3;
                            const bool shadowWorld = (proj.type == Projection::Type::Perspective) && (call.callDesc.jfgLevel || call.shaderDesc.otherMode.zUpd());
                            // High Fidelity: the game draws its sky before the level (track.c), so what comes before the level's
                            // first draw is the dome: replaced, and no caster of shadows over everything under it.
                            jfgLevelDrawn = jfgLevelDrawn || call.callDesc.jfgLevel;
                            const bool jfgSkyDraw = jfgPairHasLevel && (!jfgLevelDrawn || jfgPanelSky(call)) && (call.callDesc.triangleCount > 0);
                            if (jfgSkyDraw) {
                                jfgSkyDrawnFrame = jfgFrame; // a sky shows: its light may light the level (setJfgLights)
                            }

                            const bool jfgBeforeLevel = jfgSkyDraw && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0);
                            triangles.jfgSky = jfgBeforeLevel && (rt64_jfg_hifi_sky_on.load(std::memory_order_relaxed) != 0);
                            triangles.jfgGameSky = jfgBeforeLevel && (rt64_jfg_hifi_sky_on.load(std::memory_order_relaxed) == 0);
                            static const bool logSky = getenv("RT64_JFG_DEBUG_SKY") != nullptr;
                            if (logSky && jfgSkyDraw) {
                                float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
                                float hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
                                jfgCallBounds(call, lo, hi);
                                fprintf(stderr, "[RT64 JFG] sky draw: %u triangles persp %d levelcam %d level %d zcmp %d zupd %d size %.0f %.0f %.0f\n", call.callDesc.triangleCount,
                                    (proj.type == Projection::Type::Perspective) ? 1 : 0, jfgLevelCamera(proj) ? 1 : 0, call.callDesc.jfgLevel ? 1 : 0,
                                    call.shaderDesc.otherMode.zCmp() ? 1 : 0, call.shaderDesc.otherMode.zUpd() ? 1 : 0, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
                            }

                            // Ground the level draws without any depth (level 47's river bed): the scene's copy has it at the
                            // sky's distance, which High Fidelity's water has to know where it has no rays to ask (RasterPS).
                            // Only ground that lies under the water: level 92 draws pieces of its far scenery without depth
                            // too, and its pool (a hole to the sky under a mirror) read as a pale, shallow bed on Low.
                            if (call.callDesc.jfgLevel && !jfgBeforeLevel && (proj.type == Projection::Type::Perspective) && (call.callDesc.triangleCount > 0) &&
                                !call.shaderDesc.otherMode.zCmp() && !call.shaderDesc.otherMode.zUpd())
                            {
                                float bottom = 0.0f, top = 0.0f;
                                const float waterY = jfgWaterOverCall(call, bottom, top);
                                const bool underWater = (waterY > -FLT_MAX) && (bottom < waterY);
                                jfgNoDepthGround = jfgNoDepthGround || underWater;
                                static const bool logNoDepth = getenv("RT64_JFG_DEBUG_NODEPTH") != nullptr;
                                static std::unordered_set<uint64_t> logged;
                                const uint64_t logKey = (uint64_t(call.callDesc.triangleCount) << 32) ^ uint64_t(call.shaderDesc.otherMode.L) ^ (uint64_t(call.shaderDesc.otherMode.H) << 16);
                                if (logNoDepth && logged.insert(logKey).second) {
                                    fprintf(stderr, "[RT64 JFG] no-depth draw: %u triangles, blender %04X, y %.0f..%.0f, water over it %.0f, under water %d\n",
                                        call.callDesc.triangleCount, call.shaderDesc.otherMode.blenderInputs(), bottom, top, (waterY > -FLT_MAX) ? waterY : -99999.0f, underWater ? 1 : 0);
                                }
                            }

                            if (!jfgBeforeLevel && !triangles.vertexTestZ && shadowWorld && (shadowEnd > shadowStart) && (shadowEnd <= drawData.faceIndices.size())) {
                                const bool jfgCut = (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (call.shaderDesc.otherMode.alphaCompare() != G_AC_NONE) && (call.callDesc.tileCount > 0);
                                // What a ray needs to know about these triangles (jfgShadowTiles).
                                // See-through: blended over what's behind it, depth-tested, writing none (a bed drawn without any depth is solid).
                                const bool jfgSeeThrough = call.callDesc.jfgLevel && (call.shaderDesc.otherMode.zMode() == ZMODE_XLU) &&
                                    call.shaderDesc.otherMode.zCmp() && !call.shaderDesc.otherMode.zUpd();
                                const uint32_t jfgTile = ((call.callDesc.tileCount > 0) ? (call.callDesc.tileIndex & JfgNoTile) : JfgNoTile) |
                                    (((call.shaderDesc.otherMode.textLUT() >> G_MDSFT_TEXTLUT) & 3U) << 28) | (jfgSeeThrough ? JfgSeeThroughTile : 0U);
                                jfgShadowCandidates.push_back({ shadowStart, shadowEnd, proj.transformsIndex, call.callDesc.jfgLevel, jfgCut, jfgTile });
                            }
                            break;
                        }
                        case Projection::Type::Rectangle: {
                            instanceDrawCall.type = InstanceDrawCall::Type::RegularRect;
                            triangles.indexStart = call.meshDesc.rawVertexStart;

                            bool tileCopiesUsed = false;
                            for (uint32_t t = 0; (t < call.callDesc.tileCount) && !tileCopiesUsed; t++) {
                                tileCopiesUsed = drawData.callTiles[call.callDesc.tileIndex + t].tileCopyUsed;
                            }

                            // The call's scissor spans the whole width of the framebuffer pair scissor. The rect must not be using extended origins.
                            const bool regularOrigins = (call.callDesc.rectLeftOrigin == G_EX_ORIGIN_NONE) && (call.callDesc.rectRightOrigin == G_EX_ORIGIN_NONE);
                            const bool coversScissorWidth = regularOrigins && (call.callDesc.rect.ulx <= fbPair.scissorRect.ulx) && (call.callDesc.rect.lrx >= fbPair.scissorRect.lrx);
                            if ((tileCopiesUsed || coversScissorWidth || call.callDesc.rectAspect == G_EX_ASPECT_STRETCH) && (call.callDesc.rectAspect != G_EX_ASPECT_ADJUST)) {
                                invRatioScale = 1.0f;
                            }
                            else {
                                horizontalMisalignment = p.horizontalMisalignment;
                            }

                            RenderViewport viewportRect = convertViewportRect(call.callDesc.rect, p.resolutionScale, p.fbWidth, invRatioScale, extOriginPercentage, horizontalMisalignment, call.callDesc.rectLeftOrigin, call.callDesc.rectRightOrigin);
                            triangles.screenScale = { viewportRect.width / framebuffer.viewport.width, viewportRect.height / framebuffer.viewport.height };
                            triangles.screenOffset.x = halfPixelOffset.x + ((viewportRect.x + viewportRect.width / 2.0f) - halfViewportSize.x) / halfViewportSize.x;
                            triangles.screenOffset.y = halfPixelOffset.y + (halfViewportSize.y - (viewportRect.y + viewportRect.height / 2.0f)) / halfViewportSize.y;

                            if (p.postBlendNoise) {
                                // Indicate if post blend dither noise should be applied.
                                bool rgbDitherNoise = (call.shaderDesc.otherMode.rgbDither() == G_CD_NOISE);
                                triangles.postBlendDitherNoise = rgbDitherNoise && !call.shaderDesc.otherMode.zCmp() && !call.shaderDesc.otherMode.zUpd();
                                triangles.postBlendDitherNoiseNegative = p.postBlendNoiseNegative;
                            }

                            break;
                        }
                        case Projection::Type::Triangle: {
                            instanceDrawCall.type = InstanceDrawCall::Type::RawTriangles;
                            triangles.indexStart = call.meshDesc.rawVertexStart;
                            break;
                        }
                        case Projection::Type::None:
                        default:
                            break;
                        }

                        // Scissor aspect can override the scaling determined by the draw call.
                        float scissorInvRatioScale = invRatioScale;
                        float scissorHorizontalMisalignment = horizontalMisalignment;
                        if (call.callDesc.scissorAspect == G_EX_ASPECT_STRETCH) {
                            scissorInvRatioScale = 1.0f;
                            scissorHorizontalMisalignment = 0.0f;
                        }
                        else if (call.callDesc.scissorAspect == G_EX_ASPECT_ADJUST) {
                            scissorInvRatioScale = 1.0f / aspectRatioScale;
                            scissorHorizontalMisalignment = p.horizontalMisalignment;
                        }

                        triangles.scissor = convertFixedRect(call.callDesc.scissorRect, p.resolutionScale, p.fbWidth, scissorInvRatioScale, extOriginPercentage, int32_t(scissorHorizontalMisalignment), call.callDesc.scissorLeftOrigin, call.callDesc.scissorRightOrigin);

                        bool usesViewport = (proj.type == Projection::Type::Perspective) || (proj.type == Projection::Type::Orthographic);
                        if (usesViewport) {
                            triangles.scissor = viewportScissorIntersection(viewportClip, triangles.scissor);
                        }
                        
                        if (triangles.vertexTestZ && usesViewport) {
                            instanceDrawCallVector[vertexTestZCallIndex].vertexTestZ.indexCount += call.callDesc.triangleCount * 3;
                            vertexTestZFaceIndicesStart += call.callDesc.triangleCount * 3;
                        }
                    }
                }

                // Determine to use the draw call either in the RT scene or the raster scene.
                const uint32_t instanceIndex = static_cast<uint32_t>(instanceDrawCallVector.size());
#           if RT_ENABLED
                bool rtCall = instanceDrawCall.type == InstanceDrawCall::Type::Raytracing;
                if (rtCall) {
                    // If the current scene is not compatible, we submit it before the raster scene.
                    if (!rtProjCompatible) {
                        checkRtScene(rtScene);
                    }

                    const bool addedRasterScene = checkRasterScene(rasterScene);
                    if (rtScene.instanceIndices.empty()) {
                        float projRatioScale = 1.0f / aspectRatioScale;
                        float invRatioScale = 1.0f / aspectRatioScale;
                        const bool coversScissorWidth = (proj.scissorRect.ulx <= fbPair.scissorRect.ulx) && (proj.scissorRect.lrx >= fbPair.scissorRect.lrx);
                        if (coversScissorWidth) {
                            invRatioScale = 1.0f;
                        }
                        else {
                            projRatioScale = 1.0f;
                        }

                        rtScene.curViewMatrix = drawData.modViewTransforms[proj.transformsIndex];
                        rtScene.curProjMatrix = drawData.modProjTransforms[proj.transformsIndex];
                        rtScene.prevViewMatrix = drawData.prevViewTransforms[proj.transformsIndex];
                        rtScene.prevProjMatrix = drawData.prevProjTransforms[proj.transformsIndex];

                        const auto &viewport = drawData.rspViewports[proj.transformsIndex];
                        rtScene.viewport = convertViewportRect(viewport.rect(viewportClipRatios), p.resolutionScale, p.fbWidth, invRatioScale, extOriginPercentage, 0.0f, G_EX_ORIGIN_NONE, G_EX_ORIGIN_NONE);
                        rtScene.scissor = convertFixedRect(proj.scissorRect, p.resolutionScale, p.fbWidth, invRatioScale, extOriginPercentage, 0, G_EX_ORIGIN_NONE, G_EX_ORIGIN_NONE);

                        rtScene.presetScene = p.presetScene;
                        rtScene.screenWidth = lround(static_cast<float>(p.fbWidth) * p.resolutionScale.x);
                        rtScene.screenHeight = lround(static_cast<float>(p.fbHeight) * p.resolutionScale.y);

                        if (proj.pointLightCount > 0) {
                            rtScene.pointLights = proj.pointLights.data();
                            rtScene.lightCount = proj.pointLightCount;
                        }
                        else {
                            rtScene.pointLights = nullptr;
                            rtScene.lightCount = 0;
                        }
                    }
                    else if (rtProjCompatible && addedRasterScene) {
                        targetDrawCall.sceneIndices.pop_back();
                        const uint32_t rasterSceneIndex = static_cast<uint32_t>(targetDrawCall.rasterScenes.size() - 1);
                        const auto &rasterScene = targetDrawCall.rasterScenes[rasterSceneIndex];
                        rtScene.interleavedRasters.push_back({ rasterSceneIndex, rasterScene.instanceIndices.back(), 0, 0 });
                    }

                    rtScene.instanceIndices.push_back(instanceIndex);
                }
                else 
#           endif
                {
                    rasterScene.instanceIndices.push_back(instanceIndex);
                }

                instanceDrawCallVector.push_back(instanceDrawCall);
                globalCallIndex++;
            }
        }

#   if RT_ENABLED
        checkRtScene(rtScene);
#   endif
        checkRasterScene(rasterScene);

        // JFG PORT: the shadow map triangles: the level, and the candidates with the projection of one of its draws.
        for (const JfgShadowCandidate &c : jfgShadowCandidates) {
            bool keep = c.level;
            for (size_t i = 0; !keep && (i < jfgShadowCandidates.size()); i++) {
                const JfgShadowCandidate &l = jfgShadowCandidates[i];
                keep = l.level && ((l.transformsIndex == c.transformsIndex) ||
                    (matrixDifference(drawData.projTransforms[l.transformsIndex], drawData.projTransforms[c.transformsIndex]) < 1e-4f));
            }

            // The level's first, the characters' and objects' after it (endFramebuffers), so the ray-traced scene can tell them apart.
            if (keep) {
                std::vector<uint32_t> &dst = c.cut ? jfgShadowCutIndices : (c.level ? jfgShadowIndices : jfgShadowObjectIndices);
                dst.insert(dst.end(), drawData.faceIndices.begin() + c.start, drawData.faceIndices.begin() + c.end);
                std::vector<uint32_t> &dstTiles = c.cut ? jfgShadowCutTiles : (c.level ? jfgShadowTiles : jfgShadowObjectTiles);
                dstTiles.insert(dstTiles.end(), (c.end - c.start) / 3, c.tile);
            }
        }

        jfgShadowCandidates.clear();
    }

    void FramebufferRenderer::setJfgLights(const std::vector<interop::PointLight> &lights, const std::vector<interop::PointLight> &points,
        const std::vector<interop::JfgObjectLight> &objects, float curFrameWeight)
    {
        jfgObjects = objects;
        jfgFrameWeight = curFrameWeight;
        if (jfgObjects.empty()) {
            jfgObjects.emplace_back(); // the upload needs one
        }

        // JFG PORT: the game's lights (State::fullSync), at most MaxLights (the port sends the nearest first). Linear
        // falloff from the inner radius (pointRadius) to the radius (attenuationRadius). On in-between frames a light is
        // placed back along how far it moved since the game frame before (direction, see rt64_jfg_frame_lights), as
        // RSPProcessCS does with vertices.
        const size_t MaxLights = 64, MaxRemovers = 16;
        jfgLights.clear();
        std::vector<bool> heldSteady; // per light in jfgLights: the lighting tool holds it steady (flag 4), so High Fidelity's fire flicker leaves it
        std::vector<interop::JfgLight> removers; // switched off: after the lights, they take their painted glow away
        for (size_t i = 0; i < lights.size(); i++) {
            const interop::PointLight &l = lights[i];
            if (((l.groupBits & 2U) == 0) && (jfgLights.size() >= MaxLights)) {
                continue;
            }

            interop::JfgLight dst;
            const float back = 1.0f - curFrameWeight;
            dst.posRadius = { l.position.x - l.direction.x * back, l.position.y - l.direction.y * back, l.position.z - l.direction.z * back,
                l.attenuationRadius };
            dst.colorInner = { l.diffuseColor.x, l.diffuseColor.y, l.diffuseColor.z, l.pointRadius };
            // w: 0 casts shadows, 1 casts none, 2 lights characters and objects only, not the level (none either): a light the
            // game gives an object, as a pickup's (the port's flag 8; RasterPS, JfgFogCS, JfgProbeCS jfgLightsLevel).
            dst.shadow = { 0.0f, 0.0f, 0.0f, (l.groupBits & 8U) ? 2.0f : ((l.groupBits & 1U) ? 1.0f : 0.0f) };
            if (l.groupBits & 2U) {
                if (removers.size() < MaxRemovers) {
                    removers.emplace_back(dst);
                }
            }
            else {
                jfgLights.emplace_back(dst);
                heldSteady.push_back((l.groupBits & 4U) != 0);
            }
        }

        // The camera ([0] of the frame's points), placed on in-between frames as the lights are.
        const float back = 1.0f - curFrameWeight;
        hlslpp::float3 camera = { 0.0f, 0.0f, 0.0f };
        jfgFrameHasCamera = !points.empty();
        if (!points.empty()) {
            const interop::PointLight &c = points[0];
            camera = { float(c.position.x - c.direction.x * back), float(c.position.y - c.direction.y * back), float(c.position.z - c.direction.z * back) };
        }

        // Shadow maps for the nearest few (sent nearest first), thrown from above the light (JFG_SHADOW_LIFT,
        // JfgShadow.hlsli) out to the farthest point it lights. So that a light's shadows don't pop when another one
        // takes its map, each fades out as it gets as far as the next light in line (and the new one fades in).
        const float ShadowLift = 40.0f;
        const float ShadowMinRadius = 120.0f;
        const size_t shadowed = (rt64_jfg_shadows.load(std::memory_order_relaxed) > 0.0f) ?
            size_t(std::clamp(rt64_jfg_shadow_lights.load(std::memory_order_relaxed), 0, int(JfgShadowRows))) : 0;
        auto distanceToCamera = [&](const interop::JfgLight &light) {
            const float dx = float(light.posRadius.x) - float(camera.x);
            const float dy = float(light.posRadius.y) - float(camera.y);
            const float dz = float(light.posRadius.z) - float(camera.z);
            return sqrtf(dx * dx + dy * dy + dz * dz);
        };

        jfgShadowLights.clear();
        float shadowDistance[JfgShadowRows] = {};
        float nextDistance = -1.0f;
        for (interop::JfgLight &light : jfgLights) {
            const bool noShadows = float(light.shadow.w) > 0.5f; // set by the lighting tool
            light.shadow = { 0.0f, 0.0f, 0.0f, (float(light.shadow.w) > 1.5f) ? 2.0f : (noShadows ? 1.0f : 0.0f) }; // w kept for ray-traced shadows and objects only
            if ((float(light.posRadius.w) <= 1.0f) || noShadows) {
                continue;
            }

            // Lights too small to throw a shadow that shows (glows on characters and objects) don't take a map from
            // the lights around them (they still cast ray-traced shadows).
            if (float(light.posRadius.w) < ShadowMinRadius) {
                continue;
            }

            if (jfgShadowLights.size() < shadowed) {
                const float farPlane = float(light.posRadius.w) + ShadowLift + 8.0f;
                shadowDistance[jfgShadowLights.size()] = distanceToCamera(light);
                light.shadow = { float(jfgShadowLights.size() + 1), 1.0f, farPlane, 0.0f };
                jfgShadowLights.emplace_back(float(light.posRadius.x), float(light.posRadius.y) + ShadowLift, float(light.posRadius.z), farPlane);
            }
            else if (nextDistance < 0.0f) {
                nextDistance = distanceToCamera(light);
            }
        }

        float params[40];
        {
            std::lock_guard<std::mutex> lock(jfgParamsMutex);
            memcpy(params, jfgParams, sizeof(params));
        }

        interop::JfgFrame frame = {};
        frame.camera = { float(camera.x), float(camera.y), float(camera.z), 0.0f };
        hlslpp::float3 sunDir = { params[0], params[1], params[2] };
        const float sunLength = sqrtf(params[0] * params[0] + params[1] * params[1] + params[2] * params[2]);
        sunDir = (sunLength > 1e-4f) ? (sunDir / sunLength) : hlslpp::float3(0.0f, 1.0f, 0.0f);
        frame.sunDir = { float(sunDir.x), float(sunDir.y), float(sunDir.z), (params[3] > 0.5f) ? 1.0f : 0.0f };
        frame.sunColor = { params[4], params[5], params[6], params[7] };
        frame.material = { params[8], params[9], params[10], params[11] };
        float fade[JfgShadowRows];
        for (uint32_t r = 0; r < JfgShadowRows; r++) {
            const float transition = std::max(nextDistance * 0.2f, 40.0f);
            fade[r] = (nextDistance < 0.0f) ? 1.0f : std::clamp((nextDistance - shadowDistance[r]) / transition, 0.0f, 1.0f);
        }

        frame.shadowFade = { fade[0], fade[1], fade[2], fade[3] };
        frame.extra = { params[12], jfgSunRange, params[15], params[16] };

        // The directional light's shadow map: a square around where the camera looks ([1] of the frame's points),
        // moved only in whole texels across the light's view so its edges don't crawl as the camera moves.
        jfgSunShadow = { 0.0f, 0.0f, 0.0f, 0.0f };
        if ((frame.sunDir.w > 0.5f) && (params[13] > 0.5f) && (shadowed > 0 || rt64_jfg_shadows.load(std::memory_order_relaxed) > 0.0f) && (points.size() >= 2)) {
            const interop::PointLight &f = points[1];
            const hlslpp::float3 focus = { float(f.position.x - f.direction.x * back), float(f.position.y - f.direction.y * back), float(f.position.z - f.direction.z * back) };
            const float half = std::clamp(params[14], 250.0f, 8000.0f);
            const hlslpp::float3 forward = -sunDir;
            const hlslpp::float3 worldUp = (fabsf(float(forward.y)) > 0.99f) ? hlslpp::float3(0.0f, 0.0f, 1.0f) : hlslpp::float3(0.0f, 1.0f, 0.0f);
            const hlslpp::float3 right = hlslpp::normalize(hlslpp::cross(worldUp, forward));
            const hlslpp::float3 up = hlslpp::cross(forward, right);
            const float texel = std::max(half / float(std::max(jfgShadowTile, 1U)), 0.001f); // 2 x half over 2 tiles
            const float x = floorf(float(hlslpp::dot(focus, right)) / texel) * texel;
            const float y = floorf(float(hlslpp::dot(focus, up)) / texel) * texel;
            const float z = float(hlslpp::dot(focus, forward));
            const hlslpp::float3 centre = right * x + up * y + forward * z;
            jfgSunShadow = { float(centre.x), float(centre.y), float(centre.z), half };
        }

        frame.sunShadow = jfgSunShadow;
        frame.characters = { params[17], params[18], params[37], rt64_jfg_highlight_amount.load(std::memory_order_relaxed) };
        frame.maps = { params[15], params[20], params[19], params[21] };
        static uint32_t jfgFrameNumber = 0;
        // rays.w: the ray-saving shortcuts on (RasterPS); RT64_JFG_RAY_NO_SAVINGS=1 turns them off, for comparing.
        static const bool jfgRayNoSavings = std::getenv("RT64_JFG_RAY_NO_SAVINGS") != nullptr;
        frame.rays = { params[22], params[23], float(jfgFrameNumber++ & 0xFFFF), jfgRayNoSavings ? 0.0f : 1.0f };
        frame.occlusion = { params[24], params[25], params[26], params[27] };
        // Ray-traced indirect light: the probe grid around the camera (JfgProbes.hlsli), and the sky's light.
        const float giSpacing = std::max(params[29], 16.0f);
        // High Fidelity keeps more of what the probes learnt: its sun is far brighter, so each frame's few rays differ more.
        frame.gi = { params[28], giSpacing, (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) ? 0.98f : 0.92f, (params[28] > 0.0f) ? 1.0f : 0.0f };
        frame.giOrigin = { floorf(float(camera.x) / giSpacing) - float(JFG_PROBES_X / 2), floorf(float(camera.y) / giSpacing) - float(JFG_PROBES_Y / 2),
            floorf(float(camera.z) / giSpacing) - float(JFG_PROBES_Z / 2), std::clamp(rt64_jfg_hifi_shaft_alpha.load(std::memory_order_relaxed), 0.0f, 1.0f) };
        frame.sky = { params[32], params[33], params[34], params[30] };
        frame.reflect = { params[35], params[36], 0.0f, 0.0f }; // z and w in endFramebuffers
        // High Fidelity's clock: JFG_HIFI_TIME=<secs> holds it still, so pictures can be compared exactly.
        static const char *const hifiTimeEnv = getenv("JFG_HIFI_TIME");
        static const auto hifiStart = std::chrono::steady_clock::now();
        const float hifiTime = (hifiTimeEnv != nullptr) ? float(atof(hifiTimeEnv)) : float(fmod(std::chrono::duration<double>(std::chrono::steady_clock::now() - hifiStart).count(), 20000.0));
        const float hifiWindDir = rt64_jfg_hifi_wind_dir.load(std::memory_order_relaxed);
        const bool hifiSkyOn = (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_float_target.load(std::memory_order_relaxed) != 0) && (rt64_jfg_hifi_sky_on.load(std::memory_order_relaxed) != 0);
        const float hifiStorm = std::clamp(std::max(rt64_jfg_hifi_rain[6].load(std::memory_order_relaxed), rt64_jfg_hifi_rain[1].load(std::memory_order_relaxed) * 0.7f), 0.0f, 1.0f) *
            ((rt64_jfg_hifi_rain[0].load(std::memory_order_relaxed) > 0.5f) ? 1.0f : 0.0f); // rain brings cloud, a storm overcast
        const float hifiCoverage = rt64_jfg_hifi_clouds.load(std::memory_order_relaxed) + (1.0f - rt64_jfg_hifi_clouds.load(std::memory_order_relaxed)) * hifiStorm * 0.95f;
        auto hifiSkyParam = [](int i) { return rt64_jfg_hifi_sky_params[i].load(std::memory_order_relaxed); };
        frame.hifi6 = { hifiSkyParam(0), hifiSkyParam(1), hifiSkyParam(2), hifiSkyParam(3) };
        frame.hifi7 = { hifiSkyParam(4), hifiSkyParam(5), hifiSkyParam(6), hifiSkyParam(7) };
        frame.hifi8 = { hifiSkyParam(8), hifiSkyParam(9), hifiSkyParam(10), 0.0f };
        {
            float look[28];
            for (int i = 0; i < 28; i++) look[i] = rt64_jfg_hifi_sky_look[i].load(std::memory_order_relaxed);
            frame.skyAir = { look[0], look[1], look[2], hifiSkyOn ? look[3] : 0.0f };
            frame.skyAirColor = { look[4], look[5], look[6], look[7] };
            frame.skyHazeColor = { look[8], look[9], look[10], look[11] };
            frame.skyTop = { look[12], look[13], look[14], look[15] };
            frame.skyHorizon = { look[16], look[17], look[18], look[19] };
            frame.skyGround = { look[20], look[21], look[22], look[23] };
            frame.skyGlow = { look[24], look[25], look[26], look[27] };
            // w: the sky probe holds High Fidelity's sky round this view: drawn within the last 8 of the renderer's frames (a scene
            // with no sky, indoors, keeps the sky light instead of a stale sky from outside). Not "this frame or the one before":
            // the renderer sets up more frames than the sky is drawn in (in-between frames, a picture's several targets), and
            // the water flashed between the sky's mirror and the sky light many times a second.
            frame.skyGlow.w = ((hifiSkyProbe != nullptr) && (hifiSkyProbeFrame != 0) && ((jfgFrame - hifiSkyProbeFrame) <= 8U)) ? 1.0f : 0.0f;
            for (int i = 0; i < 25; i++) {
                frame.skyLayers[i] = { rt64_jfg_hifi_sky_layers[i * 4].load(std::memory_order_relaxed), rt64_jfg_hifi_sky_layers[i * 4 + 1].load(std::memory_order_relaxed),
                    rt64_jfg_hifi_sky_layers[i * 4 + 2].load(std::memory_order_relaxed), rt64_jfg_hifi_sky_layers[i * 4 + 3].load(std::memory_order_relaxed) };
            }

            // How far auto exposure may brighten (as submitHifiExposure's), for the sky shown as painted to undo it the same.
            frame.skyLayers[24].w = 1.0f + 1.5f * std::clamp(rt64_jfg_level_ambient.load(std::memory_order_relaxed), 0.0f, 1.0f);
            // ... and which tone curve it goes through (the tone map's Film look).
            frame.tone = { std::clamp(rt64_jfg_hifi_film.load(std::memory_order_relaxed), 0.0f, 1.0f), 0.0f, 0.0f, 0.0f };
        }
        frame.hifi4 = { hifiTime, hifiCoverage, rt64_jfg_hifi_cloud_thickness.load(std::memory_order_relaxed), rt64_jfg_hifi_wind.load(std::memory_order_relaxed) };
        frame.hifi5 = { std::cos(hifiWindDir), std::sin(hifiWindDir), hifiSkyOn ? 1.0f : 0.0f, rt64_jfg_hifi_cloud_shadows.load(std::memory_order_relaxed) };
        auto hifiWaterParam = [](int i) { return rt64_jfg_hifi_water[i].load(std::memory_order_relaxed); };
        frame.hifi9 = { 0.0f, hifiWaterParam(1), hifiWaterParam(2), hifiWaterParam(3) }; // x in endFramebuffers
        frame.hifi10 = { hifiWaterParam(4), hifiWaterParam(5), hifiWaterParam(6), hifiWaterParam(7) };
        frame.hifi11 = { hifiWaterParam(8), hifiWaterParam(9), hifiWaterParam(10), hifiWaterParam(11) };
        frame.hifiLook = { std::clamp(hifiWaterParam(14), 0.0f, 1.0f), std::clamp(hifiWaterParam(15), 0.0f, 1.0f), 0.0f, 0.0f };
        static const char *const hifiWaterDebugEnv = getenv("JFG_HIFI_WATER_DEBUG"); // 1: what's under the water, 2: its depth, 3: the water's body, 4: what it mirrors, 5: how much it mirrors
        frame.hifi12 = { hifiWaterParam(12), (hifiWaterDebugEnv != nullptr) ? float(atof(hifiWaterDebugEnv)) : 0.0f, jfgRayFrame ? 1.0f : 0.0f, 0.0f };
        {
            // The water's rings: by real time, not High Fidelity's clock, so they spread on in-between frames and while that
            // clock is held for a capture.
            std::lock_guard<std::mutex> lock(rt64_jfg_ripple_mutex);
            const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
            uint32_t used = 0;
            jfgRippleData.clear();
            for (uint32_t i = 0; i < std::min(rt64_jfg_ripple_count, uint32_t(JFG_RIPPLES)); i++) {
                const JfgRipple &r = rt64_jfg_ripples[i];
                const float age = std::chrono::duration<float>(now - r.born).count();
                if ((age >= 0.0f) && (age < jfgRippleLife(r))) {
                    jfgRippleData.emplace_back(r.x, r.y, r.z, age);
                    jfgRippleData.emplace_back(r.dirX, r.dirZ, r.speed, r.strength);
                    used++;
                }
            }

            frame.hifi21 = { float(used), hifiWaterParam(13), 0.0f, 0.0f };
            hifiSprayRings = (hifiWaterParam(13) > 0.0f) ? used : 0;
        }
        {
            // JFG PORT: High Fidelity's fires and how bright each is now: a slow sway and quicker flutters, the same for its
            // flames (RasterPS), embers (HifiFire.hlsl) and the lights around it, so they pulse together.
            auto fireParam = [](int i) { return rt64_jfg_hifi_fire[i].load(std::memory_order_relaxed); };
            const int fireCount = (fireParam(0) > 0.5f) ? std::clamp(rt64_jfg_hifi_fire_count.load(std::memory_order_relaxed), 0, 8) : 0;
            frame.hifi13 = { float(fireCount), fireParam(1), fireParam(2), fireParam(3) };
            frame.hifi14 = { fireParam(4), fireParam(5), fireParam(6), fireParam(7) };
            // A fire's flicker, as a real one's: smooth random noise (no repeating waves), most of it slow. Safe for players with
            // photosensitive epilepsy (owner, 2026-12-10, a dark cave lit only by a campfire: "can cause epilepsy"): the
            // flash guidance counts swings of 10 % or more of the light faster than 3 a second. The light's slow part
            // (under about a swing a second) is at most 10 % of it, the middle part (about 1-2 a second) 3 %, and the quick
            // part (up to about 4 a second) 1 %: nothing near 10 % is ever quicker than a second or so. The flames themselves
            // (small on screen) swing twice as much. Before: waves up to 2.8 a second at up to 17 % of the light, and the
            // light moving up to 16 units with them, its shadows sweeping the walls.
            float flicker[8] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
            float lightFlicker[8] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
            float sway[8][3] = {};
            const float flickerTime = hifiTime * std::clamp(rt64_jfg_hifi_fire_speed.load(std::memory_order_relaxed), 0.1f, 1.1f);
            for (int i = 0; i < 8; i++) {
                frame.fires[i] = { rt64_jfg_hifi_fires[i * 4].load(std::memory_order_relaxed), rt64_jfg_hifi_fires[i * 4 + 1].load(std::memory_order_relaxed),
                    rt64_jfg_hifi_fires[i * 4 + 2].load(std::memory_order_relaxed), rt64_jfg_hifi_fires[i * 4 + 3].load(std::memory_order_relaxed) };
                const uint32_t seed = (uint32_t(int32_t(float(frame.fires[i].x))) * 73856093u) ^ (uint32_t(int32_t(float(frame.fires[i].z))) * 19349663u); // by place, not by number
                const float slow = jfgFlickerNoise(flickerTime * 1.6f, seed);
                const float middle = jfgFlickerNoise(flickerTime * 3.5f, seed + 1u);
                const float quick = jfgFlickerNoise(flickerTime * 8.0f, seed + 2u);
                const float strength = std::clamp(fireParam(7), 0.0f, 2.0f);
                lightFlicker[i] = 1.0f + (slow * 0.10f + middle * 0.03f + quick * 0.01f) * std::min(strength, 1.0f);
                flicker[i] = std::max(1.0f + (slow * 0.20f + middle * 0.06f + quick * 0.02f) * strength, 0.0f);
                // The light's centre drifts a little with the flames (a few units, slowly), so its pool isn't fixed.
                const float drift = std::clamp(float(frame.fires[i].w) * 0.03f, 1.5f, 4.0f) * std::min(strength, 1.0f);
                sway[i][0] = drift * jfgFlickerNoise(flickerTime * 1.2f, seed + 10u);
                sway[i][1] = drift * 0.5f * jfgFlickerNoise(flickerTime * 1.2f, seed + 11u);
                sway[i][2] = drift * jfgFlickerNoise(flickerTime * 1.2f, seed + 12u);
            }

            frame.fireFlicker[0] = { flicker[0], flicker[1], flicker[2], flicker[3] };
            frame.fireFlicker[1] = { flicker[4], flicker[5], flicker[6], flicker[7] };
            float fireLight[8] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
            for (int i = 0; i < fireCount; i++) {
                fireLight[i] = lightFlicker[i];
            }

            for (size_t li = 0; li < jfgLights.size(); li++) {
                interop::JfgLight &light = jfgLights[li];
                for (int i = 0; i < fireCount; i++) {
                    const float h = float(frame.fires[i].w);
                    const float dx = float(light.posRadius.x) - float(frame.fires[i].x), dy = float(light.posRadius.y) - (float(frame.fires[i].y) + h * 0.5f), dz = float(light.posRadius.z) - float(frame.fires[i].z);
                    const float reach = std::max(h * 2.0f, 90.0f);
                    if ((dx * dx + dy * dy + dz * dz) < (reach * reach)) {
                        // Held steady in the lighting tool: left as it is, and the light the probes gathered around this fire
                        // doesn't swing either (2026-12-10: the owner's Steady on 168's campfire light did nothing under High
                        // Fidelity).
                        if ((li < heldSteady.size()) && heldSteady[li]) {
                            fireLight[i] = 1.0f;
                            break;
                        }

                        light.colorInner = { float(light.colorInner.x) * lightFlicker[i], float(light.colorInner.y) * lightFlicker[i], float(light.colorInner.z) * lightFlicker[i], float(light.colorInner.w) };
                        light.posRadius = { float(light.posRadius.x) + sway[i][0], float(light.posRadius.y) + sway[i][1], float(light.posRadius.z) + sway[i][2],
                            float(light.posRadius.w) * (1.0f + (lightFlicker[i] - 1.0f) * 0.3f) };
                        break;
                    }
                }
            }

            frame.fireLight[0] = { fireLight[0], fireLight[1], fireLight[2], fireLight[3] };
            frame.fireLight[1] = { fireLight[4], fireLight[5], fireLight[6], fireLight[7] };
        }
        {
            // JFG PORT: High Fidelity's air, from the level's own fog: as thick at the ground as makes about nine tenths of the view
            // gone where the game's fog is full (a little air when the level has none), in its colour, thinning with height.
            auto airParam = [](int i) { return rt64_jfg_hifi_air[i].load(std::memory_order_relaxed); };
            const bool levelFog = rt64_jfg_level_fog[5].load(std::memory_order_relaxed) > 0.5f;
            const float fogStart = rt64_jfg_level_fog[0].load(std::memory_order_relaxed);
            const float fogEnd = rt64_jfg_level_fog[1].load(std::memory_order_relaxed);
            const float reach = std::clamp(airParam(5), 500.0f, 15000.0f);
            const float baseDensity = std::max((levelFog && (fogEnd > fogStart) && (fogEnd > 50.0f)) ? (0.693f / std::max((fogStart + fogEnd) * 0.5f, 200.0f)) : 0.0f, 1.0f / 20000.0f); // half the view gone where the game's fog is half way; at least a faint haze
            static const char *const hifiAirEnv = getenv("JFG_HIFI_AIR");
            static const char *const hifiAirDebugEnv = getenv("JFG_HIFI_AIR_DEBUG");
            const bool airOn = (airParam(0) > 0.5f) && ((hifiAirEnv == nullptr) || (atoi(hifiAirEnv) != 0)) &&
                (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_float_target.load(std::memory_order_relaxed) != 0);
            // ... and air of its own on top, whatever the level's fog (Extra air: 100 % = half the view gone at 1500 units).
            const float extraDensity = std::max(rt64_jfg_hifi_air_own[4].load(std::memory_order_relaxed), 0.0f) * (0.693f / 1500.0f);
            frame.hifi15 = { airOn ? 1.0f : 0.0f, baseDensity * airParam(1), std::max(airParam(2), 10.0f), rt64_jfg_hifi_air_ground.load(std::memory_order_relaxed) };
            auto fogLinear = [](float c) { return powf(std::clamp(c, 0.0f, 1.0f), 2.2f); };
            // Its colour: the level's fog's, or the Air tab's own.
            const bool ownColour = rt64_jfg_hifi_air_own[0].load(std::memory_order_relaxed) > 0.5f;
            frame.hifi16 = { fogLinear(ownColour ? rt64_jfg_hifi_air_own[1].load(std::memory_order_relaxed) : rt64_jfg_level_fog[2].load(std::memory_order_relaxed)),
                fogLinear(ownColour ? rt64_jfg_hifi_air_own[2].load(std::memory_order_relaxed) : rt64_jfg_level_fog[3].load(std::memory_order_relaxed)),
                fogLinear(ownColour ? rt64_jfg_hifi_air_own[3].load(std::memory_order_relaxed) : rt64_jfg_level_fog[4].load(std::memory_order_relaxed)), airParam(3) };
            frame.hifi17 = { std::clamp(airParam(4), 0.0f, 0.9f), reach, extraDensity, airOn ? 1.0f : 0.0f }; // z: the extra air, as thick at every height
            frame.tone.y = std::max(rt64_jfg_hifi_air_glow.load(std::memory_order_relaxed), 0.0f); // the glow round the level's lights (JfgFogCS)
            frame.hifi18 = { levelFog ? fogStart : 0.0f, levelFog ? fogEnd : 0.0f, (hifiAirDebugEnv != nullptr) ? float(atof(hifiAirDebugEnv)) : 0.0f, 0.0f };
            // The horizon blend (JfgAir.hlsli): with the air on, as the air itself.
            const float horizonAmount = rt64_jfg_hifi_horizon[0].load(std::memory_order_relaxed);
            frame.horizon = { horizonAmount, rt64_jfg_hifi_horizon[1].load(std::memory_order_relaxed), rt64_jfg_hifi_horizon[2].load(std::memory_order_relaxed),
                (airOn && (horizonAmount > 0.0f)) ? 1.0f : 0.0f };
        }
        if (hifiSkyOn) {
            // The sky light takes its colour from this sky: blue by day, grey under cloud, dim as the sun goes down.
            const float day = std::clamp((float(sunDir.y) + 0.1f) / 0.4f, 0.05f, 1.0f);
            frame.sky.x = (0.48f + (0.66f - 0.48f) * hifiCoverage) * day;
            frame.sky.y = (0.63f + (0.68f - 0.63f) * hifiCoverage) * day;
            frame.sky.z = (0.90f + (0.72f - 0.90f) * hifiCoverage) * day;
            frame.sky.x *= hifiSkyParam(8);
            frame.sky.y *= hifiSkyParam(9);
            frame.sky.z *= hifiSkyParam(10);
            // The painted sky's colour (its top and horizon, as sRGB-like values as this is), by how much of it shows, at the
            // physical sky light's brightness; with less of its colour (Sky light colour), towards white at that brightness, so
            // a deep sunset sky doesn't tint everything it lights.
            const float painted = frame.skyAir.w;
            if (painted > 0.0f) {
                auto toGamma = [](float c) { return powf(std::max(c, 0.0f), 1.0f / 2.2f); };
                const float pr = toGamma((frame.skyTop.x + frame.skyHorizon.x) * 0.5f);
                const float pg = toGamma((frame.skyTop.y + frame.skyHorizon.y) * 0.5f);
                const float pb = toGamma((frame.skyTop.z + frame.skyHorizon.z) * 0.5f);
                const float physLuma = frame.sky.x * 0.2126f + frame.sky.y * 0.7152f + frame.sky.z * 0.0722f;
                const float paintLuma = std::max(pr * 0.2126f + pg * 0.7152f + pb * 0.0722f, 1e-3f);
                const float k = physLuma / paintLuma;
                const float tint = std::clamp(rt64_jfg_hifi_sky_tint.load(std::memory_order_relaxed), 0.0f, 1.0f);
                frame.sky.x += (physLuma + (pr * k - physLuma) * tint - frame.sky.x) * painted;
                frame.sky.y += (physLuma + (pg * k - physLuma) * tint - frame.sky.y) * painted;
                frame.sky.z += (physLuma + (pb * k - physLuma) * tint - frame.sky.z) * painted;
            }
        }

        frame.hifi3 = { rt64_jfg_hifi_detail.load(std::memory_order_relaxed), rt64_jfg_hifi_parallax.load(std::memory_order_relaxed),
            rt64_jfg_hifi_occlusion.load(std::memory_order_relaxed), rt64_jfg_hifi_shine.load(std::memory_order_relaxed) };
        frame.hifi = { rt64_jfg_hifi_sun.load(std::memory_order_relaxed), rt64_jfg_hifi_sky.load(std::memory_order_relaxed), rt64_jfg_hifi_ambient.load(std::memory_order_relaxed),
            ((rt64_jfg_hifi.load(std::memory_order_relaxed) != 0) && (rt64_jfg_float_target.load(std::memory_order_relaxed) != 0)) ? 1.0f : 0.0f };
        frame.tone.z = std::max(rt64_jfg_hifi_water_dark.load(std::memory_order_relaxed), 0.0f); // the water's least light (RasterPS jfgHifiWater)
        frame.tone.w = rt64_jfg_hifi_pbr.load(std::memory_order_relaxed); // physically based shine (RasterPS jfgPbr)
        {
            // No sky light where the game draws no sky (a cave, a base, a ship): its light came in through solid roofs and lit
            // them blue as the ambient was turned down (2026-12-10, level 168). Within the last 8 frames, as the sky probe's.
            static const bool skyLightAlways = getenv("RT64_JFG_SKY_LIGHT_ALWAYS") != nullptr; // for comparing
            // While the game rains it is outdoors, sky or not: the rainy swamps draw no dome, and as caves they lost their sky light,
            // their rain and their lit air (2026-12-11, level 121; rain[1] is the game's own rain, the Weather page's added).
            const bool raining = (rt64_jfg_hifi_rain[0].load(std::memory_order_relaxed) > 0.5f) && (rt64_jfg_hifi_rain[1].load(std::memory_order_relaxed) > 0.001f);
            const bool skyShown = skyLightAlways || raining || ((jfgSkyDrawnFrame != 0) && ((jfgFrame - jfgSkyDrawnFrame) <= 8U));
            // Under a roof (or with no sky at all) an even fill takes the sky light's place in High Fidelity: as bright, without
            // its colour, scaled by the level ambient in RasterPS (jfgSkyLight).
            auto toLinear = [](float c) { return powf(std::max(c, 0.0f), 2.2f); };
            frame.hifi8.w = (toLinear(float(frame.sky.x)) * 0.2126f + toLinear(float(frame.sky.y)) * 0.7152f + toLinear(float(frame.sky.z)) * 0.0722f) * float(frame.hifi.y);
            // Indoors (the lighting tool's Indoor level): none either, nor the sun, though the level draws a sky (level 168
            // draws a forest dome behind its cave walls; owner 2026-12-10: "no lighting from the sky for these levels").
            const bool indoor = rt64_jfg_hifi_indoor.load(std::memory_order_relaxed) != 0;
            if (!skyShown || indoor) {
                frame.hifi.y = 0.0f;
                frame.sky.w = 0.0f;
            }
            if (indoor) {
                frame.hifi.x = 0.0f;
            }
        }
        {
            // JFG PORT: High Fidelity's weather. Rain dims the sun and thickens the air; lightning lights everything for a moment from
            // high above, as a strong bluish sun with its shadows.
            auto rainParam = [](int i) { return rt64_jfg_hifi_rain[i].load(std::memory_order_relaxed); };
            const bool weatherOn = (rainParam(0) > 0.5f) && (frame.hifi.w > 0.5f);
            const float rain = weatherOn ? rainParam(1) : 0.0f;
            const float flash = weatherOn ? rainParam(5) : 0.0f;
            frame.hifi19 = { rain, weatherOn ? rainParam(4) * rainParam(8) : 0.0f, flash, hifiStorm };
            frame.hifi20 = { rainParam(2), rainParam(3), rainParam(7), rainParam(9) };
            if (weatherOn) {
                frame.hifi.x *= 1.0f - 0.85f * hifiStorm;
                frame.hifi15.y *= 1.0f + 3.0f * hifiStorm;
                if (flash > 0.0f) {
                    const hlslpp::float3 dir = hlslpp::normalize(hlslpp::float3(0.35f, 1.0f, 0.25f));
                    frame.sunDir = { float(dir.x), float(dir.y), float(dir.z), 1.0f };
                    frame.sunColor = { 0.8f, 0.86f, 1.0f, float(frame.sunColor.w) };
                    frame.hifi.x = std::max(float(frame.hifi.x), 9.0f * flash);
                }
            }
        }
        jfgFrameData.assign(1, frame);

        jfgLightCount = uint32_t(jfgLights.size());
        jfgRemoverCount = uint32_t(removers.size());
        jfgLights.insert(jfgLights.end(), removers.begin(), removers.end());
        if (jfgLights.empty()) {
            jfgLights.emplace_back(); // the upload needs one
        }
    }

    void FramebufferRenderer::endFramebuffers(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool rtEnabled) {
        if (jfgFrameData.empty()) {
            jfgFrameData.emplace_back(interop::JfgFrame{}); // JFG PORT: the upload needs one
        }

        hifiTaaActive = false; // JFG PORT: until this frame's camera says otherwise (below)

        // JFG PORT: the level camera's view to the world for the ray-traced ambient occlusion (SsaoPS), between the game
        // frame before and this one by the frame's weight, as the in-between frames are drawn.
        if ((jfgViewDrawData != nullptr) && (jfgViewTransforms < jfgViewDrawData->viewTransforms.size())) {
            const hlslpp::float4x4 cur = jfgViewDrawData->viewTransforms[jfgViewTransforms];
            const hlslpp::float4x4 prev = (jfgViewTransforms < jfgViewDrawData->prevViewTransforms.size()) ? hlslpp::float4x4(jfgViewDrawData->prevViewTransforms[jfgViewTransforms]) : cur;
            const float w = std::clamp(jfgFrameWeight, 0.0f, 1.0f);
            hlslpp::float4x4 view = cur;
            for (uint32_t r = 0; r < 4; r++) {
                for (uint32_t c = 0; c < 4; c++) {
                    view[r][c] = float(prev[r][c]) + (float(cur[r][c]) - float(prev[r][c])) * w;
                }
            }

            const hlslpp::float4x4 inverse = hlslpp::inverse(view);
            for (uint32_t r = 0; r < 4; r++) {
                jfgFrameData[0].viewToWorld[r] = { float(inverse[r][0]), float(inverse[r][1]), float(inverse[r][2]), float(inverse[r][3]) };
                jfgFrameData[0].worldToView[r] = { float(view[r][0]), float(view[r][1]), float(view[r][2]), float(view[r][3]) };
            }

            // Ray-traced reflections find where a point is in the last frame's picture with the same camera.
            jfgFrameData[0].reflect.z = jfgViewTanHalfFovY;
            jfgFrameData[0].reflect.w = ((jfgReflectPicture != nullptr) && (jfgViewTanHalfFovY > 0.0f)) ? 1.0f : 0.0f;
            jfgFrameData[0].hifi9.x = ((hifiWaterPicture != nullptr) && (jfgViewTanHalfFovY > 0.0f) && (rt64_jfg_hifi_water[0].load(std::memory_order_relaxed) > 0.5f)) ? 1.0f : 0.0f;
            jfgFrameData[0].hifi12.w = ((hifiWaterPicture != nullptr) && (jfgViewTanHalfFovY > 0.0f)) ? 1.0f : 0.0f;
            jfgFrameData[0].hifi18.w = hifiAirReady() ? 1.0f : 0.0f; // recordJfgFog fills the grid before this frame draws

            // High Fidelity's temporal anti-aliasing (HifiTaa.hlsl): this frame's jitter (Halton 2, 3 over eight frames), and the
            // camera of the frame before, to find where each point was. A jump of the camera (a cut, a warp), a changed field of
            // view or a frame without it starts afresh.
            {
                static const float Halton2[8] = { 0.5f, 0.25f, 0.75f, 0.125f, 0.625f, 0.375f, 0.875f, 0.0625f };
                static const float Halton3[8] = { 1.0f / 3.0f, 2.0f / 3.0f, 1.0f / 9.0f, 4.0f / 9.0f, 7.0f / 9.0f, 2.0f / 9.0f, 5.0f / 9.0f, 8.0f / 9.0f };
                const bool taaOn = (rt64_jfg_hifi_taa[0].load(std::memory_order_relaxed) > 0.5f) && (rt64_jfg_hifi.load(std::memory_order_relaxed) != 0);
                hifiTaaIndex = (hifiTaaIndex + 1) % 8;
                hifiTaaJitter[0] = taaOn ? (Halton2[hifiTaaIndex] - 0.5f) : 0.0f;
                hifiTaaJitter[1] = taaOn ? (Halton3[hifiTaaIndex] - 0.5f) : 0.0f;
                const float eye3[3] = { float(inverse[3][0]), float(inverse[3][1]), float(inverse[3][2]) };
                const float eyeMoved = std::sqrt((eye3[0] - hifiTaaPrevEye[0]) * (eye3[0] - hifiTaaPrevEye[0]) +
                    (eye3[1] - hifiTaaPrevEye[1]) * (eye3[1] - hifiTaaPrevEye[1]) + (eye3[2] - hifiTaaPrevEye[2]) * (eye3[2] - hifiTaaPrevEye[2]));
                const bool fresh = !hifiTaaPrevValid || !hifiTaaWritten || (eyeMoved > 400.0f) ||
                    (std::abs(hifiTaaPrevTanHalf - jfgViewTanHalfFovY) > 0.02f * jfgViewTanHalfFovY);
                for (uint32_t r = 0; r < 4; r++) {
                    jfgFrameData[0].taaPrev[r] = fresh ? jfgFrameData[0].worldToView[r] :
                        interop::float4{ hifiTaaPrevView[r * 4 + 0], hifiTaaPrevView[r * 4 + 1], hifiTaaPrevView[r * 4 + 2], hifiTaaPrevView[r * 4 + 3] };
                }

                jfgFrameData[0].taa = { hifiTaaJitter[0], hifiTaaJitter[1], taaOn ? 1.0f : 0.0f, fresh ? 1.0f : 0.0f };
                jfgFrameData[0].taa2 = { fresh ? jfgViewTanHalfFovY : hifiTaaPrevTanHalf, std::clamp(rt64_jfg_hifi_taa[1].load(std::memory_order_relaxed), 0.02f, 1.0f), hifiTaaAspect, 0.0f };
                for (uint32_t r = 0; r < 4; r++) {
                    for (uint32_t c = 0; c < 4; c++) {
                        hifiTaaPrevView[r * 4 + c] = float(view[r][c]);
                    }
                }

                for (uint32_t i = 0; i < 3; i++) {
                    hifiTaaPrevEye[i] = eye3[i];
                }

                hifiTaaPrevTanHalf = jfgViewTanHalfFovY;
                hifiTaaPrevValid = (jfgViewTanHalfFovY > 0.0f);
                hifiTaaActive = taaOn && hifiTaaPrevValid;
                hifiTaaWritten = false;
                hifiTaaMainArea = hifiTaaAreaSeen;
                hifiTaaAreaSeen = 0;
            }

            // The view from under water: this frame's eye for the port, and what it last said of the water over the eye.
            const float eye[3] = { float(inverse[3][0]), float(inverse[3][1]), float(inverse[3][2]) };
            for (uint32_t i = 0; i < 3; i++) {
                rt64_jfg_hifi_eye[i].store(eye[i], std::memory_order_relaxed);
            }

            const int64_t underAt = rt64_jfg_hifi_under_at.load(std::memory_order_relaxed);
            const int64_t nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            const float waterY = rt64_jfg_hifi_under_y.load(std::memory_order_relaxed);
            hifiUnderWater = (jfgFrameData[0].hifi9.x > 0.5f) && (hifiUnderPipeline != nullptr) && (underAt != 0) && (nowMs - underAt < 500) && (eye[1] < waterY);
            jfgFrameData[0].hifi21.z = hifiUnderWater ? 1.0f : 0.0f;
            jfgFrameData[0].skyGround.w = jfgNoDepthGround ? 1.0f : 0.0f;
            jfgFrameData[0].hifi21.w = waterY;
        }
        else {
            jfgFrameData[0].reflect.w = 0.0f;
            jfgFrameData[0].hifi9.x = 0.0f;
            jfgFrameData[0].hifi12.w = 0.0f;
            jfgFrameData[0].hifi21.z = 0.0f;
            jfgFrameData[0].skyGround.w = 0.0f;
            hifiUnderWater = false;
        }

        jfgViewDrawData = nullptr;
        jfgViewTransforms = UINT32_MAX;
        jfgNoDepthGround = false;

        uploadJfgMaterials(worker); // JFG PORT

        bool shaderViewRtEnabled = false;
        std::vector<BufferUploader::Upload> shaderUploads = {
            { renderIndicesVector.data(), { 0, renderIndicesVector.size() }, sizeof(interop::RenderIndices), RenderBufferFlag::STORAGE, { }, &renderIndicesBuffer},
            { &frameParams, { 0, 1 }, sizeof(interop::FrameParams), RenderBufferFlag::CONSTANT, { }, &frameParamsBuffer},
            { jfgLights.data(), { 0, jfgLights.size() }, sizeof(interop::JfgLight), RenderBufferFlag::STORAGE, { }, &jfgLightsBuffer }, // JFG PORT
            { jfgFrameData.data(), { 0, jfgFrameData.size() }, sizeof(interop::JfgFrame), RenderBufferFlag::STORAGE, { }, &jfgFrameBuffer },
            { jfgObjects.data(), { 0, jfgObjects.size() }, sizeof(interop::JfgObjectLight), RenderBufferFlag::STORAGE, { }, &jfgObjectsBuffer }
        };

        // JFG PORT: the shadow maps' triangles (never empty for the upload) and their atlas.
        if (jfgShadowIndices.empty() && jfgShadowObjectIndices.empty()) {
            jfgShadowLights.clear();
        }

        if (jfgShadowIndices.empty()) {
            jfgShadowIndices.assign(3, 0);
        }

        // ... with the characters' and objects' after the level's (recordJfgScene).
        jfgShadowLevelIndexCount = uint32_t(jfgShadowIndices.size());
        jfgShadowIndices.insert(jfgShadowIndices.end(), jfgShadowObjectIndices.begin(), jfgShadowObjectIndices.end());
        jfgShadowObjectIndexCount = uint32_t(jfgShadowObjectIndices.size());
        jfgShadowObjectIndices.clear();
        if (!jfgFrameData.empty()) {
            const float cutPart = float(((jfgShadowLevelIndexCount >= 3) ? 1 : 0) + ((jfgShadowObjectIndexCount >= 3) ? 1 : 0));
            jfgFrameData[0].hifi2 = { jfgShadowCutIndices.empty() ? -1.0f : cutPart, float(jfgShadowIndices.size()), float(jfgShadowLevelIndexCount), 0.0f };
        }

        jfgShadowIndices.insert(jfgShadowIndices.end(), jfgShadowCutIndices.begin(), jfgShadowCutIndices.end());
        // Every triangle's tile, in the same order.
        jfgShadowTiles.resize(jfgShadowLevelIndexCount / 3, JfgNoTile);
        jfgShadowTiles.insert(jfgShadowTiles.end(), jfgShadowObjectTiles.begin(), jfgShadowObjectTiles.end());
        jfgShadowTiles.resize((jfgShadowLevelIndexCount + jfgShadowObjectIndexCount) / 3, JfgNoTile);
        jfgShadowTiles.insert(jfgShadowTiles.end(), jfgShadowCutTiles.begin(), jfgShadowCutTiles.end());
        jfgShadowTiles.resize(std::max(jfgShadowIndices.size() / 3, size_t(1)), JfgNoTile);
        jfgShadowObjectTiles.clear();

        hifiGrassCount = uint32_t(hifiGrassData.size() / 3);
        if (hifiGrassData.empty()) {
            hifiGrassData.emplace_back(0.0f, 0.0f, 0.0f, 0.0f); // the upload needs one
        }

        shaderUploads.push_back({ hifiGrassData.data(), { 0, hifiGrassData.size() }, sizeof(hlslpp::float4), RenderBufferFlag::STORAGE, { }, &hifiGrassBuffer });
        if (jfgRippleData.size() < 2) {
            jfgRippleData.resize(2, hlslpp::float4(0.0f, 0.0f, 0.0f, 0.0f)); // the upload needs one
        }

        shaderUploads.push_back({ jfgRippleData.data(), { 0, jfgRippleData.size() }, sizeof(hlslpp::float4), RenderBufferFlag::STORAGE, { }, &jfgRippleBuffer });
        shaderUploads.push_back({ jfgShadowTiles.data(), { 0, jfgShadowTiles.size() }, sizeof(uint32_t), RenderBufferFlag::STORAGE, { }, &jfgShadowCutTilesBuffer });

        shaderUploads.push_back({ jfgShadowIndices.data(), { 0, jfgShadowIndices.size() }, sizeof(uint32_t),
            RenderBufferFlag::INDEX | (worker->device->getCapabilities().raytracing ? RenderBufferFlag::ACCELERATION_STRUCTURE_INPUT : RenderBufferFlag::NONE), { }, &jfgShadowIndicesBuffer });
        updateJfgShadowAtlas(worker);

#   if RT_ENABLED
        // FIXME: Add support for multiple raytracing scenes.
        Framebuffer *chosenFramebuffer = nullptr;
        RaytracingScene *chosenRtScene = nullptr;
        if (rtEnabled) {
            rtResources->updateBottomLevelASResources(worker);

            for (uint32_t i = 0; i < framebufferCount; i++) {
                RenderTargetDrawCall &targetDrawCall = framebufferVector[i].renderTargetDrawCall;
                if (!targetDrawCall.rtScenes.empty()) {
                    chosenFramebuffer = &framebufferVector[i];
                    chosenRtScene = &targetDrawCall.rtScenes[0];
                }
            }
        }

        if (chosenRtScene != nullptr) {
            if (rtResources->updateOutputBuffers) {
                rtResources->createOutputBuffers(worker, chosenRtScene->screenWidth, chosenRtScene->screenHeight);
                rtResources->updateOutputBuffers = false;
            }

            const RenderTarget *framebufferTarget = chosenFramebuffer->renderTargetDrawCall.fbStorage->colorTarget;
            interleavedRastersCount = static_cast<uint32_t>(chosenRtScene->interleavedRasters.size());
            rtResources->updateInterleavedRenderTargets(worker, chosenRtScene->screenWidth, chosenRtScene->screenHeight, interleavedRastersCount, framebufferTarget->multisampling, framebufferTarget->usesHDR);

            for (uint32_t i = 0; i < interleavedRastersCount; i++) {
                auto &intRaster = chosenRtScene->interleavedRasters[i];
                RenderTarget *colorTarget = rtResources->interleavedColorTargetVector[i].get();
                RenderTarget *depthTarget = rtResources->interleavedDepthTargetVector[i].get();
                intRaster.colorTextureIndex = getTextureIndex(colorTarget);
                intRaster.depthTextureIndex = getTextureIndex(depthTarget);
                chosenFramebuffer->transitionRenderTargetSet.emplace(colorTarget);
                chosenFramebuffer->transitionRenderTargetSet.emplace(depthTarget);
            }

            // Must have at least one element in the vector.
            if (chosenRtScene->interleavedRasters.empty()) {
                chosenRtScene->interleavedRasters.emplace_back();
            }

            shaderUploads.push_back({ &rtResources->rtParams, { 0, 1 }, sizeof(interop::RaytracingParams), RenderBufferFlag::CONSTANT, { }, &rtResources->rtParamsBuffer });
            shaderUploads.push_back({ chosenRtScene->interleavedRasters.data(), { 0, chosenRtScene->interleavedRasters.size() }, sizeof(interop::InterleavedRaster), RenderBufferFlag::STORAGE, { }, &interleavedRastersBuffer });

            updateRaytracingScene(worker, *chosenRtScene);
            shaderViewRtEnabled = true;
        }
#   endif

        shaderUploader->submit(worker, shaderUploads);
        jfgShadowIndexView = RenderIndexBufferView(RenderBufferReference(jfgShadowIndicesBuffer.get()), uint32_t(sizeof(uint32_t) * jfgShadowIndices.size()), RenderFormat::R32_UINT); // JFG PORT
        updateShaderViews(worker, drawBuffers, outputBuffers, shaderViewRtEnabled);
    }

    // JFG PORT: the material maps of a texture (by its hash), as GPUTile::jfgMaterial: <16 hex digits of the hash>_n.png
    // (normal map, tangent space with green up), _s.png (specular: red = how strong the shine, green = how sharp)
    // and _e.png (emission: the light the surface gives off, added
    // on top, black = none),
    // in the materials folder next to the game or anywhere in a texture pack (scanJfgMaterials). A texture's maps are
    // loaded the first time it is drawn (a pack's file is read here, under the texture cache's lock, then decoded on a
    // thread of its own); until they are uploaded the tile has none.
    static bool jfgMaterialName(const std::string &path, uint64_t &hash, int &kind) {
        const size_t slash = path.find_last_of("/\\");
        const std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
        if ((name.size() != 22) || (name[16] != '_')) {
            return false;
        }

        std::string ext = name.substr(18);
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(tolower(c)); });
        const char k = char(tolower((unsigned char)(name[17])));
        if ((ext != ".png") || ((k != 'n') && (k != 's') && (k != 'e'))) {
            return false;
        }

        char *parseEnd = nullptr;
        const std::string hex = name.substr(0, 16);
        hash = strtoull(hex.c_str(), &parseEnd, 16);
        if ((parseEnd == nullptr) || (*parseEnd != '\0')) {
            return false;
        }

        kind = (k == 'n') ? 0 : ((k == 's') ? 1 : 2);
        return true;
    }

    void FramebufferRenderer::scanJfgMaterials(const TextureCache *textureCache) {
        // The texture cache's map lock is held (updateTextureCache).
        const auto &packs = textureCache->textureMap.replacementMap.fileSystems;
        std::vector<const FileSystem *> current;
        for (const auto &fs : packs) {
            current.push_back(fs.get());
        }

        std::lock_guard<std::mutex> lock(jfgMaterialMutex);
        const bool rescan = jfgMaterialRescan.exchange(false);
        if (jfgMaterialsScanned && (current == jfgMaterialPacks) && !rescan) {
            return;
        }

        jfgMaterialsScanned = true;
        jfgMaterialPacks = current;
        jfgMaterialFiles.clear();
        jfgMaterialSlots.clear(); // loaded maps keep their slots (the descriptor set may still use them); new ones load again
        jfgMaterialRequested.clear();
        uint64_t hash = 0;
        int kind = 0;
        std::error_code ec;
        const char *dir = std::getenv("RT64_JFG_MATERIALS");
        const std::filesystem::path folder = (dir != nullptr) ? std::filesystem::path(dir) : std::filesystem::path("materials");
        for (std::filesystem::directory_iterator it(folder, ec), end; !ec && (it != end); it.increment(ec)) {
            if (jfgMaterialName(it->path().filename().string(), hash, kind)) {
                jfgMaterialFiles[hash].path[kind] = it->path().string();
                jfgMaterialFiles[hash].fileSystem[kind] = -1;
            }
        }

        for (size_t i = 0; i < packs.size(); i++) {
            for (FileSystem::Iterator it = packs[i]->begin(); it != packs[i]->end(); ++it) {
                const std::string &path = *it;
                if (jfgMaterialName(path, hash, kind) && jfgMaterialFiles[hash].path[kind].empty()) {
                    jfgMaterialFiles[hash].path[kind] = path;
                    jfgMaterialFiles[hash].fileSystem[kind] = int(i);
                }
            }
        }

        rt64_jfg_material_files = int(jfgMaterialFiles.size());
        {
            std::lock_guard<std::mutex> kindsLock(jfgMaterialKindsMutex);
            jfgMaterialKinds.clear();
            for (const auto &it : jfgMaterialFiles) {
                uint32_t kinds = 0;
                for (int k = 0; k < 3; k++) {
                    kinds |= it.second.path[k].empty() ? 0U : (1U << k);
                }

                jfgMaterialKinds[it.first] = kinds;
            }
        }

        if (!jfgMaterialFiles.empty()) {
            fprintf(stderr, "[RT64 JFG] %zu textures have material maps (%s and %zu texture packs)\n", jfgMaterialFiles.size(), folder.string().c_str(), packs.size());
        }
    }

    uint32_t FramebufferRenderer::jfgMaterialFor(uint64_t hash, TextureCache *textureCache) {
        JfgMaterialFile file;
        {
            std::lock_guard<std::mutex> lock(jfgMaterialMutex);
            if (jfgMaterialFiles.empty()) {
                return 0;
            }

            const auto slots = jfgMaterialSlots.find(hash);
            if (slots != jfgMaterialSlots.end()) {
                return slots->second;
            }

            static std::unordered_set<uint64_t> logged;
            if ((getenv("RT64_JFG_MATERIAL_LOG") != nullptr) && logged.insert(hash).second) {
                fprintf(stderr, "[RT64 JFG] drawn %016llX\n", (unsigned long long)hash);
            }

            const auto files = jfgMaterialFiles.find(hash);
            if ((files == jfgMaterialFiles.end()) || !jfgMaterialRequested.insert(hash).second) {
                return 0;
            }

            file = files->second;
        }

        for (int kind = 0; kind < 3; kind++) {
            if (file.path[kind].empty()) {
                continue;
            }

            // A pack's file is read now, while the pack can't go away; the folder's on the decoding thread.
            std::vector<uint8_t> bytes;
            if ((file.fileSystem[kind] >= 0) && (textureCache != nullptr)) {
                const std::unique_lock<std::mutex> mapLock(textureCache->textureMapMutex);
                const auto &packs = textureCache->textureMap.replacementMap.fileSystems;
                if (size_t(file.fileSystem[kind]) < packs.size()) {
                    packs[file.fileSystem[kind]]->load(file.path[kind], bytes);
                }

                if (bytes.empty()) {
                    continue;
                }
            }

            const std::string path = file.path[kind];
            std::thread([hash, kind, path, bytes = std::move(bytes), queue = jfgMaterialQueue]() mutable {
                if (bytes.empty()) {
                    std::ifstream stream(std::filesystem::path(path), std::ios::binary);
                    bytes.assign((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
                }

                int width = 0, height = 0;
                stbi_uc *data = bytes.empty() ? nullptr : stbi_load_from_memory(bytes.data(), int(bytes.size()), &width, &height, nullptr, 4);
                if (data == nullptr) {
                    fprintf(stderr, "[RT64 JFG] material map %s could not be read\n", path.c_str());
                    return;
                }

                JfgMaterialImage image;
                image.hash = hash;
                image.kind = kind;
                image.width = uint32_t(width);
                image.height = uint32_t(height);
                image.rgba.assign(data, data + size_t(width) * size_t(height) * 4);
                stbi_image_free(data);
                jfgKeepMapPreview(hash, kind, image.rgba.data(), image.width, image.height);
                if (kind == 2) {
                    double sum[3] = { 0.0, 0.0, 0.0 };
                    const size_t pixels = size_t(width) * size_t(height);
                    for (size_t p = 0; p < pixels; p++) {
                        for (int c = 0; c < 3; c++) {
                            sum[c] += image.rgba[p * 4 + c];
                        }
                    }

                    const double scale = 1.0 / (255.0 * double(std::max(pixels, size_t(1))));
                    std::lock_guard<std::mutex> emissionLock(jfgEmissionMutex);
                    jfgEmissionColours[hash] = { float(sum[0] * scale), float(sum[1] * scale), float(sum[2] * scale) };
                }

                std::lock_guard<std::mutex> imageLock(queue->mutex);
                queue->images.emplace_back(std::move(image));
            }).detach();
        }

        return 0;
    }

    // JFG PORT: the material maps decoded since the last frame go into textures of their own (recorded on this frame's
    // command list, before anything is drawn) and get their slots; the descriptor set takes them in
    // updateShaderDescriptorSet.
    void FramebufferRenderer::uploadJfgMaterials(RenderWorker *worker) {
        std::vector<JfgMaterialImage> images;
        {
            std::lock_guard<std::mutex> imageLock(jfgMaterialQueue->mutex);
            images.swap(jfgMaterialQueue->images);
        }

        if (images.empty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(jfgMaterialMutex);
        for (const JfgMaterialImage &image : images) {
            const uint32_t slot = uint32_t(jfgMaterialTextures.size());
            if (slot >= JFG_MATERIAL_SLOTS) {
                fprintf(stderr, "[RT64 JFG] more than %d material maps in use: the rest are left out\n", JFG_MATERIAL_SLOTS);
                break;
            }

            std::unique_ptr<Texture> texture = std::make_unique<Texture>();
            std::unique_ptr<RenderBuffer> upload;
            // With its mipmaps, each a box filter of the one before, for High Fidelity's filtered reads (jfgMapAt in RasterPS).
            std::vector<std::vector<uint8_t>> levels;
            levels.emplace_back(image.rgba);
            uint32_t levelWidth = image.width;
            uint32_t levelHeight = image.height;
            while ((levelWidth > 1) || (levelHeight > 1)) {
                const uint32_t nextWidth = std::max(levelWidth / 2, 1U);
                const uint32_t nextHeight = std::max(levelHeight / 2, 1U);
                const std::vector<uint8_t> &source = levels.back();
                std::vector<uint8_t> next(size_t(nextWidth) * size_t(nextHeight) * 4);
                for (uint32_t y = 0; y < nextHeight; y++) {
                    const uint32_t y0 = (levelHeight > 1) ? (y * 2) : 0;
                    const uint32_t y1 = (levelHeight > 1) ? (y * 2 + 1) : 0;
                    for (uint32_t x = 0; x < nextWidth; x++) {
                        const uint32_t x0 = (levelWidth > 1) ? (x * 2) : 0;
                        const uint32_t x1 = (levelWidth > 1) ? (x * 2 + 1) : 0;
                        for (uint32_t c = 0; c < 4; c++) {
                            const uint32_t sum = source[(size_t(y0) * levelWidth + x0) * 4 + c] + source[(size_t(y0) * levelWidth + x1) * 4 + c] +
                                source[(size_t(y1) * levelWidth + x0) * 4 + c] + source[(size_t(y1) * levelWidth + x1) * 4 + c];
                            next[(size_t(y) * nextWidth + x) * 4 + c] = uint8_t((sum + 2) / 4);
                        }
                    }
                }

                levels.emplace_back(std::move(next));
                levelWidth = nextWidth;
                levelHeight = nextHeight;
            }

            const uint32_t rowAlign = 256;
            size_t uploadSize = 0;
            levelWidth = image.width;
            levelHeight = image.height;
            for (size_t l = 0; l < levels.size(); l++) {
                uploadSize = (uploadSize + 511) & ~size_t(511);
                uploadSize += size_t((levelWidth * 4 + rowAlign - 1) & ~(rowAlign - 1)) * levelHeight;
                levelWidth = std::max(levelWidth / 2, 1U);
                levelHeight = std::max(levelHeight / 2, 1U);
            }

            texture->format = RenderFormat::R8G8B8A8_UNORM;
            texture->width = image.width;
            texture->height = image.height;
            texture->mipmaps = uint32_t(levels.size());
            RenderTextureDesc mapDesc = RenderTextureDesc::Texture2D(image.width, image.height, uint32_t(levels.size()), texture->format);
            texture->texture = worker->device->createTexture(mapDesc);
            upload = worker->device->createBuffer(RenderBufferDesc::UploadBuffer(uploadSize));
            worker->commandList->barriers(RenderBarrierStage::COPY, RenderTextureBarrier(texture->texture.get(), RenderTextureLayout::COPY_DEST));
            uint8_t *uploadBytes = reinterpret_cast<uint8_t *>(upload->map());
            size_t uploadOffset = 0;
            levelWidth = image.width;
            levelHeight = image.height;
            for (size_t l = 0; l < levels.size(); l++) {
                uploadOffset = (uploadOffset + 511) & ~size_t(511);
                const uint32_t pitch = (levelWidth * 4 + rowAlign - 1) & ~(rowAlign - 1);
                for (uint32_t y = 0; y < levelHeight; y++) {
                    memcpy(uploadBytes + uploadOffset + size_t(y) * pitch, levels[l].data() + size_t(y) * levelWidth * 4, levelWidth * 4);
                }

                worker->commandList->copyTextureRegion(RenderTextureCopyLocation::Subresource(texture->texture.get(), uint32_t(l)),
                    RenderTextureCopyLocation::PlacedFootprint(upload.get(), texture->format, levelWidth, levelHeight, 1, pitch / 4, uploadOffset));
                uploadOffset += size_t(pitch) * levelHeight;
                levelWidth = std::max(levelWidth / 2, 1U);
                levelHeight = std::max(levelHeight / 2, 1U);
            }

            upload->unmap();
            worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, RenderTextureBarrier(texture->texture.get(), RenderTextureLayout::SHADER_READ));
            jfgMaterialTextures.emplace_back(std::move(texture));
            jfgMaterialUploads.emplace_back(std::move(upload));
            jfgMaterialPending.push_back(slot);
            uint32_t &packed = jfgMaterialSlots[image.hash];
            // A map loaded again (the folder or the packs scanned again while it was on its way) takes the place of the
            // one before: the kind's 10 bits are replaced, not combined.
            const uint32_t shift = 10 * uint32_t(image.kind);
            packed = (packed & ~(0x3FFU << shift)) | ((slot + 1) << shift);
            if (getenv("RT64_JFG_MATERIAL_LOG") != nullptr) {
                fprintf(stderr, "[RT64 JFG] material map %016llX kind %d in slot %u\n", (unsigned long long)image.hash, image.kind, slot);
            }
        }

        rt64_jfg_material_loaded = int(jfgMaterialTextures.size());
    }

    // JFG PORT: the shadow atlas at the size set (six faces a row, JfgShadowRows rows). A replaced one is kept until
    // the next workload, as the command list being recorded may still use it.
    void FramebufferRenderer::updateJfgShadowAtlas(RenderWorker *worker) {
        const uint32_t tile = uint32_t(std::clamp(rt64_jfg_shadow_size.load(std::memory_order_relaxed), 128, 1024));
        if ((jfgShadowAtlas != nullptr) && (jfgShadowTile == tile)) {
            return;
        }

        if (jfgShadowAtlas != nullptr) {
            jfgShadowRetired.emplace_back(std::move(jfgShadowAtlas));
            jfgShadowRetiredViews.emplace_back(std::move(jfgShadowAtlasView));
            jfgShadowRetiredFramebuffers.emplace_back(std::move(jfgShadowFramebuffer));
        }

        RenderClearValue clearValue = RenderClearValue::Depth(RenderDepth(), RenderFormat::D32_FLOAT);
        // Rows of cubes, then the directional light's map (two tiles square) below them.
        jfgShadowAtlas = worker->device->createTexture(RenderTextureDesc::DepthTarget(tile * 6, tile * (JfgShadowRows + 2), RenderFormat::D32_FLOAT, RenderMultisampling(), &clearValue));
        jfgShadowAtlas->setName("JFG Shadow Maps");
        jfgShadowAtlasView = jfgShadowAtlas->createTextureView(RenderTextureViewDesc::Texture2D(RenderFormat::D32_FLOAT));
        jfgShadowFramebuffer = worker->device->createFramebuffer(RenderFramebufferDesc(nullptr, 0, jfgShadowAtlas.get()));
        jfgShadowTile = tile;
        jfgShadowAtlasReadable = false;
    }

    // JFG PORT: the faces of each shadowed light's cube, after the RSP has written the frame's world positions: the
    // frame's shadow triangles drawn once per face into its tile (JfgShadowVS).
    // JFG PORT: ray-traced shadows (rt64_jfg_ray_shadows, RasterPS with JFG_RAY_QUERY): the frame's shadow casters (the
    // level and the 3D draws that write depth through its camera, jfgShadowIndices) in the world (jfgWorldPos), as one
    // bottom level structure in one top level instance, rebuilt every frame (preferring a fast build) and bound at t74.
    // The buffers only grow.
    void FramebufferRenderer::recordJfgScene(RenderWorker *worker, const OutputBuffers *outputBuffers) {
        if (!jfgRayFrame || (outputBuffers == nullptr) || (outputBuffers->jfgWorldPosBuffer.buffer == nullptr) || (jfgShadowIndicesBuffer.get() == nullptr)) {
            return;
        }

        RenderDevice *device = worker->device;
        RenderBuffer *worldPos = outputBuffers->jfgWorldPosBuffer.buffer.get();
        RenderBuffer *indices = jfgShadowIndicesBuffer.defaultBuffer.get();
        // Two parts: the level, opaque, and the characters and objects after it, not opaque, so rays that should only see
        // the level (the sky occlusion's) can pass through them while every other ray takes them as opaque (FORCE_OPAQUE).
        const uint32_t vertexCount = uint32_t(outputBuffers->jfgWorldPosBuffer.allocatedSize / (sizeof(float) * 4));
        const uint32_t levelCount = std::min(jfgShadowLevelIndexCount, uint32_t(jfgShadowIndices.size()));
        const uint32_t objectCount = std::min(jfgShadowObjectIndexCount, uint32_t(jfgShadowIndices.size()) - levelCount);
        const uint32_t cutCount = uint32_t(jfgShadowIndices.size()) - levelCount - objectCount;
        RenderBottomLevelASMesh meshes[3];
        uint32_t meshCount = 0;
        if (levelCount >= 3) {
            meshes[meshCount++] = RenderBottomLevelASMesh(RenderBufferReference(indices), RenderBufferReference(worldPos), RenderFormat::R32_UINT,
                RenderFormat::R32G32B32_FLOAT, levelCount, vertexCount, sizeof(float) * 4, true);
        }

        if (objectCount >= 3) {
            meshes[meshCount++] = RenderBottomLevelASMesh(RenderBufferReference(indices, uint64_t(levelCount) * sizeof(uint32_t)), RenderBufferReference(worldPos),
                RenderFormat::R32_UINT, RenderFormat::R32G32B32_FLOAT, objectCount, vertexCount, sizeof(float) * 4, false);
        }

        if (cutCount >= 3) {
            meshes[meshCount++] = RenderBottomLevelASMesh(RenderBufferReference(indices, uint64_t(levelCount + objectCount) * sizeof(uint32_t)), RenderBufferReference(worldPos),
                RenderFormat::R32_UINT, RenderFormat::R32G32B32_FLOAT, cutCount, vertexCount, sizeof(float) * 4, false);
        }

        if (meshCount == 0) {
            meshes[meshCount++] = RenderBottomLevelASMesh(RenderBufferReference(indices), RenderBufferReference(worldPos), RenderFormat::R32_UINT,
                RenderFormat::R32G32B32_FLOAT, 3, vertexCount, sizeof(float) * 4, true);
        }

        descCommonSet->setBuffer(descCommonSet->jfgSceneIndices, indices, uint64_t(jfgShadowIndices.size()) * sizeof(uint32_t));
        descCommonSet->setBuffer(descCommonSet->jfgCutTiles, jfgShadowCutTilesBuffer.get(), uint64_t(jfgShadowTiles.size()) * sizeof(uint32_t));
        descCommonSet->setBuffer(descCommonSet->jfgSceneTexcoords, outputBuffers->genTexCoordBuffer.buffer.get(), outputBuffers->genTexCoordBuffer.allocatedSize);
        descCommonSet->setBuffer(descCommonSet->jfgSceneColors, outputBuffers->shadedColBuffer.buffer.get(), outputBuffers->shadedColBuffer.allocatedSize);
        descCommonSet->setBuffer(descCommonSet->jfgScenePositions, worldPos, outputBuffers->jfgWorldPosBuffer.allocatedSize);

        RenderBottomLevelASBuildInfo bottomInfo;
        device->setBottomLevelASBuildInfo(bottomInfo, meshes, meshCount, true, false);
        // A buffer outgrown is kept for a few frames, as the GPU may still be using it for the frames before.
        jfgSceneFrame++;
        while (!jfgRetired.empty() && (jfgSceneFrame - jfgRetired.front().first > 8)) {
            jfgRetired.pop_front();
        }

        while (!jfgRetiredAS.empty() && (jfgSceneFrame - jfgRetiredAS.front().first > 8)) {
            jfgRetiredAS.pop_front();
        }

        auto grow = [&](std::unique_ptr<RenderBuffer> &buffer, uint64_t &capacity, uint64_t size, const RenderBufferDesc &desc) {
            if ((buffer == nullptr) || (capacity < size)) {
                capacity = std::max(size * 2, uint64_t(4) << 20);
                RenderBufferDesc grown = desc;
                grown.size = capacity;
                if (buffer != nullptr) {
                    jfgRetired.emplace_back(jfgSceneFrame, std::move(buffer));
                }

                buffer = device->createBuffer(grown);
                return true;
            }

            return false;
        };

        if (grow(jfgBottomBuffer, jfgBottomCapacity, bottomInfo.accelerationStructureSize, RenderBufferDesc::AccelerationStructureBuffer(0))) {
            jfgRetiredAS.emplace_back(jfgSceneFrame, std::move(jfgBottomAS));
            jfgBottomAS = device->createAccelerationStructure(RenderAccelerationStructureDesc(RenderAccelerationStructureType::BOTTOM_LEVEL, RenderBufferReference(jfgBottomBuffer.get()), jfgBottomCapacity));
        }

        grow(jfgBottomScratch, jfgBottomScratchCapacity, bottomInfo.scratchSize, RenderBufferDesc::DefaultBuffer(0, RenderBufferFlag::ACCELERATION_STRUCTURE_SCRATCH));

        // Every buffer of a build is marked for the compute stage (which takes in the acceleration structure builds) before
        // it, so the barrier after it waits for the build: plume's Vulkan barriers wait for the stage of the barrier before
        // on the same buffer (on Vulkan the shaders otherwise read a structure still being built: every ray hit).
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, {
            RenderBufferBarrier(worldPos, RenderBufferAccess::READ),
            RenderBufferBarrier(indices, RenderBufferAccess::READ),
            RenderBufferBarrier(jfgBottomBuffer.get(), RenderBufferAccess::WRITE),
            RenderBufferBarrier(jfgBottomScratch.get(), RenderBufferAccess::WRITE)
        });

        worker->commandList->buildBottomLevelAS(jfgBottomAS.get(), RenderBufferReference(jfgBottomScratch.get()), bottomInfo);
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderBufferBarrier(jfgBottomBuffer.get(), RenderBufferAccess::READ));

        // One instance of it, in place.
        RenderAffineTransform identity;
        memset(&identity, 0, sizeof(identity));
        identity.m[0][0] = identity.m[1][1] = identity.m[2][2] = 1.0f;
        const RenderTopLevelASInstance instance(RenderBufferReference(jfgBottomBuffer.get()), 0, 0xFF, 0, true, identity);
        RenderTopLevelASBuildInfo topInfo;
        device->setTopLevelASBuildInfo(topInfo, &instance, 1, true, false);
        if (jfgInstancesBuffer == nullptr) {
            jfgInstancesBuffer = device->createBuffer(RenderBufferDesc::UploadBuffer(topInfo.instancesBufferData.size(), RenderBufferFlag::ACCELERATION_STRUCTURE_INPUT));
            void *mapped = jfgInstancesBuffer->map();
            memcpy(mapped, topInfo.instancesBufferData.data(), topInfo.instancesBufferData.size());
            jfgInstancesBuffer->unmap();
        }

        if (grow(jfgTopBuffer, jfgTopCapacity, topInfo.accelerationStructureSize, RenderBufferDesc::AccelerationStructureBuffer(0))) {
            jfgRetiredAS.emplace_back(jfgSceneFrame, std::move(jfgTopAS));
            jfgTopAS = device->createAccelerationStructure(RenderAccelerationStructureDesc(RenderAccelerationStructureType::TOP_LEVEL, RenderBufferReference(jfgTopBuffer.get()), jfgTopCapacity));
        }

        grow(jfgTopScratch, jfgTopScratchCapacity, topInfo.scratchSize, RenderBufferDesc::DefaultBuffer(0, RenderBufferFlag::ACCELERATION_STRUCTURE_SCRATCH));
        worker->commandList->barriers(RenderBarrierStage::COMPUTE, {
            RenderBufferBarrier(jfgTopBuffer.get(), RenderBufferAccess::WRITE),
            RenderBufferBarrier(jfgTopScratch.get(), RenderBufferAccess::WRITE)
        });

        worker->commandList->buildTopLevelAS(jfgTopAS.get(), RenderBufferReference(jfgTopScratch.get()), RenderBufferReference(jfgInstancesBuffer.get()), topInfo);
        // Read by the raster shaders and by the probes' and occlusion's passes.
        worker->commandList->barriers(RenderBarrierStage::GRAPHICS_AND_COMPUTE, RenderBufferBarrier(jfgTopBuffer.get(), RenderBufferAccess::READ));
        descCommonSet->setAccelerationStructure(descCommonSet->jfgScene, jfgTopAS.get());
    }

    // JFG PORT: ray-traced indirect light: every probe of the grid traces its rays (JfgProbeCS.hlsl), then the raster
    // shaders read them (t75). The probes stay from frame to frame; they are made once.
    void FramebufferRenderer::recordJfgProbes(RenderWorker *worker, const OutputBuffers *outputBuffers) {
        RenderDevice *device = worker->device;
        // Not without the camera: the grid would move to the world's origin, and what the probes had learnt would be lost.
        const bool giOn = jfgFrameHasCamera && jfgRayFrame && (jfgTopAS != nullptr) && (shaderLibrary->jfgProbe.pipeline != nullptr) && !jfgFrameData.empty() &&
            (float(jfgFrameData[0].gi.w) > 0.5f);
        // Made the first time there's a ray-traced frame, whether or not the indirect light is on, and filled with zeros. Made
        // later, when the indirect light was turned on while playing (High Fidelity Quality from Low or Medium to High), it
        // came up on memory other things had used, and the probes it held lit whole cells of the level white.
        if (jfgProbeBuffer == nullptr) {
            if (!jfgRayFrame || (jfgTopAS == nullptr) || (shaderLibrary->jfgProbe.pipeline == nullptr)) {
                return;
            }

            const uint64_t size = uint64_t(sizeof(interop::JfgProbe)) * JFG_PROBES_X * JFG_PROBES_Y * JFG_PROBES_Z;
            jfgProbeBuffer = device->createBuffer(RenderBufferDesc::DefaultBuffer(size, RenderBufferFlag::STORAGE | RenderBufferFlag::UNORDERED_ACCESS));
            jfgProbeSet = std::make_unique<JfgProbeDescriptorSet>(device);
            jfgProbeZeros = device->createBuffer(RenderBufferDesc::UploadBuffer(size));
            void *zeros = jfgProbeZeros->map();
            memset(zeros, 0, size_t(size));
            jfgProbeZeros->unmap();
            worker->commandList->barriers(RenderBarrierStage::COPY, RenderBufferBarrier(jfgProbeBuffer.get(), RenderBufferAccess::WRITE));
            worker->commandList->copyBufferRegion(jfgProbeBuffer.get(), jfgProbeZeros.get(), size);
            worker->commandList->barriers(RenderBarrierStage::COMPUTE | RenderBarrierStage::GRAPHICS, RenderBufferBarrier(jfgProbeBuffer.get(), RenderBufferAccess::READ));
        }

        descCommonSet->setBuffer(descCommonSet->jfgProbes, jfgProbeBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgProbe)));
        if (!giOn) {
            return;
        }

        jfgProbeSet->setAccelerationStructure(jfgProbeSet->scene, jfgTopAS.get());
        jfgProbeSet->setBuffer(jfgProbeSet->lights, jfgLightsBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgLight)));
        jfgProbeSet->setBuffer(jfgProbeSet->frame, jfgFrameBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgFrame)));
        jfgProbeSet->setBuffer(jfgProbeSet->worldPos, outputBuffers->jfgWorldPosBuffer.buffer.get(), outputBuffers->jfgWorldPosBuffer.allocatedSize);
        jfgProbeSet->setBuffer(jfgProbeSet->indices, jfgShadowIndicesBuffer.get(), uint64_t(jfgShadowIndices.size()) * sizeof(uint32_t));
        jfgProbeSet->setBuffer(jfgProbeSet->probes, jfgProbeBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgProbe)));

        struct {
            uint32_t lightCount;
            uint32_t levelIndexCount;
            uint32_t levelPart;
            uint32_t frame;
        } cb = { jfgLightCount, jfgShadowLevelIndexCount, (jfgShadowLevelIndexCount >= 3) ? 1U : 0U, jfgProbeFrame++ };

        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderBufferBarrier(jfgProbeBuffer.get(), RenderBufferAccess::WRITE));
        worker->commandList->setPipeline(shaderLibrary->jfgProbe.pipeline.get());
        worker->commandList->setComputePipelineLayout(shaderLibrary->jfgProbe.pipelineLayout.get());
        worker->commandList->setComputePushConstants(0, &cb);
        worker->commandList->setComputeDescriptorSet(jfgProbeSet->get(), 0);
        worker->commandList->dispatch(JFG_PROBES_X * JFG_PROBES_Y * JFG_PROBES_Z, 1, 1);
        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderBufferBarrier(jfgProbeBuffer.get(), RenderBufferAccess::READ));
    }

    // JFG PORT: High Fidelity's air: every column of the fog grid in front of the camera gathers the light the air scatters
    // towards the camera, cell by cell from near to far, with a ray towards the sun in each (JfgFogCS.hlsl). The picture then
    // reads it at each pixel's distance (HifiAir.hlsl).
    // Without ray tracing (High Fidelity on Low, a card without it) the same grid comes from JfgFogPlainCS, with the sun on all
    // the air the clouds let it reach. (It once waited for a ray-traced frame, as its bindings needed a scene: started on Low,
    // a level had no air at all, its far islands pale, until the preset had been higher once.)
    bool FramebufferRenderer::hifiAirReady() const {
        return (hifiAirBuffer != nullptr) && (hifiAirPlainSet != nullptr) && (shaderLibrary->jfgFogPlain.pipeline != nullptr) && jfgFrameHasCamera &&
            !jfgFrameData.empty() && (float(jfgFrameData[0].hifi15.x) > 0.5f) && (float(jfgFrameData[0].reflect.z) > 0.0f);
    }

    void FramebufferRenderer::recordJfgFog(RenderWorker *worker) {
        static const bool airLog = std::getenv("JFG_HIFI_AIR_LOG") != nullptr;
        static uint32_t airLogTick = 0;
        if (airLog && ((++airLogTick % 300) == 1)) {
            fprintf(stderr, "[air] grid %d set %d pipeline %d apply %d camera %d frame %d on %.0f tan %.3f rays %d scene %d seen %d\n", int(hifiAirBuffer != nullptr), int(hifiAirSet != nullptr),
                int(shaderLibrary->jfgFog.pipeline != nullptr), int(hifiAirPipeline != nullptr), int(jfgFrameHasCamera), int(!jfgFrameData.empty()), jfgFrameData.empty() ? -1.0f : float(jfgFrameData[0].hifi15.x),
                jfgFrameData.empty() ? -1.0f : float(jfgFrameData[0].reflect.z), int(jfgRayFrame), int(jfgTopAS != nullptr), int(hifiAirPlainSet != nullptr));
        }

        if (!hifiAirReady()) {
            return;
        }

        const bool rays = jfgRayFrame && (jfgTopAS != nullptr) && (hifiAirSet != nullptr) && (shaderLibrary->jfgFog.pipeline != nullptr);
        if (rays) {
            hifiAirSet->setAccelerationStructure(hifiAirSet->scene, jfgTopAS.get());
            hifiAirSet->setBuffer(hifiAirSet->frame, jfgFrameBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgFrame)));
            hifiAirSet->setBuffer(hifiAirSet->fog, hifiAirBuffer.get(), RenderBufferStructuredView(sizeof(hlslpp::float4)));
            hifiAirSet->setBuffer(hifiAirSet->lights, jfgLightsBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgLight)));
        }
        else {
            hifiAirPlainSet->setBuffer(hifiAirPlainSet->frame, jfgFrameBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgFrame)));
            hifiAirPlainSet->setBuffer(hifiAirPlainSet->fog, hifiAirBuffer.get(), RenderBufferStructuredView(sizeof(hlslpp::float4)));
            hifiAirPlainSet->setBuffer(hifiAirPlainSet->lights, jfgLightsBuffer.get(), RenderBufferStructuredView(sizeof(interop::JfgLight)));
        }

        struct {
            uint32_t width, height, depth, flags;
            float aspect;
            uint32_t lightCount;
            uint32_t pad;
            uint32_t frame;
        } cb = { HifiAirWidth, HifiAirHeight, HifiAirDepth, rays ? 1U : 0U, hifiAirAspect, jfgLightCount, 0, hifiAirFrame++ };

        worker->commandList->barriers(RenderBarrierStage::COMPUTE, RenderBufferBarrier(hifiAirBuffer.get(), RenderBufferAccess::WRITE));
        const ShaderRecord &fogShader = rays ? shaderLibrary->jfgFog : shaderLibrary->jfgFogPlain;
        worker->commandList->setPipeline(fogShader.pipeline.get());
        worker->commandList->setComputePipelineLayout(fogShader.pipelineLayout.get());
        worker->commandList->setComputePushConstants(0, &cb);
        worker->commandList->setComputeDescriptorSet(rays ? hifiAirSet->get() : hifiAirPlainSet->get(), 0);
        worker->commandList->dispatch((HifiAirWidth * HifiAirHeight + 63) / 64, 1, 1);
        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderBufferBarrier(hifiAirBuffer.get(), RenderBufferAccess::READ));
    }

    void FramebufferRenderer::recordJfgShadows(RenderWorker *worker) {
        if (jfgShadowAtlas == nullptr) {
            return;
        }

        const bool sun = float(jfgSunShadow.w) > 0.0f;
        const bool draw = (jfgShadowPipeline != nullptr) && (rendererPipelineLayout != nullptr) && (!jfgShadowLights.empty() || sun);
        if (!draw) {
            if (!jfgShadowAtlasReadable) {
                worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(jfgShadowAtlas.get(), RenderTextureLayout::DEPTH_READ));
                jfgShadowAtlasReadable = true;
            }

            return;
        }

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(jfgShadowAtlas.get(), RenderTextureLayout::DEPTH_WRITE));
        worker->commandList->setFramebuffer(jfgShadowFramebuffer.get());
        const RenderRect fullRect(0, 0, int32_t(jfgShadowTile * 6), int32_t(jfgShadowTile * (JfgShadowRows + 2)));
        worker->commandList->setViewports(RenderViewport(0.0f, 0.0f, float(fullRect.right), float(fullRect.bottom)));
        worker->commandList->setScissors(fullRect);
        worker->commandList->clearDepth();
        worker->commandList->setPipeline(jfgShadowPipeline);
        worker->commandList->setGraphicsPipelineLayout(rendererPipelineLayout);
        worker->commandList->setGraphicsDescriptorSet(descCommonSet->get(), 0);
        worker->commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        worker->commandList->setIndexBuffer(&jfgShadowIndexView);
        const uint32_t indexCount = uint32_t(jfgShadowIndices.size());
        for (uint32_t row = 0; row < uint32_t(jfgShadowLights.size()); row++) {
            const hlslpp::float4 &light = jfgShadowLights[row];
            interop::RasterParams params = {};
            const float pos[3] = { float(light.x), float(light.y), float(light.z) };
            memcpy(&params.padding, pos, sizeof(pos));
            params.screenScale.x = 1.0f;
            params.screenScale.y = float(light.w);
            for (uint32_t face = 0; face < 6; face++) {
                const int32_t x = int32_t(face * jfgShadowTile);
                const int32_t y = int32_t(row * jfgShadowTile);
                worker->commandList->setViewports(RenderViewport(float(x), float(y), float(jfgShadowTile), float(jfgShadowTile)));
                worker->commandList->setScissors(RenderRect(x, y, x + int32_t(jfgShadowTile), y + int32_t(jfgShadowTile)));
                params.renderIndex = face;
                worker->commandList->setGraphicsPushConstants(0, &params);
                worker->commandList->drawIndexedInstanced(indexCount, 1, 0, 0, 0);
            }
        }

        if (sun) {
            interop::RasterParams params = {};
            const float centre[3] = { float(jfgSunShadow.x), float(jfgSunShadow.y), float(jfgSunShadow.z) };
            memcpy(&params.padding, centre, sizeof(centre));
            params.renderIndex = 6; // JFG_SUN_FACE
            params.screenScale.x = float(jfgSunShadow.w);
            params.screenScale.y = jfgSunRange;
            const int32_t y = int32_t(JfgShadowRows * jfgShadowTile), size = int32_t(jfgShadowTile * 2);
            worker->commandList->setViewports(RenderViewport(0.0f, float(y), float(size), float(size)));
            worker->commandList->setScissors(RenderRect(0, y, size, y + size));
            worker->commandList->setGraphicsPushConstants(0, &params);
            worker->commandList->drawIndexedInstanced(indexCount, 1, 0, 0, 0);
        }

        worker->commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(jfgShadowAtlas.get(), RenderTextureLayout::DEPTH_READ));
        jfgShadowAtlasReadable = true;
    }

    void FramebufferRenderer::advanceFrame(bool rtEnabled) {
        frameParams.frameCount++;

#   if RT_ENABLED
        if (rtEnabled) {
            rtResources->swapBuffers = !rtResources->swapBuffers;
            rtResources->skipReprojection = false;
        }
#   endif
    }
};

/*
void RT64::View::renderIm3d() {
    if (Im3d::GetDrawListCount() > 0) {
        commandList->SetGraphicsRootSignature(worker->device->getIm3dRootSignature());

        commandList->SetDescriptorHeaps(1, &descriptorHeap);
        commandList->SetGraphicsRootDescriptorTable(0, descriptorHeap->GetGPUDescriptorHandleForHeapStart());
        commandList->RSSetViewports(1, &rtViewport);
        commandList->RSSetScissorRects(1, &rtScissor);

        unsigned int totalVertexCount = 0;
        for (Im3d::U32 i = 0, n = Im3d::GetDrawListCount(); i < n; ++i) {
            auto &drawList = Im3d::GetDrawLists()[i];
            totalVertexCount += drawList.m_vertexCount;
        }

        if (totalVertexCount > 0) {
            // Release the previous vertex buffer if it should be bigger.
            if (!im3dVertexBuffer.IsNull() && (totalVertexCount > im3dVertexCount)) {
                im3dVertexBuffer.Release();
            }

            // Create the vertex buffer if it's empty.
            const UINT vertexBufferSize = totalVertexCount * sizeof(Im3d::VertexData);
            if (im3dVertexBuffer.IsNull()) {
                CD3DX12_RESOURCE_DESC uploadBufferDesc = CD3DX12_RESOURCE_DESC::Buffer(vertexBufferSize);
                im3dVertexBuffer = worker->device->allocateResource(D3D12_HEAP_TYPE_UPLOAD, &uploadBufferDesc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr);
                im3dVertexCount = totalVertexCount;
                im3dVertexBufferView.BufferLocation = im3dVertexBuffer.Get()->GetGPUVirtualAddress();
                im3dVertexBufferView.StrideInBytes = sizeof(Im3d::VertexData);
                im3dVertexBufferView.SizeInBytes = vertexBufferSize;
            }

            // Copy data to vertex buffer.
            UINT8 *pDataBegin;
            CD3DX12_RANGE readRange(0, 0);
            D3D12_CHECK(im3dVertexBuffer.Get()->Map(0, &readRange, reinterpret_cast<void **>(&pDataBegin)));
            for (Im3d::U32 i = 0, n = Im3d::GetDrawListCount(); i < n; ++i) {
                auto &drawList = Im3d::GetDrawLists()[i];
                size_t copySize = sizeof(Im3d::VertexData) * drawList.m_vertexCount;
                memcpy(pDataBegin, drawList.m_vertexData, copySize);
                pDataBegin += copySize;
            }

            im3dVertexBuffer.Get()->Unmap(0, nullptr);

            unsigned int vertexOffset = 0;
            for (Im3d::U32 i = 0, n = Im3d::GetDrawListCount(); i < n; ++i) {
                auto &drawList = Im3d::GetDrawLists()[i];
                commandList->IASetVertexBuffers(0, 1, &im3dVertexBufferView);
                switch (drawList.m_primType) {
                case Im3d::DrawPrimitive_Points:
                    commandList->SetPipelineState(worker->device->getIm3dPipelineStatePoint());
                    commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
                    break;
                case Im3d::DrawPrimitive_Lines:
                    commandList->SetPipelineState(worker->device->getIm3dPipelineStateLine());
                    commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST);
                    break;
                case Im3d::DrawPrimitive_Triangles:
                    commandList->SetPipelineState(worker->device->getIm3dPipelineStateTriangle());
                    commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    break;
                default:
                    break;
                }

                commandList->DrawInstanced(drawList.m_vertexCount, 1, vertexOffset, 0);
                vertexOffset += drawList.m_vertexCount;
            }
        }
    }
}
*/

/*
namespace RT64 {
    class View {
    private:
        // Im3D
        AllocatedResource im3dVertexBuffer;
        D3D12_VERTEX_BUFFER_VIEW im3dVertexBufferView;
        unsigned int im3dVertexCount;
    };
};
*/