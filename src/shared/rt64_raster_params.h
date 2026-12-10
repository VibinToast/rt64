//
// RT64
//

#pragma once

#include "shared/rt64_hlsl.h"

// JFG PORT: for the game's raster draws, padding.x holds RASTER_JFG_* bits (the full-screen passes, SsaoPS, FogPS,
// VignettePS, use the padding for their own parameters). INDEXED: an indexed triangle draw, whose SV_VertexID indexes
// the RSP's per-vertex output buffers (the world position in RasterVS). DEBUG_WORLD: show the world position as colour
// (RT64_JFG_DEBUG_WORLD).
#define RASTER_JFG_INDEXED      0x1
#define RASTER_JFG_DEBUG_WORLD  0x2
#define RASTER_JFG_LEVEL        0x4 // the level's own geometry: light it per pixel with padding.y of the frame's lights
#define RASTER_JFG_DEBUG_NORMAL 0x8 // show the surface direction as colour
#define RASTER_JFG_DEBUG_SHADOW 0x10 // paint where the casters block the frame's lights red
#define RASTER_JFG_LINEAR       0x40 // High Fidelity: the world's draws output linear light; tone mapped before the HUD
#define RASTER_JFG_AIR          0x80 // High Fidelity: drawn after the air went over the solid scene, so it takes its own (JfgAir.hlsli)
#define RASTER_JFG_UNLIT        0x20 // an object the game draws unlit (no lit model), seen through the level's camera:
                                     // lit like the level, facing from its own surface (rt64_jfg_unlit_objects)
#define RASTER_JFG_UNDER        0x100 // High Fidelity's water: a see-through draw's turn before the water: only what is under it
#define RASTER_JFG_OVER         0x200 // ... and its turn after the water: only what isn't
#define RASTER_JFG_SOLID        0x400 // ... of the turn before: only what is at least half there (this draw writes depth)
#define RASTER_JFG_FAINT        0x800 // ... of the turn before: only what is less than half there
#define RASTER_JFG_MOTION       0x1000 // High Fidelity's anti-aliasing: a character's or object's draw writes how far each of its
                                       // pixels moved since the last frame (jfgMotion, RasterMotion in RasterPS)
#define RASTER_JFG_SHAFT        0x2000 // High Fidelity: one of the game's painted light shafts (the port's list): fainter (JfgFrame giOrigin.w)
// padding.x bits 16-23: how dark the shadows of characters and objects are (0-255).
// padding.x bits 24-31: the level's ambient, a scale on its own colours (128 = as the game, 0-255 = 0 to ~2).
// padding.y: the frame's lights (low 16 bits) and shadow casters (high 16 bits) for the level lighting.
// padding.z (float bits): how much the level lighting depends on which way a surface faces its light (0-1).

#ifdef HLSL_CPU
namespace interop {
#endif
    struct RasterParams {
        uint renderIndex;
        uint3 padding;
        float2 screenScale;
        float2 screenOffset;
    };
#ifdef HLSL_CPU
};
#endif
