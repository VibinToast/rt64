//
// RT64
//

#pragma once

#include "shared/rt64_hlsl.h"

// JFG PORT: one of the game's dynamic lights (its track lights) as the raster shaders get them for per-pixel level
// lighting (RasterPS). Full strength within the inner radius, fading linearly to nothing at the radius, as the game's
// own per-vertex lighting (trackLightAsm). Position in game world units, colour 0-1.
#ifdef HLSL_CPU
namespace interop {
#endif
    struct JfgLight {
        float4 posRadius;   // xyz = position, w = radius
        float4 colorInner;  // rgb = colour, w = inner radius
        float4 shadow;      // x = its tile row in the shadow map atlas + 1 (0 = casts no shadows), y = near, z = far
                            // (w, only in setJfgLights: 1 = set not to cast shadows)
    };

    // JFG PORT: how the game lights one character or object this frame (its ObjectLighting, read by the port at
    // lightObject): brightness = ambient + the sum over its directions of range x how much the surface faces them, as
    // the game's lightSingleLight / lightTwoLights / lightMultiLight do per vertex, here per pixel with the model's
    // normals. 0-1 units (the game's 0-255 / 255).
    struct JfgObjectLight {
        float4 dirs[4];      // xyz = direction towards the light (world), w = range (max - min)
        float4 colors[4];    // rgb = that light's colour (its colour table in the game; white for the first)
        float4 positions[4]; // xyz = where that light is, w = 1 when known (for its shadows)
        float4 params;       // x = ambient (min), y = directions used, z = how much the frame's lights add (0-1)
    };

    // JFG PORT: how many disturbances of High Fidelity's water a frame carries at most (jfgRipples, t85: two float4 each,
    // xyz = where, y the water's surface there, w = how long ago in seconds; then xy = the way its maker was going (unit,
    // world x and z), z = how fast in units a second, 0 for a ring, w = how hard). They have a buffer of their own: an
    // element of a structured buffer, as JfgFrame is, can't be over 2048 bytes.
#define JFG_RIPPLES 64

    // JFG PORT: the distance the scene's copy (jfgWaterPicture, its alpha: HifiWaterDepthPS) holds where nothing was drawn
    // (the sky): further than any far plane, and a number a 16-bit float holds exactly.
#define JFG_PICTURE_NOTHING 60000.0f

    // JFG PORT: what the lighting needs once per frame (FramebufferRenderer::setJfgLights, binding 70).
    struct JfgFrame {
        float4 camera;      // xyz = the camera's position (world), placed on in-between frames as the lights are
        float4 sunDir;      // xyz = direction towards the directional light (normalised), w = 1 when it is on
        float4 sunColor;    // rgb = its colour x intensity, w = how much it lights characters (0-1)
        float4 material;    // x = surface detail height (world units), y = shine strength, z = shine sharpness,
                            // w = how much a shadow takes from the level's painted glow (0-1)
        float4 shadowFade;  // how much each shadow map row's shadows count (rows 1-4), so lights fade in and out
        float4 extra;       // x = share of the surface detail on characters and objects (0-1), y = the directional
                            // light's shadow map depth half range, z = how much authored material maps count (0 = off),
                            // w = the level's smooth surface directions on (0/1)
        float4 sunShadow;   // xyz = centre of the directional light's shadow map, w = its half size (0 = none)
        float4 characters;  // x = shine strength on characters and objects, y = its sharpness, z = ray-traced shadows
                            // instead of the shadow maps (1; with ray tracing on), w = how bright the lighting tool's
                            // highlighted texture pulses now (0-1)
        float4 maps;        // how much each kind of authored material map counts (0 = off): x = normal maps,
                            // y = specular maps, z = emission maps; w = how much the frame's lights on the level take
                            // each surface's own colour (its vertex colour's hue)
        float4 rays;        // ray-traced shadows: x = the lights' size (radius, world units; 0 = hard edges), y = the
                            // directional light's angular radius (radians), z = the frame's number (turns the sampling
                            // pattern each frame), w = the ray-saving shortcuts on (1)
        float4 occlusion;   // ray-traced (SsaoPS): x = ambient occlusion's reach (world units; 0 = off), y = its strength
                            // (0-2), z = sky occlusion's strength (0-2; 0 = off), w = how far a ray must go to count as
                            // seeing the sky
        float4 viewToWorld[4]; // the level camera's view space to the world (rows: world = x r0 + y r1 + z r2 + r3, view
                               // space as OpenGL's, looking down -z), placed on in-between frames (SsaoPS ray-traced AO)
        float4 gi;          // ray-traced indirect light (JfgProbes.hlsli): x = strength, y = probe spacing (world units),
                            // z = how much of a probe's light is kept each frame (0-1), w = on (1)
        float4 giOrigin;    // xyz = the probe grid's first cell (the camera's cell minus half the grid), w = High Fidelity's light shafts' opacity (RASTER_JFG_SHAFT)
        float4 sky;         // rgb = the sky's colour, w = its strength, for the probes' rays that get out (sky light)
        float4 reflect;     // ray-traced reflections: x = on shiny surfaces (specular maps; 0 = off), y = on water (0 = off),
                            // z = the level camera's tan(half the vertical field of view), w = the last picture is there (1)
        float4 worldToView[4]; // the level camera's world to view space (rows, as viewToWorld), for finding a point in it
        float4 hifi;        // High Fidelity: x = the sun's strength in linear light, y = the sky light's, z = how much of the
                            // level's own colours stay as ambient, w = on (1)
        float4 hifi6;       // sky: x = brightness, y = horizon haze (how low the air's colour is held), z = cloud base height, w = cloud size
        float4 hifi7;       // x = cloud brightness, y = cloud density, z = sun disc brightness, w = cloud shadow softness
        float4 hifi8;       // rgb = the sky's tint, w = the even fill under a roof in the sky light's place (RasterPS jfgSkyLight)
        float4 hifi4;       // clouds: x = time (seconds), y = coverage (0-1), z = layer thickness, w = wind speed (JfgSky.hlsli)
        float4 hifi5;       // xy = wind direction, z = modern sky on (1), w = how dark cloud shadows are (0-1)
        float4 hifi3;       // x = how much of the surface detail stays (0-1), y = parallax depth (world units), z = how much the
                            // material maps' occlusion counts (0-1), w = how much of the shine stays (0-2)
        float4 hifi2;       // x = the ray-traced scene's part for cut-out casters (-1 = none), y = its first index,
                            // z = the objects' first index (the level's triangles come first)
        float4 hifi9;       // water: x = on (1, the scene's copy is there), y = ripples, z = their speed, w = clarity (world units)
        float4 hifi10;      // rgb = deep water's colour, w = how much the game's own water colour counts (0-1)
        float4 hifi11;      // x = refraction, y = reflections, z = foam, w = caustics
        float4 hifi12;      // x = sun glints, y = JFG_HIFI_WATER_DEBUG, z = the ray-traced scene is there (1), w = the scene's copy
                            // (jfgWaterPicture: linear light, distance along the view in alpha) is there (1)
        float4 hifi13;      // fire: x = how many fires (0 = off), y = flame glow, z = flame motion, w = soft edges
        float4 hifi14;      // x = embers, y = smoke, z = heat haze, w = flicker
        float4 fires[8];    // xyz = the bottom of a fire's flames (world), w = their height
        float4 fireFlicker[2]; // how bright each fire is now (1 = its average), four a row
        float4 hifi15;      // air (JfgFogCS.hlsl, HifiAir.hlsl): x = on (1), y = density at the ground (per world unit), z = how fast it
                            // thins with height (world units for 1/e), w = the height it starts thinning from (world y)
        float4 hifi16;      // rgb = the air's own colour (linear, from the level's fog), w = how bright the sun's shafts are
        float4 hifi17;      // x = how much the light leans forward (Henyey-Greenstein g), y = the fog grid's far distance (units),
                            // z = dust in the shafts, w = the game's own fog off (1)
        float4 hifi19;      // weather (HifiRain.hlsl, RasterPS): x = rain (0-1, 0 = none), y = how wet things are (0-1, times the
                            // Wetness setting), z = the lightning flash now (0-1), w = storm (0-1)
        float4 hifi20;      // xy = the rain's drift (world units a second, x and z), z = the Rain setting, w = the Puddles setting
        float4 hifi18;      // x = the level's fog start, y = its end (world units, 0 = none), z = JFG_HIFI_AIR_DEBUG, w = the
                            // fog grid is there (1)
        float4 hifi21;      // water's rings and wakes (RasterPS jfgWaterRings): x = how many disturbances jfgRipples holds,
                            // y = their strength (the Water page's setting)
        float4 taaPrev[4];  // temporal anti-aliasing (HifiTaa.hlsl): last frame's world to view space (rows, as worldToView)
        float4 taa;         // x, y = this frame's jitter (pixels, right and down), z = on (1), w = start afresh (1: a cut, the
                            // first frame, a changed field of view)
        float4 taa2;        // x = last frame's tan(half the vertical field of view), y = how much of the new frame goes in (0-1),
                            // z = the main picture's aspect (RasterMotion)
        // The sky's look (HifiSkyPS, JfgSky.hlsli jfgPaintedSky), after Godot's two sky materials. Colours are linear.
        float4 skyAir;      // physical: x = the air's scattering (Rayleigh, 1 = real), y = the haze's (Mie), z = how much the haze
                            // leans towards the sun (Henyey-Greenstein g), w = how much of the painted sky shows over it (0-1)
        float4 skyAirColor; // rgb = what colour the air scatters (multiplies the real one), w = the painted sky's brightness
        float4 skyHazeColor;// rgb = what colour the haze scatters, w = the painted gradient's curve (Godot's sky_curve)
        float4 skyTop;      // painted: rgb = the colour overhead, w = the sun glow's reach (radians)
        float4 skyHorizon;  // rgb = the colour at the horizon, w = the sun glow's curve (Godot's sun_curve)
        float4 skyGround;   // rgb = the colour below the horizon, w = the level draws ground without any depth (1; a river's bed:
                            // RasterPS jfgHifiWater without ray tracing)
        float4 skyGlow;     // rgb = the sun glow's colour x its strength, w = unused
        float4 horizon;     // High Fidelity's horizon blend (JfgAir.hlsli): x = how much (0-1), y = where it starts, z = where it's
                            // full (distance along the view), w = 1 when on
        // The sky's layers (HifiSkyPS; the Sky layers and Space pages, a sky's own lighting/sky_N.txt). Colours linear, angles radians.
        //  0, 1: the painted gradient's low and high stops: rgb, w = their height (< 0: none)
        //  2: the cloud sea: rgb = its sunlit tops, w = how much (0 = none); 3: rgb = its hollows, w = its height (world y)
        //  4: x = billow size (world units), y = cover (0-1), z = haze distance (world units), w = brightness
        //  5, 7: ridges far and near: rgb, w = their height; 6, 8: x = peaks round the horizon, y = sharpness, z = haze, w = shape
        //  9-12, 13-16: two planets, moons or suns: dir xyz, w = angular radius (0 = none); rgb, w = glow; x = lit by the sun (1),
        //     y = surface (0 smooth, 1 rocky, 2 banded), z = rings (0-1), w = their tilt; rgb = atmosphere rim, w = its strength
        //  17: x = stars, y = how many, z = galaxy band, w = space (1: no air, black behind)
        //  18: xyz = the galaxy band's pole, w = its half width; 19: rgb = its colour, w = nebulae
        //  20: rgb = the nebulae's colour, w = their size; 21: rgb = their second colour, w = their shape
        //  22: rgb = the wisps' colour, w = how much; 23: x = their scale, y = stretch, z = direction, w = cover + shape x 10
        //  24: x = shown as painted (1: the sky's colours are what the screen shows, the tone map and exposure undone),
        //      y = the exposure bias (High Fidelity's Exposure), z = how much the view adapts (Auto exposure, 0-1)
        float4 skyLayers[25];
        float4 fireLight[2]; // how bright each fire's light is now (1 = its average; 1 too when that light is held steady), four a row
        float4 tone;         // x = the tone curve's Film look (0 the game's colours, 1 ACES; BloomPS hifiTone), for the painted sky's undoing; y = the air's glow round the level's lights (JfgFogCS); z = the least light High Fidelity's water gets (RasterPS); w = physically based shine on (RasterPS jfgPbr)
        float4 hifiLook;     // x = High Fidelity's water tint (0-1): the deep colour's hue laid over the body at its brightness (RasterPS
                             // jfgHifiWater); y = how much of the game's fog the level's see-through parts keep (0-1, RasterPS)
    };

    // JFG PORT: an irradiance probe of the ray-traced indirect light (JfgProbeCS.hlsl): the light coming from the six
    // directions (+x, -x, +y, -y, +z, -z; rgb), and the world cell it holds (w = 1 once written).
#define JFG_PROBES_X 16
#define JFG_PROBES_Y 8
#define JFG_PROBES_Z 16
    struct JfgProbe {
        float4 cube[6];
        int4 cell;
    };
#ifdef HLSL_CPU
};
#endif
