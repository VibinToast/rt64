//
// RT64 - JFG PORT: High Fidelity's air, the fog grid (FramebufferRenderer::recordJfgFog, before the frame draws).
//
// A grid of cells in front of the camera, Width x Height across the view and Depth deep, the depth slices spread out with
// distance (near to JfgFrame.hifi17.y). One thread a column: from the camera outwards it gathers the light the air scatters
// towards the camera in each cell and how much of the view gets through, and keeps both at the end of each cell, so the
// picture can read them at any pixel's distance (HifiAir.hlsl).
//   The air: thickest at the level's lowest ground (hifi15.w) and thinning upwards (hifi15.z), as thick as the level's own
//   fog makes it (hifi15.y), in the fog's colour (hifi16.rgb) lit by the sky.
//   The sun: through a ray towards it from each cell (when ray tracing is on) and the clouds' shadow, leaning forwards
//   (Henyey-Greenstein, hifi17.x), so shafts show through the canopy, windows and gaps in the clouds.
//   The level's lights: a soft glow around each in the air, no shadows.
// Built twice: with ray queries, and without (JFG_FOG_NO_RAYS: JfgFogPlainCS, for High Fidelity on Low and cards without ray
// tracing), where the sun lights all the air the clouds let it.
//

#include "shared/rt64_jfg_light.h"

struct JfgFogCB {
    uint width;
    uint height;
    uint depth;
    uint flags; // 1: rays towards the sun
    float aspect;
    uint lightCount;
    uint pad;
    uint frame;
};

[[vk::push_constant]] ConstantBuffer<JfgFogCB> gConstants : register(b0, space0);
#ifndef JFG_FOG_NO_RAYS
RaytracingAccelerationStructure jfgScene : register(t1, space0);
#endif
StructuredBuffer<JfgFrame> jfgFrame : register(t2, space0);
RWStructuredBuffer<float4> jfgFog : register(u3, space0);
StructuredBuffer<JfgLight> jfgLights : register(t4, space0);

#include "JfgSky.hlsli"

#define AIR_NEAR 15.0f
#define AIR_LIGHTS 16

float airSliceDistance(float slice, float farDistance) {
    return AIR_NEAR * pow(farDistance / AIR_NEAR, slice / float(gConstants.depth));
}

bool airSunOpen(float3 origin, float3 direction) {
#ifdef JFG_FOG_NO_RAYS
    return true;
#else
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 1.0f;
    ray.TMax = 3000.0f;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
    query.Proceed();
    return query.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
#endif
}

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    const uint column = id.x;
    if (column >= (gConstants.width * gConstants.height)) {
        return;
    }

    const JfgFrame f = jfgFrame[0];
    const uint x = column % gConstants.width;
    const uint y = column / gConstants.width;
    const float2 ndc = float2((float(x) + 0.5f) / float(gConstants.width) * 2.0f - 1.0f, 1.0f - (float(y) + 0.5f) / float(gConstants.height) * 2.0f);
    const float tanHalf = f.reflect.z;
    const float3 viewRay = float3(ndc.x * gConstants.aspect * tanHalf, ndc.y * tanHalf, -1.0f); // one unit along the view
    const float3 worldRay = f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z;
    const float3 eye = f.viewToWorld[3].xyz;
    const float rayLength = length(worldRay);
    const float3 direction = worldRay / rayLength;
    const float farDistance = max(f.hifi17.y, AIR_NEAR * 2.0f);

    // The sun's light in linear light, as the grass and the water take it, and how much of it goes towards the camera.
    const bool sunOn = f.sunDir.w > 0.5f;
    const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
    const float3 sunLight = sunHue * f.hifi.x * f.hifi16.w * 0.35f;
    const float g = f.hifi17.x;
    const float cosAngle = dot(direction, f.sunDir.xyz);
    const float hg = (1.0f - g * g) / pow(max(1.0f + g * g - 2.0f * g * cosAngle, 1e-4f), 1.5f); // x 4 pi: 1 when even
    const float phase = lerp(1.0f, hg, 0.6f);
    const float3 skyLinear = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
    // With no sky light (an Indoor level, or no sky drawn) the air has none either, only the level's lights' glow below: lit at
    // least as 15 % of its colour, a cave lit by lamps alone had a pale grey-blue veil over it, thickest at the floor where the
    // hero stands (owner, 2026-12-10, level 168: "what is this fog in high fidelity … The fog makes it look bad").
    // JFG_HIFI_AIR_DEBUG=5 keeps that floor (to compare).
    const float airFloor = ((f.hifi.y > 0.0f) || (f.hifi18.z == 5.0f)) ? 0.15f : 0.0f;
    const float3 ambient = lerp(f.hifi16.rgb * max(dot(skyLinear, float3(0.3f, 0.59f, 0.11f)) * 2.0f, airFloor), skyLinear, 0.35f);
    const bool rays = (gConstants.flags & 1u) != 0;

    float3 scattered = 0.0f;
    float through = 1.0f;
    float start = 0.0f;
    for (uint z = 0; z < gConstants.depth; z++) {
        const float end = airSliceDistance(float(z) + 1.0f, farDistance);
        const float middle = airSliceDistance(float(z) + 0.5f, farDistance);
        const float3 p = eye + worldRay * middle;
        const float thickness = (end - start) * rayLength;
        // ... plus the Air tab's extra air (hifi17.z), as thick at every height: thinning from the level's lowest ground, far
        // under a sea, it hardly showed where the level is.
        // The extra air starts where the game's fog does (hifi18.x; 600 units without one), fading in over the half before it:
        // from the camera on, it veiled the ground at the hero's feet as much as the far trees (owner, 2026-12-11, level 47:
        // "fog is too strong ... notice some part of the level not affected by the fog").
        const float clearTo = (f.hifi18.x > 1.0f) ? f.hifi18.x : 600.0f;
        const float extra = f.hifi17.z * smoothstep(clearTo * 0.5f, clearTo, middle * rayLength);
        const float density = f.hifi15.y * exp(-max(p.y - f.hifi15.w, 0.0f) / f.hifi15.z) + extra;
        float3 light = ambient;
        if (sunOn) {
            float sun = jfgCloudLit(p, f);
            if (rays && (sun > 0.0f)) {
                sun *= airSunOpen(p, f.sunDir.xyz) ? 1.0f : 0.0f;
            }

            light += sunLight * phase * sun;
            if (f.hifi18.z == 3.0f) { // JFG_HIFI_AIR_DEBUG=3: only where the sun reaches the air (white) or not
                light = sun.xxx;
            }
            else if (f.hifi18.z == 4.0f) { // 4: the same test with rays down instead of towards the sun (checks the rays: nearly all dark)
                light = (rays && airSunOpen(p, -f.sunDir.xyz)) ? 1.0f : 0.0f;
            }
        }

        // The level's lights glow softly in the air around them.
        for (uint i = 0; i < min(gConstants.lightCount, uint(AIR_LIGHTS)); i++) {
            const JfgLight l = jfgLights[i];
            const float d = distance(p, l.posRadius.xyz);
            if ((d < l.posRadius.w) && (l.shadow.w < 1.5f)) { // not an object's own light (shadow.w 2: a pickup's)
                const float fall = 1.0f - d / l.posRadius.w;
                // Times the Air tab's Glow round lights (tone.y, off by default): at the old 2, low down in level 168's lamp-lit
                // cave, where the air is thickest, it lit the air into a pale fog over everything (owner, 2026-12-10).
                light += pow(max(l.colorInner.rgb, 0.0f), 2.2f) * fall * fall * 2.0f * f.tone.y;
            }
        }

        const float kept = exp(-density * thickness);
        scattered += through * light * (1.0f - kept);
        through *= kept;
        jfgFog[column * gConstants.depth + z] = float4(scattered, through);
        start = end;
    }
}
