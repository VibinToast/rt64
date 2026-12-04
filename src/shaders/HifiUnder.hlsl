//
// RT64 - JFG PORT: High Fidelity's view from under water (submitRasterScene, with the other effects: over all the scene has
// drawn, before fog, glow and the tone map). A full-screen triangle, drawn only while the eye is under a water surface;
// the port finds the water over the eye with the game's own floor search (rt64_jfg_hifi_under) and jfgFrame's hifi21 has
// its height. It takes the place of the game's own effect, bands of blue drawn over the picture.
//
// Each pixel's view is cut short by the water as it is from above (RasterPS jfgHifiWater: the same deep colour, the same
// Beer-Lambert) and takes on the water's own lit colour over that way. The sun's caustics lie on what is under water. Where
// the view leaves the water it meets the surface from below: a window onto what is above within 49 degrees of straight
// up, its rim breaking up with the ripples, the sun's glitter in it, and beyond that a mirror (total reflection): the bed
// shows in it where the scene's picture has what the mirrored view would meet, the water's own colour elsewhere, both
// shaded by the ripples, which is what makes the surface a wavering ceiling from below and not a flat sheet.
//
// Two outputs for one blend (ONE, SRC1_COLOR): what is added, and how much of each colour of what is there gets through.
//
// Parameters: none (RasterParams unused).
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0); // the scene before see-through draws; alpha = distance along the view

#include "JfgWater.hlsli"

#ifdef UNDER_VS
void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION) {
    const float2 corner = float2((id << 1) & 2, id & 2);
    oPosition = float4(corner * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}
#else
void PSMain(in float4 pos : SV_POSITION
    , [[vk::location(0)]] [[vk::index(0)]] out float4 added : SV_TARGET0
    , [[vk::location(0)]] [[vk::index(1)]] out float4 kept : SV_TARGET1)
{
    added = float4(0.0f, 0.0f, 0.0f, 0.0f);
    kept = float4(1.0f, 1.0f, 1.0f, 1.0f);
    const JfgFrame f = jfgFrame[0];
    const float3 eye = f.viewToWorld[3].xyz;
    const float under = f.hifi21.w - eye.y; // how far the eye is under the surface
    if ((f.hifi21.z < 0.5f) || (f.hifi12.w < 0.5f) || (under <= 0.0f)) {
        return;
    }

    uint width, height;
    jfgWaterPicture.GetDimensions(width, height);
    const float2 size = float2(width, height);
    const int2 pixel = clamp(int2(pos.xy), int2(0, 0), int2(size) - 1);
    const float2 uv = (float2(pixel) + 0.5f) / size;
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float3 viewRay = float3(ndc.x * (size.x / size.y) * f.reflect.z, ndc.y * f.reflect.z, -1.0f);
    const float3 worldRay = f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z;
    const float rayLength = length(worldRay);
    const float3 dir = worldRay / rayLength;
    const float dist = jfgWaterPicture.Load(int3(pixel, 0)).a * rayLength; // to the solid scene
    const float leaves = (dir.y > 1e-4f) ? (under / dir.y) : 1e9f; // where this view meets the surface
    const bool out_ = leaves < dist;
    const float way = min(dist, leaves);

    // The water takes what its deep colour lacks, most of all red. Far less per unit than seen from above, where a clear
    // shallow over a bright bed is the look and the deep goes blue within a few body lengths: under it the player has to
    // see where the bed and the ruins go, some hundreds of units off (at the same rate there was nothing to see but blue).
    const float clarity = max(f.hifi9.w, 1.0f) * 9.0f;
    const float3 absorb = (1.2f - f.hifi10.rgb) * 0.45f / clarity;
    const float3 through = exp(-absorb * way);

    // Its own colour: the deep colour lit from above, less the deeper the eye, brighter looking up than down.
    const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
    const float3 sunLight = (f.sunDir.w > 0.5f) ? (sunHue * f.hifi.x * saturate(f.sunDir.y * 4.0f)) : float3(0.0f, 0.0f, 0.0f);
    const float3 skyLight = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
    const float lightLeft = exp(-under / 500.0f);
    const float3 own = f.hifi10.rgb * (skyLight + sunLight * saturate(f.sunDir.y) * 0.35f) * 0.8f * lightLeft * lerp(0.55f, 1.3f, saturate(dir.y * 0.5f + 0.5f));

    const float time = f.hifi4.x * f.hifi9.z;
    const float pixelSize = 2.0f * f.reflect.z / size.y; // world units a pixel covers, per unit of distance
    const float3 p = eye + dir * min(dist, 1e5f); // what the view meets, and which way that faces (towards the eye)
    const float3 facing = normalize(cross(ddy(p), ddx(p)) + float3(0.0f, 1e-6f, 0.0f));
    if (!out_) {
        // Something under water. Caustics on it: the same moving lines of light as on a bed seen from above, on what faces up,
        // fading with its depth and with distance.
        float light = 1.0f;
        if ((f.hifi11.w > 0.0f) && (f.sunDir.w > 0.5f) && (dist < 2500.0f)) {
            const float depth = f.hifi21.w - p.y;
            const float r1 = 1.0f - abs(jfgWaterNoise(p.xz / 31.0f + float2(time * 0.11f, time * 0.07f)) * 2.0f - 1.0f);
            const float r2 = 1.0f - abs(jfgWaterNoise(p.xz / 23.0f - float2(time * 0.09f, -time * 0.12f)) * 2.0f - 1.0f);
            const float lines = pow(min(r1, r2), 5.0f) * (1.0f - smoothstep(3.0f, 10.0f, dist * pixelSize));
            light += lines * 2.0f * f.hifi11.w * dot(sunLight, float3(0.2126f, 0.7152f, 0.0722f)) * saturate(depth / 6.0f) * exp(-max(depth, 0.0f) / clarity) *
                saturate(facing.y * 1.5f + 0.25f);
        }

        added.rgb = own * (1.0f - through);
        kept.rgb = through * light;
        return;
    }

    // The surface from below, where this view meets it, rippled as from above.
    const float3 spot = eye + dir * leaves;
    const float3 waves = jfgWaterWaves(spot.xz, leaves * pixelSize / max(dir.y, 0.05f), f);
    const float tilt = f.hifi9.y * 1.6f;
    const float3 n = normalize(float3(-waves.y * tilt, 1.0f, -waves.z * tilt));
    const float cosIn = saturate(dot(dir, n));
    const float sinOut2 = 1.7689f * (1.0f - cosIn * cosIn); // Snell, water to air: 1.33 squared
    // What gets out: nothing past the critical angle, less and less towards it (Schlick on the angle it leaves at).
    const float mirror = (sinOut2 >= 1.0f) ? 1.0f : saturate(0.02f + 0.98f * pow(1.0f - sqrt(1.0f - sinOut2), 5.0f));
    // The mirror shows what lies under it. Where the mirrored view comes down on something the scene's picture has (a bed a
    // little under the eye is assumed), that, through the water it crossed; else the water's own colour, darker than
    // towards the light.
    float3 mirrored = own * 0.55f;
    if (mirror > 0.01f) {
        const float3 down = reflect(dir, -n);
        const float reach = min((under + 60.0f) / max(-down.y, 0.08f), 3000.0f);
        const float3 q = spot + down * reach;
        const float3 v = f.worldToView[0].xyz * q.x + f.worldToView[1].xyz * q.y + f.worldToView[2].xyz * q.z + f.worldToView[3].xyz;
        const float2 at = float2(0.5f, 0.5f) + float2(v.x, -v.y) / (max(-v.z, 0.001f) * float2(size.x / size.y * f.reflect.z, f.reflect.z)) * 0.5f;
        if ((v.z < -1.0f) && all(at > 0.0f) && all(at < 1.0f)) {
            const float4 seen = jfgWaterPicture.Load(int3(clamp(int2(at * size), int2(0, 0), int2(size) - 1), 0));
            // Only what is under water there and within sight (the sky and what stands over the water showed as pale streaks
            // and blocks in the mirror); fading out towards the picture's edges.
            const float2 atNdc = float2(at.x * 2.0f - 1.0f, 1.0f - at.y * 2.0f);
            const float seenY = eye.y + (f.viewToWorld[0].y * atNdc.x * (size.x / size.y) * f.reflect.z + f.viewToWorld[1].y * atNdc.y * f.reflect.z - f.viewToWorld[2].y) * seen.a;
            const float2 edge = min(at, 1.0f - at);
            const float found = (((seen.a < 6000.0f) && (seenY < f.hifi21.w - 2.0f)) ? 1.0f : 0.0f) * saturate(min(edge.x, edge.y) * 12.0f);
            const float3 crossed = exp(-absorb * reach);
            mirrored = lerp(mirrored, seen.rgb * crossed + own * (1.0f - crossed), found);
        }
    }
    // The sun through the window: glitter where the ripples bend its light this way.
    float3 glitter = float3(0.0f, 0.0f, 0.0f);
    if ((sinOut2 < 1.0f) && (f.sunDir.w > 0.5f)) {
        const float3 leaving = refract(dir, -n, 1.33f);
        glitter = sunLight * pow(saturate(dot(leaving, f.sunDir.xyz)), 180.0f) * 6.0f;
    }

    // Light and shade over the ceiling by the ripples' height and by which way their sides face, so the mirror wavers.
    const float swell = lerp(0.8f, 1.25f, saturate(waves.x / 3.4f)) * (1.0f + clamp((waves.y * 0.8f + waves.z * 0.6f) * tilt * 4.0f, -0.3f, 0.45f));
    added.rgb = own * (1.0f - through) + through * (mirrored * swell * mirror + glitter * (1.0f - mirror));
    kept.rgb = through * (1.0f - mirror);
}
#endif
