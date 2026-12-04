//
// RT64 - JFG PORT: High Fidelity's view from under water (submitRasterScene, with the other effects: over all the scene has
// drawn, before fog, glow and the tone map). A full-screen triangle, drawn only while the eye is under a water surface;
// the port finds the water over the eye with the game's own floor search (rt64_jfg_hifi_under) and jfgFrame's hifi21 has
// its height. It takes the place of the game's own effect, bands of blue drawn over the picture.
//
// It reads the scene as it stands (jfgWaterPicture, copied again right before this pass: colour, and each pixel's
// distance in alpha) and writes the picture anew:
// - Light from above loses its red on the way down, so what is under water is lit blue-green, the more the deeper it
//   lies; the way from there to the eye takes more of the same and adds the water's own lit colour. (With the view's way
//   alone, a character a few steps from the camera kept the colours it has on land, and looked as if it flew through air.)
// - The sun's caustics lie on what faces up, and its shafts stand in the water between.
// - Specks drift in the water, nearer ones passing faster as the camera moves: what tells water from air when nothing else
//   is near.
// - The whole picture wavers a little.
// - Where the view leaves the water it meets the surface from below: a window onto what is above within 49 degrees of
//   straight up, its rim breaking up with the ripples, the sun's glitter in it, and beyond that a mirror (total
//   reflection) of what is under water, shaded by the ripples: a wavering ceiling, not a flat sheet.
//
// Two outputs for one blend (ONE, SRC1_COLOR): the picture, and nothing of what was there.
//
// Parameters: none (RasterParams unused).
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
SamplerState gLinearClampClampSampler : register(s15, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0); // the scene as it stands; alpha = distance along the view

#include "JfgWater.hlsli"

#ifdef UNDER_VS
void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION) {
    const float2 corner = float2((id << 1) & 2, id & 2);
    oPosition = float4(corner * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}
#else
// Four numbers (0-1) for a cell of a grid in space.
float4 underHash(int3 c, int layer) {
    const int2 a = int2(c.x + c.z * 57 + layer * 131, c.y + c.z * 113);
    return float4(jfgWaterHash(a), jfgWaterHash(a + int2(977, 313)), jfgWaterHash(a + int2(5519, 1777)), jfgWaterHash(a + int2(2203, 4421)));
}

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
    const float aspect = size.x / size.y;
    const float time = f.hifi4.x * f.hifi9.z;
    // The picture wavers: a pixel or two, slowly.
    const float2 straight = (floor(pos.xy) + 0.5f) / size;
    const float2 uv = saturate(straight + float2(sin(straight.y * 31.0f + time * 1.9f), sin(straight.x * 27.0f + time * 1.6f) * aspect) * 0.0011f);
    const float4 scene = jfgWaterPicture.SampleLevel(gLinearClampClampSampler, uv, 0);
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float3 viewRay = float3(ndc.x * aspect * f.reflect.z, ndc.y * f.reflect.z, -1.0f);
    const float3 worldRay = f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z;
    const float rayLength = length(worldRay);
    const float3 dir = worldRay / rayLength;
    // The farthest of the four pixels the colour was blended from (each of them its own farthest sample). At a silhouette
    // the colour is part near thing, part what is far behind it, drawn without any fog: by the near distance the far part
    // stayed as it was, a bright outline round everything under water; by the far distance the near thing's rim goes the
    // water's colour, which nobody sees.
    const float4 four = jfgWaterPicture.GatherAlpha(gLinearClampClampSampler, uv);
    const float dist = max(max(four.x, four.y), max(four.z, four.w)) * rayLength;
    const float leaves = (dir.y > 1e-4f) ? (under / dir.y) : 1e9f; // where this view meets the surface
    const bool out_ = leaves < dist;
    const float way = min(dist, leaves);

    // What the water takes, per unit of the way: least of its own hue, most of what that lacks (red, in blue-green water;
    // five times as fast). At the Water page's clarity of 35 its own hue is down to a third after 900 units; seen from
    // above the same setting goes blue within a few body lengths, which is the look there, but under it the player has
    // to see where the bed and the ruins go.
    const float3 hue = f.hifi10.rgb / max(max(f.hifi10.r, max(f.hifi10.g, f.hifi10.b)), 1e-3f);
    const float3 absorb = ((1.0f - hue) * 5.0f + 1.0f) * (35.0f / max(f.hifi9.w, 1.0f)) / 900.0f;
    const float3 through = exp(-absorb * way);

    // The light under water: the sky's and the sun's, less its red the deeper.
    const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
    const float3 sunLight = (f.sunDir.w > 0.5f) ? (sunHue * f.hifi.x * saturate(f.sunDir.y * 4.0f)) : float3(0.0f, 0.0f, 0.0f);
    const float sunLuma = dot(sunLight, float3(0.2126f, 0.7152f, 0.0722f));
    const float3 skyLight = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;

    // Shafts of sunlight in the water along this view: where the sun's rays, bent by the ripples, bunch together. A few
    // spots along the way, each asked how bright the surface is where its light came through.
    float shafts = 0.0f;
    const float dither = frac(sin(dot(floor(pos.xy), float2(12.9898f, 78.233f))) * 43758.5453f);
    if ((f.sunDir.w > 0.5f) && (f.sunDir.y > 0.15f)) {
        const float reach = min(way, 280.0f);
        for (uint i = 0; i < 6; i++) {
            const float3 q = eye + dir * (reach * (float(i) + dither) / 6.0f);
            const float deep = f.hifi21.w - q.y;
            if (deep > 0.0f) {
                const float2 s = q.xz + f.sunDir.xz * (deep / f.sunDir.y);
                const float a = 1.0f - abs(jfgWaterNoise(s / 44.0f + float2(time * 0.05f, time * 0.03f)) * 2.0f - 1.0f);
                const float b = 1.0f - abs(jfgWaterNoise(s / 71.0f - float2(time * 0.04f, -time * 0.05f)) * 2.0f - 1.0f);
                shafts += smoothstep(0.55f, 0.95f, min(a, b)) * exp(-deep / 260.0f);
            }
        }

        shafts *= (reach / 280.0f) / 6.0f;
    }

    // The water's own colour over the way: its hue lit from above, less the deeper the eye, brighter looking up than down.
    const float3 atEye = exp(-absorb * under * 0.7f);
    const float3 own = hue * (skyLight * 0.45f + sunLight * saturate(f.sunDir.y) * 0.16f) * atEye * lerp(0.55f, 1.3f, saturate(dir.y * 0.5f + 0.5f)) *
        (1.0f + shafts * 3.0f * saturate(sunLuma));

    const float pixelSize = 2.0f * f.reflect.z / size.y; // world units a pixel covers, per unit of distance
    const float3 p = eye + dir * min(dist, 1e5f); // what the view meets, and which way that faces (towards the eye)
    const float3 facing = normalize(cross(ddy(p), ddx(p)) + float3(0.0f, 1e-6f, 0.0f));
    float3 color;
    if (!out_) {
        // Something under water: lit by what light gets down to it, the caustics on what faces up (the same moving lines of
        // light as on a bed seen from above, fading with depth and distance).
        const float depth = max(f.hifi21.w - p.y, 0.0f);
        float light = 1.0f;
        if ((f.hifi11.w > 0.0f) && (f.sunDir.w > 0.5f) && (dist < 2500.0f)) {
            const float r1 = 1.0f - abs(jfgWaterNoise(p.xz / 31.0f + float2(time * 0.11f, time * 0.07f)) * 2.0f - 1.0f);
            const float r2 = 1.0f - abs(jfgWaterNoise(p.xz / 23.0f - float2(time * 0.09f, -time * 0.12f)) * 2.0f - 1.0f);
            const float lines = pow(min(r1, r2), 4.0f) * (1.0f - smoothstep(3.0f, 10.0f, dist * pixelSize));
            light += lines * 2.6f * f.hifi11.w * saturate(sunLuma) * saturate(depth / 6.0f) * exp(-depth / 350.0f) * saturate(facing.y * 1.5f + 0.25f);
        }

        color = scene.rgb * exp(-absorb * depth) * light * through + own * (1.0f - through);
    }
    else {
        // The surface from below, where this view meets it, rippled as from above.
        const float3 spot = eye + dir * leaves;
        const float3 waves = jfgWaterWaves(spot.xz, leaves * pixelSize / max(dir.y, 0.05f), f);
        const float tilt = f.hifi9.y * 1.6f;
        const float3 n = normalize(float3(-waves.y * tilt, 1.0f, -waves.z * tilt));
        const float cosIn = saturate(dot(dir, n));
        const float sinOut2 = 1.7689f * (1.0f - cosIn * cosIn); // Snell, water to air: 1.33 squared
        // What gets out: nothing past the critical angle, less and less towards it (Schlick on the angle it leaves at).
        const float mirror = (sinOut2 >= 1.0f) ? 1.0f : saturate(0.02f + 0.98f * pow(1.0f - sqrt(1.0f - sinOut2), 5.0f));
        // The mirror shows what lies under it. Where the mirrored view comes down on something the picture has (a bed a
        // little under the eye is assumed), that, lit and seen through the water as it is; else the water's own colour,
        // darker than towards the light.
        float3 mirrored = own * 0.55f;
        if (mirror > 0.01f) {
            const float3 down = reflect(dir, -n);
            const float reach = min((under + 60.0f) / max(-down.y, 0.08f), 3000.0f);
            const float3 q = spot + down * reach;
            const float3 v = f.worldToView[0].xyz * q.x + f.worldToView[1].xyz * q.y + f.worldToView[2].xyz * q.z + f.worldToView[3].xyz;
            const float2 at = float2(0.5f, 0.5f) + float2(v.x, -v.y) / (max(-v.z, 0.001f) * float2(aspect * f.reflect.z, f.reflect.z)) * 0.5f;
            if ((v.z < -1.0f) && all(at > 0.0f) && all(at < 1.0f)) {
                const float4 seen = jfgWaterPicture.Load(int3(clamp(int2(at * size), int2(0, 0), int2(size) - 1), 0));
                // Only what is under water there and within sight (the sky and what stands over the water showed as pale
                // streaks and blocks in the mirror); fading out towards the picture's edges.
                const float2 atNdc = float2(at.x * 2.0f - 1.0f, 1.0f - at.y * 2.0f);
                const float seenY = eye.y + (f.viewToWorld[0].y * atNdc.x * aspect * f.reflect.z + f.viewToWorld[1].y * atNdc.y * f.reflect.z - f.viewToWorld[2].y) * seen.a;
                const float2 edge = min(at, 1.0f - at);
                const float found = (((seen.a < 6000.0f) && (seenY < f.hifi21.w - 2.0f)) ? 1.0f : 0.0f) * saturate(min(edge.x, edge.y) * 12.0f);
                const float3 crossed = exp(-absorb * (reach + max(f.hifi21.w - seenY, 0.0f)));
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
        color = (scene.rgb * (1.0f - mirror) + mirrored * swell * mirror + glitter * (1.0f - mirror)) * through + own * (1.0f - through);
    }

    // Specks in the water: space is cut into cells of 9 units, most of them hold a speck at a place of their own (drifting
    // slowly), and the view is followed through every cell it crosses for the first 84 units; a speck shows where the view
    // passes close by it. So each one stays where it is in the world while the eye moves and turns, is seen from afar,
    // grows a little as it comes near and slips past: a steady stream when swimming, as it is in real water.
    // (Looked for at three set distances only, each speck showed just while the eye was at one of those distances from it:
    // they blinked all over the picture as soon as the camera moved. As a grid over directions before that, thin dashes.)
    float specks = 0.0f;
    {
        const float Cell = 9.0f;
        const float Reach = min(way, 84.0f);
        const float3 g = (eye + float3(time * 0.4f, -time * 0.25f, time * 0.15f)) / Cell;
        const float3 d = float3((abs(dir.x) > 1e-5f) ? dir.x : 1e-5f, (abs(dir.y) > 1e-5f) ? dir.y : 1e-5f, (abs(dir.z) > 1e-5f) ? dir.z : 1e-5f);
        const int3 stride = int3((d.x > 0.0f) ? 1 : -1, (d.y > 0.0f) ? 1 : -1, (d.z > 0.0f) ? 1 : -1);
        const float3 across = abs(1.0f / d); // how far along the view one cell is, each way
        int3 c = int3(floor(g));
        float3 next = (float3(c) + max(float3(stride), 0.0f) - g) / d; // where the view leaves the cell, each way
        for (int i = 0; i < 22; i++) {
            const float4 h = underHash(c, 0);
            if (h.w < 0.6f) {
                // Well inside its cell, so the view that passes it always crosses the cell.
                const float3 to = (float3(c) + 0.5f + (h.xyz - 0.5f) * 0.6f - g) * Cell;
                const float along = dot(to, dir);
                if ((along > 2.0f) && (along < Reach)) {
                    const float radius = clamp(0.1f + 0.2f * h.x, along * 0.0011f, along * 0.0042f); // a pixel at least, four at most
                    specks += (1.0f - smoothstep(radius * 0.35f, radius, length(to - dir * along))) * smoothstep(2.0f, 9.0f, along) *
                        (1.0f - smoothstep(55.0f, 84.0f, along)) * lerp(0.5f, 1.0f, h.y);
                }
            }

            const float leave = min(next.x, min(next.y, next.z));
            if (leave * Cell > Reach) {
                break;
            }

            if (next.x <= leave) {
                c.x += stride.x;
                next.x += across.x;
            }
            else if (next.y <= leave) {
                c.y += stride.y;
                next.y += across.y;
            }
            else {
                c.z += stride.z;
                next.z += across.z;
            }
        }
    }

    // Lit by the light that gets down this far, and at least a good deal brighter than the water round them: by that light
    // alone they were gone at a low sun and deep down.
    const float3 speckLight = max((skyLight * 0.5f + sunLight * 0.25f) * atEye, (dot(color, float3(0.2126f, 0.7152f, 0.0722f)) * 3.0f + 0.03f).xxx);
    color += specks * (hue * 0.6f + 0.4f) * speckLight * 0.7f;
    added.rgb = max(color, 0.0f);
    kept = float4(0.0f, 0.0f, 0.0f, 1.0f);
}
#endif
