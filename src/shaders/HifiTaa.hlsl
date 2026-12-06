//
// RT64 - JFG PORT: High Fidelity's temporal anti-aliasing (submitRasterScene, with the other effects: over all the scene has
// drawn, before fog, glow and the tone map). The scene's 3D draws are moved by a fraction of a pixel each frame (a Halton
// pattern, JfgFrame.taa.xy); this pass blends each pixel with where the same point was in the frames before (the history,
// t86), so edges, thin blades, rain and sparkles settle into what they cover on average instead of flickering.
//
// - Where the point was: its distance (the scene's copy taken right before this pass, t82: alpha) puts it in the world
//   with this frame's camera, and last frame's camera (JfgFrame.taaPrev) puts it in last frame's picture. The sky (further
//   than anything) goes by its direction alone. Things that move by themselves aren't followed (no motion vectors yet): the
//   clipping below keeps them from leaving trails.
// - What it may have looked like: the history is clipped to the colours around the pixel now (their mean and spread),
//   so what was there before and isn't now (a character that moved, a door that opened) can't stay.
// - Both in a compressed range (c / (1 + brightest)), so a lone bright speck doesn't outweigh its neighbours.
//
// Written over the scene with alpha left as it was (the copy's alpha is its distance).
//
// Parameters (RasterParams): padding.x = the view's aspect (as a float), screenScale = near, far,
// screenOffset = the viewport's depth scale and offset.
// JFG_HIFI_WATER_DEBUG=40: the pass's state (red: on, green: starting afresh); 41: how far each pixel's point moved since
// last frame (red: 1 pixel; green: by its own motion, a character or object; blue: the history was clipped).
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
SamplerState gLinearClampClampSampler : register(s15, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0); // the scene now; alpha = distance along the view
Texture2D<float4> jfgTaaHistory : register(t86, space0); // what this pass gave last frame
RWTexture2D<float4> jfgMotion : register(u88, space0); // how far moving things' pixels moved (RasterMotion): uv, distance, written

#ifdef TAA_VS
void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION) {
    const float2 corner = float2((id << 1) & 2, id & 2);
    oPosition = float4(corner * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}
#else
// Light below zero in a channel, kept up to half the brightest one: a colour deeper than the tone map can make from
// light alone (a sky shown as painted, HifiSkyPS) needs it to come out as painted. Anything else below zero is dropped.
float3 taaFloor(float3 c) {
    return max(c, -0.5f * max(max(c.r, max(c.g, c.b)), 0.0f));
}

float3 taaSqueeze(float3 c) {
    return c / (1.0f + max(c.r, max(c.g, c.b)));
}

float3 taaUnsqueeze(float3 c) {
    return c / max(1.0f - max(c.r, max(c.g, c.b)), 1e-4f);
}

float3 taaToYCoCg(float3 c) {
    return float3(dot(c, float3(0.25f, 0.5f, 0.25f)), dot(c, float3(0.5f, 0.0f, -0.5f)), dot(c, float3(-0.25f, 0.5f, -0.25f)));
}

float3 taaFromYCoCg(float3 c) {
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// The history at uv, sharp: Catmull-Rom from five bilinear reads (the corners' weights are small enough to leave out).
float3 taaHistoryAt(float2 uv, float2 size) {
    const float2 position = uv * size;
    const float2 center = floor(position - 0.5f) + 0.5f;
    const float2 f = position - center;
    const float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    const float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    const float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    const float2 w3 = f * f * (-0.5f + 0.5f * f);
    const float2 w12 = w1 + w2;
    const float2 tc0 = (center - 1.0f) / size;
    const float2 tc3 = (center + 2.0f) / size;
    const float2 tc12 = (center + w2 / w12) / size;
    float3 result = jfgTaaHistory.SampleLevel(gLinearClampClampSampler, float2(tc12.x, tc0.y), 0).rgb * (w12.x * w0.y);
    result += jfgTaaHistory.SampleLevel(gLinearClampClampSampler, float2(tc0.x, tc12.y), 0).rgb * (w0.x * w12.y);
    result += jfgTaaHistory.SampleLevel(gLinearClampClampSampler, float2(tc12.x, tc12.y), 0).rgb * (w12.x * w12.y);
    result += jfgTaaHistory.SampleLevel(gLinearClampClampSampler, float2(tc3.x, tc12.y), 0).rgb * (w3.x * w12.y);
    result += jfgTaaHistory.SampleLevel(gLinearClampClampSampler, float2(tc12.x, tc3.y), 0).rgb * (w12.x * w3.y);
    const float total = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return taaFloor(result / total);
}

float4 PSMain(in float4 pos : SV_POSITION) : SV_TARGET {
    const JfgFrame f = jfgFrame[0];
    uint width, height;
    jfgWaterPicture.GetDimensions(width, height);
    const float2 size = float2(width, height);
    const int2 pixel = clamp(int2(pos.xy), int2(0, 0), int2(width, height) - 1);
    const float4 now = jfgWaterPicture.Load(int3(pixel, 0));
    // A moving thing's own motion, when it is still what this pixel shows (its distance is the scene's). Cleared for the
    // next frame as it's read.
    const float4 motion = jfgMotion[pixel];
    jfgMotion[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    // (Its depth turned into a distance the way the scene's copy turned the depth buffer's, HifiWaterDepthPS: screenScale =
    // near, far, screenOffset = the viewport's depth scale and offset.)
    const float nearZ = gConstants.screenScale.x;
    const float farZ = gConstants.screenScale.y;
    const float depthScale = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.x : 0.5f;
    const float depthOffset = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.y : 0.5f;
    const float motionDistance = (2.0f * nearZ * farZ) / ((farZ + nearZ) - min((motion.z - depthOffset) / depthScale, 1.0f) * (farZ - nearZ));
    const bool ownMotion = (motion.w > 0.5f) && (abs(motionDistance - now.a) < max(0.02f * now.a, 1.0f));
    if (f.hifi12.y == 40.0f) {
        return float4(f.taa.z, f.taa.w, 0.25f, 1.0f);
    }
    else if (f.hifi12.y == 42.0f) { // 42: red where a moving thing wrote its motion, green where it's used (its distance is the scene's)
        return float4((motion.w > 0.5f) ? 1.0f : 0.0f, ownMotion ? 1.0f : 0.0f, 0.0f, 1.0f);
    }
    else if (f.hifi12.y == 43.0f) { // 43: where written, how far its distance is from the scene's (green: the same, red: 10 % off)
        const float off = saturate(abs(motionDistance - now.a) / max(now.a, 1.0f) * 10.0f);
        return (motion.w > 0.5f) ? float4(off, 1.0f - off, 0.0f, 1.0f) : float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    if ((f.taa.z < 0.5f) || (f.taa.w > 0.5f)) {
        return float4(now.rgb, 1.0f); // off, or nothing to blend with (a cut, the first frame)
    }

    uint historyWidth, historyHeight;
    jfgTaaHistory.GetDimensions(historyWidth, historyHeight);
    if ((historyWidth != width) || (historyHeight != height)) {
        return float4(now.rgb, 1.0f);
    }

    // The colours around the pixel now: their mean and spread, in the compressed range.
    float3 m1 = 0.0f;
    float3 m2 = 0.0f;
    float3 lo = 1e9f;
    float3 hi = -1e9f;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            const int2 p = clamp(pixel + int2(x, y), int2(0, 0), int2(width, height) - 1);
            const float3 c = taaToYCoCg(taaSqueeze(taaFloor(jfgWaterPicture.Load(int3(p, 0)).rgb)));
            m1 += c;
            m2 += c * c;
            lo = min(lo, c);
            hi = max(hi, c);
        }
    }

    m1 /= 9.0f;
    const float3 sigma = sqrt(max(m2 / 9.0f - m1 * m1, 0.0f));

    // Where this pixel's point was in last frame's picture: by the pixel's own middle, as the history holds the result
    // there (going by where the jitter put this frame's sample moved the history a fraction of a pixel every frame, and
    // reading it there over and over blurred it).
    const float tanHalf = f.reflect.z;
    const float aspect = asfloat(gConstants.padding.x);
    const float2 middle = float2(pixel) + 0.5f;
    const float2 ndc = float2(middle.x / size.x * 2.0f - 1.0f, 1.0f - middle.y / size.y * 2.0f);
    const float3 viewRay = float3(ndc.x * aspect * tanHalf, ndc.y * tanHalf, -1.0f);
    // (The sky lies further than anything, JFG_PICTURE_NOTHING: far enough that the camera's own movement hardly shifts it.)
    const float3 view = viewRay * now.a;
    const float3 world = f.viewToWorld[0].xyz * view.x + f.viewToWorld[1].xyz * view.y + f.viewToWorld[2].xyz * view.z + f.viewToWorld[3].xyz;
    const float3 previousView = f.taaPrev[0].xyz * world.x + f.taaPrev[1].xyz * world.y + f.taaPrev[2].xyz * world.z + f.taaPrev[3].xyz;

    if ((previousView.z > -1e-3f) && !ownMotion) {
        return float4(now.rgb, 1.0f);
    }

    const float previousTanHalf = f.taa2.x;
    const float2 previousNdc = float2(previousView.x / (-previousView.z * aspect * previousTanHalf), previousView.y / (-previousView.z * previousTanHalf));
    const float2 previousUv = ownMotion ? (middle / size + motion.xy) : float2(previousNdc.x * 0.5f + 0.5f, 0.5f - previousNdc.y * 0.5f);
    if (any(previousUv < 0.0f) || any(previousUv > 1.0f)) {
        return float4(now.rgb, 1.0f); // it wasn't in the picture
    }

    // The history, kept within what's around the pixel now (clipped towards the mean, so it keeps its hue): a tighter box the
    // faster the picture moves, as what was resampled from farther away is softer (turning fast, the blur stayed).
    const float moved = length((previousUv - (float2(pixel) + 0.5f) / size) * size);
    const float spread = lerp(1.25f, 0.75f, saturate(moved / 8.0f));
    const float3 boxLo = max(lo, m1 - sigma * spread);
    const float3 boxHi = min(hi, m1 + sigma * spread);
    const float3 history = taaToYCoCg(taaSqueeze(taaHistoryAt(previousUv, size)));
    const float3 halfBox = max((boxHi - boxLo) * 0.5f, 1e-5f);
    const float3 boxMiddle = (boxHi + boxLo) * 0.5f;
    const float3 offset = (history - boxMiddle) / halfBox;
    const float outside = max(abs(offset.x), max(abs(offset.y), abs(offset.z)));
    const float3 clipped = (outside > 1.0f) ? (boxMiddle + (history - boxMiddle) / outside) : history;

    // Moving fast, less of the past: it was drawn from farther away and resampling blurs it (0.025 a pixel moved left turning
    // soft; 0.04 follows sooner).
    const float amount = saturate(f.taa2.y + moved * 0.04f);
    const float3 current = taaToYCoCg(taaSqueeze(taaFloor(now.rgb)));
    const float3 blended = lerp(clipped, current, amount);
    if (f.hifi12.y == 41.0f) {
        return float4(saturate(moved), ownMotion ? 1.0f : 0.0f, (outside > 1.0f) ? 0.5f : 0.0f, 1.0f);
    }

    return float4(taaUnsqueeze(taaFloor(saturate(taaFromYCoCg(blended)) + min(taaFromYCoCg(blended), 0.0f))), 1.0f);
}
#endif
