//
// RT64 - JFG PORT: High Fidelity's air over the solid scene (submitRasterScene, at the SSAO marker, right after the scene's
// copy is taken). A full-screen triangle; each pixel reads the fog grid (JfgFogCS.hlsl, t83) at its distance (the copy, t82:
// alpha) and gives the light the air adds plus how much of what's behind gets through, blended ONE, SRC_ALPHA. What is
// drawn after it (see-through draws with RASTER_JFG_AIR, the grass, the fire) takes its own air at its own distance.
//
// Parameters (RasterParams): padding.x = aspect (as a float).
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0);
StructuredBuffer<float4> jfgFog : register(t83, space0);

#include "JfgAir.hlsli"

#ifdef AIR_VS
void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION) {
    const float2 corner = float2((id << 1) & 2, id & 2);
    oPosition = float4(corner * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
}
#else
float4 PSMain(in float4 pos : SV_POSITION) : SV_TARGET {
    const JfgFrame f = jfgFrame[0];
    if (!jfgAirOn(f) || (f.hifi12.w < 0.5f)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    uint width, height;
    jfgWaterPicture.GetDimensions(width, height);
    const int2 pixel = clamp(int2(pos.xy), int2(0, 0), int2(width, height) - 1);
    const float distanceAlong = jfgWaterPicture.Load(int3(pixel, 0)).a;
    // A sky shown as painted (HifiSkyPS) is what the screen shows: no air over it (only over what is drawn).
    if ((f.skyLayers[24].x > 0.5f) && (distanceAlong > JFG_PICTURE_NOTHING * 0.8f)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    const float4 air = jfgAirAt(float2(pixel) + 0.5f, float2(width, height), distanceAlong, f);
    if ((f.hifi18.z == 1.0f) || (f.hifi18.z == 3.0f) || (f.hifi18.z == 4.0f)) { // JFG_HIFI_AIR_DEBUG=1: only the light the air adds (3: the sun's part, from JfgFogCS)
        return float4(air.rgb, 0.0f);
    }
    else if (f.hifi18.z == 2.0f) { // 2: how much of the view gets through (white: all)
        return float4(air.aaa, 0.0f);
    }

    // A little dither against banding in the dark.
    const float dither = (frac(sin(dot(float2(pixel), float2(12.9898f, 78.233f))) * 43758.5453f) - 0.5f) / 512.0f;
    return float4(max(air.rgb + dither * air.rgb, 0.0f), saturate(air.a));
}
#endif
