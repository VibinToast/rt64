//
// RT64 - JFG PORT: reading High Fidelity's air (the fog grid JfgFogCS.hlsl fills; JfgFrame.hifi15-18). The includer declares
// StructuredBuffer<float4> jfgFog (t83). jfgAirAt gives, for a pixel and a distance along the view, the light the air adds on
// the way (rgb) and how much of what's there gets through (a); (0, 0, 0, 1) when there is no air.
// The horizon blend (JfgFrame.horizon) goes on top: far off, what's there fades into the sky just over it in that direction (the
// sky probe, t89, HifiSkyPS's sky as drawn), so the land and the sea meet the sky without a hard line.
//

#ifndef JFG_SKY_PROBE_DECLARED
#define JFG_SKY_PROBE_DECLARED
Texture2D<float4> jfgSkyProbe : register(t89, space0);
#endif

#define AIR_NEAR 15.0f
#define AIR_WIDTH 160
#define AIR_HEIGHT 90
#define AIR_DEPTH 64

float4 jfgAirCell(int x, int y, float slice) {
    const uint column = uint(clamp(y, 0, AIR_HEIGHT - 1)) * AIR_WIDTH + uint(clamp(x, 0, AIR_WIDTH - 1));
    const float z0 = floor(slice);
    const float w = slice - z0;
    const float4 a = (z0 < 0.0f) ? float4(0.0f, 0.0f, 0.0f, 1.0f) : jfgFog[column * AIR_DEPTH + uint(min(z0, float(AIR_DEPTH - 1)))];
    const float4 b = jfgFog[column * AIR_DEPTH + uint(clamp(z0 + 1.0f, 0.0f, float(AIR_DEPTH - 1)))];
    return lerp(a, b, w);
}

bool jfgAirOn(JfgFrame f) {
    return (f.hifi15.x > 0.5f) && (f.hifi18.w > 0.5f);
}

// The sky as drawn in a direction (the probe: longitude across, latitude down), its texel loaded (no sampler here).
float3 jfgAirSkyAt(float3 dir) {
    uint pw, ph;
    jfgSkyProbe.GetDimensions(pw, ph);
    const float2 uv = float2(atan2(dir.x, dir.z) / 6.2831853f + 0.5f, 0.5f - asin(clamp(dir.y, -1.0f, 1.0f)) / 3.1415927f);
    return jfgSkyProbe.Load(int3(clamp(int2(uv * float2(pw, ph)), int2(0, 0), int2(pw, ph) - 1), 0)).rgb;
}

float4 jfgAirAt(float2 pixel, float2 size, float distanceAlong, JfgFrame f) {
    float4 air = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (jfgAirOn(f)) {
        const float farDistance = max(f.hifi17.y, AIR_NEAR * 2.0f);
        const float d = clamp(distanceAlong, AIR_NEAR, farDistance);
        // Each cell keeps the light and what's left at its far end.
        const float slice = log(d / AIR_NEAR) / log(farDistance / AIR_NEAR) * float(AIR_DEPTH) - 1.0f;
        const float2 grid = pixel / size * float2(AIR_WIDTH, AIR_HEIGHT) - 0.5f;
        const int2 g0 = int2(floor(grid));
        const float2 w = grid - float2(g0);
        air = lerp(lerp(jfgAirCell(g0.x, g0.y, slice), jfgAirCell(g0.x + 1, g0.y, slice), w.x),
            lerp(jfgAirCell(g0.x, g0.y + 1, slice), jfgAirCell(g0.x + 1, g0.y + 1, slice), w.x), w.y);
    }

    // The horizon blend: only on what's drawn (nothing drawn is the sky itself), with the sky probe holding this view's sky.
    if ((f.horizon.w > 0.5f) && (f.skyGlow.w > 0.5f) && (distanceAlong < 50000.0f) && (f.reflect.z > 0.0f)) {
        const float amount = f.horizon.x * smoothstep(f.horizon.y, max(f.horizon.z, f.horizon.y + 1.0f), distanceAlong);
        if (amount > 0.001f) {
            const float2 ndc = float2(pixel.x / size.x * 2.0f - 1.0f, 1.0f - pixel.y / size.y * 2.0f);
            const float3 viewRay = float3(ndc.x * (size.x / size.y) * f.reflect.z, ndc.y * f.reflect.z, -1.0f);
            const float3 dir = normalize(f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z);
            // The sky a little over the horizon in this direction: what the far land and sea melt into.
            const float3 sky = jfgAirSkyAt(normalize(float3(dir.x, max(dir.y, 0.03f), dir.z)));
            air.rgb = lerp(air.rgb, sky, amount);
            air.a *= 1.0f - amount;
        }
    }

    return air;
}
