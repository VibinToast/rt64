//
// RT64 - JFG PORT: High Fidelity's clouds, shared by the sky (HifiSkyPS.hlsl) and what they shade (RasterPS, JfgProbeCS).
// Needs JfgFrame. World units; hifi4: x = time (seconds), y = coverage (0-1), z = layer thickness, w = wind speed;
// hifi5: xy = wind direction, z = modern sky on (1), w = how dark cloud shadows are (0-1).
//

#pragma once

float jfgHash2(float2 p) {
    float3 q = frac(float3(p.xyx) * 0.1031f);
    q += dot(q, q.yzx + 33.33f);
    return frac((q.x + q.y) * q.z);
}

float jfgHash3(float3 p) {
    p = frac(p * 0.1031f);
    p += dot(p, p.zyx + 31.32f);
    return frac((p.x + p.y) * p.z);
}

float jfgNoise2(float2 p) {
    const float2 i = floor(p);
    float2 f = p - i;
    f = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(jfgHash2(i), jfgHash2(i + float2(1.0f, 0.0f)), f.x), lerp(jfgHash2(i + float2(0.0f, 1.0f)), jfgHash2(i + float2(1.0f, 1.0f)), f.x), f.y);
}

float jfgNoise3(float3 p) {
    const float3 i = floor(p);
    float3 f = p - i;
    f = f * f * (3.0f - 2.0f * f);
    return lerp(
        lerp(lerp(jfgHash3(i), jfgHash3(i + float3(1, 0, 0)), f.x), lerp(jfgHash3(i + float3(0, 1, 0)), jfgHash3(i + float3(1, 1, 0)), f.x), f.y),
        lerp(lerp(jfgHash3(i + float3(0, 0, 1)), jfgHash3(i + float3(1, 0, 1)), f.x), lerp(jfgHash3(i + float3(0, 1, 1)), jfgHash3(i + float3(1, 1, 1)), f.x), f.y), f.z);
}

// How much cloud the sky has over (x, z), 0-1: big shapes drifting with the wind.
float jfgCloudWeather(float2 xz, JfgFrame f) {
    const float2 p = (xz - f.hifi5.xy * f.hifi4.w * f.hifi4.x) / (7000.0f * f.hifi6.w);
    const float n = jfgNoise2(p) * 0.65f + jfgNoise2(p * 2.3f + 17.0f) * 0.25f + jfgNoise2(p * 5.1f + 41.0f) * 0.10f;
    const float c = f.hifi4.y;
    return smoothstep(1.0f - c - 0.12f, 1.0f - c + 0.18f, n + (c - 0.5f) * 0.2f);
}

// How much of the sun gets through the clouds to p (1 = all).
float jfgCloudLit(float3 p, JfgFrame f) {
    if ((f.hifi5.z < 0.5f) || (f.hifi5.w <= 0.0f) || (f.hifi4.y <= 0.0f) || (f.sunDir.y < 0.03f)) {
        return 1.0f;
    }

    const float t = (f.hifi6.z + f.hifi4.z * 0.5f - p.y) / f.sunDir.y;
    // A full overcast leaves next to no direct sun, whatever the setting.
    const float darkness = lerp(f.hifi5.w, 0.93f, smoothstep(0.7f, 1.0f, f.hifi4.y));
    return 1.0f - darkness * smoothstep(0.5f - f.hifi7.w, 0.5f + f.hifi7.w, jfgCloudWeather(p.xz + f.sunDir.xz * t, f));
}
