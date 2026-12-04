//
// RT64 - JFG PORT: High Fidelity's water: its noise and its waves, for whatever draws the water (RasterPS's jfgHifiWater from
// above, HifiUnder.hlsl from below). The including shader declares JfgFrame (shared/rt64_jfg_light.h) first.
//

// A lattice point's random number (0-1), in whole-number arithmetic. The sine hash this replaced gave one corner a
// different number from each of the cells around it wherever their sums were rounded differently, so the height jumped
// along the cells' straight edges and the slope across each jump drew a one-pixel line over the water.
float jfgWaterHash(int2 c) {
    uint h = uint(c.x) * 0x27D4EB2DU + uint(c.y) * 0x165667B1U;
    h ^= h >> 15;
    h *= 0x2C1B3C6DU;
    h ^= h >> 12;
    h *= 0x297A2D39U;
    h ^= h >> 15;
    return float(h & 0xFFFFFFU) / 16777216.0f;
}

// Smooth noise (x, 0-1) and its slope (yz): lattice values blended by a curve whose slope and curvature both run on
// smoothly over the cells' edges, so a surface built from it has no creases either.
float3 jfgWaterNoiseD(float2 p) {
    const float2 cell = floor(p);
    const int2 i = int2(cell);
    const float2 t = p - cell;
    const float2 u = t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    const float2 du = 30.0f * t * t * (t * (t - 2.0f) + 1.0f);
    const float a = jfgWaterHash(i);
    const float b = jfgWaterHash(i + int2(1, 0));
    const float c = jfgWaterHash(i + int2(0, 1));
    const float d = jfgWaterHash(i + int2(1, 1));
    return float3(lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y), du.x * lerp(b - a, d - c, u.y), du.y * lerp(c - a, d - b, u.x));
}

float jfgWaterNoise(float2 p) {
    return jfgWaterNoiseD(p).x;
}

// One train of waves: noise stretched along its crests, which lie across the way it travels (dir), moving that way.
// Height (x, 0-1) and slope over the world's x and z (yz).
float3 jfgWaterTrain(float2 xz, float2 dir, float span, float travelled) {
    const float2 across = float2(-dir.y, dir.x);
    const float Stretch = 2.4f;
    const float3 n = jfgWaterNoiseD(float2(dot(xz, dir) / span - travelled, dot(xz, across) / (span * Stretch)));
    return float3(n.x, dir * (n.y / span) + across * (n.z / (span * Stretch)));
}

// The surface's height (x, world units) and slope (yz) at xz: three trains moving with the wind, each turned from the last
// so they cross. Each fades out once a pixel covers more of the water than about half its length (footprint, world
// units), where it would only shimmer.
float3 jfgWaterWaves(float2 xz, float footprint, JfgFrame f) {
    const float t = f.hifi4.x * f.hifi9.z * (0.5f + saturate(f.hifi4.w / 120.0f));
    const float2 w = (dot(f.hifi5.xy, f.hifi5.xy) > 1e-4f) ? normalize(f.hifi5.xy) : float2(1.0f, 0.0f);
    const float2 w2 = float2(w.x * 0.8f - w.y * 0.6f, w.x * 0.6f + w.y * 0.8f);
    const float2 w3 = float2(w.x * 0.5f + w.y * 0.87f, -w.x * 0.87f + w.y * 0.5f);
    const float3 fade = 1.0f - smoothstep(float3(22.0f, 8.0f, 3.0f), float3(55.0f, 20.0f, 8.0f), footprint.xxx);
    return jfgWaterTrain(xz, w, 90.0f, t * 0.16f) * 2.2f * fade.x +
        jfgWaterTrain(xz, w2, 34.0f, t * 0.34f) * 0.9f * fade.y +
        jfgWaterTrain(xz, w3, 13.0f, t * 0.7f) * 0.32f * fade.z;
}
