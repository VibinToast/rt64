//
// RT64 - JFG PORT: reading High Fidelity's air (the fog grid JfgFogCS.hlsl fills; JfgFrame.hifi15-18). The includer declares
// StructuredBuffer<float4> jfgFog (t83). jfgAirAt gives, for a pixel and a distance along the view, the light the air adds on
// the way (rgb) and how much of what's there gets through (a); (0, 0, 0, 1) when there is no air.
//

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

float4 jfgAirAt(float2 pixel, float2 size, float distanceAlong, JfgFrame f) {
    if (!jfgAirOn(f)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    const float farDistance = max(f.hifi17.y, AIR_NEAR * 2.0f);
    const float d = clamp(distanceAlong, AIR_NEAR, farDistance);
    // Each cell keeps the light and what's left at its far end.
    const float slice = log(d / AIR_NEAR) / log(farDistance / AIR_NEAR) * float(AIR_DEPTH) - 1.0f;
    const float2 grid = pixel / size * float2(AIR_WIDTH, AIR_HEIGHT) - 0.5f;
    const int2 g0 = int2(floor(grid));
    const float2 w = grid - float2(g0);
    return lerp(lerp(jfgAirCell(g0.x, g0.y, slice), jfgAirCell(g0.x + 1, g0.y, slice), w.x),
        lerp(jfgAirCell(g0.x, g0.y + 1, slice), jfgAirCell(g0.x + 1, g0.y + 1, slice), w.x), w.y);
}
