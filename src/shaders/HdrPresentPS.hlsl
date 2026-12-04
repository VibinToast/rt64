//
// RT64 - JFG PORT: HDR output (scRGB: linear light, BT.709 primaries, 1.0 = 80 nits). The present queue draws the game's
// picture (gScene: the VI's output, sRGB-encoded with paper white at 1.0 and High Fidelity's highlights above it) and the
// UI (gUi: drawn over transparent black, which leaves what drawing it straight over the picture would add: rgb, and how
// much of the picture still shows: 1 - a) apart; this puts them together as an SDR swap chain would have, then turns
// that into light at the paper white's brightness, no brighter than the display's peak.
//

struct HdrPresentCB {
    float paperWhite; // nits
    float peak;       // nits
    float padding0;
    float padding1;
};

[[vk::push_constant]] ConstantBuffer<HdrPresentCB> gConstants : register(b0);
Texture2D<float4> gScene : register(t1);
Texture2D<float4> gUi : register(t2);

// sRGB's curve, carried on past 1 for the highlights.
float3 srgbToLinear(float3 c) {
    c = max(c, 0.0f);
    return lerp(c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f), step(0.04045f, c));
}

float4 PSMain(in float4 pos : SV_Position, in float2 uv : TEXCOORD0) : SV_TARGET {
    const int3 p = int3(int2(pos.xy), 0);
    const float3 scene = max(gScene.Load(p).rgb, 0.0f);
    const float4 ui = gUi.Load(p);
    const float3 c = ui.rgb + scene * (1.0f - ui.a);
    const float3 nits = min(srgbToLinear(c) * gConstants.paperWhite, gConstants.peak);
    return float4(nits / 80.0f, 1.0f);
}
