//
// RT64 - JFG PORT: High Fidelity's grass and flowers (FramebufferRenderer::addFramebuffer scatters them on a world grid,
// submitRasterScene draws them right before the effects). No vertex buffers: the vertex number says which blade and
// which corner, and the blade comes from jfgGrass (three float4: root and height; colour and seed; push away from what stands there).
//
// Parameters (RasterParams): padding.x = aspect, padding.z = tan(half the vertical field of view) as floats,
// padding.y = the view's height in pixels (low 16 bits) and samples a pixel (high 16), screenScale.xy = near, far,
// screenOffset.xy = the viewport's depth scale and offset.
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
StructuredBuffer<float4> jfgGrass : register(t81, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0);
StructuredBuffer<float4> jfgFog : register(t83, space0);

#include "JfgSky.hlsli"
#include "JfgAir.hlsli"

#ifdef JFG_RAY_QUERY
RaytracingAccelerationStructure jfgScene : register(t74, space0);
#endif

#define BLADE_VERTICES 15

#ifdef GRASS_VS
// Corners along the blade: (side -1 to 1, height 0 to 1); three segments and a tip.
static const float2 Corners[BLADE_VERTICES] = {
    float2(-1, 0), float2(1, 0), float2(-0.8f, 0.4f), float2(1, 0), float2(0.8f, 0.4f), float2(-0.8f, 0.4f),
    float2(-0.8f, 0.4f), float2(0.8f, 0.4f), float2(-0.5f, 0.75f), float2(0.8f, 0.4f), float2(0.5f, 0.75f), float2(-0.5f, 0.75f),
    float2(-0.5f, 0.75f), float2(0.5f, 0.75f), float2(0.0f, 1.0f)
};

void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION, out float3 oColor : COLOR0, out float3 oWorld : TEXCOORD0,
    out float3 oRoot : TEXCOORD1, out float3 oNormal : TEXCOORD2, out float oAlong : TEXCOORD3, out float oCover : TEXCOORD4) {
    const JfgFrame f = jfgFrame[0];
    const float4 a = jfgGrass[(id / BLADE_VERTICES) * 3];
    const float4 b = jfgGrass[(id / BLADE_VERTICES) * 3 + 1];
    const float3 push = jfgGrass[(id / BLADE_VERTICES) * 3 + 2].xyz;
    const float2 corner = Corners[id % BLADE_VERTICES];
    const float seed = b.w;
    // Blades at the lens shrink away rather than fill the view.
    const float height = a.w * saturate((distance(a.xyz, f.camera.xyz) - 10.0f) / 30.0f);
    const float angle = seed * 6.2831853f * 7.0f;
    const float3 side = float3(cos(angle), 0.0f, sin(angle));
    const float3 facing = float3(-side.z, 0.0f, side.x);
    // The lean each blade grows with, and the wind: gusts as bands rolling along its direction.
    const float2 wind = f.hifi5.xy;
    const float gust = sin(dot(a.xz, wind) * 0.006f - f.hifi4.x * 1.3f) * 0.5f + 0.5f;
    const float flutter = sin(f.hifi4.x * 3.1f + seed * 40.0f) * 0.12f;
    const float windAmount = saturate(f.hifi4.w / 120.0f) * (gust * gust * 0.8f + 0.1f) + flutter * saturate(f.hifi4.w / 60.0f);
    const float bend = corner.y * corner.y * height;
    const float3 lean = facing * (0.25f + 0.3f * frac(seed * 13.0f)) * bend + float3(wind.x, 0.0f, wind.y) * windAmount * bend;
    // Bent over by what stands there, keeping about its length: the tip goes out and down, the root stays.
    const float pushed = length(push);
    const float3 bentOver = push * height * 1.3f * corner.y * (0.4f + 0.6f * corner.y);
    const float aspect = asfloat(gConstants.padding.x);
    const float tanHalf = asfloat(gConstants.padding.z);
    // How wide the blade is: with several samples a pixel, never under about a pixel and a half on screen, and what it
    // was widened by it gives back in coverage (alpha to coverage), so a far blade is a faint, steady line rather than
    // one that flickers in and out between pixels. Without, it widens with distance instead (thicker, but steady).
    const float halfWidth = clamp(height * 0.045f, 0.35f, 0.9f);
    const float samples = float(gConstants.padding.y >> 16);
    const float viewHeight = float(gConstants.padding.y & 0xFFFF);
    const float3 rootView = f.worldToView[0].xyz * a.x + f.worldToView[1].xyz * a.y + f.worldToView[2].xyz * a.z + f.worldToView[3].xyz;
    const float pixelsPerUnit = viewHeight * 0.5f / (max(-rootView.z, 1.0f) * tanHalf);
    float widen = 1.0f + saturate(distance(a.xyz, f.camera.xyz) / 900.0f) * 2.0f;
    float cover = 1.0f;
    if ((samples > 1.5f) && (viewHeight > 0.0f)) {
        widen = max(0.75f / max(halfWidth * pixelsPerUnit, 1e-4f), 1.0f);
        cover = 1.0f / widen;
    }
    const float3 world = a.xyz + float3(0.0f, corner.y * height * (1.0f - 0.7f * saturate(pushed * 1.6f)), 0.0f) + bentOver + lean + side * corner.x * halfWidth * widen;
    const float3 v = f.worldToView[0].xyz * world.x + f.worldToView[1].xyz * world.y + f.worldToView[2].xyz * world.z + f.worldToView[3].xyz;
    const float n = gConstants.screenScale.x;
    const float fr = gConstants.screenScale.y;
    // A true clip position: a blade's corner behind the camera must be clipped, or it stretches over the whole screen.
    const float zv = -v.z;
    // Depth as the scene's draws have it: z / w x the viewport's depth scale + its offset (screenOffset.xy; 511 / 1024 each
    // in this game, not a half: with a half this was tested against the scene as if it were further off than it is).
    const float depthScale = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.x : 0.5f;
    const float depthOffset = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.y : 0.5f;
    const float zClip = (((fr + n) * zv - 2.0f * n * fr) / (fr - n)) * depthScale + zv * depthOffset;
    oPosition = float4(v.x / (aspect * tanHalf), v.y / tanHalf, zClip, zv);
    oColor = b.rgb;
    oWorld = world;
    oRoot = a.xyz;
    oNormal = normalize(facing + float3(0.0f, 0.6f, 0.0f));
    oAlong = corner.y;
    oCover = cover;
}
#else
float rootLit(float3 root, JfgFrame f) {
#ifdef JFG_RAY_QUERY
    if (f.characters.z > 0.5f) {
        RayDesc ray;
        ray.Origin = root + float3(0.0f, 6.0f, 0.0f);
        ray.Direction = f.sunDir.xyz;
        ray.TMin = 0.5f;
        ray.TMax = 2500.0f;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
        query.Proceed();
        return (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0f : 1.0f;
    }
#endif
    return 1.0f;
}

float4 PSMain(in float4 pos : SV_POSITION, in float3 color : COLOR0, in float3 world : TEXCOORD0, in nointerpolation float3 root : TEXCOORD1,
    in float3 normal : TEXCOORD2, in float along : TEXCOORD3, in float cover : TEXCOORD4, in bool front : SV_IsFrontFace) : SV_TARGET {
    const JfgFrame f = jfgFrame[0];
    const float3 n = normalize(front ? normal : -normal);
    const float3 toCamera = normalize(f.camera.xyz - world);
    const float lit = (f.sunDir.w > 0.5f) ? (rootLit(root, f) * jfgCloudLit(world, f)) : 0.0f;
    const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
    const float3 albedo = color * lerp(0.45f, 1.25f, along);
    const float diffuse = saturate(dot(n, f.sunDir.xyz)) * 0.7f + 0.3f;
    // Backlit blades glow: light through the leaf towards the camera.
    const float through = pow(saturate(dot(-toCamera, f.sunDir.xyz)), 3.0f) * 1.4f * along;
    const float3 sky = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y * lerp(0.35f, 1.0f, along);
    const float3 result = albedo * (sunHue * f.hifi.x * lit * (diffuse + through) * 0.55f + sky);
    // The air between it and the camera (drawn after the air went over the rest of the scene).
    uint airWidth, airHeight;
    jfgWaterPicture.GetDimensions(airWidth, airHeight);
    const float4 air = jfgAirAt(pos.xy, float2(airWidth, airHeight), pos.w, f);
    return float4(result * air.a + air.rgb, cover); // the alpha only says how much of the pixel it covers
}
#endif
