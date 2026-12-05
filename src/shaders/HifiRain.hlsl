//
// RT64 - JFG PORT: High Fidelity's rain (submitRasterScene, with the fire after the grass): streaks falling around the camera
// and splashes where drops land, from the weather the port sends (JfgFrame.hifi19-20: the game's rain or this level's own). No
// vertex buffers: the vertex number says which drop or splash and which corner. Additive (alpha 0), tested against the depth
// without writing it. The ray-traced variant (JFG_RAY_QUERY) leaves out what falls under a roof, canopy or overhang.
//
// Drops sit on a grid in the world, so they don't swim as the camera moves: each falls through a box around the camera and
// comes back at the top. Splashes take a random pixel of the scene's copy (t82, its distance in alpha) each moment, so they
// land on whatever is there, and only on what faces up.
//
// Parameters (RasterParams): padding.x = aspect, padding.z = tan(half the vertical field of view) as floats,
// screenScale.xy = near, far, screenOffset.xy = the viewport's depth scale and offset.
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0);
StructuredBuffer<float4> jfgFog : register(t83, space0);

#ifdef JFG_RAY_QUERY
RaytracingAccelerationStructure jfgScene : register(t74, space0);
#endif

#include "JfgAir.hlsli"

#define RAIN_DROPS 8000
#define RAIN_SPLASHES 1200
#define RAIN_BOX 900.0f
#define RAIN_SPEED 420.0f

float rainHash(float n) {
    return frac(sin(n * 12.9898f + 1.618f) * 43758.5453f);
}

#ifdef RAIN_VS
float3 rainView(float3 world, JfgFrame f) {
    return f.worldToView[0].xyz * world.x + f.worldToView[1].xyz * world.y + f.worldToView[2].xyz * world.z + f.worldToView[3].xyz;
}

void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION, out float4 oColor : COLOR0, out float2 oUV : TEXCOORD0,
    out nointerpolation float4 oWorld : TEXCOORD1) {
    const JfgFrame f = jfgFrame[0];
    const uint quad = id / 6;
    const float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, -1), float2(1, 1), float2(-1, 1) };
    const float2 corner = corners[id % 6];
    const float t = f.hifi4.x;
    const float density = f.hifi19.x;
    const float3 camera = f.viewToWorld[3].xyz; // the eye of the view drawn (f.camera can be elsewhere)
    const float3 wind = float3(f.hifi20.x, 0.0f, f.hifi20.y);
    float3 world = 0.0f;
    float4 color = 0.0f;
    float4 info = 0.0f; // xyz = where it is (for the cover test), w = 0 drop, 1 splash
    bool shown = false;
    if (quad < RAIN_DROPS) {
        const float n = float(quad);
        if (rainHash(n * 1.37f) < saturate(density * f.hifi20.z)) {
            // A place on the world grid around the camera and how far through its fall it is.
            const float hx = rainHash(n * 3.1f), hz = rainHash(n * 5.7f), hy = rainHash(n * 7.3f);
            const float speed = RAIN_SPEED * (0.85f + 0.3f * rainHash(n * 9.1f));
            const float fall = frac(hy + t * speed / RAIN_BOX);
            const float3 drift = wind * (fall * RAIN_BOX / speed);
            float3 p;
            p.x = camera.x + (frac(hx - camera.x / RAIN_BOX) - 0.5f) * RAIN_BOX;
            p.z = camera.z + (frac(hz - camera.z / RAIN_BOX) - 0.5f) * RAIN_BOX;
            p.y = camera.y + RAIN_BOX * 0.45f - fall * RAIN_BOX;
            p += drift;
            // A thin streak along its fall, as long as it moves in about a frame, facing the camera.
            const float3 along = normalize(float3(wind.x, -speed, wind.z));
            const float3 toCamera = normalize(camera - p);
            const float3 side = normalize(cross(along, toCamera));
            const float distanceHere = length(camera - p);
            const float width = 0.22f + distanceHere * 0.0012f; // at least about a pixel wide further off
            world = p + side * corner.x * width + along * corner.y * 7.0f;
            if (f.hifi12.y == 30.0f) { // JFG_HIFI_WATER_DEBUG=30: the drops wide and red, to see where they are
                world = p + side * corner.x * 4.0f + along * corner.y * 12.0f;
            }
            // Lit by the sky and the sun, brighter in a flash; fainter close up so they don't blur the view.
            const float3 sky = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
            const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
            const float near = saturate((distanceHere - 20.0f) / 60.0f);
            color = float4((sky * 0.6f + sunHue * f.hifi.x * 0.05f * f.sunDir.w + f.hifi19.z * 1.5f) * 1.2f * near, 0.0f);
            if (f.hifi12.y == 30.0f) {
                color = float4(4.0f, 0.0f, 0.0f, 0.0f);
            }

            info = float4(p, 0.0f);
            shown = true;
        }
    }
    else if (quad < RAIN_DROPS + RAIN_SPLASHES) {
        const float n = float(quad - RAIN_DROPS);
        // Each splash lives a fifth of a second, at a new random place each time.
        const float life = 0.2f;
        const float cycle = t / life + rainHash(n * 2.3f);
        const float phase = frac(cycle);
        const float c = floor(cycle) * 17.13f + n;
        if ((f.hifi12.w > 0.5f) && (rainHash(c * 0.71f) < saturate(density * f.hifi20.z))) {
            uint width, height;
            jfgWaterPicture.GetDimensions(width, height);
            const float2 uv = float2(rainHash(c * 1.9f), 0.25f + 0.75f * rainHash(c * 2.7f)); // the lower part of the view: the ground
            const int2 pixel = int2(uv * float2(width, height));
            const float d = jfgWaterPicture.Load(int3(pixel, 0)).a;
            const float aspect = asfloat(gConstants.padding.x);
            const float tanHalf = asfloat(gConstants.padding.z);
            const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
            const float3 viewRay = float3(ndc.x * aspect * tanHalf, ndc.y * tanHalf, -1.0f);
            const float3 worldRay = f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z;
            const float3 p = f.viewToWorld[3].xyz + worldRay * d;
            // Only on what faces up: the distance a few pixels below and to the side.
            const float dDown = jfgWaterPicture.Load(int3(min(pixel + int2(0, 4), int2(width, height) - 1), 0)).a;
            const float dSide = jfgWaterPicture.Load(int3(min(pixel + int2(4, 0), int2(width, height) - 1), 0)).a;
            const float3 pDown = f.viewToWorld[3].xyz + (worldRay + (f.viewToWorld[1].xyz * (-8.0f / float(height)) * tanHalf)) * dDown;
            const float3 pSide = f.viewToWorld[3].xyz + (worldRay + (f.viewToWorld[0].xyz * (8.0f / float(height)) * tanHalf)) * dSide;
            const float3 normal = normalize(cross(pSide - p, pDown - p));
            if ((d < 1500.0f) && (abs(normal.y) > 0.8f)) {
                const float3 toCamera = normalize(camera - p);
                const float3 side = normalize(cross(float3(0.0f, 1.0f, 0.0f), toCamera));
                const float size = 1.2f + 2.5f * phase;
                world = p + side * corner.x * size + float3(0.0f, 1.0f, 0.0f) * (corner.y * 0.5f + 0.5f) * size * 1.4f;
                const float3 sky = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
                color = float4((sky * 0.8f + f.hifi19.z * 1.5f) * (1.0f - phase) * 0.6f, 0.0f);
                info = float4(p, 1.0f);
                shown = true;
            }
        }
    }

    const float3 v = rainView(world, f);
    const float aspect = asfloat(gConstants.padding.x);
    const float tanHalf = asfloat(gConstants.padding.z);
    const float nearZ = gConstants.screenScale.x;
    const float farZ = gConstants.screenScale.y;
    const float zv = -v.z;
    // Depth as the scene's draws have it: z / w x the viewport's depth scale + its offset (screenOffset.xy; 511 / 1024 each
    // in this game, not a half: with a half this was tested against the scene as if it were further off than it is).
    const float depthScale = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.x : 0.5f;
    const float depthOffset = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.y : 0.5f;
    const float zClip = (((farZ + nearZ) * zv - 2.0f * nearZ * farZ) / (farZ - nearZ)) * depthScale + zv * depthOffset;
    oPosition = shown ? float4(v.x / (aspect * tanHalf), v.y / tanHalf, zClip, zv) : float4(0.0f, 0.0f, -1.0f, 1.0f);
    oColor = color;
    oUV = corner;
    oWorld = info;
}
#else
float4 PSMain(in float4 pos : SV_POSITION, in float4 color : COLOR0, in float2 uv : TEXCOORD0, in nointerpolation float4 info : TEXCOORD1) : SV_TARGET {
    const JfgFrame f = jfgFrame[0];
    float shape;
    if (info.w < 0.5f) {
        shape = saturate(1.0f - abs(uv.x)) * saturate(1.0f - uv.y * uv.y); // a streak, soft at its ends
    }
    else {
        const float r = length(float2(uv.x, uv.y * 0.5f + 0.5f));
        shape = saturate(1.0f - abs(r - 0.7f) * 4.0f); // a crown
    }

    if (shape <= 0.0f) {
        discard;
    }

#ifdef JFG_RAY_QUERY
    // Not under a roof, canopy or overhang: a ray up from where it is.
    if (f.hifi12.z > 0.5f) {
        RayDesc ray;
        ray.Origin = info.xyz + float3(0.0f, 2.0f, 0.0f);
        ray.Direction = float3(0.0f, 1.0f, 0.0f);
        ray.TMin = 0.5f;
        ray.TMax = 1500.0f; // level 47 has stray polygons about 3000 units up
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
        query.Proceed();
        if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            discard;
        }
    }
#endif

    uint width, height;
    jfgWaterPicture.GetDimensions(width, height);
    const float4 air = jfgAirAt(pos.xy, float2(width, height), pos.w, f);
    return float4(color.rgb * shape * air.a, 0.0f);
}
#endif
