//
// RT64 - JFG PORT: High Fidelity's rain (submitRasterScene, with the fire after the grass): streaks falling around the camera
// and ripples where drops land, from the weather the port sends (JfgFrame.hifi19-20: the game's rain or this level's own). No
// vertex buffers: the vertex number says which drop or ripple and which corner. Premultiplied (ONE, INV_SRC_ALPHA): a drop lets
// part of what's behind it through and adds the light it catches. Tested against the depth without writing it. The ray-traced
// variant (JFG_RAY_QUERY) leaves out what falls under a roof, canopy or overhang. (The game's own rain, dashes drawn on the
// finished picture, is left out while this one is on: jfg_cpu_layer.cpp.)
//
// Everything stays where it is in the world as the camera moves. Each drop falls along its own slanted line through the world
// (down at its speed, across with the wind), and a box of the world around the camera, wrapped, holds them: so they neither
// swim nor rise and sink with the camera. Each ripple takes a new place on the ground each time it starts (a world spot near
// the camera, its height found by walking down that spot's vertical line through the scene's copy, t82, its distance along
// the view in alpha) and keeps it while it spreads; only on what faces up.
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
ByteAddressBuffer jfgCutTiles : register(t78, space0); // each scene triangle's tile; bit 30: a see-through surface of the level

// The first solid thing from a point along a straight up or down ray within tMax: 0 nothing, 1 something of the level, 2 an
// object, with how far (t). See-through surfaces (water, mist) are passed through.
uint rainRay(float3 origin, float dirY, float tMax, JfgFrame f, out float t) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = float3(0.0f, dirY, 0.0f);
    ray.TMin = 0.5f;
    ray.TMax = tMax;
    t = tMax;
    for (uint attempt = 0; attempt < 4; attempt++) {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return 0;
        }

        // Geometry 0 is the level, the cut-outs' is hifi2.x, the objects' lies between them (RasterPS's jfgReflectHit).
        const uint geometry = query.CommittedGeometryIndex();
        const bool cut = int(geometry) == int(f.hifi2.x);
        const uint first = ((geometry == 0) ? 0U : (cut ? uint(f.hifi2.y) : uint(f.hifi2.z))) + query.CommittedPrimitiveIndex() * 3;
        t = query.CommittedRayT();
        if ((jfgCutTiles.Load((first / 3) * 4) & 0x40000000U) == 0) {
            return ((geometry == 0) || cut) ? 1 : 2;
        }

        ray.TMin = t + 0.5f;
    }

    return 0;
}

// Whether a point is sheltered from the rain: something over it with less than RAIN_SHELTER between that and the ground under
// it (a roof, a porch, an overhang, a canopy). Higher is the sky's: some levels close the sky over with a solid lid of mist
// (one about 950 units over its ground), and the rain falls under it.
#define RAIN_SHELTER 500.0f
bool rainSheltered(float3 origin, bool onGround, JfgFrame f, out float up) {
    if (rainRay(origin, 1.0f, RAIN_SHELTER, f, up) == 0) {
        return false;
    }

    float down = 0.0f;
    return onGround || (rainRay(origin, -1.0f, RAIN_SHELTER - up, f, down) != 0);
}
#endif

#include "JfgAir.hlsli"

#define RAIN_DROPS 8000
#define RAIN_SPLASHES 2400        // ripples (rt64_framebuffer_renderer.h: HifiRainQuads)
#define RAIN_BOX 900.0f           // the box of the world around the camera the drops fall through
#define RAIN_SPEED 420.0f         // units a second
#define RAIN_DROP_WIDTH 0.12f     // how thick a drop really is (units): drawn at least about a pixel wide, fainter for it
#define SPLASH_BOX 800.0f         // the ripples: where they may start, around the camera
#define SPLASH_REACH 380.0f       // ... and how far off they still show
#define SPLASH_LIFE 0.38f         // seconds
#define SPLASH_SIZE 2.6f          // how far a ripple spreads (units)

float rainHash(float n) {
    return frac(sin(n * 12.9898f + 1.618f) * 43758.5453f);
}

// A world coordinate wrapped into the box of that size around the camera's.
float rainWrap(float value, float camera, float box) {
    return camera + (frac((value - camera) / box + 0.5f) - 0.5f) * box;
}

// The light a drop or ripple catches: the sky's, a little of the sun's, and the lightning.
float3 rainLight(JfgFrame f) {
    const float3 sky = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
    const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
    return sky * 0.75f + sunHue * f.hifi.x * 0.06f * f.sunDir.w + f.hifi19.z * 1.5f;
}

#ifdef RAIN_VS
float3 rainView(float3 world, JfgFrame f) {
    return f.worldToView[0].xyz * world.x + f.worldToView[1].xyz * world.y + f.worldToView[2].xyz * world.z + f.worldToView[3].xyz;
}

// Where a world point falls in the scene's copy (x, y: 0-1 across and down; z: its distance along the view).
float3 rainProject(float3 world, JfgFrame f, float aspect, float tanHalf) {
    const float3 v = rainView(world, f);
    const float zv = max(-v.z, 1e-3f);
    return float3(v.x / (aspect * tanHalf * zv) * 0.5f + 0.5f, 0.5f - v.y / (tanHalf * zv) * 0.5f, -v.z);
}

// How a point stands against what the scene's copy shows there: 1 in front (in the open air), -1 behind it, 0 off the view.
float rainAgainstScene(float3 world, JfgFrame f, float aspect, float tanHalf, float2 size, out float sceneDistance) {
    const float3 s = rainProject(world, f, aspect, tanHalf);
    sceneDistance = 0.0f;
    if ((s.z < 1.0f) || any(s.xy < 0.0f) || any(s.xy >= 1.0f)) {
        return 0.0f;
    }

    sceneDistance = jfgWaterPicture.Load(int3(int2(s.xy * size), 0)).a;
    return (s.z < sceneDistance) ? 1.0f : -1.0f;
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
    const float aspect = asfloat(gConstants.padding.x);
    const float tanHalf = asfloat(gConstants.padding.z);
    uint pictureWidth, pictureHeight;
    jfgWaterPicture.GetDimensions(pictureWidth, pictureHeight);
    const float2 size = float2(pictureWidth, pictureHeight);
    float3 world = 0.0f;
    float4 color = 0.0f;
    float4 info = 0.0f; // xyz = where it is (for the cover test), w = 0 drop, 1 + how far through its life for a ripple
    bool shown = false;
    if (quad < RAIN_DROPS) {
        const float n = float(quad);
        if (rainHash(n * 1.37f) < saturate(density * f.hifi20.z)) {
            // Its own line through the world: where it is now, wrapped into the box around the camera.
            const float speed = RAIN_SPEED * (0.85f + 0.3f * rainHash(n * 9.1f));
            float3 p;
            p.x = rainWrap(rainHash(n * 3.1f) * RAIN_BOX + wind.x * t, camera.x, RAIN_BOX);
            p.z = rainWrap(rainHash(n * 5.7f) * RAIN_BOX + wind.z * t, camera.z, RAIN_BOX);
            p.y = rainWrap(rainHash(n * 7.3f) * RAIN_BOX - speed * t, camera.y, RAIN_BOX);
            // A thin streak along its fall, as long as it moves in about a thirtieth of a second, facing the camera.
            const float3 along = normalize(float3(wind.x, -speed, wind.z));
            const float3 toCamera = normalize(camera - p);
            const float3 side = normalize(cross(along, toCamera));
            const float distanceHere = length(camera - p);
            const float pixel = 2.0f * max(distanceHere, 1.0f) * tanHalf / size.y; // a pixel's size there (units)
            const float width = max(RAIN_DROP_WIDTH, pixel * 1.1f);
            const float halfLength = speed * (0.014f + 0.008f * rainHash(n * 11.3f));
            world = p + side * corner.x * width + along * corner.y * halfLength;
            if ((f.hifi12.y == 30.0f) || (f.hifi12.y == 31.0f)) { // JFG_HIFI_WATER_DEBUG=30: the drops wide and red, to see where they are
                world = p + side * corner.x * 4.0f + along * corner.y * 12.0f;
            }

            // Fainter as it gets thinner than a pixel, close up (so they don't blur the view) and at the box's sides (where
            // they wrap), some drops brighter than others.
            const float coverage = sqrt(RAIN_DROP_WIDTH / width); // (a square root: further drops still read as rain)
            const float near = saturate((distanceHere - 25.0f) / 70.0f);
            const float2 fromCentre = abs(p.xz - camera.xz) / (RAIN_BOX * 0.5f);
            const float edge = saturate((1.0f - max(fromCentre.x, fromCentre.y)) * 6.0f);
            const float alpha = (0.35f + 0.65f * rainHash(n * 13.7f)) * coverage * near * edge;
            color = float4(rainLight(f) * 2.6f * alpha, alpha * 0.25f);
            if (f.hifi12.y == 30.0f) {
                color = float4(4.0f, 0.0f, 0.0f, 0.0f);
            }

            info = float4(p, 0.0f);
            shown = alpha > 0.002f;
        }
    }
    else if (quad < RAIN_DROPS + RAIN_SPLASHES) {
        const float n = float(quad - RAIN_DROPS);
        // Each ripple lives SPLASH_LIFE, at a new place in the world each time.
        const float cycle = t / SPLASH_LIFE + rainHash(n * 2.3f);
        const float phase = frac(cycle);
        const float c = floor(cycle) * 17.13f + n;
        if ((f.hifi12.w > 0.5f) && (rainHash(c * 0.71f) < saturate(density * f.hifi20.z))) {
            // A spot in the world near the camera (as with the drops, fixed in the world, not in the view) ...
            float3 p;
            p.x = rainWrap(rainHash(c * 1.9f) * 4096.0f, camera.x, SPLASH_BOX);
            p.z = rainWrap(rainHash(c * 2.7f) * 4096.0f, camera.z, SPLASH_BOX);
            // ... and the ground there: down its vertical line until the line goes behind what the scene shows, then halved
            // in on it.
            const float top = camera.y + 250.0f;
            const float step = 60.0f;
            float above = 0.0f, below = 0.0f;
            bool found = false;
            float sceneDistance;
            float wasInFront = 0.0f;
            [loop]
            for (int k = 0; k < 24; k++) {
                const float y = top - step * float(k);
                const float against = rainAgainstScene(float3(p.x, y, p.z), f, aspect, tanHalf, size, sceneDistance);
                if ((against < 0.0f) && (wasInFront > 0.0f)) {
                    above = y + step;
                    below = y;
                    found = true;
                    break;
                }

                wasInFront = against;
            }

            if (found) {
                [unroll]
                for (int i = 0; i < 6; i++) {
                    const float mid = (above + below) * 0.5f;
                    if (rainAgainstScene(float3(p.x, mid, p.z), f, aspect, tanHalf, size, sceneDistance) > 0.0f) {
                        above = mid;
                    }
                    else {
                        below = mid;
                    }
                }

                p.y = (above + below) * 0.5f;
                // On the surface itself (not behind something in front of it), facing up: the distance a few pixels below and
                // to the side.
                const float3 s = rainProject(p, f, aspect, tanHalf);
                const int2 pixel = int2(s.xy * size);
                const float d = jfgWaterPicture.Load(int3(pixel, 0)).a;
                const float2 ndc = float2(s.x * 2.0f - 1.0f, 1.0f - s.y * 2.0f);
                const float3 viewRay = float3(ndc.x * aspect * tanHalf, ndc.y * tanHalf, -1.0f);
                const float3 worldRay = f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z;
                const float3 onScene = camera + worldRay * d;
                const float dDown = jfgWaterPicture.Load(int3(min(pixel + int2(0, 4), int2(size) - 1), 0)).a;
                const float dSide = jfgWaterPicture.Load(int3(min(pixel + int2(4, 0), int2(size) - 1), 0)).a;
                const float3 pDown = camera + (worldRay + (f.viewToWorld[1].xyz * (-8.0f / size.y) * tanHalf)) * dDown;
                const float3 pSide = camera + (worldRay + (f.viewToWorld[0].xyz * (8.0f / size.y) * tanHalf)) * dSide;
                const float3 normal = normalize(cross(pSide - onScene, pDown - onScene));
                const float distanceHere = length(camera - p);
                if ((abs(d - s.z) < 2.0f + s.z * 0.02f) && (abs(normal.y) > 0.8f) && (distanceHere < SPLASH_REACH)) {
                    // A flat ring lying on the ground, just over it, spreading and fading.
                    const float lift = 0.25f + distanceHere * 0.0015f;
                    world = p + float3(corner.x * SPLASH_SIZE, lift, corner.y * SPLASH_SIZE);
                    const float far = saturate((SPLASH_REACH - distanceHere) / 120.0f);
                    const float near = saturate((distanceHere - 8.0f) / 30.0f);
                    color = float4(rainLight(f) * 0.9f * far * near, 0.0f);
                    info = float4(p, 1.0f + phase);
                    shown = true;
                }
            }
        }
    }

    const float3 v = rainView(world, f);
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
        // A streak: soft across, fading in from its tail to its leading (lower) end.
        const float across = saturate(1.0f - abs(uv.x));
        const float alongIt = saturate(1.0f - uv.y * uv.y) * (0.35f + 0.65f * (uv.y * 0.5f + 0.5f));
        shape = across * across * alongIt;
    }
    else {
        // A ripple: a thin ring spreading out and fading, a second fainter one inside it, and a bright point where the drop
        // hit at first.
        const float phase = info.w - 1.0f;
        const float r = length(uv);
        const float radius = 0.12f + 0.88f * sqrt(phase);
        const float ringWidth = 0.05f + 0.06f * phase;
        const float ring = saturate(1.0f - abs(r - radius) / ringWidth);
        const float inner = saturate(1.0f - abs(r - radius * 0.55f) / ringWidth) * 0.45f * saturate(phase * 4.0f - 0.4f);
        const float hit = saturate(1.0f - r / 0.12f) * saturate(1.0f - phase * 5.0f) * 1.5f;
        shape = ((ring + inner) * pow(1.0f - phase, 1.5f) * 0.7f + hit) * step(r, 1.0f);
    }

    if (shape <= 0.0f) {
        discard;
    }

#ifdef JFG_RAY_QUERY
    // Not under a roof, canopy or overhang: a ray up from where it is.
    if (f.hifi12.z > 0.5f) {
        float coverT;
        const bool sheltered = rainSheltered(info.xyz + float3(0.0f, 2.0f, 0.0f), info.w > 0.5f, f, coverT);
        if (f.hifi12.y == 31.0f) { // JFG_HIFI_WATER_DEBUG=31: sheltered red (darker the higher its cover), out in the rain white
            return float4((sheltered ? float3(2.0f, 0.0f, 0.0f) * (1.0f - coverT / 600.0f) : float3(1.0f, 1.0f, 1.0f)) * shape, 0.0f);
        }

        if (sheltered) {
            discard;
        }
    }
#endif

    uint width, height;
    jfgWaterPicture.GetDimensions(width, height);
    const float4 air = jfgAirAt(pos.xy, float2(width, height), pos.w, f);
    return float4(color.rgb * shape * air.a, color.a * shape * air.a);
}
#endif
