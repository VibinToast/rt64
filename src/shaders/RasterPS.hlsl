//
// RT64
//

#include "shared/rt64_blender.h"
#include "shared/rt64_color_combiner.h"
#include "shared/rt64_jfg_light.h"
#include "shared/rt64_raster_params.h"

#include "Depth.hlsli"
#include "JfgShadow.hlsli"
#include "FbRendererCommon.hlsli"
#include "Library.hlsli"
#include "Random.hlsli"
#include "TextureSampler.hlsli"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);

// JFG PORT: the frame's lights for the per-pixel level lighting (FramebufferRenderer::setJfgLights), padding.y of them.
StructuredBuffer<JfgLight> jfgLights : register(t69, space0);
static float3 jfgGrazeNormal = float3(0.0f, 0.0f, 0.0f); // the level's smooth normal where it is lit (jfgRayGraze)
// ... and how the frame's characters and objects are lit, by slot (FramebufferRenderer::setJfgLights).
StructuredBuffer<JfgObjectLight> jfgObjects : register(t72, space0);
// ... and what the lighting needs once per frame: camera, directional light, materials, shadow fade.
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
#include "JfgSky.hlsli"
// ... and the shadow maps of the nearest lights: a cube each, one atlas row of six faces (JfgShadow.hlsli).
Texture2D<float> jfgShadowMap : register(t73, space0);

// JFG PORT: High Fidelity: a material map at u, v and a mipmap: a plain bilinear read that wraps, or stops at the tile's
// edge on an axis that clamps (maps have mipmaps of their own, and parallax asks many times per pixel, too often to inline
// the N64's full sampling).
float4 jfgMapAt(float2 uv, RDPTile rdpTile, GPUTile base, uint index, int lod) {
    Texture2D map = gTextures[NonUniformResourceIndex(index)];
    uint width, height;
    map.GetDimensions(width, height);
    const int2 top = int2(width, height);
    const float2 scale = base.tcScale * float2(top) / max(base.textureDimensions.xy, float2(1.0f, 1.0f));
    const int2 size = max(top >> lod, int2(1, 1));
    const float2 c = (uv * float2(rdpTile.shifts, rdpTile.shiftt) * scale - (float2(rdpTile.uls, rdpTile.ult) * scale) / 4.0f) * float2(size) / float2(top) - 0.5f;
    const float2 toLevel = scale * float2(size) / float2(top) / 4.0f;
    const float2 last = float2(rdpTile.lrs - rdpTile.uls, rdpTile.lrt - rdpTile.ult) * toLevel;
    float2 d = c;
    if (rdpTile.cms & G_TX_CLAMP) {
        d.x = clamp(d.x, 0.0f, max(min(last.x, float(size.x - 1)), 0.0f));
    }

    if (rdpTile.cmt & G_TX_CLAMP) {
        d.y = clamp(d.y, 0.0f, max(min(last.y, float(size.y - 1)), 0.0f));
    }

    const int2 i = int2(floor(d));
    const float2 f = d - float2(i);
    const int2 a = ((i % size) + size) % size;
    const int2 b = (a + int2(1, 1)) % size;
    return lerp(lerp(map.Load(int3(a.x, a.y, lod)), map.Load(int3(b.x, a.y, lod)), f.x),
        lerp(map.Load(int3(a.x, b.y, lod)), map.Load(int3(b.x, b.y, lod)), f.x), f.y);
}

// JFG PORT: High Fidelity: how far down a map's mipmaps a pixel's footprint reaches.
float jfgMapLod(float2 duvdx, float2 duvdy, GPUTile base, uint index, RDPTile rdpTile) {
    uint width, height;
    gTextures[NonUniformResourceIndex(index)].GetDimensions(width, height);
    const float2 scale = float2(rdpTile.shifts, rdpTile.shiftt) * base.tcScale * float2(width, height) / max(base.textureDimensions.xy, float2(1.0f, 1.0f));
    const float2 fx = duvdx * scale;
    const float2 fy = duvdy * scale;
    return clamp(0.5f * log2(max(max(dot(fx, fx), dot(fy, fy)), 1e-6f)), 0.0f, 9.0f);
}

// JFG PORT: the scene under High Fidelity's water, each pixel's distance in alpha (FramebufferRenderer submitHifiWaterPicture).
Texture2D<float4> jfgWaterPicture : register(t82, space0);
Texture2D<float4> jfgSkyProbe : register(t89, space0); // JFG PORT: High Fidelity's sky as drawn, all round (skyGlow.w = 1 when it holds this view's)
#define JFG_SKY_PROBE_DECLARED
StructuredBuffer<float4> jfgFog : register(t83, space0); // JFG PORT: High Fidelity's air (JfgAir.hlsli)
StructuredBuffer<float4> jfgRipples : register(t85, space0); // JFG PORT: what disturbed High Fidelity's water lately (rt64_jfg_light.h)

#ifdef JFG_RAY_QUERY
// JFG PORT: ray-traced shadows (FramebufferRenderer::recordJfgScene): the frame's shadow casters in the world, the level
// and the characters and objects drawn through its camera.
RaytracingAccelerationStructure jfgScene : register(t74, space0);
// ... and the indirect light's probes (FramebufferRenderer::recordJfgProbes, JfgProbes.hlsli).
StructuredBuffer<JfgProbe> jfgProbes : register(t75, space0);
#include "JfgProbes.hlsli"
// ... and the last frame's 3D picture, before fog, glow and the HUD (FramebufferRenderer copyReflectPicture).
Texture2D<float4> jfgPicture : register(t76, space0);
// ... and for High Fidelity's shadows through holes and what its water mirrors: the scene's triangles, each triangle's tile
// (bits 0-27, JfgNoTile: untextured; 28-29 its draw's palette mode; 30 a see-through surface of the level; the level's
// triangles first, then the objects', then the cut-outs': hifi2) and the vertices' texture coordinates, positions and
// colours (FramebufferRenderer::recordJfgScene).
ByteAddressBuffer jfgSceneIndices : register(t77, space0);
ByteAddressBuffer jfgCutTiles : register(t78, space0);
ByteAddressBuffer jfgSceneTexcoords : register(t79, space0);
ByteAddressBuffer jfgScenePositions : register(t80, space0);
ByteAddressBuffer jfgSceneColors : register(t84, space0);
static const uint JfgNoTile = 0x0FFFFFFFU;
static const uint JfgSeeThroughTile = 0x40000000U;

// Whether a cut-out triangle (leaves, fences) is solid where a ray crosses it: its replacement texture's alpha there.
bool jfgCutSolid(uint primitive, float2 bary, JfgFrame f) {
    const uint first = uint(f.hifi2.y) + primitive * 3;
    const float2 uv0 = asfloat(jfgSceneTexcoords.Load2(jfgSceneIndices.Load(first * 4) * 8));
    const float2 uv1 = asfloat(jfgSceneTexcoords.Load2(jfgSceneIndices.Load((first + 1) * 4) * 8));
    const float2 uv2 = asfloat(jfgSceneTexcoords.Load2(jfgSceneIndices.Load((first + 2) * 4) * 8));
    const uint tile = jfgCutTiles.Load((first / 3) * 4) & JfgNoTile;
    if (tile == JfgNoTile) {
        return true;
    }

    const GPUTile gpuTile = GPUTiles[tile];
    if (gpuTileFlagRawTMEM(gpuTile.flags)) {
        return true; // no replacement: the texture memory isn't plain colours
    }

    const float2 uv = uv0 * (1.0f - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
    return jfgMapAt(uv, RDPTiles[tile], gpuTile, gpuTile.textureIndex, 1).a >= 0.5f;
}

// How far along a ray the nearest surface is, or -1 when there is none within tMax.
float jfgRayDistance(float3 origin, float3 dir, float tMax) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.5f;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed()) { }
    return (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? query.CommittedRayT() : -1.0f;
}

// How much of the sky a point sees, 0 to 1: rays over the sky above it in a fixed pattern (straight up counted twice, and
// four 45 degrees off it), so no grain. A cave, a base or a ship has its roof over all of them, and the sky light stays out:
// it came in through solid roofs and lit a cave blue-green as its ambient was turned down (2026-12-10, level 168, whose
// sky the game draws behind its walls). As far as the sun's shadows reach: some levels have stray polygons far above.
float jfgSkyOpen(float3 p, float3 n) {
    const float SkyReach = 2500.0f;
    const float3 origin = p + n * 1.5f;
    const float d = 0.70710678f;
    float open = (jfgRayDistance(origin, float3(0.0f, 1.0f, 0.0f), SkyReach) < 0.0f) ? 2.0f : 0.0f;
    open += (jfgRayDistance(origin, float3(d, d, 0.0f), SkyReach) < 0.0f) ? 1.0f : 0.0f;
    open += (jfgRayDistance(origin, float3(-d, d, 0.0f), SkyReach) < 0.0f) ? 1.0f : 0.0f;
    open += (jfgRayDistance(origin, float3(0.0f, d, d), SkyReach) < 0.0f) ? 1.0f : 0.0f;
    open += (jfgRayDistance(origin, float3(0.0f, d, -d), SkyReach) < 0.0f) ? 1.0f : 0.0f;
    return open / 6.0f;
}

// What a mirror at p facing n shows (rgb) and how sure that is (a): the reflected ray traced into the scene. Where it
// hits something the camera saw last frame (in the picture, and nothing between the camera and it), that picture's
// colour there, less sure towards the picture's edge; where it gets out, the sky's colour; anything else (hidden or
// off the picture) isn't known, and the surface keeps its own look there rather than show a guess.
float4 jfgReflection(float3 p, float3 n, JfgFrame f) {
    const float3 v = normalize(p - f.camera.xyz);
    const float3 r = reflect(v, n);
    const float3 origin = p + n * 1.5f;
    const float t = jfgRayDistance(origin, r, 6000.0f);
    if (t < 0.0f) {
        return float4(f.sky.rgb * max(f.sky.w, 0.5f), 1.0f);
    }

    const float3 hit = origin + r * t;
    if (f.reflect.w > 0.5f) {
        const float3 view = f.worldToView[0].xyz * hit.x + f.worldToView[1].xyz * hit.y + f.worldToView[2].xyz * hit.z + f.worldToView[3].xyz;
        const float depth = -view.z; // OpenGL view space looks down -z
        if (depth > 1.0f) {
            uint width, height;
            jfgPicture.GetDimensions(width, height);
            const float aspect = float(width) / float(height);
            const float2 ndc = float2(view.x / (depth * aspect * f.reflect.z), view.y / (depth * f.reflect.z));
            const float edge = saturate((1.0f - max(abs(ndc.x), abs(ndc.y))) * 8.0f);
            if (edge > 0.0f) {
                const float3 toHit = hit - f.camera.xyz;
                const float seen = length(toHit);
                if (jfgRayDistance(f.camera.xyz, toHit / seen, seen - 2.0f) < 0.0f) {
                    const float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
                    return float4(jfgPicture.SampleLevel(gLinearClampClampSampler, uv, 0).rgb, edge);
                }
            }
        }
    }

    return float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// 1 when nothing is between p and target, else 0. The ray starts a little off p's surface on the target's side and
// stops gap short of the target (a lamp's own model around its light).
float jfgRayLit(float3 p, float3 n, float3 target, float gap) {
    const float3 side = (dot(n, target - p) < 0.0f) ? -n : n;
    // High Fidelity's stronger light shows a surface catching its own bumps as black specks: further off it.
    const float3 origin = p + side * ((jfgFrame[0].hifi.w > 0.5f) ? 4.0f : 1.0f);
    const float3 toTarget = target - origin;
    const float distanceToTarget = length(toTarget);
    if (distanceToTarget <= gap + 1.0f) {
        return 1.0f;
    }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = toTarget / distanceToTarget;
    ray.TMin = 0.5f;
    ray.TMax = distanceToTarget - gap;
    // The objects' part is built not opaque for the sky rays (SsaoPS), so each of its triangles is accepted here; a
    // cut-out's only where solid.
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
    const JfgFrame cutFrame = jfgFrame[0];
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if ((int(query.CandidateGeometryIndex()) != int(cutFrame.hifi2.x)) ||
                jfgCutSolid(query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), cutFrame)) {
                query.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return 1.0f;
    }

    // High Fidelity: a character's or object's shadow fades out as it stretches. Thrown by a light low beside it (a campfire,
    // a lamp by a spinning pickup) it ran many times its own size across the ground (owner, 2026-12-10, level 231's
    // campfire). A real flame is wide, and such shadows blur away within a short distance: here full while the shadow
    // reaches no further than twice the caster's distance from the light, gone at three and a half times. The level's own
    // walls and rocks (geometry 0) keep their shadows whole.
    if ((jfgFrame[0].hifi.w > 0.5f) && (query.CommittedGeometryIndex() != 0)) {
        const float casterToLight = max(distanceToTarget - query.CommittedRayT(), 1.0f);
        const float stretch = distanceToTarget / casterToLight;
        return smoothstep(2.0f, 3.5f, stretch);
    }

    return 0.0f;
}

// High Fidelity: 1 when the sun reaches p along dir. The level's low-poly ground doesn't count as a caster: at a low sun
// each gentle fold of it threw a hard, straight-edged shadow over its neighbours. So a level triangle that faces mostly
// up is passed through (the ray goes on from there), unless it's far off: a real hill in the distance still casts.
float jfgSunRayLit(float3 p, float3 n, float3 dir, float reach, JfgFrame f) {
    const float3 side = (dot(n, dir) < 0.0f) ? -n : n;
    RayDesc ray;
    ray.Origin = p + side * 4.0f;
    ray.Direction = dir;
    ray.TMin = 0.5f;
    ray.TMax = reach;
    for (uint attempt = 0; attempt < 4; attempt++) {
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
        query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
        while (query.Proceed()) {
            if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if ((int(query.CandidateGeometryIndex()) != int(f.hifi2.x)) ||
                    jfgCutSolid(query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), f)) {
                    query.CommitNonOpaqueTriangleHit();
                }
            }
        }

        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return 1.0f;
        }

        // Geometry 0 is the level when it has one (only the level's triangles are opaque there).
        if ((query.CommittedGeometryIndex() != 0) || (query.CommittedRayT() > 900.0f)) {
            return 0.0f;
        }

        const uint first = query.CommittedPrimitiveIndex() * 3;
        const float3 a = asfloat(jfgScenePositions.Load3(jfgSceneIndices.Load(first * 4) * 16));
        const float3 b = asfloat(jfgScenePositions.Load3(jfgSceneIndices.Load((first + 1) * 4) * 16));
        const float3 c = asfloat(jfgScenePositions.Load3(jfgSceneIndices.Load((first + 2) * 4) * 16));
        const float3 faceNormal = cross(b - a, c - a);
        const float faceLength = length(faceNormal);
        if ((faceLength < 1e-4f) || (abs(faceNormal.y) / faceLength < 0.65f)) {
            return 0.0f; // a wall or a steep rock: a real caster
        }

        ray.TMin = query.CommittedRayT() + 1.0f;
    }

    return 1.0f;
}

// How much a ray-traced shadow counts for light reaching p's surface (n) from target: fading out as the light comes in
// along the surface. Rays skimming the level's low-poly ground catch its own bumps and folds, which threw triangles of
// shadow across it (the shadow maps' depth bias hid them).
// The level's smooth normal where it is lit (RasterPS sets it; zero elsewhere): what decides that a surface turns away from a
// light. By each triangle's flat normal, a rounded rock's polygons went lit and black by turns in a cave's lamplight, where
// High Fidelity off (shadow maps, no such cut) shades it smoothly (owner, 2026-12-10, level 168: "inconsistent shadows on
// polygons on the walls"). The rays still start off the flat side (jfgRayLit).
float jfgRayGraze(float3 p, float3 n, float3 target) {
    const float3 g = (dot(jfgGrazeNormal, jfgGrazeNormal) > 0.5f) ? jfgGrazeNormal : n;
    return saturate((dot(g, normalize(target - p)) - 0.05f) * 5.0f);
}

// The pixel being shaded (RasterPS sets it), for the sampling pattern, and how far from the camera it is.
static float2 jfgPixel = float2(0.0f, 0.0f);
static float jfgViewDistance = 0.0f;

// Interleaved gradient noise (0-1) at a pixel, moved each frame so the pattern's grain changes from frame to frame.
float jfgNoise(float2 pixel, float frame) {
    pixel += frame * 5.588238f;
    return frac(52.9829189f * frac(dot(pixel, float2(0.06711056f, 0.00583715f))));
}

// How much of a light of the given radius around target reaches p (0-1): rays to points over a disc facing p, sixteen
// on a golden-angle spiral turned by the pixel's noise. Four spread over the disc first; only where they disagree (a
// shadow's edge) the other twelve, so lit and fully shadowed pixels cost four rays (two first left a dither along the
// edges, where some pixels stopped early and their neighbours didn't). Far from the camera (where a soft edge is
// narrower than a pixel) one ray to the light's middle. blur: the rays also start from points over a disc of that radius
// on p's surface, as a shadow map's filter does: the edge fades over that width and the shadow's middle stays dark (a
// bigger light alone washed a torch's shadow out before its edge was as soft as High Fidelity off has it).
float jfgRaySoft(float3 p, float3 n, float3 target, float gap, float radius, float blur = 0.0f) {
    if (((radius <= 0.01f) && (blur <= 0.01f)) || ((jfgViewDistance > 2500.0f) && (jfgFrame[0].rays.w > 0.5f))) {
        return jfgRayLit(p, n, target, gap);
    }

    const float3 dir = normalize(target - p);
    const float3 helper = (abs(dir.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 right = normalize(cross(helper, dir));
    const float3 up = cross(dir, right);
    const float3 nn = (dot(n, n) > 0.5f) ? normalize(n) : dir;
    const float3 along = normalize(cross((abs(nn.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f), nn));
    const float3 across = cross(nn, along);
    // High Fidelity: the same pattern at every pixel unless its temporal anti-aliasing smooths the noise (without, it read as
    // grain); with it, turned per pixel and frame, so a wide soft edge (its bigger lights) blends instead of showing sixteen
    // stepped copies of the shadow.
    const float turn = ((jfgFrame[0].hifi.w > 0.5f) && (jfgFrame[0].taa.z < 0.5f)) ? 0.0f : (jfgNoise(jfgPixel, jfgFrame[0].rays.z) * 6.2831853f);
    float lit = 0.0f;
    float count = 0.0f;
    for (uint i = 0; i < 16; i++) {
        if ((i == 4) && ((lit == 0.0f) || (lit == 4.0f))) {
            break;
        }

        const uint k = ((i & 3) << 2) | (i >> 2); // 0, 4, 8, 12 first: spread from the middle to the edge
        const float r = radius * sqrt((float(k) + 0.5f) / 16.0f);
        const float a = float(k) * 2.39996323f + turn;
        // The surface's disc by another spiral (turned half way round), so start and end don't move together.
        const float rb = blur * sqrt((float(k) + 0.5f) / 16.0f);
        const float b = a + 3.14159265f;
        lit += jfgRayLit(p + (along * cos(b) + across * sin(b)) * rb, n, target + (right * cos(a) + up * sin(a)) * r, gap);
        count += 1.0f;
    }

    return lit / count;
}

// JFG PORT: High Fidelity's water looks at the world through rays instead of through the picture, which only has what the
// camera sees: a mirror image cut off at the screen's edge and behind every object showed as hard-edged patches of sky.
// What a ray meets first, where solid: cut-outs count only where their texture is, and the level's see-through
// surfaces (the water itself, light shafts, mist sheets) are passed through. t < 0: nothing within reach.
struct JfgHit {
    float t;
    uint first; // the triangle's first index in jfgSceneIndices
    float2 bary;
    bool level; // the level's own geometry (cut-outs go with it): its colours are painted light
};

// levelOnly: characters and objects are passed through too (the water's bed: what swims over it isn't it).
JfgHit jfgTraceSolidOf(float3 origin, float3 dir, float tMax, bool levelOnly, JfgFrame f) {
    JfgHit hit;
    hit.t = -1.0f;
    hit.first = 0;
    hit.bary = float2(0.0f, 0.0f);
    hit.level = true;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.25f;
    ray.TMax = tMax;
    for (uint attempt = 0; attempt < 4; attempt++) {
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
        query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
        while (query.Proceed()) {
            if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                if ((int(query.CandidateGeometryIndex()) != int(f.hifi2.x)) ? !levelOnly :
                    jfgCutSolid(query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), f)) {
                    query.CommitNonOpaqueTriangleHit();
                }
            }
        }

        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return hit;
        }

        // Geometry 0 is the level (never empty), the cut-outs' is hifi2.x, the objects' lies between them.
        const uint geometry = query.CommittedGeometryIndex();
        const bool cut = int(geometry) == int(f.hifi2.x);
        const uint first = ((geometry == 0) ? 0U : (cut ? uint(f.hifi2.y) : uint(f.hifi2.z))) + query.CommittedPrimitiveIndex() * 3;
        if ((jfgCutTiles.Load((first / 3) * 4) & JfgSeeThroughTile) == 0) {
            hit.t = query.CommittedRayT();
            hit.first = first;
            hit.bary = query.CommittedTriangleBarycentrics();
            hit.level = (geometry == 0) || cut;
            return hit;
        }

        ray.TMin = query.CommittedRayT() + 0.05f;
    }

    return hit;
}

JfgHit jfgTraceSolid(float3 origin, float3 dir, float tMax, JfgFrame f) {
    return jfgTraceSolidOf(origin, dir, tMax, false, f);
}

// A texture's colour where a ray hit it (the game's colours, not linear): a replacement at a blurry mipmap, as a mirror
// image in rippled water has no use for more and a sharp one shimmers; else the N64's own texels.
float3 jfgHitTexel(float2 uv, uint tileWord) {
    const uint tile = tileWord & JfgNoTile;
    if (tile == JfgNoTile) {
        return float3(1.0f, 1.0f, 1.0f);
    }

    const RDPTile rdpTile = RDPTiles[tile];
    const GPUTile gpuTile = GPUTiles[tile];
    if (gpuTileFlagRawTMEM(gpuTile.flags)) {
        const float2 c = uv * float2(rdpTile.shifts, rdpTile.shiftt) * gpuTile.tcScale - (float2(rdpTile.uls, rdpTile.ult) * gpuTile.ulScale) / 4.0f;
        return sampleTextureLevel(rdpTile, gpuTile, false, false, true, c, ((tileWord >> 28) & 3U) << G_MDSFT_TEXTLUT, true, 0, false).rgb;
    }

    uint width, height, levels;
    gTextures[NonUniformResourceIndex(gpuTile.textureIndex)].GetDimensions(0, width, height, levels);
    const int lod = int(clamp(log2(float(max(width, height))) - 6.0f, 0.0f, float(levels) - 1.0f));
    return jfgMapAt(uv, rdpTile, gpuTile, gpuTile.textureIndex, lod).rgb;
}

// What a hit looks like from the ray's side (linear light): its texture and vertex colours under the sun, the sky, the
// probes and the level's own painted light, the way RasterPS lights the level, without the frame's lamps or any detail.
float3 jfgHitColor(JfgHit hit, float3 origin, float3 dir, float levelAmbient, JfgFrame f) {
    const uint3 i = uint3(jfgSceneIndices.Load(hit.first * 4), jfgSceneIndices.Load((hit.first + 1) * 4), jfgSceneIndices.Load((hit.first + 2) * 4));
    const float3 w = float3(1.0f - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    const float3 a = asfloat(jfgScenePositions.Load3(i.x * 16));
    const float3 b = asfloat(jfgScenePositions.Load3(i.y * 16));
    const float3 c = asfloat(jfgScenePositions.Load3(i.z * 16));
    float3 n = cross(b - a, c - a);
    const float nLength = length(n);
    n = (nLength > 1e-6f) ? (n / nLength) : float3(0.0f, 1.0f, 0.0f);
    n = (dot(n, dir) > 0.0f) ? -n : n;
    const float2 uv = asfloat(jfgSceneTexcoords.Load2(i.x * 8)) * w.x + asfloat(jfgSceneTexcoords.Load2(i.y * 8)) * w.y + asfloat(jfgSceneTexcoords.Load2(i.z * 8)) * w.z;
    const float3 shade = saturate(asfloat(jfgSceneColors.Load3(i.x * 16)) * w.x + asfloat(jfgSceneColors.Load3(i.y * 16)) * w.y + asfloat(jfgSceneColors.Load3(i.z * 16)) * w.z);
    const float3 texel = saturate(jfgHitTexel(uv, jfgCutTiles.Load((hit.first / 3) * 4)));
    const float3 p = origin + dir * hit.t;

    const float3 skyLinear = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
    const float probeShare = jfgProbeCoverage(p, f) * f.gi.w;
    float3 light = skyLinear * (n.y * 0.5f + 0.5f) * (1.0f - probeShare) + jfgProbeIrradiance(p, n, f) * f.gi.x * probeShare;
    if (f.sunDir.w > 0.5f) {
        const float facing = saturate(dot(n, f.sunDir.xyz));
        if (facing > 0.01f) {
            const float sunPeak = max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b));
            light += pow(f.sunColor.rgb / max(sunPeak, 1e-3f), 2.2f) * f.hifi.x * facing *
                jfgSunRayLit(p, n, f.sunDir.xyz, min(2.0f * f.extra.y, 2500.0f), f) * jfgCloudLit(p, f);
        }
    }

    if (!hit.level) {
        // A character or an object: its colour is its own, lit as a whole.
        return pow(texel * shade, 2.2f) * (light + skyLinear * 0.25f);
    }

    const float peak = max(shade.r, max(shade.g, shade.b));
    const float3 hue = lerp(float3(1.0f, 1.0f, 1.0f), shade / max(peak, 0.001f), smoothstep(0.01f, 0.05f, peak));
    const float3 own = pow(saturate(texel * shade * levelAmbient * pow(max(f.hifi.z, 0.0f), 1.0f / 2.2f)), 2.2f);
    return own + pow(saturate(texel * shade / max(peak, 0.05f)), 2.2f) * light * lerp(float3(1.0f, 1.0f, 1.0f), hue, saturate(f.maps.w));
}
#endif

// JFG PORT: High Fidelity's sky light (linear) where `open` of the sky shows, and under a roof (1 - open) an even fill in
// its place: as bright as the sky light, without its colour, and scaled with the level ambient (`ambient`), so a cave or
// a ship's room keeps its brightness without turning blue, and a level made dark stays dark (2026-12-10: without the fill,
// character select had dark patches wherever a roof stopped the rays, and auto exposure lifted level 168 at 1 % ambient).
// hifi8.w: the fill, the sky light's brightness; hifi.y is 0 where no sky shows at all (FramebufferRenderer).
float3 jfgSkyLight(float open, float ambient, JfgFrame f) {
    return pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y * open + (f.hifi8.w * max(ambient, 0.0f) * (1.0f - open)).xxx;
}

// JFG PORT: the share of the shadow map around pos (texels, in a size x size area at origin) that is not nearer than
// depth: each of 3 x 3 neighbours compared at the four texels around it and blended by where pos falls between them
// (bilinear comparison), so shadow edges are smooth instead of stepped. linearize: stored values are cube depths
// (turned back into distances with near / far) rather than the directional map's plain depths.
float jfgShadowLit(float2 pos, int2 origin, int size, float depth, bool linearize, float nearPlane, float farPlane) {
    const float2 p = pos - 0.5f;
    const int2 base = int2(floor(p));
    const float2 f = p - float2(base);
    float lit = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float s[4];
            for (int k = 0; k < 4; k++) {
                const int2 t = clamp(base + int2(dx + (k & 1), dy + (k >> 1)), int2(0, 0), int2(size - 1, size - 1));
                float stored = jfgShadowMap.Load(int3(origin + t, 0));
                if (linearize) {
                    stored = jfgShadowDistance(stored, nearPlane, farPlane);
                }

                s[k] = (depth <= stored) ? 1.0f : 0.0f;
            }

            lit += lerp(lerp(s[0], s[1], f.x), lerp(s[2], s[3], f.x), f.y);
        }
    }

    return lit / 9.0f;
}

// JFG PORT: how much of a light reaches p, from its shadow cube (FramebufferRenderer::recordJfgShadows): the face that
// looks towards p, p's distance along it against the nearest surface the light sees there, over 3 x 3 texels for a
// soft edge. p is pushed a little towards the light first, along its surface, so a surface doesn't shadow itself. A
// light without a cube (beyond the nearest few) casts no shadows. darkness: how dark a full shadow is (0-1).
float jfgShadowVisibility(float3 p, float3 n, JfgLight light, float darkness) {
#ifdef JFG_RAY_QUERY
    // Ray-traced (characters.z: ray-traced shadows on; else the shadow maps below): every light that casts shadows
    // (shadow.w = 1: it doesn't).
    if (jfgFrame[0].characters.z > 0.5f) {
        if ((light.shadow.w > 0.5f) || (darkness <= 0.0f)) {
            return 1.0f;
        }

        const float3 rayTarget = light.posRadius.xyz + float3(0.0f, JFG_SHADOW_LIFT, 0.0f);
        // Soft edges only for a light bright here (a dim one's soft edge doesn't show): one ray for the others.
        const float radius = light.posRadius.w;
        const float d = distance(light.posRadius.xyz, p);
        const float inner = min(light.colorInner.w, radius - 1.0f);
        const float strength = max(light.colorInner.r, max(light.colorInner.g, light.colorInner.b)) * saturate((radius - d) / max(radius - inner, 1.0f));
        const float size = ((strength > 0.15f) || (jfgFrame[0].rays.w < 0.5f)) ? jfgFrame[0].rays.x : 0.0f;
        // High Fidelity: rays.x is how wide the edge fades (hifi_light_size), over the surface, from a small light.
        const bool hifiEdge = jfgFrame[0].hifi.w > 0.5f;
        return 1.0f - darkness * jfgRayGraze(p, n, rayTarget) * (1.0f - jfgRaySoft(p, n, rayTarget, max(light.shadow.y, 12.0f),
            hifiEdge ? min(size, 4.0f) : size, hifiEdge ? size : 0.0f));
    }
#endif
    const uint row = uint(light.shadow.x + 0.5f);
    if ((row == 0) || (darkness <= 0.0f)) {
        return 1.0f;
    }

    uint width, height;
    jfgShadowMap.GetDimensions(width, height);
    const int tile = int(width / 6);
    const float3 lightPos = light.posRadius.xyz + float3(0.0f, JFG_SHADOW_LIFT, 0.0f);
    const float3 toLight = lightPos - p;
    const float3 side = (dot(n, toLight) < 0.0f) ? -n : n;
    const float3 v = (p + side * 1.5f + normalize(toLight) * 1.0f) - lightPos;
    const uint face = jfgShadowFaceOf(v);
    const float3 f = jfgShadowFace(v, face);
    const float nearPlane = light.shadow.y;
    const float farPlane = light.shadow.z;
    if (f.z <= nearPlane) {
        return 1.0f;
    }

    // NDC x right, y up; the viewport puts y = +1 at the tile's top row.
    const float2 ndc = f.xy / f.z;
    const float2 pos = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f) * float(tile);
    const int2 origin = int2(int(face) * tile, int(row - 1) * tile);
    const float bias = 0.5f + f.z * 0.01f;
    const float lit = jfgShadowLit(pos, origin, tile, f.z - bias, true, nearPlane, farPlane);
    return 1.0f - darkness * jfgFrame[0].shadowFade[row - 1] * (1.0f - lit);
}

// JFG PORT: how much of the directional light reaches p, from its shadow map (orthographic, two tiles square below
// the cubes; FramebufferRenderer::setJfgLights / recordJfgShadows): 3 x 3 texels for a soft edge, lit outside it.
float jfgSunVisibility(float3 p, float3 n, float darkness) {
    const JfgFrame f = jfgFrame[0];
    if ((f.sunShadow.w <= 0.0f) || (darkness <= 0.0f)) {
        return 1.0f;
    }

#ifdef JFG_RAY_QUERY
    // Ray-traced (characters.z): towards the light, as far as its shadow map's depth range reaches.
    if (f.characters.z > 0.5f) {
        // High Fidelity: only what's near casts sun shadows: some levels have stray polygons far above them, which shade all
        // of the ground (over 3000 units away at level 47).
        const float sunReach = (f.hifi.w > 0.5f) ? min(2.0f * f.extra.y, 2500.0f) : (2.0f * f.extra.y);
        if (f.hifi.w > 0.5f) {
            // Rays over the sun's disc in a fixed pattern, for an even soft edge without grain: sixteen on a golden-angle spiral,
            // as few as four showed as separate copies of a shadow cast from high up. Four first; the rest only where they disagree.
            const float3 helper = (abs(f.sunDir.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
            const float3 right = normalize(cross(helper, f.sunDir.xyz));
            const float3 up = cross(f.sunDir.xyz, right);
            const float spread = tan(f.rays.y);
            float sunLit = 0.0f;
            float sunRays = 0.0f;
            for (uint i = 0; i < 16; i++) {
                if ((i == 4) && ((sunLit == 0.0f) || (sunLit == 4.0f))) {
                    break;
                }

                const uint k = ((i & 3) << 2) | (i >> 2);
                const float r = spread * sqrt((float(k) + 0.5f) / 16.0f);
                const float angle = float(k) * 2.39996323f;
                sunLit += jfgSunRayLit(p, n, normalize(f.sunDir.xyz + (right * cos(angle) + up * sin(angle)) * r), sunReach, f);
                sunRays += 1.0f;
            }

            return 1.0f - darkness * (1.0f - sunLit / sunRays);
        }

        const float3 sunTarget = p + f.sunDir.xyz * sunReach;
        return 1.0f - darkness * jfgRayGraze(p, n, sunTarget) * (1.0f - jfgRaySoft(p, n, sunTarget, 0.0f, sunReach * tan(f.rays.y)));
    }
#endif

    uint width, height;
    jfgShadowMap.GetDimensions(width, height);
    const int tile = int(width / 6);
    float3 right, up, forward;
    jfgSunBasis(f.sunDir.xyz, right, up, forward);
    // Pushed off the surface by about a texel and a half (along it, towards the light), and compared with a bias of
    // two texels: a slope at a low angle to the light otherwise shadows itself in a fine pattern.
    const int size = tile * 2;
    const float texelWorld = 2.0f * f.sunShadow.w / float(size);
    const float3 side = (dot(n, f.sunDir.xyz) < 0.0f) ? -n : n;
    const float3 v = (p + side * texelWorld * 1.5f + f.sunDir.xyz * texelWorld) - f.sunShadow.xyz;
    const float2 ndc = float2(dot(v, right), dot(v, up)) / f.sunShadow.w;
    if (any(abs(ndc) >= 1.0f)) {
        return 1.0f;
    }

    const float range = f.extra.y;
    const float depth = (dot(v, forward) + range) / (2.0f * range);
    const int2 origin = int2(0, tile * 4);
    const float2 pos = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f) * float(size);
    const float bias = texelWorld * 2.0f / (2.0f * range);
    const float lit = jfgShadowLit(pos, origin, size, depth - bias, false, 0.0f, 0.0f);
    // Fade out towards the map's edge rather than stop at a line.
    const float edge = saturate((1.0f - max(abs(ndc.x), abs(ndc.y))) * 8.0f);
    return 1.0f - darkness * edge * (1.0f - lit);
}

// JFG PORT: a texture's authored material map (FramebufferRenderer::jfgMaterialFor) at the same place as the texture:
// the texture's tile with the map's index and size instead, sampled as a high resolution replacement.
float4 jfgSampleMaterial(OtherMode otherMode, RenderFlags flags, float2 uv, float2 ddxUV, float2 ddyUV, RDPTile rdpTile, GPUTile base, uint index) {
    uint width, height;
    gTextures[NonUniformResourceIndex(index)].GetDimensions(width, height);
    const float2 dims = float2(width, height);
    GPUTile tile = base;
    tile.textureIndex = index;
    tile.tcScale = base.tcScale * dims / max(base.textureDimensions.xy, float2(1.0f, 1.0f));
    tile.ulScale = tile.tcScale;
    tile.textureDimensions = float3(dims, 1.0f);
    tile.flags = 0x2; // high resolution, nothing else
    return sampleTexture(otherMode, flags, uv, ddxUV, ddyUV, rdpTile, tile, false);
}

// JFG PORT: ... and the map read between the two mipmaps either side of that.
float4 jfgMapFiltered(float2 uv, float2 duvdx, float2 duvdy, RDPTile rdpTile, GPUTile base, uint index) {
    const float lod = jfgMapLod(duvdx, duvdy, base, index, rdpTile);
    const int low = int(floor(lod));
    return lerp(jfgMapAt(uv, rdpTile, base, index, low), jfgMapAt(uv, rdpTile, base, index, low + 1), lod - float(low));
}

// JFG PORT: an authored normal map's direction (tangent space, green up) on the surface n: the tangent frame from how
// the texture coordinates change across the screen against the surface (the texture's t grows downwards), mixed in by
// strength.
float3 jfgMappedNormal(float3 n, float3 dpdx, float3 dpdy, float2 duvdx, float2 duvdy, float3 mapped, float strength) {
    const float3 dp2perp = cross(dpdy, n);
    const float3 dp1perp = cross(n, dpdx);
    const float3 t = dp2perp * duvdx.x + dp1perp * duvdy.x;
    const float3 b = dp2perp * duvdx.y + dp1perp * duvdy.y;
    const float scale = rsqrt(max(max(dot(t, t), dot(b, b)), 1e-20f));
    const float3 m = mapped * 2.0f - 1.0f;
    const float3 world = normalize(t * scale * m.x - b * scale * m.y + n * max(m.z, 0.05f));
    return normalize(lerp(n, world, saturate(strength)));
}

// JFG PORT: the surface direction tilted by the texture's detail: the texture's brightness taken as a height (height =
// how many world units full white stands out), its change across the screen against how the surface spans the screen
// (dpdx, dpdy) gives the slope (surface gradient, Mikkelsen, "Bump Mapping Unparametrized Surfaces on the GPU").
float3 jfgDetailNormal(float3 n, float3 dpdx, float3 dpdy, float2 heightDeriv, float height) {
    const float3 r1 = cross(dpdy, n);
    const float3 r2 = cross(n, dpdx);
    const float det = dot(dpdx, r1);
    if ((height <= 0.0f) || (abs(det) < 1e-10f)) {
        return n;
    }

    const float3 grad = sign(det) * (heightDeriv.x * r1 + heightDeriv.y * r2) * height;
    return normalize(abs(det) * n - grad);
}

// JFG PORT: High Fidelity, a surface with a material map: its GGX roughness squared and head-on reflectance. Its shine
// is linear light, added after the conversion in RasterPS.
static bool jfgPbr = false;
static float jfgPbrA2 = 1.0f;
static float3 jfgPbrF0 = float3(0.04f, 0.04f, 0.04f);
static float jfgSpecularMetal = 0.0f; // the map's metalness (blue)
static float jfgShineWiden = 0.0f;    // how much wider highlights get over fast-changing bumps (as a GGX a2)
static float jfgPomSun = 1.0f; // parallax: how much of the sun the surface's own relief leaves here
static float3 jfgLightLinear = float3(0.0f, 0.0f, 0.0f); // High Fidelity: light added to the surface, unclamped and linear
static float3 jfgShadeHue = float3(1.0f, 1.0f, 1.0f); // ... and the hue of its vertex colours, which it multiplies
static float jfgProbeShare = 0.0f; // ... and how much of its sky light the probes gave
// ... and what a shiny material mirrors in place of an environment: the sky as much as it is open above (jfgSkyOpen), the
// fill under a roof (grey, at the level ambient). It mirrored the sky everywhere: in a dark cave the hero's soles, seen
// edge-on from behind, shone sky blue (owner, 2026-12-10, level 168 at Level ambient 0).
static float jfgEnvOpen = 1.0f;
static float jfgEnvFill = 0.0f;
// JFG PORT: how far up a see-through sheet of the level faces to be taken for water: within 18 degrees. The game's water lies
// level (its rivers 0.98 and up); at 0.7 (45 degrees) the slanting light shafts of level 92's landing pad passed for water
// and came out as dark panes of it (2026-12-06). rt64_framebuffer_renderer.cpp's jfgWaterTriangles go by the same.
static const float JfgWaterUp = 0.95f;

// JFG PORT: a light's shine (Blinn-Phong) on a surface facing nb, seen from the camera; shine = strength x how shiny
// the texture is there. High Fidelity: GGX (height-correlated Smith, Schlick's Fresnel).
float3 jfgShine(float3 nb, float3 p, float3 toLight, float3 color, float shine, float sharpness) {
    if ((shine <= 0.0f) || (dot(nb, toLight) <= 0.0f)) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    if (jfgPbr) {
        const float3 pv = normalize(jfgFrame[0].camera.xyz - p);
        const float3 ph = normalize(toLight + pv);
        const float nl = saturate(dot(nb, toLight));
        const float nv = max(dot(nb, pv), 1e-3f);
        const float nh = saturate(dot(nb, ph));
        const float d = nh * nh * (jfgPbrA2 - 1.0f) + 1.0f;
        const float dist = jfgPbrA2 / max(3.14159265f * d * d, 1e-5f);
        const float vis = 0.5f / max(nl * sqrt(nv * nv * (1.0f - jfgPbrA2) + jfgPbrA2) + nv * sqrt(nl * nl * (1.0f - jfgPbrA2) + jfgPbrA2), 1e-4f);
        // The highlight's shape is GGX's, its strength the specular map's as without High Fidelity: GGX's distribution scaled
        // to peak at 1 where the surface faces halfway between light and camera (as Blinn-Phong's does), Fresnel lifting it
        // a little towards grazing. With a non-metal's real 4 % reflectance the map's shine came out 20 to 75 times weaker
        // than without High Fidelity and the shiny ground of level 168 went matte (owner, 2026-12-10: "in non high fidelity
        // we have a shiny ground which I like"); with the full GGX term at its strength, the visibility term and Fresnel
        // washed the floor white seen along it. Metals keep their colour's tint.
        const float lobe = saturate(dist * 3.14159265f * jfgPbrA2);
        const float rise = pow(1.0f - saturate(dot(toLight, ph)), 5.0f);
        const float3 tint = lerp((1.0f + 0.5f * rise).xxx, jfgPbrF0 + (1.0f - jfgPbrF0) * rise, jfgSpecularMetal);
        return pow(max(color, 0.0f), 2.2f) * shine * jfgFrame[0].hifi3.w * lobe * tint * nl;
    }

    // Widened over fast-changing bumps as High Fidelity's is (exponent s as a GGX a2 = 2 / (s + 2)), its peak lowered by as
    // much so the sheen stays as bright overall: the specks become an even shine instead of glitter.
    const float a2 = 2.0f / (max(sharpness, 1.0f) + 2.0f);
    const float a2Wide = min(a2 + jfgShineWiden, 1.0f);
    const float s = max(2.0f / a2Wide - 2.0f, 1.0f);
    const float3 v = normalize(jfgFrame[0].camera.xyz - p);
    const float3 h = normalize(toLight + v);
    return color * shine * (a2 / a2Wide) * pow(saturate(dot(nb, h)), s);
}

// JFG PORT: the shadow of the frame light at pos (a character's own light direction, from the same torch or lamp).
float jfgShadowAt(float3 p, float3 n, float3 pos, uint lightCount, float darkness) {
    for (uint i = 0; i < lightCount; i++) {
        const JfgLight light = jfgLights[i];
        if (distance(light.posRadius.xyz, pos) < 4.0f) {
            return jfgShadowVisibility(p, n, light, darkness);
        }
    }

    return 1.0f;
}

#if defined(MULTISAMPLING)
Texture2DMS<float> gBackgroundDepth : register(t2, space3);

float sampleBackgroundDepth(int2 pixelPos, uint sampleCount) {
    float v = gBackgroundDepth.Load(pixelPos, 0);
    if (sampleCount >= 2) {
        v += gBackgroundDepth.Load(pixelPos, 1);
    }

    if (sampleCount >= 4) {
        v += gBackgroundDepth.Load(pixelPos, 2);
        v += gBackgroundDepth.Load(pixelPos, 3);
    }

    if (sampleCount >= 8) {
        v += gBackgroundDepth.Load(pixelPos, 4);
        v += gBackgroundDepth.Load(pixelPos, 5);
        v += gBackgroundDepth.Load(pixelPos, 6);
        v += gBackgroundDepth.Load(pixelPos, 7);
    }

    return v / float(sampleCount);
}
#elif defined(DYNAMIC_RENDER_PARAMS) || defined(SPEC_CONSTANT_RENDER_PARAMS) || defined(LIBRARY)
Texture2D<float> gBackgroundDepth : register(t2, space3);

float sampleBackgroundDepth(int2 pixelPos, uint sampleCount) {
    return gBackgroundDepth.Load(int3(pixelPos, 0));
}
#endif

// JFG PORT: High Fidelity's water (linear light). What's under it comes from jfgWaterPicture, the scene before any
// see-through draw, with each pixel's distance from the camera along the view direction in alpha; what it mirrors and how
// deep it is come from rays (jfgTraceSolid).
//
#include "JfgWater.hlsli"

// A point of the world in the scene's picture: xy = uv, z = distance along the view direction (<= 0 behind the camera).
float3 jfgWaterProject(float3 p, float aspect, JfgFrame f) {
    const float3 v = f.worldToView[0].xyz * p.x + f.worldToView[1].xyz * p.y + f.worldToView[2].xyz * p.z + f.worldToView[3].xyz;
    const float z = -v.z;
    const float2 ndc = v.xy / (max(z, 0.001f) * float2(aspect * f.reflect.z, f.reflect.z));
    return float3(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f, z);
}

// JFG PORT: High Fidelity's fire. The nearest fire (jfgFrame's fires: the bottom of the flames and their height) within
// reach of a point (w = 0 when there is none), and how bright it is now.
float4 jfgNearFire(float3 p, JfgFrame f, out float flicker) {
    flicker = 1.0f;
    float4 nearest = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float best = 1e9f;
    for (uint i = 0; i < 8; i++) {
        if (float(i) >= f.hifi13.x) {
            break;
        }

        // Within the flames' column: about their width across, from just below them to a little above.
        const float4 fire = f.fires[i];
        const float d = distance(p.xz, fire.xz);
        if ((d < max(fire.w * 0.45f, 25.0f)) && (p.y > fire.y - 15.0f) && (p.y < fire.y + fire.w * 1.2f) && (d < best)) {
            best = d;
            const float4 row = f.fireFlicker[i / 4];
            const uint c = i % 4;
            nearest = fire;
            flicker = (c == 0) ? row.x : ((c == 1) ? row.y : ((c == 2) ? row.z : row.w));
        }
    }

    return nearest;
}

// How bright High Fidelity's fires' light is now around p, against its average (1): the light the probes gathered is averaged over
// many frames, so near a fire it would stay still while the fire's own light swings; it takes the same swing, fading out with
// distance (2026-12-10: the fire's light on a campfire room's walls looked still). fireLight is the light's own swing (1 when
// the lighting tool holds that light steady).
float jfgFireLightNow(float3 p, JfgFrame f) {
    float k = 1.0f;
    for (uint i = 0; i < 8; i++) {
        if (float(i) >= f.hifi13.x) {
            break;
        }

        const float4 fire = f.fires[i];
        const float reach = max(fire.w * 6.0f, 500.0f);
        const float w = saturate(1.0f - distance(p, fire.xyz + float3(0.0f, fire.w * 0.5f, 0.0f)) / reach);
        const float4 row = f.fireLight[i / 4];
        const uint c = i % 4;
        const float light = (c == 0) ? row.x : ((c == 1) ? row.y : ((c == 2) ? row.z : row.w));
        k *= lerp(1.0f, light, w);
    }

    return k;
}

// Smooth noise in 3D, from two layers of the 2D noise.
float jfgFireNoise(float3 p) {
    const float y = floor(p.y);
    const float u = frac(p.y) * frac(p.y) * (3.0f - 2.0f * frac(p.y));
    return lerp(jfgWaterNoise(p.xz + y * float2(17.3f, 31.7f)), jfgWaterNoise(p.xz + (y + 1.0f) * float2(17.3f, 31.7f)), u);
}

// A see-through draw by a fire (linear light): its bright, warm parts glow in HDR, tongues of brighter and darker flame rise
// through it, it pulses with the fire's light, and it fades out where it meets what's behind it (the ground, the logs).
void jfgHifiFlame(inout float3 color, inout float alpha, float3 world, float2 pixel, float4 fire, float flicker, JfgFrame f) {
    const float t = f.hifi4.x;
    const float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
    const float warm = saturate((color.r - color.b) / max(color.r, 1e-3f));
    const float up = saturate((world.y - fire.y) / max(fire.w, 1.0f)); // 0 at the bottom of the flames, 1 at their top
    const float tongues = jfgFireNoise(world * float3(0.08f, 0.045f, 0.08f) + float3(0.0f, -t * 2.1f, 0.0f)) * 0.65f +
        jfgFireNoise(world * float3(0.19f, 0.11f, 0.19f) + float3(3.1f, -t * 3.9f, 1.7f)) * 0.35f;
    const float motion = saturate(f.hifi13.z);
    color *= lerp(1.0f, 0.7f + 0.6f * tongues, motion * 0.8f);
    alpha *= lerp(1.0f, saturate(0.3f + 1.2f * tongues), motion * 0.5f * smoothstep(0.6f, 0.95f, up)); // licking at the tips only
    // The game blends its flames over the scene in its gamma-encoded colours; blended in linear light their faint red fringe
    // came out about twice as bright, a big red ghost around the fire (2026-12-10, level 168's campfire). As faint as the game
    // has it over a dark background (a^2.2); the solid core is unchanged.
    alpha = pow(saturate(alpha), 2.2f);
    color *= 1.0f + f.hifi13.y * 4.0f * smoothstep(0.25f, 0.7f, luma) * warm;
    color *= flicker;
    if ((f.hifi12.w > 0.5f) && (f.hifi13.w > 0.0f)) {
        uint width, height;
        jfgWaterPicture.GetDimensions(width, height);
        const float behind = jfgWaterPicture.Load(int3(clamp(int2(pixel), int2(0, 0), int2(width, height) - 1), 0)).a;
        const float here = jfgWaterProject(world, float(width) / float(height), f).z;
        alpha *= saturate((behind - here) / (14.0f * f.hifi13.w));
    }
}

#include "JfgAir.hlsli"

// JFG PORT: High Fidelity's rain rings: drops landing on still water at random spots, each ring spreading and fading. The slope
// they give the surface (xz), for a normal.
float2 jfgRainRings(float2 xz, float t) {
    const float Cell = 9.0f;
    const float2 base = floor(xz / Cell);
    float2 slope = 0.0f;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            const float2 c = base + float2(x, y);
            const float h = frac(sin(dot(c, float2(12.9898f, 78.233f))) * 43758.5453f);
            const float cycle = t / 0.9f + h;
            const float phase = frac(cycle);
            const float k = floor(cycle) + h * 31.0f;
            const float2 centre = (c + float2(frac(sin(k * 3.17f) * 43758.5453f), frac(sin(k * 7.31f) * 43758.5453f))) * Cell;
            const float2 away = xz - centre;
            const float r = length(away);
            const float ring = r - phase * 5.0f;
            const float wave = exp(-ring * ring * 1.5f) * (1.0f - phase) * sin(ring * 5.0f);
            slope += (r > 0.01f) ? (away / r) * wave : 0.0f;
        }
    }

    return slope;
}

// What characters do to the water (jfgRipples, from the port): the slope it gives the surface at p, for its normal,
// how much splash foam lies there, and how churned the water is (wash).
// Something coming down into the water, or leaving it, sends out a ring: a front moving outwards with a few lower crests
// behind it, widening, flattening and lengthening as it goes. The harder the water was hit, the bigger the ring: higher,
// longer waves that travel faster and last longer.
// Something moving through the water leaves a wake, not a ring a step: each piece of its path spreads sideways as it ages,
// so the two edges open into a V behind it, with the water between them churned. The pieces overlap along the path, so
// the edges run on unbroken; the faster it went, the higher and wider the wake.
float2 jfgWaterRings(float3 p, float footprint, JfgFrame f, out float splash, out float wash) {
    splash = 0.0f;
    wash = 0.0f;
    float2 slope = float2(0.0f, 0.0f);
    const uint count = min(uint(f.hifi21.x), uint(JFG_RIPPLES));
    for (uint i = 0; i < count; i++) {
        const float4 ring = jfgRipples[i * 2];
        // On this water: another pool above or below keeps its own.
        if (abs(ring.y - p.y) > 12.0f) {
            continue;
        }

        const float age = ring.w;
        const float2 away = p.xz - ring.xz;
        const float4 heading = jfgRipples[i * 2 + 1]; // the way its maker went and how fast (0: a ring), and how hard
        const float strength = heading.w;
        if (heading.z > 0.0f) {
            // A piece of a wake: as long along the path as the pieces lie apart, its two edges this far out by now.
            const float speed = max(heading.z, 20.0f);
            const float t = age / clamp(260.0f / speed, 0.8f, 2.2f); // as FramebufferRenderer's jfgRippleLife
            const float along = dot(away, heading.xy);
            const float window = exp(-along * along / 64.0f);
            if ((t >= 1.0f) || (window < 0.02f)) {
                continue;
            }

            const float2 across = float2(-heading.y, heading.x);
            const float lat = dot(away, across);
            const float out_ = 2.5f + 0.25f * speed * age; // half the wake's width here
            const float sigma = 1.6f + 2.4f * t;
            const float u = (abs(lat) - out_) / sigma;
            const float fade = saturate(age * 15.0f) * (1.0f - t) * window * strength;
            if (abs(u) < 4.0f) {
                // A short train of crests, the highest at the wake's edge: its slope across the path. Fresh, the edge foams.
                const float crest = exp(-u * u * 0.3f) * (-0.6f * u * cos(2.0f * u) - 2.0f * sin(2.0f * u));
                slope += across * (((lat < 0.0f) ? -1.0f : 1.0f) * crest / sigma * fade * 1.4f);
                splash += fade * exp(-u * u) * saturate(1.0f - t * 2.5f) * 0.7f;
            }

            wash += fade * (1.0f - t) * (1.0f - smoothstep(out_ * 0.4f, out_ + sigma, abs(lat))); // settles before the edges flatten
            continue;
        }

        const float big = 0.75f + 0.25f * strength; // 1 for a step into it, 1.75 for the hardest landing
        const float r = length(away);
        const float front = 1.5f + 24.0f * sqrt(big) * age;
        const float width = (2.0f + 3.2f * age) * big;
        const float behind = (r - front) / width; // 0 at the front, negative inside it
        if ((behind > 2.2f) || (behind < -4.0f)) {
            continue;
        }

        // A sharp leading edge, a longer tail of crests left behind it.
        const float envelope = (behind > 0.0f) ? exp(-behind * behind * 2.2f) : exp(-behind * behind * 0.4f);
        const float fade = saturate(age * 10.0f) * exp(-age * 1.15f / big) / sqrt(1.0f + front * 0.1f);
        const float wave = sin((r - front) * (1.5f / (big * (1.0f + 0.3f * age))));
        slope += (away / max(r, 0.5f)) * (wave * envelope * fade * strength * smoothstep(0.0f, 1.5f, r));
        // Where something came down hard the water is white for a moment, out to the ring it threw up.
        splash += saturate(strength - 1.2f) * saturate(1.0f - age / (0.6f + 0.2f * strength)) * saturate(1.0f - r / (5.0f * big + front));
    }

    // Not where a pixel covers more water than a crest is long: they would only flicker. And no steeper than water stands.
    slope *= 0.42f * f.hifi21.y * (1.0f - smoothstep(1.5f, 4.5f, footprint));
    const float steep = length(slope);
    return (steep > 1.2f) ? (slope * (1.2f / steep)) : slope;
}

// The sky a mirror shows where its ray gets out (linear light): paler towards the horizon, and the clouds the sky has
// over that way, from the same weather the sky pass draws them from.
// High Fidelity's sky as the sky pass drew it, in a direction: the probe it draws each frame round the camera (longitude
// across, latitude down; HifiSkyPS's probe mode).
float3 jfgSkyProbeAt(float3 dir) {
    const float2 uv = float2(atan2(dir.x, dir.z) / 6.2831853f + 0.5f, 0.5f - asin(clamp(dir.y, -1.0f, 1.0f)) / 3.1415927f);
    return jfgSkyProbe.SampleLevel(gLinearWrapClampSampler, uv, 0).rgb;
}

// What the water mirrors of the sky. With the sky pass's probe, the sky as drawn: its colours, its clouds and the glow round the
// sun at their own brightness, so a sunset lights the water as it lights the sky. (Made from the sky light, a level's lighting
// figure that dims with the sun, the water stayed a dark brown under a bright orange sunset.) Without it (the game's own sky
// kept, or a scene with no sky drawn last frame), from the sky light as before.
float3 jfgWaterSky(float3 p, float3 dir, float3 skyLight, float3 sunLight, JfgFrame f) {
    if (f.skyGlow.w > 0.5f) {
        // A little over half as bright: the reflections' strength was set against the sky light, and at full brightness a clear
        // day's sky washed out the shallows the water should let one see.
        return jfgSkyProbeAt(normalize(float3(dir.x, max(dir.y, 0.01f), dir.z))) * 0.55f;
    }

    float3 sky = skyLight * lerp(1.1f, 0.5f, saturate(dir.y * 1.6f));
    // The painted sky (the Sky tab): its own gradient and sun glow, at the sky light's brightness.
    if ((f.hifi5.z > 0.5f) && (f.skyAir.w > 0.0f)) {
        const float3 overhead = jfgPaintedSky(float3(0.0f, 1.0f, 0.0f), f.sunDir.xyz, f);
        const float scale = dot(skyLight, float3(0.2126f, 0.7152f, 0.0722f)) / max(dot(overhead, float3(0.2126f, 0.7152f, 0.0722f)), 1e-3f);
        sky = lerp(sky, jfgPaintedSky(dir, f.sunDir.xyz, f) * scale * 0.8f, f.skyAir.w);
    }
    if ((f.hifi5.z > 0.5f) && (f.hifi4.y > 0.0f) && (dir.y > 0.02f)) {
        const float t = (f.hifi6.z + f.hifi4.z * 0.5f - p.y) / dir.y;
        // The sky pass carves its clouds out of this weather, so only the densest of it shows as cloud; soft-edged here, as the
        // ripples blur a mirror image anyway (hard-edged white shapes on the water read as a fault).
        const float weather = jfgCloudWeather(p.xz + dir.xz * t, f);
        const float cloud = smoothstep(0.25f, 1.0f, weather) * smoothstep(0.02f, 0.12f, dir.y);
        const float skyLuma = dot(skyLight, float3(0.2126f, 0.7152f, 0.0722f));
        sky = lerp(sky, (skyLuma * 1.2f + sunLight * 0.12f) * f.hifi7.x, cloud * 0.6f);
    }

    return sky;
}

#ifdef JFG_RAY_QUERY
// For a point under High Fidelity's water: how far towards the eye until the view comes out of the water (-1: it doesn't
// pass through any, or something solid of the level stands between). Only the level is asked: its see-through surfaces
// that face up or down are water. Tells a see-through draw's two turns apart (RASTER_JFG_UNDER, RASTER_JFG_OVER).
float jfgWaterOver(float3 p, float3 eye, JfgFrame f) {
    const float3 toEye = eye - p;
    const float dist = length(toEye);
    RayDesc ray;
    ray.Origin = p;
    ray.Direction = toEye / max(dist, 0.001f);
    ray.TMin = 0.05f;
    ray.TMax = min(dist, 4000.0f);
    for (uint attempt = 0; attempt < 3; attempt++) {
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
        query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return -1.0f;
        }

        const uint first = query.CommittedPrimitiveIndex() * 3; // the level's is the only opaque part, and the first
        if ((jfgCutTiles.Load((first / 3) * 4) & JfgSeeThroughTile) == 0) {
            return -1.0f;
        }

        const float3 a = asfloat(jfgScenePositions.Load3(jfgSceneIndices.Load(first * 4) * 16));
        const float3 b = asfloat(jfgScenePositions.Load3(jfgSceneIndices.Load((first + 1) * 4) * 16));
        const float3 c = asfloat(jfgScenePositions.Load3(jfgSceneIndices.Load((first + 2) * 4) * 16));
        const float3 n = cross(b - a, c - a);
        if (abs(n.y) > 0.7f * length(n)) {
            return query.CommittedRayT();
        }

        ray.TMin = query.CommittedRayT() + 0.05f;
    }

    return -1.0f;
}
#endif

// The distance along the view of what the scene's picture shows: its alpha (HifiWaterDepthPS), but where nothing was drawn
// (JFG_PICTURE_NOTHING there, or most of the way to it where a blend of neighbours took some in), further than anything.
// (Told by the far plane's distance for a while, which the picture had there: that distance is worked out from the game's
// projection each frame and comes out up to 1 % different from one frame to the next while the camera moves, so on some
// frames the sky counted as a thing 15000 units off, and all the open water mirrored it: the water flickered.)
float jfgPictureDistance(float alpha) {
    return (alpha > JFG_PICTURE_NOTHING * 0.8f) ? 1e6f : alpha;
}

// Where a pixel of the scene's picture is, in view space (the camera at 0, looking down -z), from its distance.
float3 jfgPictureViewPos(int2 px, float2 size, float aspect, JfgFrame f) {
    const float z = jfgPictureDistance(jfgWaterPicture.Load(int3(px, 0)).a);
    const float2 ndc = float2((float(px.x) + 0.5f) / size.x * 2.0f - 1.0f, 1.0f - (float(px.y) + 0.5f) / size.y * 2.0f);
    return float3(ndc.x * z * aspect * f.reflect.z, ndc.y * z * f.reflect.z, -z);
}

// The way the surface at a pixel of the picture faces, in view space, towards the camera: from its neighbours, on each axis the
// one nearer in distance, so an edge doesn't take in what's behind it.
float3 jfgPictureNormal(int2 px, float2 size, float aspect, JfgFrame f) {
    const int2 last = int2(size) - 1;
    const float3 c = jfgPictureViewPos(px, size, aspect, f);
    const float3 l = jfgPictureViewPos(clamp(px - int2(1, 0), int2(0, 0), last), size, aspect, f);
    const float3 r = jfgPictureViewPos(clamp(px + int2(1, 0), int2(0, 0), last), size, aspect, f);
    const float3 u = jfgPictureViewPos(clamp(px - int2(0, 1), int2(0, 0), last), size, aspect, f);
    const float3 d = jfgPictureViewPos(clamp(px + int2(0, 1), int2(0, 0), last), size, aspect, f);
    const float3 dx = (abs(r.z - c.z) < abs(c.z - l.z)) ? (r - c) : (c - l);
    const float3 dy = (abs(d.z - c.z) < abs(c.z - u.z)) ? (d - c) : (c - u);
    float3 n = cross(dx, dy);
    const float nLength = length(n);
    n = (nLength > 1e-6f) ? (n / nLength) : float3(0.0f, 0.0f, 1.0f);
    return (dot(n, -c) < 0.0f) ? -n : n;
}

// The height in the world of what the scene's picture shows at a pixel, from its distance there.
float jfgPictureWorldY(int2 px, float z, float2 size, float aspect, JfgFrame f) {
    const float2 ndc = float2((float(px.x) + 0.5f) / size.x * 2.0f - 1.0f, 1.0f - (float(px.y) + 0.5f) / size.y * 2.0f);
    return (f.viewToWorld[0].y * ndc.x * aspect * f.reflect.z + f.viewToWorld[1].y * ndc.y * f.reflect.z - f.viewToWorld[2].y) * z + f.viewToWorld[3].y;
}

// Without ray tracing (High Fidelity on Low, a card without it, or Ray Tracing off): what the water's mirror image meets in
// the scene's picture from before the water (jfgWaterPicture, with jfgPictureDistance for how far each pixel is).
// The mirrored ray is followed across the picture, not through the world: from the water's pixel in a straight line towards
// the point of the picture the ray heads for at any distance, in steps of a few pixels (shorter at first), with the ray's own
// distance at each step (1 / distance changes evenly along a line on the screen). So the steps are as fine as the picture
// however far the ray has to go. (They were 28 steps along the ray in the world, out to 3000 units and hundreds of units
// apart by then: water in front of an island far across the sea has further than that to go to it.)
// Where a step lands behind what the picture shows, the stretch since the last step is halved down to the spot, which counts
// if the picture's distance there is about the ray's: where it's far nearer, the ray only passed behind something in front of
// it (a character, a post) and goes on. What the picture shows under the water (an island's sunken foot, the bed) never
// stops the ray: it lies below the mirror.
// (All of that needs the picture's true distances. While HifiWaterDepthPS took the depth buffer to run over the whole range,
// which the game's viewport doesn't quite, they were too near by a sixth at 1000 units and by half at 5000: an island's
// sunken side read as standing over the water and nearer than the water in front of it, the rays from there went "behind"
// it at once, matched nothing, and mirrored the sky. That was the bright band between every island and its reflection,
// about as many pixels high for a far island as for a near one, and higher the higher the camera.)
// rgb, and how sure (a): less towards the picture's sides, 0 where the ray meets nothing, so the sky's colour shows there. A
// ray that leaves by the top (what the near water mirrors is mostly over the picture's top) takes the top rows' colour around
// where it left, blurred wide (one row's colour drew straight streaks down the water): more of the same trees or walls rather
// than the sky's colour under a forest. A spot the ray could only reach from behind (an island's top, which the camera sees
// from above, met by a ray going up from the water before it) is the underside the picture doesn't have: dark, as ray tracing
// shows it. kind: 1 met something, 2 left by the top, 0 neither (view 44).
float4 jfgWaterScreenReflection(float3 origin, float3 R, float2 size, float aspect, float2 pixel, JfgFrame f, out int kind) {
    kind = 0;
    const float waterY = origin.y - 2.0f; // the origin is 1.5 over the water
    const float Nothing = 50000.0f; // further than anything drawn: jfgPictureDistance where nothing was
    const float Near = 0.99f; // the picture's distance comes a little off the true one: a ray this close in front counts as there
    const int2 last = int2(size) - 1;
    const float2 tanHalf = float2(aspect * f.reflect.z, f.reflect.z);
    const float3 v0 = f.worldToView[0].xyz * origin.x + f.worldToView[1].xyz * origin.y + f.worldToView[2].xyz * origin.z + f.worldToView[3].xyz;
    const float3 dv = f.worldToView[0].xyz * R.x + f.worldToView[1].xyz * R.y + f.worldToView[2].xyz * R.z;
    const float z0 = -v0.z;
    if (z0 <= 1.0f) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // The ray's far end: further than anything is drawn, or just short of the camera's own plane where it comes this way.
    const float tEnd = (dv.z > 1e-5f) ? min(30000.0f, (z0 - 1.0f) / dv.z) : 30000.0f;
    const float3 v1 = v0 + dv * tEnd;
    const float z1 = -v1.z;
    const float2 uv0 = float2(v0.x / (z0 * tanHalf.x), -v0.y / (z0 * tanHalf.y)) * 0.5f + 0.5f;
    const float2 uv1 = float2(v1.x / (z1 * tanHalf.x), -v1.y / (z1 * tanHalf.y)) * 0.5f + 0.5f;
    const float2 across = uv1 - uv0;
    const float k0 = 1.0f / z0;
    const float k1 = 1.0f / z1;

    // How much of that line lies on the picture, and whether it leaves by the top.
    float uMax = 1.0f;
    bool byTop = false;
    if (across.x > 1e-6f) {
        uMax = min(uMax, (1.0f - uv0.x) / across.x);
    }
    else if (across.x < -1e-6f) {
        uMax = min(uMax, uv0.x / -across.x);
    }

    if (across.y > 1e-6f) {
        uMax = min(uMax, (1.0f - uv0.y) / across.y);
    }
    else if (across.y < -1e-6f) {
        const float uTop = uv0.y / -across.y;
        if (uTop < uMax) {
            uMax = uTop;
            byTop = true;
        }
    }

    uMax = saturate(uMax);
    const float lengthPx = length(across * uMax * size);
    const int MaxSteps = 48;
    const int steps = clamp(int(lengthPx / max(size.y / 360.0f, 2.0f)) + 1, 8, MaxSteps);
    const float perPixel = uMax / max(lengthPx, 1.0f);
    // Each pixel's steps start a little further on than its neighbours' (interleaved gradient noise), so the steps don't
    // show as bands; the anti-aliasing blends them.
    const float dither = frac(52.9829189f * frac(dot(pixel, float2(0.06711056f, 0.00583715f))));
    float uBefore = 0.0f;
    bool wasInFront = true;
    for (int i = 0; i < MaxSteps; i++) {
        if (i >= steps) {
            break;
        }

        const float s = (float(i) + dither) / float(steps);
        const float u = uMax * s * (0.35f + 0.65f * s);
        const float z = 1.0f / lerp(k0, k1, u);
        const int2 atPx = clamp(int2((uv0 + across * u) * size), int2(0, 0), last);
        const float scene = jfgPictureDistance(jfgWaterPicture.Load(int3(atPx, 0)).a);
        const bool behind = (z > scene * Near) && (scene < Nothing) && (jfgPictureWorldY(atPx, scene, size, aspect, f) >= waterY);
        if (behind) {
            float uHit = u;
            if (wasInFront) {
                float lo = uBefore;
                for (int j = 0; j < 5; j++) {
                    const float mid = (lo + uHit) * 0.5f;
                    const float zMid = 1.0f / lerp(k0, k1, mid);
                    const int2 midPx = clamp(int2((uv0 + across * mid) * size), int2(0, 0), last);
                    const float sceneMid = jfgPictureDistance(jfgWaterPicture.Load(int3(midPx, 0)).a);
                    if ((zMid > sceneMid * Near) && (sceneMid < Nothing) && (jfgPictureWorldY(midPx, sceneMid, size, aspect, f) >= waterY)) {
                        uHit = mid;
                    }
                    else {
                        lo = mid;
                    }
                }
            }

            const float2 hit = uv0 + across * uHit;
            const float zHit = 1.0f / lerp(k0, k1, uHit);
            const int2 hitPx = clamp(int2(hit * size), int2(0, 0), last);
            const float sceneHit = jfgPictureDistance(jfgWaterPicture.Load(int3(hitPx, 0)).a);
            // About the ray's distance: within a twentieth of it, or what the ray covers in two pixels (far over the sea,
            // skimming the water, that is hundreds of units).
            const float about = max(max(20.0f, zHit * 0.05f), abs(k0 - k1) * zHit * zHit * perPixel * 2.0f);
            if (zHit - sceneHit < about) {
                const float2 edge = saturate(min(hit, 1.0f - hit) * float2(12.0f, 8.0f));
                const float3 facing = jfgPictureNormal(hitPx, size, aspect, f);
                // Nearly a sign test: far off, the mirrored ray climbs only a little, so it meets an island's top at a slant.
                const float behindIt = smoothstep(0.002f, 0.015f, dot(facing, dv));
                kind = 1;
                return float4(jfgWaterPicture.SampleLevel(gLinearClampClampSampler, saturate(hit), 0).rgb * lerp(1.0f, 0.18f, behindIt), edge.x * edge.y);
            }
        }

        wasInFront = !behind;
        uBefore = u;
    }

    if (byTop) {
        const float x = uv0.x + across.x * uMax;
        const float side = saturate(min(x, 1.0f - x) * 12.0f);
        // Only what the top rows have that is something: where they show the sky (nothing drawn, the far plane's
        // distance), the sky this ray really points at is the mirror image (jfgWaterSky), which the caller has.
        // The top rows' sky is the sky low over the horizon, and the near water mirrors the sky high up.
        float3 top = float3(0.0f, 0.0f, 0.0f);
        float things = 0.0f;
        for (int k = 0; k < 9; k++) {
            const float2 tap = float2(saturate(x + (float(k % 3) - 1.0f) * 0.04f), (0.5f + float(k / 3) * 0.03f * size.y) / size.y);
            const float4 seen = jfgWaterPicture.SampleLevel(gLinearClampClampSampler, tap, 0);
            // Nor what they show under the water (looking down on open water the top rows are the sea bed, and the
            // far water mirrored it: a pale band along the picture's top, in streaks).
            const int2 tapPx = clamp(int2(tap * size), int2(0, 0), last);
            const float tapZ = jfgPictureDistance(jfgWaterPicture.Load(int3(tapPx, 0)).a);
            const float thing = (jfgPictureWorldY(tapPx, tapZ, size, aspect, f) < origin.y - 4.5f) ? 0.0f : (1.0f - smoothstep(9000.0f, 12000.0f, tapZ));
            top += seen.rgb * thing;
            things += thing;
        }

        kind = 2;
        return float4(top / max(things, 1e-3f), side * 0.7f * (things / 9.0f));
    }

    return float4(0.0f, 0.0f, 0.0f, 0.0f);
}

float3 jfgHifiWater(float3 surface, float2 pixel, float3 tint, float levelAmbient, float3 lampShine) {
    const JfgFrame f = jfgFrame[0];
    uint width, height;
    jfgWaterPicture.GetDimensions(width, height);
    const float2 size = float2(width, height);
    const float aspect = size.x / size.y;
    const float2 uv = pixel / size;
    // The view's own eye: f.camera is the game's camera, which a fly camera or an in-between frame leaves behind.
    const float3 eye = f.viewToWorld[3].xyz;
    // With multisampling a pixel at a triangle's edge gets a position from beyond the triangle, far off when the water is seen
    // edge-on: there, the spot on the level surface this pixel's own ray meets instead. Only there: it's off by a few units
    // with distance, which would make the patterns slide as the camera moves.
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float3 viewRay = float3(ndc.x * aspect * f.reflect.z, ndc.y * f.reflect.z, -1.0f);
    const float3 worldRay = f.viewToWorld[0].xyz * viewRay.x + f.viewToWorld[1].xyz * viewRay.y + f.viewToWorld[2].xyz * viewRay.z;
    const float3 onPlane = (abs(worldRay.y) > 0.001f) ? (eye + worldRay * ((surface.y - eye.y) / worldRay.y)) : surface;
    const float3 p = (distance(onPlane, surface) > 20.0f) ? onPlane : surface;
    const float3 toEye = eye - p;
    const float dist = length(toEye);
    const float3 V = toEye / max(dist, 0.001f);
    const float zWater = max(jfgWaterProject(p, aspect, f).z, 1.0f);
    const float3 up = float3(0.0f, 1.0f, 0.0f);

    // Ripples. How much of the water one pixel covers (world units along the view) decides which of them still show.
    const float footprint = dist * 2.0f * f.reflect.z / size.y / max(V.y, 0.04f);
    const float near = saturate(1.0f - dist / 1500.0f);
    const float3 waves = jfgWaterWaves(p.xz, footprint, f);
    const float2 rings = (f.hifi19.x > 0.0f) ? jfgRainRings(p.xz, f.hifi4.x) * saturate(f.hifi19.x * 2.0f) * 0.35f * near : 0.0f; // rain on it
    const float tilt = f.hifi9.y * lerp(0.6f, 2.0f, near);
    // ... and the rings and wakes characters leave in it; churned water is choppy in small.
    float splash = 0.0f;
    float wash = 0.0f;
    float2 wading = ((f.hifi21.x > 0.5f) && (f.hifi21.y > 0.0f)) ? jfgWaterRings(p, footprint, f, splash, wash) : float2(0.0f, 0.0f);
    wash = saturate(wash);
    if (wash > 0.01f) {
        const float churnTime = f.hifi4.x * 2.5f;
        const float2 chop = jfgWaterNoiseD(p.xz / 1.7f + float2(churnTime, -churnTime * 0.7f)).yz + jfgWaterNoiseD(p.xz / 0.8f - float2(churnTime * 1.3f, churnTime)).yz * 0.6f;
        wading += chop * (wash * 0.22f * (1.0f - smoothstep(1.0f, 3.0f, footprint)));
    }

    const float3 n = normalize(float3(-waves.y * tilt - rings.x - wading.x, 1.0f, -waves.z * tilt - rings.y - wading.y));
    if ((f.hifi12.y > 6.5f) && (f.hifi12.y < 7.5f)) {
        return float3(n.x * 2.0f + 0.5f, n.y, n.z * 2.0f + 0.5f) * 0.3f;
    }

    const float lit = (f.sunDir.w > 0.5f) ? (jfgSunVisibility(p, up, 1.0f) * jfgCloudLit(p, f)) : 0.0f;
    const float3 sunHue = pow(f.sunColor.rgb / max(max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b)), 1e-3f), 2.2f);
    const float3 sunLight = sunHue * f.hifi.x * lit;
    const float3 skyLight = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;

    // How far the view goes on through the water before it meets the bed. What's under the water is the picture's, which shows
    // what the straight view meets, so the way through the water is to that very spot: as deep as it lies, at the slant the
    // view has once bent down into the water (over a level bed, just the bent view's way to it). The bent view's own way to
    // whatever it met stood here first. Seen at a slant it dives far short of what the picture shows at that pixel, so each
    // sunken block's outline in the water's depth lay well off its outline in the picture, further with depth: over level
    // 229's sea, hundreds of units deep, pale and dark sheets with hard straight edges lay beside every sunken wall.
    // With ray tracing a ray along the straight view tells the level's distance, as some river beds write no depth (level
    // 47's has none at all, and an assumed depth left no colour by depth and no shallows), and the picture's distance what
    // swims or stands in the water (below). Without, the picture's distance alone.
    const float3 into = refract(-V, up, 0.75f);
    const float MaxAlong = 900.0f;
    const float Nothing = 50000.0f; // further than anything drawn: jfgPictureDistance where nothing was
    const float bentPerStraight = max(V.y, 0.02f) / max(-into.y, 0.3f);
    float along = 24.0f / max(-into.y, 0.3f);
    bool noBed = false; // the ray met nothing at all
    bool film = false;
#ifdef JFG_RAY_QUERY
    if (f.hifi12.z > 0.5f) {
        const JfgHit bed = jfgTraceSolidOf(p, -V, MaxAlong / bentPerStraight, true, f);
        along = (bed.t >= 0.0f) ? min(bed.t * bentPerStraight, MaxAlong) : MaxAlong;
        noBed = bed.t < 0.0f;
        // At the water's edge a pixel is shared by the water and the bank it laps against, and the water's point at the
        // pixel's middle can lie inside the bank: banks are hollow, so the ray runs through to whatever is far behind,
        // the bend that follows from that depth reads the picture somewhere else altogether, and the pixel came out the
        // deep colour: a blue line along the water's edge. Told by the picture having something nearer than the water at
        // this very pixel and the level lying right at or over the water's point (from a unit under it: the ray skips
        // what is within a quarter unit of its start). A film of water there, as on the pixels beside it. Something that
        // only stands in front of the water (a post, a character) has nothing over the water's point.
        if ((jfgPictureDistance(jfgWaterPicture.Load(int3(clamp(int2(uv * size), int2(0, 0), int2(size) - 1), 0)).a) < zWater) &&
            (jfgTraceSolidOf(p - up, up, 13.0f, true, f).t >= 0.0f)) {
            along = 0.0f;
            noBed = false;
            film = true;
        }
    }
    else
#endif
    {
        // With nothing behind the water: deep, as over open sea with no bed drawn, where the picture has the sky. Unless the
        // level draws a bed without any depth (level 47's river; skyGround.w says so), which the picture's distances can't
        // tell from the sky: there the 36 units or so assumed above.
        const float behind = jfgPictureDistance(jfgWaterPicture.SampleLevel(gLinearClampClampSampler, uv, 0).a);
        if (behind < Nothing) {
            along = min(max(behind - zWater, 0.0f) * dist / zWater * bentPerStraight, MaxAlong);
        }
        else if (f.skyGround.w < 0.5f) {
            along = MaxAlong;
        }
    }

    const float depth = along * -into.y; // straight down

    // What's under it, bent by the ripples: the deeper the water, the further the bed seems to move, as in real water but
    // about three times as much (real refraction over a knee-deep bed is a pixel or two; more than this smears the bed into
    // streaks). A spot of the picture that lies outside it, is nearer than the water, or stands above it (the hero's body,
    // the far bank) isn't what's under this pixel: not bent there.
    const float2 bend = n.xz * (min(depth, 60.0f) * 0.8f * f.hifi11.x / (zWater * 2.0f * f.reflect.z)) * float2(1.0f / aspect, 1.0f);
    const float2 bentUV = uv + bend;
    float4 under = jfgWaterPicture.SampleLevel(gLinearClampClampSampler, bentUV, 0);
    under.a = jfgPictureDistance(under.a);
    float2 underUV = bentUV;
    {
        const float2 bentNdc = float2(bentUV.x * 2.0f - 1.0f, 1.0f - bentUV.y * 2.0f);
        const float bentY = eye.y + (f.viewToWorld[0].y * bentNdc.x * aspect * f.reflect.z + f.viewToWorld[1].y * bentNdc.y * f.reflect.z - f.viewToWorld[2].y) * under.a;
        if (any(bentUV < 0.0f) || any(bentUV > 1.0f) || (under.a < zWater) || (bentY > p.y + 1.0f)) {
            under = jfgWaterPicture.SampleLevel(gLinearClampClampSampler, uv, 0);
            under.a = jfgPictureDistance(under.a);
            underUV = uv;
        }
    }

    // The ray tells the level's distance; the picture shows what the straight view meets. Where that is nearer (a fish over
    // a deep bed), the way through the water ends there: by the bed's distance, level 122's fish, 500 units over
    // their pool's bed, were taken by the water altogether while their fins, drawn after it, lay on a blue sheet. (That one
    // pixel's own distance, not a blend with its neighbours': next to something standing in front of the water a blend
    // comes out too near, and its outline would stay clear of the water's colour.)
#ifdef JFG_RAY_QUERY
    if (f.hifi12.z > 0.5f) {
        const float seen = jfgPictureDistance(jfgWaterPicture.Load(int3(clamp(int2(underUV * size), int2(0, 0), int2(size) - 1), 0)).a);
        if ((seen > zWater) && (seen < Nothing) && !film) {
            along = min(along, (seen - zWater) * dist / zWater * bentPerStraight);
        }
    }
#endif

    if ((f.hifi12.y > 5.5f) && (f.hifi12.y < 6.5f)) {
        return float3(saturate(along / 20.0f), saturate(along / 80.0f), saturate(along / 320.0f)) * 0.3f;
    }
    if ((f.hifi12.y > 1.5f) && (f.hifi12.y < 2.5f)) {
        return saturate(depth / 60.0f).xxx * 0.5f;
    }
    else if ((f.hifi12.y > 0.5f) && (f.hifi12.y < 1.5f)) {
        return under.rgb;
    }

    float3 below = under.rgb;

    // Caustics: soft lines of light moving over the bed, where the sun gets in: none in the shallowest water, fading with depth
    // and where a pixel covers more than a line's width.
    if (f.hifi11.w > 0.0f) {
        const float t = f.hifi4.x * f.hifi9.z;
        const float2 c = (p - V * (along / bentPerStraight)).xz; // the spot the picture shows
        const float r1 = 1.0f - abs(jfgWaterNoise(c / 31.0f + float2(t * 0.11f, t * 0.07f)) * 2.0f - 1.0f);
        const float r2 = 1.0f - abs(jfgWaterNoise(c / 23.0f - float2(t * 0.09f, -t * 0.12f)) * 2.0f - 1.0f);
        const float lines = pow(min(r1, r2), 5.0f) * (1.0f - smoothstep(3.0f, 10.0f, footprint));
        below *= 1.0f + lines * 0.5f * f.hifi11.w * dot(sunLight, float3(0.2126f, 0.7152f, 0.0722f)) * saturate(depth / 6.0f) * exp(-depth / max(f.hifi9.w, 1.0f));
    }

    // Colour by depth: Beer-Lambert over the way through the water, what the deep colour lacks is taken most; the water's own
    // colour takes over as the view goes in.
    const float3 absorb = (1.2f - f.hifi10.rgb) * 0.45f / max(f.hifi9.w, 1.0f);
    // Nothing shows through from as deep as the way through the water is followed, or beyond: over open sea with no bed the
    // picture under the water is the sky's, which showed through the far water (a third of it, in clear water) and gave its
    // brightness to the deep colour below: a pale sheet over the far sea, ending in a hard line where the bed begins.
    // ... and far off (from 2000 units, gone by 3500) the bed doesn't show through at all: at that slant the water is its colour
    // and its mirror, and the bed mesh's own dark rim where it ends stayed as a thin line across the far sea.
    const float gone = max(smoothstep(0.75f, 1.0f, along / MaxAlong), smoothstep(2000.0f, 3500.0f, dist));
    const float3 through = exp(-absorb * along) * (1.0f - gone);
    // Darker where the swell's troughs are, so the ripples show even over deep water where there's nothing to bend.
    const float swell = lerp(0.7f, 1.3f, saturate(waves.x / 3.4f));
    // The deep colour is the light the water scatters: the sky's and the sun's, and at least as bright as the bed the level
    // lights itself (the picture under it). By the sky alone, at a low sun (level 229's sunset) it went nearly black, and every
    // drop-off beside a walkway read as a hole cut in the water with hard straight edges.
    // Where nothing shows through there is no bed to go by: about what the level's own light leaves on a plain bed.
    const float bedLight = lerp(dot(below, float3(0.2126f, 0.7152f, 0.0722f)), 0.3f * pow(levelAmbient, 2.2f) * max(f.hifi.z, 0.0f), gone);
    // ... and the level's own lights on the surface, gathered here (as the air gathers them): lamps and torches light the water
    // as they light the ground. By the sky and the sun alone, a cave's water (an Indoor level has neither) was black beside
    // lamp-lit banks (owner, 2026-12-10: "can we have water be more visible even in lower lighting"). Not the game's water
    // picture lit (tint): it swaps pictures as it animates, and its bright frames blinked white on the water.
    float3 lampLight = float3(0.0f, 0.0f, 0.0f);
    const uint lampCount = gConstants.padding.y & 0xFFFF;
    for (uint li = 0; li < lampCount; li++) {
        const JfgLight lamp = jfgLights[li];
        const float lampDistance = distance(lamp.posRadius.xyz, surface);
        if ((lampDistance < lamp.posRadius.w) && (lamp.shadow.w < 1.5f)) { // not an object's own light (a pickup's)
            const float inner = min(lamp.colorInner.w, lamp.posRadius.w - 1.0f);
            lampLight += pow(max(lamp.colorInner.rgb * saturate((lamp.posRadius.w - lampDistance) / (lamp.posRadius.w - inner)), 0.0f), 2.2f);
        }
    }
    // Their brightness, not their hue: an orange lamp on the blue deep colour made the river olive green (2026-12-10).
    const float lampBright = dot(max(jfgLightLinear, lampLight), float3(0.2126f, 0.7152f, 0.0722f));
    // At least the Water tab's Seen in the dark (tone.z), so it never goes black.
    const float3 deepLight = max(max(max(skyLight + sunLight * saturate(f.sunDir.y) * 0.35f, (bedLight * 0.9f).xxx), lampBright.xxx), f.tone.z.xxx);
    const float3 deep = lerp(f.hifi10.rgb * deepLight * 0.8f * swell, tint * 0.35f, f.hifi10.w);
    float3 body = below * through + deep * (1.0f - through);
    // The Water tab's Tint: the deep colour's hue over all of it, at the body's own brightness and a little brighter (as the game's
    // see-through water brightens what it covers). A flat colour, not the game's water picture, which animates: a shallow river
    // showed its sandy bed almost untouched, khaki where the game has it bright cyan (owner, 2026-12-11, level 47).
    if (f.hifiLook.x > 0.0f) {
        const float3 lum = float3(0.2126f, 0.7152f, 0.0722f);
        const float3 hue = f.hifi10.rgb / max(max(f.hifi10.r, max(f.hifi10.g, f.hifi10.b)), 1e-3f);
        const float3 tinted = hue * (dot(body, lum) / max(dot(hue, lum), 1e-3f)) * (1.0f + 2.2f * f.hifiLook.x); // at 100 % about Modern's brightness there (level 47's river)
        body = lerp(body, tinted, f.hifiLook.x);
    }
    // The ripples' own light and shade, faintly: their sides towards the sun let more of it in. Without it a calm surface over
    // a plain bed, mirroring nothing, doesn't show at all.
    if (f.sunDir.w > 0.5f) {
        body *= 1.0f + clamp(dot(n.xz, f.sunDir.xz) * 2.0f, -0.12f, 0.12f) * lit;
    }

    // Reflections: the mirror direction of a surface tilted a little by the ripples, so the image wobbles with them. With ray
    // tracing a ray goes that way and brings back what it hits, shaded from the scene itself: its texture, its colours, the sun
    // and the sky on it. (Reading it from the picture instead showed only what the camera saw: the rest fell back to the sky's
    // colour in patches with straight edges, and at a low camera, where most of the water mirrors, those were all one saw.)
    // Without ray tracing that picture is all there is (jfgWaterScreenReflection), over the sky's colour where it has nothing.
    float3 R = reflect(-V, normalize(float3(n.x * 0.3f, 1.0f, n.z * 0.3f)));
    R.y = max(R.y, 0.02f);
    R = normalize(R);
    const float3 mirrorSun = sunHue * f.hifi.x * saturate(f.sunDir.y * 4.0f);
    float3 mirrored = jfgWaterSky(p, R, skyLight, mirrorSun, f);
#ifdef JFG_RAY_QUERY
    if (f.hifi12.z > 0.5f) {
        const float3 origin = p + float3(0.0f, 1.5f, 0.0f);
        const float Reach = 4000.0f;
        const JfgHit hit = jfgTraceSolid(origin, R, Reach, f);
        // Far above the water it's the level's stray polygons (about 3000 units over level 47), not its surroundings.
        if ((hit.t >= 0.0f) && (R.y * hit.t < 1500.0f)) {
            mirrored = lerp(jfgHitColor(hit, origin, R, levelAmbient, f), mirrored, smoothstep(Reach * 0.7f, Reach, hit.t));
        }
    }
    else
#endif
    {
        int kind;
        const float4 seen = jfgWaterScreenReflection(p + float3(0.0f, 1.5f, 0.0f), R, size, aspect, pixel, f, kind);
        if ((f.hifi12.y > 43.5f) && (f.hifi12.y < 44.5f)) { // 44: how sure the picture's mirror image is: green met something, red left by the top
            return float3((kind == 2) ? seen.a : 0.0f, (kind == 1) ? seen.a : 0.0f, (kind == 0) ? 0.15f : 0.0f);
        }

        mirrored = lerp(mirrored, seen.rgb, seen.a);
    }
    // What's mirrored stays within what paper-white can show, or a bright sky washes out all that's under the water.
    mirrored = min(mirrored, 1.2f);

    // How much it mirrors: little looking down, most of it skimming the surface (Schlick, 2 % head-on). Steeper ripples than the
    // normal's own, so the sky's reflection breaks up instead of lying as one sheet.
    const float cosView = saturate(dot(normalize(n * float3(2.0f, 1.0f, 2.0f)), V));
    const float fresnel = min(saturate((0.02f + 0.98f * pow(1.0f - cosView, 5.0f)) * f.hifi11.y), 0.8f);
    if ((f.hifi12.y > 2.5f) && (f.hifi12.y < 5.5f)) {
        return (f.hifi12.y < 3.5f) ? body : ((f.hifi12.y < 4.5f) ? mirrored : fresnel.xxx);
    }

    float3 result = lerp(body, mirrored, fresnel);
    // The lamps' own shine on it, as on the ground (the water takes the pixel's place, so the shine added before is gone):
    // their glints on the ripples. Twice the ground's: water is a mirror.
    result += pow(max(lampShine, 0.0f), 2.2f) * 2.0f; // the shine is in the game's gamma (added before the picture turns linear)

    // The shore. Where the bed rises to the surface the water thins out to nothing: its colour, its mirror image and its
    // ripples fade over the last few units of depth (they used to start at full strength at the waterline, a hard straight
    // line across a sloping slab), and its edge washes in and out over the shallows, quicker in than out and not everywhere
    // at once, with a line of foam at its front and the bed left wet where it has drawn back.
    // How deep: straight down, to the level alone. The view's own way down meets a wall or a post right under the surface
    // however deep the water beside it (a thin broken white line along every waterline), and what stands or swims in the
    // water has its rings and its wake.
    const float3 foamColor = (skyLight + sunLight * saturate(f.sunDir.y) * 0.5f) * 0.9f;
#ifdef JFG_RAY_QUERY
    if (f.hifi12.z > 0.5f) {
        // Also where the bent ray met nothing: at the waterline against a gently rising bank it starts a hair under the bank
        // and finds no bed, which left a line of deep water's colour along the water's edge there.
        const float ShoreReach = 9.0f;
        if ((depth < ShoreReach * 2.0f) || noBed) {
            // From a little over the surface: right at the waterline a pixel's point lies a hair inside the shore, and a ray
            // from there finds no bed at all (a thin straight line of deep water's colour along the water's edge).
            const float Lift = 1.5f;
            const JfgHit down = jfgTraceSolidOf(p + float3(0.0f, Lift, 0.0f), float3(0.0f, -1.0f, 0.0f), ShoreReach + Lift, true, f);
            if (down.t >= 0.0f) {
                const float bedDepth = max(down.t - Lift, 0.0f);
                const float t = f.hifi4.x * f.hifi9.z;
                // One wash every six seconds or so, its turn coming at another moment along the shore.
                const float turn = frac(t * 0.17f + jfgWaterNoise(p.xz / 55.0f) * 2.0f + jfgWaterNoise(p.xz / 13.0f) * 0.35f);
                const float in_ = (turn < 0.3f) ? smoothstep(0.0f, 0.3f, turn) : (1.0f - smoothstep(0.3f, 1.0f, turn));
                const float drawnBack = 2.8f * (1.0f - in_); // the water's edge lies where the bed is this deep
                const float over = bedDepth - drawnBack; // the water over the bed here; none where the wash has drawn back
                const float3 bed = jfgWaterPicture.SampleLevel(gLinearClampClampSampler, uv, 0).rgb;
                // Wet: darker, and a little of the sky on it.
                const float3 wet = bed * lerp(0.72f, 0.82f, in_) + mirrored * 0.03f;
                result = lerp(wet, result, smoothstep(0.0f, 3.0f, over));
                if (f.hifi11.z > 0.0f) {
                    const float drift = t * 0.25f;
                    const float broken = jfgWaterNoise(p.xz / 5.0f + drift) * 0.45f + jfgWaterNoise(p.xz / 1.9f - drift) * 0.35f + jfgWaterNoise(p.xz / 0.7f + drift * 2.0f) * 0.2f;
                    // The front: thickest as the wash comes in, a thin broken line as it goes out.
                    // (Broken up well, and never a solid coat: over a bank that dips under the water for a wide stretch it lay
                    // there like paint.)
                    const float frontWidth = (0.45f + 1.0f * in_) * f.hifi11.z;
                    const float front = (over > 0.0f) ? saturate(1.0f - over / frontWidth) * smoothstep(0.38f, 0.75f, broken + in_ * 0.2f) : 0.0f;
                    // Behind it, foam in patches over the shallows, thinning out with depth.
                    const float reach = 4.0f * f.hifi11.z;
                    const float edge = (over > 0.0f) ? (1.0f - saturate(over / reach)) : 0.0f;
                    const float patches = smoothstep(0.75f - edge * 0.5f, 1.0f - edge * 0.5f, broken) * edge * edge;
                    result = lerp(result, foamColor, saturate(max(front * 0.6f, patches * 0.5f)));
                }
            }
        }
    }
    else
#endif
    if (f.hifi11.z > 0.0f) {
        // Without rays: foam where the view meets something just under the surface, broken up, drifting a little. In patches
        // even right at the bank, as the rays' wash leaves it (it covered the last unit or so whole: a white line along every
        // bank).
        const float t = f.hifi4.x * f.hifi9.z * 0.25f;
        const float broken = jfgWaterNoise(p.xz / 5.0f + t) * 0.45f + jfgWaterNoise(p.xz / 1.9f - t) * 0.35f + jfgWaterNoise(p.xz / 0.7f + t * 2.0f) * 0.2f;
        // Only over a bed (what's under the water facing up, as the picture's depths show it), never on a steep face: an island's
        // sunken foot, seen at a slant from afar, is "just under the surface" for a broad strip, which foamed all over, a band of
        // sunlit froth across the foot of every island that the ray-traced presets (foam where the bed is right below) don't have.
        const float3 bedFacing = jfgPictureNormal(clamp(int2(uv * size), int2(0, 0), int2(size) - 1), size, aspect, f);
        const float bedUp = f.viewToWorld[0].y * bedFacing.x + f.viewToWorld[1].y * bedFacing.y + f.viewToWorld[2].y * bedFacing.z;
        const float edge = (1.0f - saturate(depth / (4.0f * f.hifi11.z))) * smoothstep(0.55f, 0.8f, bedUp);
        const float foam = smoothstep(0.75f - edge * 0.3f, 1.0f - edge * 0.3f, broken) * edge * edge;
        result = lerp(result, foamColor, foam * 0.5f);
    }

    // ... and in the churned water of a wake, in streaks that thin out as it settles.
    if (wash > 0.01f) {
        const float t = f.hifi4.x;
        const float streaks = jfgWaterNoise(p.xz / 2.6f + float2(t * 0.9f, t * 0.4f)) * 0.6f + jfgWaterNoise(p.xz / 0.9f - t * 1.6f) * 0.4f;
        const float white = wash * smoothstep(0.62f - wash * 0.25f, 0.9f - wash * 0.2f, streaks);
        result = lerp(result, (skyLight + sunLight * saturate(f.sunDir.y) * 0.5f) * 0.9f, white * 0.55f);
    }

    // ... and where something just came down into the water (jfgWaterRings), breaking up as it fades.
    if (splash > 0.0f) {
        const float churn = jfgWaterNoise(p.xz / 1.6f + f.hifi4.x * 1.3f) * 0.6f + jfgWaterNoise(p.xz / 0.6f - f.hifi4.x * 2.1f) * 0.4f;
        const float white = saturate(splash) * smoothstep(0.75f - saturate(splash) * 0.6f, 0.95f - saturate(splash) * 0.5f, churn);
        result = lerp(result, (skyLight + sunLight * saturate(f.sunDir.y) * 0.5f) * 0.95f, white * 0.8f);
    }

    // Sun glints: far brighter than white, so bloom takes them. Sparkles around the sun's reflection, not one blob sliding over
    // the water: facets fixed to the world, a few pixels across at any distance (their size doubles as a pixel covers more
    // water, each size fading into the next; at one fixed size they were white blocks up close and noise far off).
    if (f.hifi12.x > 0.0f) {
        const float nh = saturate(dot(n, normalize(V + f.sunDir.xyz)));
        const float lod = log2(max(footprint / 0.12f, 1.0f));
        const float cell = 0.35f * exp2(floor(lod));
        const float2 drift = f.hifi4.x * f.hifi9.z * float2(0.5f, 0.3f);
        const float facet = lerp(jfgWaterNoise(p.xz / cell + drift), jfgWaterNoise(p.xz / (cell * 2.0f) + drift), frac(lod));
        result += sunLight * pow(nh, 400.0f) * smoothstep(0.75f, 0.95f, facet) * 10.0f * f.hifi12.x;
    }

    return result;
}

LIBRARY_EXPORT bool RasterPS(const RenderParams rp, float4 vertexPosition, float2 vertexUV, float4 vertexSmoothColor, float4 vertexFlatColor,
    float4 vertexWorldPos, float4 vertexWorldNorm, bool isFrontFace, out float4 resultColor, out float4 resultAlpha) 
{
    const OtherMode otherMode = { rp.omL, rp.omH };
#if defined(DYNAMIC_RENDER_PARAMS)
    if ((otherMode.cycleType() != G_CYC_COPY) && renderFlagCulling(rp.flags) && isFrontFace) {
        return false;
    }
#endif
    
    const uint instanceIndex = instanceRenderIndices[gConstants.renderIndex].instanceIndex;
    const float4 vertexColor = renderFlagSmoothShade(rp.flags) ? vertexSmoothColor : float4(vertexFlatColor.rgb, vertexSmoothColor.a);

    // JFG PORT: the surface's direction from how the world position changes across the screen: one direction per
    // triangle (the level has no normals). Worked out here, outside any branch, as screen-space derivatives need.
    // ddy x ddx points towards the camera for every visible surface.
    const float3 jfgFlatNormal = normalize(cross(ddy(vertexWorldPos.xyz), ddx(vertexWorldPos.xyz)));
    // JFG PORT: on the level, its smooth direction (vertexWorldNorm.w = 255, src/jfg/jfg_lighting.cpp) blended with the
    // flat one of the triangle: fully smooth where they are within 30 degrees, flat beyond 45 (a real corner), so
    // shine, detail and facing flow across neighbouring planes and corners stay sharp.
    const bool jfgLevelSmooth = (vertexWorldNorm.w > 254.5f) && (dot(vertexWorldNorm.xyz, vertexWorldNorm.xyz) > 0.25f) && (jfgFrame[0].extra.w > 0.5f);
    const bool jfgCharacter = (vertexWorldNorm.w > 0.5f) && (vertexWorldNorm.w < 254.5f);
    // JFG PORT: an object the game draws unlit (a bridge, a crate): lit like the level, with its flat facing; its share
    // of the surface detail is the characters' (extra.x).
    const bool jfgUnlitObject = ((gConstants.padding.x & RASTER_JFG_UNLIT) != 0) && !jfgCharacter;
    float3 jfgNormal = jfgFlatNormal;
    if (jfgLevelSmooth) {
        float3 smoothN = normalize(vertexWorldNorm.xyz);
        smoothN = (dot(smoothN, jfgFlatNormal) < 0.0f) ? -smoothN : smoothN;
        const float agree = smoothstep(0.707f, 0.866f, dot(smoothN, jfgFlatNormal));
        jfgNormal = normalize(lerp(jfgFlatNormal, smoothN, agree));
    }
    const ColorCombiner colorCombiner = { rp.ccL, rp.ccH };
    const bool depthClampNear = renderFlagNoN(rp.flags);
    const bool depthDecal = (otherMode.zMode() == ZMODE_DEC);
    const bool zSourcePrim = (otherMode.zSource() == G_ZS_PRIM);
    int2 pixelPosSeed = floor(vertexPosition.xy);
#ifdef JFG_RAY_QUERY
    jfgPixel = vertexPosition.xy; // JFG PORT: the soft shadows' sampling pattern
    jfgViewDistance = distance(jfgFrame[0].camera.xyz, vertexWorldPos.xyz);
#endif
    uint randomSeed = initRand(FrParams.frameCount, instanceIndex * pixelPosSeed.y * pixelPosSeed.x, 16); // TODO: Review seed.

    // The F3D family of microcodes has a bug where polygons are clipped earlier than expected despite the depth being computed
    // in a wider range of values. Not accounting for this can lead to geometry showing up that should otherwise be invisible.
    // This max range was determined by using a test ROM against an LLE implementation.
    // FIXME: This should be turned off for non-F3D microcodes.
    const bool simulateDepthClipF3D = true;
    const float MaxDepth = simulateDepthClipF3D && !renderFlagRect(rp.flags) && !zSourcePrim ? (1022.0f / 1024.0f) : 1.0f;
    
    // FIXME: This can be implemented by checking feature support for the API and embedding the depth bounds into the pipeline.
    const bool pipelineDepthBounds = false;
    
    // Handle no-nearclipping by clamping the minimum depth and manually clipping above the maximum.
    if (depthClampNear) {
        // Since depth clip is disabled on the PSO so near clip can be ignored, we manually clip any values above the allowed depth.
        if (vertexPosition.z > MaxDepth) {
            return false;
        }
    }
    // Do depth clipping manually on the fragment shader if pipeline's depth bounds are not being used due to lack of hardware support.
    else if (!pipelineDepthBounds) {
        if ((vertexPosition.z < 0.0f) || (vertexPosition.z > MaxDepth)) {
            return false;
        }
    }

    if (depthDecal) {
        // Sample the depth buffer for this pixel to compare for the decal check.
        int2 pixelPos = floor(vertexPosition.xy);
        uint sampleCount = 1U << renderFlagSampleCount(rp.flags);
        float surfaceDepth = sampleBackgroundDepth(pixelPos, sampleCount);

        // Calculate the decal depth tolerance based on the depth derivatives (or the prim dz value if prim depth source is enabled).
        float dz;
        if (zSourcePrim) {
            dz = instanceRDPParams[instanceIndex].primDepth.y;
        }
        else {
            dz = (abs(ddx(vertexPosition.z)) + abs(ddy(vertexPosition.z))) * FbParams.resolutionScale.y;
        }

        // Perform the decal depth tolerance check.
        const float DepthTolerance = max(CoplanarDepthTolerance(surfaceDepth), dz);
        const float pixelDepth = select(depthClampNear, max(vertexPosition.z, 0.0f), vertexPosition.z);
        if (abs(pixelDepth - surfaceDepth) > DepthTolerance) {
            return false;
        }
    }
    
    // JFG PORT: High Fidelity's water seen from below, while the view is under it, is HifiUnder.hlsl's to draw (a window
    // straight up, a mirror past that): the game's own sheet over it is left out.
    if ((jfgFrame[0].hifi21.z > 0.5f) && ((gConstants.padding.x & RASTER_JFG_LINEAR) != 0) && ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) &&
        (jfgFrame[0].hifi9.x > 0.5f) && (vertexWorldPos.w > 0.5f) && Blender::usesAlphaBlend(otherMode) && (otherMode.zMode() == ZMODE_XLU) && !otherMode.zUpd() &&
        (jfgFlatNormal.y < -JfgWaterUp)) {
        return false;
    }

#ifdef JFG_RAY_QUERY
    // JFG PORT: a see-through draw in a scene with High Fidelity's water has two turns (rt64_framebuffer_renderer.cpp): before
    // the water takes its copy of the scene, what the water lies over, so the water bends and tints it with all else under
    // it; after the water, the rest.
    if ((gConstants.padding.x & (RASTER_JFG_UNDER | RASTER_JFG_OVER)) != 0) {
        const bool wet = (vertexWorldPos.w > 0.5f) && (jfgWaterOver(vertexWorldPos.xyz, jfgFrame[0].viewToWorld[3].xyz, jfgFrame[0]) > 0.0f);
        if (wet != ((gConstants.padding.x & RASTER_JFG_UNDER) != 0)) {
            return false;
        }
    }
#endif

    float2 ddxVertexUV = ddx(vertexUV);
    float2 ddyVertexUV = ddy(vertexUV);
    float2 lowResUV = vertexUV;
    if (!renderFlagUpscale2D(rp.flags)) {
        float2 screenPos = floor(vertexPosition.xy);
        screenPos.x += FbParams.horizontalMisalignment;
        lowResUV -= fmod(screenPos.xy, FbParams.resolutionScale.yy) * float2(ddxVertexUV.x, ddyVertexUV.y);
    }
    
    int tileIndex0 = 0;
    int tileIndex1 = 1;
    float lodFraction;
    float lodScale = 1.0f;
    if (!renderFlagUpscaleLOD(rp.flags)) {
        lodScale = FbParams.resolutionScale.y;
    }
    
    computeLOD(otherMode, instanceRenderIndices[gConstants.renderIndex].rdpTileCount, instanceRDPParams[instanceIndex].primLOD, lodScale, ddxVertexUV, ddyVertexUV, tileIndex0, tileIndex1, lodFraction);

    float4 texVal0 = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float4 texVal1 = float4(0.0f, 0.0f, 0.0f, 1.0f);
    // JFG PORT: the texture's brightness one step along u and along v (the surface detail's slope, see below), sampled
    // as the texture itself is so it changes smoothly between texels.
    // ... and its authored material maps, when it has them (maps: how much each kind counts, 0 = off).
    float4 jfgNormalMap = float4(0.5f, 0.5f, 1.0f, 1.0f);
    float4 jfgSpecularMap = float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool jfgHasNormalMap = false;
    bool jfgHasSpecularMap = false;
    float3 jfgEmission = float3(0.0f, 0.0f, 0.0f); // the light it gives off: its emission map
    bool jfgHighlight = false; // the lighting tool's picked or selected texture
    const bool jfgDetailOn = (jfgFrame[0].material.x > 0.0f) &&
        (((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) || ((jfgFrame[0].extra.x > 0.0f) && (jfgCharacter || jfgUnlitObject)));
    float2 jfgTexGrad = float2(0.0f, 0.0f);
    if (renderFlagUsesTexture0(rp.flags)) {
        const uint globalTileIndex = instanceRenderIndices[gConstants.renderIndex].rdpTileIndex + tileIndex0;
        RDPTile rdpTile = RDPTiles[globalTileIndex];
        if (!renderFlagDynamicTiles(rp.flags)) {
            rdpTile.cms = renderCMS0(rp.flags);
            rdpTile.cmt = renderCMT0(rp.flags);
            rdpTile.nativeSampler = renderFlagNativeSampler0(rp.flags);
        }
        
        const GPUTile gpuTile = GPUTiles[globalTileIndex];
        float2 textureUV = gpuTileFlagHighRes(gpuTile.flags) ? vertexUV : lowResUV;
        // JFG PORT: High Fidelity: parallax occlusion on the level, from the height in the normal map's alpha: the view's
        // ray stepped down through it (u and v change across the surface by the gradients gradU and gradV), then towards
        // the sun from what it hit for the relief's own shadow.
        const uint jfgPomSlot = gpuTile.jfgMaterial & 0x3FF;
        const bool jfgMapWraps = ((rdpTile.cms & G_TX_CLAMP) == 0) && ((rdpTile.cmt & G_TX_CLAMP) == 0); // jfgMapAt only wraps
        if ((gConstants.padding.x & RASTER_JFG_LINEAR) && (gConstants.padding.x & RASTER_JFG_LEVEL) && jfgMapWraps && (jfgPomSlot != 0) && (jfgFrame[0].maps.x > 0.0f) && (vertexWorldPos.w > 0.5f)) {
            const float3 pomToCamera = jfgFrame[0].camera.xyz - vertexWorldPos.xyz;
            const float pomFade = saturate(1.6f - length(pomToCamera) / 600.0f);
            const float3 pomDpdx = ddx(vertexWorldPos.xyz);
            const float3 pomDpdy = ddy(vertexWorldPos.xyz);
            const float3 pomR1 = cross(pomDpdy, jfgFlatNormal);
            const float3 pomR2 = cross(jfgFlatNormal, pomDpdx);
            const float pomDet = dot(pomDpdx, pomR1);
            if ((pomFade > 0.0f) && (jfgFrame[0].hifi3.y > 0.0f) && (abs(pomDet) > 1e-8f)) {
                const float3 gradU = (pomR1 * ddxVertexUV.x + pomR2 * ddyVertexUV.x) / pomDet;
                const float3 gradV = (pomR1 * ddxVertexUV.y + pomR2 * ddyVertexUV.y) / pomDet;
                const float3 pomView = normalize(pomToCamera);
                const float pomDepth = jfgFrame[0].hifi3.y * pomFade; // world units at height 0
                const float pomCos = max(dot(pomView, jfgFlatNormal), 0.35f);
                const float2 pomStep = float2(dot(pomView, gradU), dot(pomView, gradV)) * (-pomDepth / pomCos);
                const uint pomIndex = JFG_MATERIAL_BASE + jfgPomSlot - 1;
                float pomT = 0.0f;
                float pomPrevT = 0.0f;
                float pomPrevGap = 0.0f;
                const int pomLod = int(jfgMapLod(ddxVertexUV, ddyVertexUV, gpuTile, pomIndex, rdpTile) + 0.5f);
                float pomGap = 1.0f - jfgMapAt(textureUV, rdpTile, gpuTile, pomIndex, pomLod).a;
                if (pomGap > 0.002f) {
                    const int PomSteps = 20;
                    pomPrevGap = -pomGap;
                    for (int i = 1; i <= PomSteps; i++) {
                        pomPrevT = pomT;
                        pomT = float(i) / float(PomSteps);
                        const float below = 1.0f - jfgMapAt(textureUV + pomStep * pomT, rdpTile, gpuTile, pomIndex, pomLod).a;
                        pomGap = pomT - below;
                        if (pomGap >= 0.0f) {
                            break;
                        }

                        pomPrevGap = pomGap;
                    }

                    if (pomGap >= 0.0f) {
                        pomT = lerp(pomPrevT, pomT, saturate(-pomPrevGap / max(pomGap - pomPrevGap, 1e-4f)));
                    }

                    textureUV += pomStep * pomT;
                    if (jfgFrame[0].sunDir.w > 0.5f) {
                        const float3 pomSun = jfgFrame[0].sunDir.xyz;
                        const float2 sunStep = float2(dot(pomSun, gradU), dot(pomSun, gradV)) * (pomDepth / max(dot(pomSun, jfgFlatNormal), 0.2f));
                        float pomBlock = 0.0f;
                        for (int i = 1; i <= 5; i++) {
                            const float f = pomT * float(i) / 5.0f;
                            const float top = jfgMapAt(textureUV + sunStep * f, rdpTile, gpuTile, pomIndex, pomLod).a;
                            pomBlock = max(pomBlock, (top - (1.0f - pomT + f)) * 6.0f);
                        }

                        jfgPomSun = 1.0f - 0.8f * saturate(pomBlock);
                    }
                }
            }
        }

        texVal0 = sampleTexture(otherMode, rp.flags, textureUV, ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, false);
        jfgHighlight = gpuTileFlagJfgHighlight(gpuTile.flags);
        if (gpuTile.jfgMaterial != 0) {
            const uint normalSlot = gpuTile.jfgMaterial & 0x3FF;
            const uint specularSlot = (gpuTile.jfgMaterial >> 10) & 0x3FF;
            const uint emissionSlot = (gpuTile.jfgMaterial >> 20) & 0x3FF;
            if ((emissionSlot != 0) && (jfgFrame[0].maps.z > 0.0f)) {
                jfgEmission = jfgSampleMaterial(otherMode, rp.flags, textureUV, ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, JFG_MATERIAL_BASE + emissionSlot - 1).rgb;
            }

            // The normal and specular maps between their mipmaps, with or without High Fidelity: read like the texture
            // (jfgSampleMaterial, without the maps' mipmaps) each pixel took one texel of a 4K map, and the bumps and their
            // shine came out as speckle that crawled as the camera moved (owner, 2026-12-10: "the ground flickers a lot as if
            // oversharpen", "Yes, Modern too").
            if ((normalSlot != 0) && (jfgFrame[0].maps.x > 0.0f)) {
                jfgNormalMap = jfgMapFiltered(textureUV, ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, JFG_MATERIAL_BASE + normalSlot - 1);
                jfgHasNormalMap = true;
            }

            if ((specularSlot != 0) && (jfgFrame[0].maps.y > 0.0f)) {
                jfgSpecularMap = jfgMapFiltered(textureUV, ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, JFG_MATERIAL_BASE + specularSlot - 1);
                jfgHasSpecularMap = true;
            }
        }

        if (jfgDetailOn) {
            const float3 toLum = float3(0.299f, 0.587f, 0.114f);
            const float lum = dot(texVal0.rgb, toLum);
            const float4 alongU = sampleTexture(otherMode, rp.flags, textureUV + float2(1.0f, 0.0f), ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, false);
            const float4 alongV = sampleTexture(otherMode, rp.flags, textureUV + float2(0.0f, 1.0f), ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, false);
            jfgTexGrad = float2(dot(alongU.rgb, toLum) - lum, dot(alongV.rgb, toLum) - lum);
        }
    }
    
    if (renderFlagUsesTexture1(rp.flags)) {
        const bool oneCycleHardwareBug = (otherMode.cycleType() == G_CYC_1CYCLE);
        const uint globalTileIndex = instanceRenderIndices[gConstants.renderIndex].rdpTileIndex + (oneCycleHardwareBug ? tileIndex0 : tileIndex1);
        RDPTile rdpTile = RDPTiles[globalTileIndex];
        if (!renderFlagDynamicTiles(rp.flags)) {
            rdpTile.cms = oneCycleHardwareBug ? renderCMS0(rp.flags) : renderCMS1(rp.flags);
            rdpTile.cmt = oneCycleHardwareBug ? renderCMT0(rp.flags) : renderCMT1(rp.flags);
            rdpTile.nativeSampler = oneCycleHardwareBug ? renderFlagNativeSampler0(rp.flags) : renderFlagNativeSampler1(rp.flags);
        }
        
        const GPUTile gpuTile = GPUTiles[globalTileIndex];
        const float2 textureUV = gpuTileFlagHighRes(gpuTile.flags) ? vertexUV : lowResUV;
        const uint nativeSampler = renderFlagNativeSampler1(rp.flags);
        texVal1 = sampleTexture(otherMode, rp.flags, textureUV, ddxVertexUV, ddyVertexUV, rdpTile, gpuTile, oneCycleHardwareBug);
    }
    
    // JFG PORT: what the lighting below needs from the texture (outside any branch, for the screen derivatives): its
    // brightness, taken as a height for the surface detail and as how shiny it is, and the surface's span on screen.
    const JfgFrame jfgF = jfgFrame[0];
    const float jfgTexLum = dot(texVal0.rgb, float3(0.299f, 0.587f, 0.114f));
    // The slope across the screen, from the slope along the texture (chain rule: the texture's own screen derivatives).
    const float2 jfgLumDeriv = float2(dot(jfgTexGrad, ddxVertexUV), dot(jfgTexGrad, ddyVertexUV));
    const float3 jfgDpdx = ddx(vertexWorldPos.xyz);
    const float3 jfgDpdy = ddy(vertexWorldPos.xyz);
    const float jfgCameraDistance = distance(jfgF.camera.xyz, vertexWorldPos.xyz);
    // High Fidelity: much less of it (a 4K texture's brightness read as bumps looks over-sharpened in strong light), and none
    // once a pixel covers more than about a texel, where it can only alias.
    const float jfgTexelsPerPixel = sqrt(max(dot(ddxVertexUV, ddxVertexUV), dot(ddyVertexUV, ddyVertexUV)));
    const float jfgDetailScale = (gConstants.padding.x & RASTER_JFG_LINEAR) ? (jfgF.hifi3.x * saturate(1.5f - jfgTexelsPerPixel * 2.0f)) : 1.0f;
    const float jfgHeight = jfgF.material.x * jfgDetailScale * saturate(1.5f - jfgCameraDistance / 1500.0f); // fades out with distance
    // Shine: from the specular map when there is one (red = strength, green = sharpness 2 to 256), else from the
    // texture's brightness with the settings' strength and sharpness.
    const float jfgShineStrength = jfgHasSpecularMap ? (jfgSpecularMap.r * 2.0f * jfgF.maps.y) : (jfgF.material.y * lerp(0.25f, 1.0f, jfgTexLum));
    const float jfgSharpness = jfgHasSpecularMap ? exp2(lerp(1.0f, 8.0f, jfgSpecularMap.g)) : max(jfgF.material.z, 1.0f);
    // ... and on characters and objects, with their own strength and sharpness (a specular map still decides).
    const float jfgShineStrengthChar = jfgHasSpecularMap ? jfgShineStrength : (jfgF.characters.x * lerp(0.25f, 1.0f, jfgTexLum));
    const float jfgSharpnessChar = jfgHasSpecularMap ? jfgSharpness : max(jfgF.characters.y, 1.0f);
    float3 jfgSpecular = float3(0.0f, 0.0f, 0.0f);
    // JFG PORT: High Fidelity: a surface with a material map is shaded physically: roughness from the map, widened where
    // the surface direction changes fast across a pixel so highlights don't sparkle (Kaplanyan's specular anti-aliasing).
    // Only with the Materials tab's Physical shine (tone.w, off by default): the owner likes the shine as without High
    // Fidelity, which the maps' surfaces otherwise get here too (owner, 2026-12-10, level 168: "the shine still looks
    // different, make it match modern").
    jfgPbr = ((gConstants.padding.x & RASTER_JFG_LINEAR) != 0) && jfgHasSpecularMap && (jfgF.tone.w > 0.5f);
    const float jfgMetal = jfgPbr ? jfgSpecularMap.b : 0.0f;
    const float jfgMapAO = jfgPbr ? lerp(1.0f, jfgSpecularMap.a, jfgF.hifi3.z) : 1.0f;
    // How much wider every highlight gets where the bumps change across a pixel (Kaplanyan's specular anti-aliasing): a tight
    // highlight caught each bump of the normal map as a speck, and the ground glittered as the camera moved (owner,
    // 2026-12-10: "the ground flickers a lot as if oversharpen"; Modern too: "Yes, Modern too").
    {
        const float3 dndx = ddx(jfgNormal);
        const float3 dndy = ddy(jfgNormal);
        jfgShineWiden = min(dot(dndx, dndx) + dot(dndy, dndy), 0.3f);
    }
    if (jfgPbr) {
        const float rough = max(1.0f - jfgSpecularMap.g, 0.05f);
        // No sharper than the same map's highlight without High Fidelity (Blinn-Phong exponent s ~ GGX a2 = 2 / (s + 2)).
        jfgPbrA2 = saturate(max(rough * rough * rough * rough, 2.0f / (jfgSharpness + 2.0f)) + jfgShineWiden);
        jfgPbrF0 = lerp(float3(0.04f, 0.04f, 0.04f), pow(max(texVal0.rgb, 0.0f), 2.2f), jfgMetal);
        jfgSpecularMetal = jfgMetal;
    }

    float3 jfgShadedNormal = jfgNormal; // the direction the lights saw, bumps included (the debug view)

    // Color combiner.
    float4 shadeColor = vertexColor;

    // JFG PORT: the game's dynamic lights on the level, per pixel. The game adds them to the level's vertex colours on
    // the CPU (trackLightAsm, skipped while this is on), so they go into the shade colour here, before the combiner
    // multiplies it with the texture: full strength within the inner radius, linear to nothing at the radius.
    // JFG PORT: characters and objects, lit as the game lights them but per pixel with the model's own normals
    // (vertexWorldNorm.w = object slot + 1): base colour (in the vertex colour) x (ambient, scaled with the level's,
    // + each of the game's directions by how much the surface faces it, shadowed by its light's shadow map when that
    // light has one), the directional light, then the frame's lights by the object's share of them.
    if (jfgCharacter && (vertexWorldPos.w > 0.5f)) {
        const JfgObjectLight object = jfgObjects[uint(vertexWorldNorm.w + 0.5f) - 1];
        const float3 n = normalize(vertexWorldNorm.xyz);
        const float3 nb = jfgHasNormalMap ? jfgMappedNormal(n, jfgDpdx, jfgDpdy, ddxVertexUV, ddyVertexUV, jfgNormalMap.rgb, jfgF.maps.x)
            : jfgDetailNormal(n, jfgDpdx, jfgDpdy, jfgLumDeriv, jfgHeight * jfgF.extra.x); // their own share
        jfgShadedNormal = nb;
        const uint lightCount = gConstants.padding.y & 0xFFFF;
        const float darkness = float((gConstants.padding.x >> 16) & 0xFF) / 255.0f;
        // The first setting is the level's own light (its ambient and one direction, from the level header), so the
        // level ambient scales both; the others come from nearby lights (torches, lamps) and are left as they are.
        const float levelAmbient = float(gConstants.padding.x >> 24) / 128.0f;
        float3 brightness = object.params.x * levelAmbient;
#ifdef JFG_RAY_QUERY
        brightness += jfgProbeIrradiance(vertexWorldPos.xyz, n, jfgF) * jfgF.gi.x; // ray-traced indirect light and sky light
#endif
        for (uint k = 0; k < uint(object.params.y + 0.5f); k++) {
            const float scale = (k == 0) ? levelAmbient : 1.0f;
            const float3 dir = normalize(object.dirs[k].xyz);
            const float shadow = (object.positions[k].w > 0.5f) ? jfgShadowAt(vertexWorldPos.xyz, n, object.positions[k].xyz, lightCount, darkness) : 1.0f;
            const float3 light = object.colors[k].rgb * object.dirs[k].w * scale * shadow;
            brightness += light * saturate(dot(nb, dir));
            jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, dir, light, jfgShineStrengthChar, jfgSharpnessChar);
        }

        if (jfgF.sunDir.w > 0.5f) {
            if (gConstants.padding.x & RASTER_JFG_LINEAR) {
                // High Fidelity: the same sun as the level (its hue at its own strength, linear), so a character stands
                // in the light the level is in and the sun's placement lights them too.
                const float sunPeak = max(jfgF.sunColor.r, max(jfgF.sunColor.g, jfgF.sunColor.b));
                const float3 sunLinear = pow(jfgF.sunColor.rgb / max(sunPeak, 1e-3f), 2.2f) * jfgF.hifi.x * jfgSunVisibility(vertexWorldPos.xyz, n, darkness) * jfgCloudLit(vertexWorldPos.xyz, jfgF);
                jfgLightLinear += sunLinear * saturate(dot(nb, jfgF.sunDir.xyz));
                jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, jfgF.sunDir.xyz, pow(sunLinear, 1.0f / 2.2f), jfgShineStrengthChar, jfgSharpnessChar);
            }
            else {
                const float3 sun = jfgF.sunColor.rgb * jfgF.sunColor.w * jfgSunVisibility(vertexWorldPos.xyz, n, darkness) * jfgCloudLit(vertexWorldPos.xyz, jfgF);
                brightness += sun * saturate(dot(nb, jfgF.sunDir.xyz));
                jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, jfgF.sunDir.xyz, sun, jfgShineStrengthChar, jfgSharpnessChar);
            }
        }

        // High Fidelity: the sky's light from above, as on the level (2026-12-05: characters had only the game's own light
        // on them, a silhouette against a sunlit level). Its sides get half, its underside none.
        // Under a roof the even fill in its place (jfgSkyFill).
        if (gConstants.padding.x & RASTER_JFG_LINEAR) {
            float skyOpen = (jfgF.hifi.y > 0.0f) ? 1.0f : 0.0f;
#ifdef JFG_RAY_QUERY
            if ((jfgF.characters.z > 0.5f) && (jfgF.hifi.y > 0.0f)) {
                skyOpen = jfgSkyOpen(vertexWorldPos.xyz, float3(0.0f, 1.0f, 0.0f));
            }
#endif
            jfgLightLinear += jfgSkyLight(skyOpen, levelAmbient, jfgF) * (nb.y * 0.5f + 0.5f);
            jfgEnvOpen = skyOpen;
            jfgEnvFill = jfgF.hifi8.w * max(levelAmbient, 0.0f);
        }

        float3 added = float3(0.0f, 0.0f, 0.0f);
        const float share = object.params.z;
        if (share > 0.0f) {
            const float facing = saturate(asfloat(gConstants.padding.z));
            for (uint i = 0; i < lightCount; i++) {
                const JfgLight light = jfgLights[i];
                const float radius = light.posRadius.w;
                const float3 toLight = light.posRadius.xyz - vertexWorldPos.xyz;
                const float d = length(toLight);
                if (d < radius) {
                    const float inner = min(light.colorInner.w, radius - 1.0f);
                    const float3 l = toLight / max(d, 0.001f);
                    const float towards = saturate(dot(nb, l));
                    // No shadow rays for a light too weak here to show one (JFG_RAY_QUERY: they cost).
                    const float reach = saturate((radius - d) / (radius - inner));
                    const float strength = max(light.colorInner.r, max(light.colorInner.g, light.colorInner.b)) * reach * share;
                    const float visibility = ((strength > 0.004f) || (jfgFrame[0].rays.w < 0.5f)) ? jfgShadowVisibility(vertexWorldPos.xyz, n, light, darkness) : 1.0f;
                    const float3 lit = light.colorInner.rgb * reach * visibility;
                    added += lit * lerp(1.0f, towards, facing);
                    jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, l, lit * share, jfgShineStrengthChar, jfgSharpnessChar);
                }
            }
        }

        shadeColor.rgb = saturate(shadeColor.rgb * (saturate(brightness) + added * share));
    }

    // The level: its own colours are its ambient (and hold its torches' painted glow), the frame's lights and the
    // directional light are added. Facing (padding.z): how much a surface turned away from a light gets less of it,
    // which the game never does; the surface detail tilts each light whatever facing is set to.
    // (Except where the level is see-through, after the combiner below.)
    const bool jfgGroundLayer = (otherMode.zMode() == ZMODE_DEC) || ((jfgFlatNormal.y > JfgWaterUp) && Blender::usesAlphaBlend(otherMode) &&
        (otherMode.zMode() == ZMODE_XLU) && !otherMode.zUpd()); // decals, water
    const bool jfgGlowCandidate = ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) && (vertexWorldPos.w > 0.5f) && !jfgGroundLayer &&
        (otherMode.alphaCompare() == G_AC_NONE);
    const float4 jfgGameShade = shadeColor;
    if (((gConstants.padding.x & RASTER_JFG_LEVEL) || jfgUnlitObject) && (vertexWorldPos.w > 0.5f)) {
        const float facing = saturate(asfloat(gConstants.padding.z));
        const uint lightCount = gConstants.padding.y & 0xFFFF;
        const float darkness = float((gConstants.padding.x >> 16) & 0xFF) / 255.0f;
        const float ambient = float(gConstants.padding.x >> 24) / 128.0f; // the level's own colours are its ambient light
        const float3 nb = jfgHasNormalMap ? jfgMappedNormal(jfgNormal, jfgDpdx, jfgDpdy, ddxVertexUV, ddyVertexUV, jfgNormalMap.rgb, jfgF.maps.x)
            : jfgDetailNormal(jfgNormal, jfgDpdx, jfgDpdy, jfgLumDeriv, jfgHeight * (jfgUnlitObject ? jfgF.extra.x : 1.0f));
        jfgShadedNormal = nb;
        jfgGrazeNormal = jfgNormal; // turned away from a light by the smooth normal (jfgRayGraze)
        float3 added = float3(0.0f, 0.0f, 0.0f);
        float painted = 1.0f; // how much of the level's own colours a shadow (and the detail) leaves
        float3 litGamma = float3(0.0f, 0.0f, 0.0f); // High Fidelity: the lights, in the game's colours, until they meet its own
        for (uint i = 0; i < lightCount; i++) {
            const JfgLight light = jfgLights[i];
            // A light the game gives an object (shadow.w 2: a pickup's) lights objects, not the level: it turned the walls
            // round every ammo pickup cyan (owner, 2026-12-11, level 168). An object drawn unlit (the pickup) keeps it.
            if ((light.shadow.w > 1.5f) && !jfgUnlitObject) {
                continue;
            }
            const float radius = light.posRadius.w;
            const float3 toLight = light.posRadius.xyz - vertexWorldPos.xyz;
            const float d = length(toLight);
            if (d < radius) {
                const float inner = min(light.colorInner.w, radius - 1.0f);
                const float3 l = toLight / max(d, 0.001f);
                const float towards = saturate(dot(jfgNormal, l));
                const float relief = saturate(1.0f + dot(nb, l) - dot(jfgNormal, l)); // the detail's light and shade
                const float reach = saturate((radius - d) / (radius - inner));
                // No shadow rays for a light too weak here to show one (JFG_RAY_QUERY: they cost).
                const float strength = max(light.colorInner.r, max(light.colorInner.g, light.colorInner.b)) * reach;
                const float visibility = ((strength > 0.004f) || (jfgFrame[0].rays.w < 0.5f)) ? jfgShadowVisibility(vertexWorldPos.xyz, jfgFlatNormal, light, darkness) : 1.0f;
                // An object's own light on that unlit object (the pickup in its glow): white at its brightness, so the object
                // shows its own colours as the game draws it, not tinted (owner, 2026-12-11: "the crates are now blue tinted").
                const float3 lightColour = (light.shadow.w > 1.5f) ? max(light.colorInner.r, max(light.colorInner.g, light.colorInner.b)).xxx : light.colorInner.rgb;
                const float3 lit = lightColour * reach * visibility;
                if (gConstants.padding.x & RASTER_JFG_LINEAR) {
                    litGamma += lit * lerp(1.0f, towards, facing) * relief;
                }
                else {
                    added += lit * lerp(1.0f, towards, facing) * relief;
                }

                jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, l, lit, jfgShineStrength, jfgSharpness);
                // The level's colours already hold the glow of its torches and lamps, so a shadow from one takes that
                // too (as much as the light reaches there, up to material.w of the colour), and the detail shades it.
                painted *= (1.0f - jfgF.material.w * reach * (1.0f - visibility)) * lerp(1.0f, relief, reach * 0.5f);
            }
        }

        // Level lights switched off in the lighting tool (after the lights, padding.y >> 16 of them): the glow painted
        // around them is taken away, their colour where they reach fully and less towards their edge, never below a
        // fifth of the level's own colour.
        float3 removed = float3(0.0f, 0.0f, 0.0f);
        const uint removerCount = gConstants.padding.y >> 16;
        for (uint r = lightCount; r < lightCount + removerCount; r++) {
            const JfgLight light = jfgLights[r];
            const float radius = light.posRadius.w;
            const float d = distance(light.posRadius.xyz, vertexWorldPos.xyz);
            if (d < radius) {
                const float inner = min(light.colorInner.w, radius - 1.0f);
                removed += light.colorInner.rgb * saturate((radius - d) / (radius - inner));
            }
        }

        if (jfgF.sunDir.w > 0.5f) {
            const float3 sun = jfgF.sunColor.rgb * jfgSunVisibility(vertexWorldPos.xyz, jfgFlatNormal, darkness) * jfgPomSun;
            if (gConstants.padding.x & RASTER_JFG_LINEAR) {
                // High Fidelity: the sun's hue at its own strength: real sunlight against the level's painted ambient.
                const float sunPeak = max(jfgF.sunColor.r, max(jfgF.sunColor.g, jfgF.sunColor.b));
                const float3 sunLinear = pow(jfgF.sunColor.rgb / max(sunPeak, 1e-3f), 2.2f) * jfgF.hifi.x * jfgSunVisibility(vertexWorldPos.xyz, jfgFlatNormal, darkness) * jfgPomSun * jfgCloudLit(vertexWorldPos.xyz, jfgF);
                jfgLightLinear += sunLinear * saturate(dot(nb, jfgF.sunDir.xyz));
                jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, jfgF.sunDir.xyz, pow(sunLinear, 1.0f / 2.2f), jfgShineStrength, jfgSharpness);
            }
            else {
                added += sun * saturate(dot(nb, jfgF.sunDir.xyz));
                jfgSpecular += jfgShine(nb, vertexWorldPos.xyz, jfgF.sunDir.xyz, sun, jfgShineStrength, jfgSharpness);
            }
        }

#ifdef JFG_RAY_QUERY
        if (gConstants.padding.x & RASTER_JFG_LINEAR) {
            jfgProbeShare = jfgProbeCoverage(vertexWorldPos.xyz, jfgF) * jfgF.gi.w;
            jfgLightLinear += jfgProbeIrradiance(vertexWorldPos.xyz, jfgNormal, jfgF) * jfgF.gi.x * jfgProbeShare * jfgFireLightNow(vertexWorldPos.xyz, jfgF); // the probes hold linear light then
        }
        else {
            added += jfgProbeIrradiance(vertexWorldPos.xyz, jfgNormal, jfgF) * jfgF.gi.x; // ray-traced indirect light and sky light
        }
#endif

        // High Fidelity: without the probes, the sky as light from above. Contact shadow: what's close above the surface
        // (a character's feet) keeps the sky and the painted ambient off it.
        float jfgContact = 1.0f;
        if (gConstants.padding.x & RASTER_JFG_LINEAR) {
            float skyOpen = (jfgF.hifi.y > 0.0f) ? 1.0f : 0.0f;
#ifdef JFG_RAY_QUERY
            if ((jfgF.characters.z > 0.5f) && (jfgF.hifi.y > 0.0f) && (dot(jfgFlatNormal, jfgFlatNormal) > 0.5f)) {
                // From the side the view sees (as the contact shadow below): from behind a wall every ray met the wall.
                skyOpen = jfgSkyOpen(vertexWorldPos.xyz, (dot(jfgFlatNormal, jfgF.viewToWorld[3].xyz - vertexWorldPos.xyz) < 0.0f) ? -jfgFlatNormal : jfgFlatNormal);
            }
#endif
            // The sky's part where the probes don't hold it; the fill under a roof whatever the probes hold (they have no
            // sky there, and without it the probes' patches showed as dark ones).
            const float up = nb.y * 0.5f + 0.5f;
            jfgLightLinear += jfgSkyLight(skyOpen, 0.0f, jfgF) * up * (1.0f - jfgProbeShare) + jfgSkyLight(0.0f, ambient, jfgF) * up * (1.0f - skyOpen);
            jfgEnvOpen = skyOpen;
            jfgEnvFill = jfgF.hifi8.w * max(ambient, 0.0f);
#ifdef JFG_RAY_QUERY
            if ((jfgF.characters.z > 0.5f) && (jfgCameraDistance < 1200.0f) && (dot(jfgFlatNormal, jfgFlatNormal) > 0.5f)) {
                const float ContactReach = 45.0f;
                // Off the side the view sees. Not by which side faces up: on an upright wall that turned with each pixel's
                // rounding, and half the rays started behind the wall and hit it (static-like dark specks).
                const float3 seen = (dot(jfgFlatNormal, jfgF.viewToWorld[3].xyz - vertexWorldPos.xyz) < 0.0f) ? -jfgFlatNormal : jfgFlatNormal;
                const float hitAt = jfgRayDistance(vertexWorldPos.xyz + seen * 1.5f, seen, ContactReach);
                if (hitAt >= 0.0f) {
                    jfgContact = 1.0f - 0.75f * saturate(1.0f - hitAt / ContactReach);
                }
            }
#endif
        }

        // The surface's own colour (maps.w): the light added takes the hue of the level's colours there (at full
        // brightness), so blue water lit by a white light stays blue when the ambient is down; nearly black colours
        // have no hue to give and leave the light as it is.
        const float shadePeak = max(shadeColor.r, max(shadeColor.g, shadeColor.b));
        const float3 shadeHue = lerp(float3(1.0f, 1.0f, 1.0f), shadeColor.rgb / max(shadePeak, 0.001f), smoothstep(0.01f, 0.05f, shadePeak));
        added *= lerp(float3(1.0f, 1.0f, 1.0f), shadeHue, saturate(jfgF.maps.w));

        const float3 own = shadeColor.rgb * ambient * painted;
        if (gConstants.padding.x & RASTER_JFG_LINEAR) {
            // The light added takes the level's own colours' hue only as much as Light tint says (below), as with High Fidelity
            // off: always multiplied by it, the cave walls of level 168, painted dark (their colour over 0.05 when darker),
            // took a quarter of a lamp's light and lost its orange (owner, 2026-12-10: "Lighting looks better than high
            // fidelity. Its more vivid").
            jfgShadeHue = float3(1.0f, 1.0f, 1.0f);
            // The ambient's strength is a linear scale, so it goes through the conversion's curve.
            shadeColor.rgb = saturate(max(own - removed, own * 0.2f) * pow(jfgF.hifi.z * jfgContact, 1.0f / 2.2f));
            // The game's lights add to its own colours there as the game adds them, in its colours, and the sum becomes light:
            // each turned into light on its own and added, a torch's pool came out about a third darker than with High
            // Fidelity off and its flicker hardly showed (2026-12-09, a campfire's room). Where there is no colour of its own
            // (black) it is the light alone, as before.
            const float ownPeak = max(shadeColor.r, max(shadeColor.g, shadeColor.b));
            jfgLightLinear += max(pow(ownPeak + max(litGamma, 0.0f), 2.2f) - pow(ownPeak, 2.2f), 0.0f);
        }

        jfgLightLinear *= lerp(float3(1.0f, 1.0f, 1.0f), shadeHue, saturate(jfgF.maps.w));
        if ((gConstants.padding.x & RASTER_JFG_LINEAR) == 0) {
            shadeColor.rgb = saturate(max(own - removed, own * 0.2f) + added);
        }
    }
    float4 combinerColor;
    float alphaCompareValue;
    ColorCombiner::Inputs ccInputs;
    ccInputs.otherMode = otherMode;
    ccInputs.alphaOnly = false;
    ccInputs.texVal0 = texVal0;
    ccInputs.texVal1 = texVal1;
    ccInputs.primColor = instanceRDPParams[instanceIndex].primColor;
    ccInputs.shadeColor = shadeColor;
    ccInputs.envColor = instanceRDPParams[instanceIndex].envColor;
    ccInputs.keyCenter = instanceRDPParams[instanceIndex].keyCenter;
    ccInputs.keyScale = instanceRDPParams[instanceIndex].keyScale;
    ccInputs.lodFraction = lodFraction;
    ccInputs.primLodFrac = instanceRDPParams[instanceIndex].primLOD.x;
    ccInputs.noise = nextRand(randomSeed);
    ccInputs.K4 = (instanceRDPParams[instanceIndex].convertK[4] / 255.0f);
    ccInputs.K5 = (instanceRDPParams[instanceIndex].convertK[5] / 255.0f);
    colorCombiner.run(ccInputs, combinerColor, alphaCompareValue);
    // JFG PORT: the level where it is see-through (light shafts, mist, waterfalls): its colours are its light, as the game draws
    // them, as with an object's glows and flames. Lit like the level, the pad lights' bright shafts in level 92 came out as
    // dark, hard-edged panes (2026-12-06). They write depth and slant enough to pass for flat, so it goes by how see-through
    // the pixel is. Not water or a layer on the ground (they stay lit like the ground), not cut-out textures (leaves), whose
    // edges would show as bright rims.
    const float jfgCombinerAlpha = combinerColor.a;
    const bool jfgGlowHere = jfgGlowCandidate && (combinerColor.a < 0.9f);
    if (jfgGlowHere) {
        ccInputs.shadeColor = jfgGameShade;
        colorCombiner.run(ccInputs, combinerColor, alphaCompareValue);
        shadeColor = jfgGameShade;
        jfgLightLinear = float3(0.0f, 0.0f, 0.0f);
        jfgSpecular = float3(0.0f, 0.0f, 0.0f);
    }
    // JFG PORT: High Fidelity: what the added light multiplies: the same combiner with the shade's hue alone.
    float3 jfgAlbedo = float3(0.0f, 0.0f, 0.0f);
    if ((gConstants.padding.x & RASTER_JFG_LINEAR) && any(jfgLightLinear > 0.0f)) {
        ccInputs.shadeColor = float4(saturate(jfgShadeHue), shadeColor.a);
        float4 albedoColor;
        float albedoAlpha;
        colorCombiner.run(ccInputs, albedoColor, albedoAlpha);
        jfgAlbedo = pow(saturate(albedoColor.rgb), 2.2f);
        // A see-through layer (water) gets the light on what's under it too: it would count twice at full strength. Only
        // where it is see-through: the level's solid ground and walls drawn with blending on (level 168's cave) got a third
        // of the light and came out far darker than with High Fidelity off (owner, 2026-12-10: "Lighting looks better than
        // high fidelity. Its more vivid").
        if (Blender::usesAlphaBlend(otherMode) && (combinerColor.a < 0.95f)) {
            jfgAlbedo *= 0.35f;
        }
    }
    
#if 0
    // Alpha dither.
    // TODO: To avoid increasing the alpha values here, the only viable choice would be to drop the precision down to 5-bit.
    // Since we'd rather keep the full precision of the alpha channel from the texture, this step is ignored for now.
    if (otherMode.alphaDither() != G_AD_DISABLE) {
        uint rgbDither = (otherMode.rgbDither() >> G_MDSFT_RGBDITHER) & 0x3;
        uint alphaDither = (otherMode.alphaDither() >> G_MDSFT_ALPHADITHER) & 0x3;
        float alphaDitherFloat = (AlphaDitherValue(rgbDither, alphaDither, floor(vertexPosition.xy), randomSeed) / 255.0f);
        if (!otherMode.alphaCvgSel()) {
            combinerColor.a += alphaDitherFloat;
        }
        
        shadeColor.a += alphaDitherFloat;
        alphaCompareValue += alphaDitherFloat;
    }
#endif
    
    // Alpha compare.
    if (otherMode.alphaCompare() == G_AC_DITHER) {
        if (alphaCompareValue < nextRand(randomSeed)) {
            return false;
        }
    }
    else if (otherMode.alphaCompare() == G_AC_THRESHOLD) {
        if (alphaCompareValue < instanceRDPParams[instanceIndex].blendColor.a) {
            return false;
        }
    }
    
    // Compute coverage estimation.
    const bool usesHDR = renderFlagUsesHDR(rp.flags);
    const float cvgRange = usesHDR ? 65535.0f : 255.0f;
    float resultCvg = (8.0f / cvgRange) * (otherMode.cvgXAlpha() ? combinerColor.a : 1.0f);
    
    // Discard all pixels without coverage.
    const float CoverageThreshold = 1.0f / cvgRange;
    if (resultCvg < CoverageThreshold) {
        return false;
    }
    
    // Add the blender if it can be replicated with simple emulation.
    Blender::Inputs blInputs;
    blInputs.blendColor = instanceRDPParams[instanceIndex].blendColor;
    blInputs.fogColor = instanceRDPParams[instanceIndex].fogColor;
    blInputs.shadeAlpha = shadeColor.a;
    // JFG PORT: High Fidelity's air takes the place of the game's fog (its fog cycle blends the fog colour by the shade's alpha),
    // and with the air off there is none: the game's fog, a flat colour at the game's own brightness, laid a pale wash over
    // everything far off under High Fidelity's light (the owner turned the Air off and the islands went lavender; so did a
    // level started on Low before its air could run).
    // The level's see-through glows (above) keep it: the game's light shafts are pale with it, and faded to nearly nothing
    // without (level 92's landing pad). How much they keep is the Air tab's "Game's fog on see-through parts" (hifiLook.y): all
    // of it on a level's far foliage cards (see-through, not cut out) fogged them flat teal while the solid cliffs beside them
    // took only the air (owner, 2026-12-11, level 47: "fog is still not consistent with the wall not getting a fog").
    if (((gConstants.padding.x & RASTER_JFG_LINEAR) != 0) && Blender::usesStandardFogCycle(otherMode)) {
        blInputs.shadeAlpha *= jfgGlowHere ? jfgFrame[0].hifiLook.y : 0.0f;
    }
    resultColor = Blender::run(otherMode, rp.flags, blInputs, combinerColor, false);
    // JFG PORT: a see-through draw's turn before High Fidelity's water is two draws: what is at least half there writes depth,
    // which tells the water how far it is; the rest writes none.
    if ((gConstants.padding.x & (RASTER_JFG_SOLID | RASTER_JFG_FAINT)) != 0) {
        const bool solid = Blender::usesAlphaBlend(otherMode) && (resultColor.a >= 0.5f);
        if (solid != ((gConstants.padding.x & RASTER_JFG_SOLID) != 0)) {
            return false;
        }
    }
    if (!jfgPbr && ((gConstants.padding.x & RASTER_JFG_LINEAR) == 0)) {
        resultColor.rgb += jfgSpecular; // JFG PORT: shine goes on top of the texture, not into it (High Fidelity: below)
    }

    resultColor.rgb += jfgEmission * jfgFrame[0].maps.z; // JFG PORT: ... and so does an emission map's light
    // JFG PORT: High Fidelity's water: blended, drawn as a see-through surface that writes no depth, facing up. Not by how
    // see-through each texel is: the game's water textures have opaque foam in them, which stayed as white patches of the old
    // water swapping about on the new.
    const bool jfgHifiWaterHere = ((gConstants.padding.x & RASTER_JFG_LINEAR) != 0) && ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) && (jfgFrame[0].hifi9.x > 0.5f) &&
        (vertexWorldPos.w > 0.5f) && Blender::usesAlphaBlend(otherMode) && (otherMode.zMode() == ZMODE_XLU) && !otherMode.zUpd() && (jfgFlatNormal.y > JfgWaterUp);
#ifdef JFG_RAY_QUERY
    // JFG PORT: ray-traced reflections: on surfaces with a specular map (its strength, Schlick's Fresnel from 4 %) and on
    // water (the level's see-through surfaces facing up, Fresnel from 2 %, made more opaque where they reflect).
    if ((vertexWorldPos.w > 0.5f) && ((jfgFrame[0].reflect.x > 0.0f) || (jfgFrame[0].reflect.y > 0.0f))) {
        const JfgFrame rf = jfgFrame[0];
        const float3 rn = normalize(jfgShadedNormal);
        const float cosView = saturate(dot(rn, normalize(rf.camera.xyz - vertexWorldPos.xyz)));
        const float schlick = pow(1.0f - cosView, 5.0f);
        float amount = 0.0f;
        if (jfgHasSpecularMap && (rf.reflect.x > 0.0f)) {
            amount = saturate(jfgSpecularMap.r * rf.maps.y * rf.reflect.x * (0.04f + 0.96f * schlick));
        }

        // Water: blended, drawn as a see-through surface (the N64's translucent depth mode; ground layers blended on as
        // decals don't count), actually see-through here, and facing up.
        const bool water = ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) && Blender::usesAlphaBlend(otherMode) && (otherMode.zMode() == ZMODE_XLU) &&
            (resultColor.a < 0.9f) && (rn.y > JfgWaterUp);
        float waterAmount = 0.0f;
        if (water && (rf.reflect.y > 0.0f) && !jfgHifiWaterHere) {
            waterAmount = saturate(rf.reflect.y * (0.02f + 0.98f * schlick));
            amount = max(amount, waterAmount);
        }

        if (amount > 0.004f) {
            float4 mirrored = jfgReflection(vertexWorldPos.xyz, rn, rf);
            if (gConstants.padding.x & RASTER_JFG_LINEAR) { // High Fidelity: that picture is linear light already
                mirrored.rgb = pow(max(mirrored.rgb, 0.0f), 1.0f / 2.2f);
            }

            resultColor.rgb = lerp(resultColor.rgb, mirrored.rgb, amount * mirrored.a);
            resultColor.a = lerp(resultColor.a, 1.0f, waterAmount * mirrored.a);
        }
    }
#endif
    if (jfgHighlight) { // JFG PORT: the lighting tool's picked or selected texture pulses brighter
        resultColor.rgb = lerp(resultColor.rgb, float3(1.0f, 1.0f, 1.0f), jfgFrame[0].characters.w * 0.75f);
    }
    resultAlpha = 1.0f;
    
    // When using alpha blending, we store the blending factor into the dedicated output so the main one can be used for coverage.
    const bool alphaBlend = (otherMode.cycleType() != G_CYC_COPY) && Blender::usesAlphaBlend(otherMode);
    if (alphaBlend) {
        resultAlpha.a = resultColor.a;
        // JFG PORT: High Fidelity: the game's painted light shafts (a texture list the port reads), fainter: drawn as the game
        // has them they stood as near-opaque white cones and panes (2026-12-10, character select). giOrigin.w: how opaque (0-1).
        if ((gConstants.padding.x & RASTER_JFG_SHAFT) != 0) {
            resultAlpha.a *= saturate(jfgFrame[0].giOrigin.w);
        }
    }

    // Preserve the value in the destination.
    if (otherMode.cvgDst() == CVG_DST_SAVE) {
        resultColor.a = 0.0f;
    }
    // Write a full coverage value regardless of the computed coverage.
    else if (otherMode.cvgDst() == CVG_DST_FULL) {
        resultColor.a = 7.0f / cvgRange;
    }
    // Write the coverage value clamped to the full value allowed.
    else if (otherMode.cvgDst() == CVG_DST_CLAMP) {
        resultColor.a = min(resultCvg, 7.0f / cvgRange);
    }
    // Write out the computed coverage. It'll be added on wrap mode.
    else {
        resultColor.a = resultCvg;
    }
    
    // Add highlight color to the last step.
    uint highlightColorUint = instanceRenderIndices[gConstants.renderIndex].highlightColor;
    if (highlightColorUint > 0) {
        float4 highlightColor = RGBA32ToFloat4(highlightColorUint);
        resultColor = lerp(resultColor, highlightColor, highlightColor.a);
    }
    
#ifdef DYNAMIC_RENDER_PARAMS
    if (FrParams.viewUbershaders) {
        resultColor.rgb = lerp(resultColor.rgb, float3(1.0f, 0.0f, 0.0f), 0.5f);
    }
#endif

    // JFG PORT: RT64_JFG_DEBUG_WORLD=1: the world position as colour, repeating every 256 units; magenta where a draw
    // has none (raw triangles, rectangles).
    if (gConstants.padding.x & RASTER_JFG_DEBUG_WORLD) {
        resultColor.rgb = (vertexWorldPos.w > 0.5f) ? frac(vertexWorldPos.xyz / 256.0f) : float3(1.0f, 0.0f, 1.0f);
    }

    // JFG PORT: the surface direction as colour (x red, y green, z blue; up is green), magenta without a position: the
    // one the lights saw, with a normal map's or the surface detail's bumps; a texture with a normal map is shown
    // brighter in its top-left quarter of each 8 x 8 pixel block, so which surfaces use one can be told apart.
    if (gConstants.padding.x & RASTER_JFG_DEBUG_NORMAL) {
        resultColor.rgb = (vertexWorldPos.w > 0.5f) ? (jfgShadedNormal * 0.5f + 0.5f) : float3(1.0f, 0.0f, 1.0f);
        if (jfgHasNormalMap && all((uint2(vertexPosition.xy) & 7u) < 2u)) {
            resultColor.rgb = float3(1.0f, 1.0f, 1.0f);
        }
    }

    // JFG PORT: the lights' shadows as red, at full darkness, from every light that reaches the surface and from the
    // directional light.
    if ((gConstants.padding.x & RASTER_JFG_DEBUG_SHADOW) && (vertexWorldPos.w > 0.5f)) {
        const uint lightCount = gConstants.padding.y & 0xFFFF;
        float shadow = 0.0f;
        for (uint i = 0; i < lightCount; i++) {
            const JfgLight light = jfgLights[i];
            if (distance(light.posRadius.xyz, vertexWorldPos.xyz) < light.posRadius.w) {
                shadow = max(shadow, 1.0f - jfgShadowVisibility(vertexWorldPos.xyz, jfgFlatNormal, light, 1.0f));
            }
        }

        if (jfgFrame[0].sunDir.w > 0.5f) {
            shadow = max(shadow, 1.0f - jfgSunVisibility(vertexWorldPos.xyz, jfgFlatNormal, 1.0f));
        }

        resultColor.rgb = lerp(resultColor.rgb, float3(1.0f, 0.0f, 0.0f), shadow);
    }

    // JFG PORT: High Fidelity: the game's sRGB colours as linear light, for what blends after this and the tone map.
    if (gConstants.padding.x & RASTER_JFG_LINEAR) {
        const float3 c = max(resultColor.rgb, 0.0f);
        resultColor.rgb = lerp(c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f), step(0.04045f, c));
        resultColor.rgb += jfgAlbedo * jfgLightLinear;
        // The shine as without High Fidelity: on top of the lit colour as it shows. Added to the unlit colour before it turned
        // linear, as before, it shrank with it: on a dark cave wall a third of the shine without High Fidelity (owner,
        // 2026-12-10, level 168: "the shine still looks different, make it match modern").
        if (!jfgPbr && any(jfgSpecular > 0.0f)) {
            resultColor.rgb = pow(pow(max(resultColor.rgb, 0.0f), 1.0f / 2.2f) + jfgSpecular, 2.2f);
        }

        if (jfgPbr) {
            // Metals have no diffuse colour, and the map's occlusion dims what isn't direct light; the sky's reflection
            // stands in for an environment (the sky's colour, less towards the ground, rougher means duller).
            const float3 skyLinear = pow(max(jfgFrame[0].sky.rgb, 0.0f), 2.2f);
            const float3 toCamera = normalize(jfgFrame[0].camera.xyz - vertexWorldPos.xyz);
            const float3 mirror = reflect(-toCamera, normalize(jfgShadedNormal));
            const float3 envColor = (skyLinear * jfgEnvOpen + (jfgEnvFill * (1.0f - jfgEnvOpen)).xxx) * lerp(0.25f, 1.0f, saturate(mirror.y * 0.5f + 0.5f));
            const float rough = sqrt(sqrt(jfgPbrA2));
            const float grazing = pow(1.0f - saturate(dot(toCamera, normalize(jfgShadedNormal))), 5.0f);
            const float3 envFresnel = jfgPbrF0 + (max((1.0f - rough).xxx, jfgPbrF0) - jfgPbrF0) * grazing;
            resultColor.rgb = resultColor.rgb * (1.0f - jfgMetal) * jfgMapAO * (1.0f - envFresnel) + jfgSpecular + envColor * envFresnel * jfgMapAO * (1.0f - 0.5f * rough);
        }

        // JFG PORT: High Fidelity's weather: what the rain reaches gets wet, darker and shinier with the sky in it, and flat ground fills
        // with puddles that take the rain's rings. Not under cover (a ray up), not water, not see-through effects.
        if ((jfgFrame[0].hifi19.y > 0.001f) && (vertexWorldPos.w > 0.5f) && !jfgHifiWaterHere && !(Blender::usesAlphaBlend(otherMode) && !otherMode.zUpd())) {
            const JfgFrame wf = jfgFrame[0];
            const float3 wn = normalize(jfgShadedNormal);
            float exposed = saturate(wn.y * 0.6f + 0.55f); // walls a little, undersides not at all
#ifdef JFG_RAY_QUERY
            if ((wf.hifi12.z > 0.5f) && (exposed > 0.0f)) {
                RayDesc ray;
                ray.Origin = vertexWorldPos.xyz + jfgFlatNormal * 2.0f;
                ray.Direction = float3(0.0f, 1.0f, 0.0f);
                ray.TMin = 0.5f;
                // Cover within 500 units, as HifiRain.hlsl's RAIN_SHELTER: higher is the sky's (some levels close the sky over
                // with a solid lid of mist, one about 950 units over its ground, and it rains under it).
                ray.TMax = 500.0f;
                RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> query;
                query.TraceRayInline(jfgScene, RAY_FLAG_NONE, 0xFF, ray);
                query.Proceed();
                if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                    exposed = 0.0f;
                }
            }
#endif
            const float wet = wf.hifi19.y * exposed;
            if (wet > 0.001f) {
                const float3 toEye = normalize(wf.viewToWorld[3].xyz - vertexWorldPos.xyz); // the view's eye: f.camera is the game's camera, not the fly camera
                float puddle = 0.0f;
                if (((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) && (jfgFlatNormal.y > 0.96f)) {
                    const float mask = jfgWaterNoise(vertexWorldPos.xz / 160.0f) * 0.7f + jfgWaterNoise(vertexWorldPos.xz / 47.0f) * 0.3f;
                    const float level = 1.0f - saturate(wet * 0.28f * wf.hifi20.w);
                    puddle = smoothstep(level, level + 0.08f, mask);
                }

                float3 pn = wn;
                if ((puddle > 0.0f) && (wf.hifi19.x > 0.0f)) {
                    const float2 rings = jfgRainRings(vertexWorldPos.xz, wf.hifi4.x) * saturate(wf.hifi19.x * 2.0f) * 0.3f;
                    pn = normalize(lerp(wn, normalize(float3(-rings.x, 1.0f, -rings.y)), puddle));
                }

                const float3 skyLinear = pow(max(wf.sky.rgb, 0.0f), 2.2f) * wf.hifi.y + wf.hifi19.z * 2.0f;
                const float3 mirror = reflect(-toEye, pn);
                float3 mirrored = skyLinear * lerp(0.3f, 1.0f, saturate(mirror.y * 0.5f + 0.5f));
#ifdef JFG_RAY_QUERY
                // Puddles mirror what is around them (the ray-traced reflections' picture), the sky where that has nothing.
                if ((puddle > 0.0f) && (wf.reflect.w > 0.5f) && (wf.hifi12.z > 0.5f)) {
                    const float4 around = jfgReflection(vertexWorldPos.xyz, pn, wf);
                    mirrored = lerp(mirrored, around.rgb, around.a);
                }
#endif
                const float fresnel = 0.02f + 0.98f * pow(1.0f - saturate(dot(pn, toEye)), 5.0f);
                const float porous = saturate(1.0f - jfgMetal); // metal doesn't darken
                resultColor.rgb *= lerp(1.0f, 0.55f, wet * porous);
                resultColor.rgb += mirrored * fresnel * wet * 0.35f;
                resultColor.rgb = lerp(resultColor.rgb, resultColor.rgb * 0.3f + mirrored * lerp(0.05f, 0.9f, fresnel), puddle);
            }
        }

        // JFG PORT: High Fidelity's fire: a blended draw that writes no depth (not the level's), by a fire.
        if (((gConstants.padding.x & RASTER_JFG_LEVEL) == 0) && (jfgFrame[0].hifi13.x > 0.5f) && (vertexWorldPos.w > 0.5f) &&
            Blender::usesAlphaBlend(otherMode) && !otherMode.zUpd()) {
            float fireFlicker;
            const float4 fire = jfgNearFire(vertexWorldPos.xyz, jfgFrame[0], fireFlicker);
            if (fire.w > 0.0f) {
                jfgHifiFlame(resultColor.rgb, resultAlpha.a, vertexWorldPos.xyz, vertexPosition.xy, fire, fireFlicker, jfgFrame[0]);
            }
        }

        // JFG_HIFI_WATER_DEBUG=14: the blended draws that write no depth (not the level's), in their own shape: red where they
        // get the fire's look, green where no fire is near, blue where their place in the world isn't known, yellow when
        // they don't blend by alpha.
        if ((jfgFrame[0].hifi12.y > 13.5f) && (jfgFrame[0].hifi12.y < 14.5f) && ((gConstants.padding.x & RASTER_JFG_LEVEL) == 0) && !otherMode.zUpd()) {
            float fireFlicker;
            const bool byFire = (vertexWorldPos.w > 0.5f) && (jfgNearFire(vertexWorldPos.xyz, jfgFrame[0], fireFlicker).w > 0.0f);
            resultColor.rgb = !Blender::usesAlphaBlend(otherMode) ? float3(0.5f, 0.5f, 0.0f) : ((vertexWorldPos.w <= 0.5f) ? float3(0.0f, 0.0f, 0.5f) : (byFire ? float3(0.5f, 0.0f, 0.0f) : float3(0.0f, 0.5f, 0.0f)));
        }

        if ((jfgFrame[0].hifi12.y > 10.5f) && (jfgFrame[0].hifi12.y < 11.5f) && ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) && Blender::usesAlphaBlend(otherMode) && !otherMode.zUpd()) {
            resultColor.rgb = jfgHifiWaterHere ? float3(0.0f, saturate((jfgFlatNormal.y - JfgWaterUp) / (1.0f - JfgWaterUp)) * 0.3f + 0.05f, (otherMode.zMode() == ZMODE_XLU) ? 0.0f : 0.3f) : float3(0.3f, 0.0f, (otherMode.zMode() == ZMODE_XLU) ? 0.0f : 0.3f);
            resultAlpha.a = 1.0f;
        }
        else if ((jfgFrame[0].hifi12.y > 11.5f) && (jfgFrame[0].hifi12.y < 12.5f) && ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0) && Blender::usesAlphaBlend(otherMode) && !otherMode.zUpd()) {
            // JFG_HIFI_WATER_DEBUG=12: the depth mode of the level's blended draws that write no depth: opaque red, interpenetrating
            // green, see-through blue, decal yellow; darker without a depth test.
            const uint zm = otherMode.zMode();
            resultColor.rgb = ((zm == ZMODE_OPA) ? float3(0.3f, 0.0f, 0.0f) : ((zm == ZMODE_INTER) ? float3(0.0f, 0.3f, 0.0f) : ((zm == ZMODE_XLU) ? float3(0.0f, 0.0f, 0.3f) : float3(0.3f, 0.3f, 0.0f)))) *
                (otherMode.zCmp() ? 1.0f : 0.4f);
            resultAlpha.a = 1.0f;
        }
        else if ((jfgFrame[0].hifi12.y > 12.5f) && (jfgFrame[0].hifi12.y < 13.5f) && ((gConstants.padding.x & RASTER_JFG_LEVEL) != 0)) {
            // JFG_HIFI_WATER_DEBUG=13: what keeps the level's see-through parts in the game's own colours: red where the pixel is
            // see-through (the combiner's alpha under 0.9), green where it isn't water or a layer on the ground, blue where it
            // isn't cut out (no alpha compare); grey where all three hold, so it is drawn unlit.
            resultColor.rgb = float3((jfgCombinerAlpha < 0.9f) ? 0.5f : 0.0f, !jfgGroundLayer ? 0.5f : 0.0f, (otherMode.alphaCompare() == G_AC_NONE) ? 0.5f : 0.0f);
            resultAlpha.a = 1.0f;
        }
        else if (jfgHifiWaterHere) {
            // It replaces what is behind it with the copy of the scene it read, so it covers fully; the game's colour is its tint.
            resultColor.rgb = jfgHifiWater(vertexWorldPos.xyz, vertexPosition.xy, resultColor.rgb, float(gConstants.padding.x >> 24) / 128.0f, jfgSpecular);
            resultAlpha.a = 1.0f;
        }

        // JFG PORT: High Fidelity's air on what is drawn after the solid scene got its own: at this surface's distance.
        if (((gConstants.padding.x & RASTER_JFG_AIR) != 0) && (vertexWorldPos.w > 0.5f)) {
            uint airWidth, airHeight;
            jfgWaterPicture.GetDimensions(airWidth, airHeight);
            const float airDistance = jfgWaterProject(vertexWorldPos.xyz, float(airWidth) / float(airHeight), jfgFrame[0]).z;
            const float4 air = jfgAirAt(vertexPosition.xy, float2(airWidth, airHeight), airDistance, jfgFrame[0]);
            resultColor.rgb = resultColor.rgb * air.a + air.rgb;
        }
    }

    return true;
}

#if defined(DYNAMIC_RENDER_PARAMS)
RenderParams getRenderParams() {
    uint instanceIndex = instanceRenderIndices[gConstants.renderIndex].instanceIndex;
    return DynamicRenderParams[instanceIndex];
}
#elif defined(SPEC_CONSTANT_RENDER_PARAMS)
#   include "RenderParamsSpecConstants.hlsli"
#endif

// JFG PORT: High Fidelity's anti-aliasing: a moving thing's pixel (RASTER_JFG_MOTION) writes how far it moved since the frame
// before, in the picture (uv), and its distance, which HifiTaa.hlsl checks against the scene's to know the pixel is still this
// one's (a later draw behind it can write here too, as this runs before the depth test). From where the pixel's point is in
// the world now and was then (RSPProcessCS), through this frame's camera and the one before (JfgFrame.taaPrev).
RWTexture2D<float4> jfgMotion : register(u88, space0);

LIBRARY_EXPORT void RasterMotion(float4 vertexPosition, float4 worldPos, float4 prevWorldPos) {
    if (((gConstants.padding.x & RASTER_JFG_MOTION) == 0) || (worldPos.w < 0.5f) || (prevWorldPos.w < 0.5f)) {
        return;
    }

    const JfgFrame f = jfgFrame[0];
    const float aspect = f.taa2.z;
    const float tanHalf = f.reflect.z;
    const float prevTanHalf = f.taa2.x;
    if ((aspect <= 0.0f) || (tanHalf <= 0.0f) || (prevTanHalf <= 0.0f)) {
        return;
    }

    const float3 now = f.worldToView[0].xyz * worldPos.x + f.worldToView[1].xyz * worldPos.y + f.worldToView[2].xyz * worldPos.z + f.worldToView[3].xyz;
    const float3 then = f.taaPrev[0].xyz * prevWorldPos.x + f.taaPrev[1].xyz * prevWorldPos.y + f.taaPrev[2].xyz * prevWorldPos.z + f.taaPrev[3].xyz;
    if ((now.z > -1e-3f) || (then.z > -1e-3f)) {
        return;
    }

    const float2 nowUv = float2(now.x / (-now.z * aspect * tanHalf) * 0.5f + 0.5f, 0.5f - now.y / (-now.z * tanHalf) * 0.5f);
    const float2 thenUv = float2(then.x / (-then.z * aspect * prevTanHalf) * 0.5f + 0.5f, 0.5f - then.y / (-then.z * prevTanHalf) * 0.5f);
    jfgMotion[int2(vertexPosition.xy)] = float4(thenUv - nowUv, vertexPosition.z, 1.0f); // its depth as the depth buffer has it
}

#if defined(DYNAMIC_RENDER_PARAMS) || defined(SPEC_CONSTANT_RENDER_PARAMS)
void PSMain(
      in float4 vertexPosition : SV_POSITION
    , in float2 vertexUV : TEXCOORD
    , in float4 vertexSmoothColor : COLOR0
#if defined(DYNAMIC_RENDER_PARAMS) || defined(VERTEX_FLAT_COLOR)
    , nointerpolation in float4 vertexFlatColor : COLOR1
#endif
    , in float4 vertexWorldPos : TEXCOORD1 // JFG PORT: last, as in RasterVS
    , in float4 vertexWorldNorm : TEXCOORD2
    , in float4 vertexPrevWorldPos : TEXCOORD3
#if defined(DYNAMIC_RENDER_PARAMS)
    , bool isFrontFace : SV_IsFrontFace
#endif
    , [[vk::location(0)]] [[vk::index(0)]] out float4 pixelColor : SV_TARGET0
    , [[vk::location(0)]] [[vk::index(1)]] out float4 pixelAlpha : SV_TARGET1
)
{
#if !defined(DYNAMIC_RENDER_PARAMS)
#if !defined(VERTEX_FLAT_COLOR)
    float4 vertexFlatColor = 0.0f;
#endif
    bool isFrontFace = false;
#endif
    float4 resultColor;
    float4 resultAlpha;
    float resultDepth;
    if (!RasterPS(getRenderParams(), vertexPosition, vertexUV, vertexSmoothColor, vertexFlatColor, vertexWorldPos, vertexWorldNorm, isFrontFace, resultColor, resultAlpha)) {
        discard;
    }

    RasterMotion(vertexPosition, vertexWorldPos, vertexPrevWorldPos); // JFG PORT

    pixelColor = resultColor;
    pixelAlpha = resultAlpha;
}
#endif