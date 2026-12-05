//
// RT64 - JFG PORT: High Fidelity's spray over the water: drops thrown up where something disturbed it (jfgRipples: a
// character moving through it, a landing in it; the rings and wakes they leave on the surface are RasterPS's jfgWaterRings) and a
// puff of mist from a hard landing. submitRasterScene draws them with the other effects, with no vertex buffers: the vertex
// number says which disturbance, which quad and which corner. A drop's whole flight follows from its number and the
// disturbance's age: thrown up and outwards, falling back under gravity, gone when it meets the water again.
// Output is premultiplied (ONE, INV_SRC_ALPHA), tested against the depth buffer, not writing it.
// A drop is a little lens: what's behind it (the scene's copy, taken again just before, so the water and the air are in it),
// upside down, a little brighter at its rim, with a glint of the sun; mist is a lighter veil over what's behind. Coloured
// with the sky's light instead they were dark red beads over a sunset: that light dims as the sun sets, the sky behind doesn't.
//
// Parameters (RasterParams): padding.x = aspect, padding.z = tan(half the vertical field of view) as floats,
// screenScale.xy = near, far, screenOffset.xy = the viewport's depth scale and offset.
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);
Texture2D<float4> jfgWaterPicture : register(t82, space0); // the scene before see-through draws; alpha = distance along the view
StructuredBuffer<float4> jfgFog : register(t83, space0); // High Fidelity's air (JfgAir.hlsli)
StructuredBuffer<float4> jfgRipples : register(t85, space0); // what disturbed the water lately (rt64_jfg_light.h)

#include "JfgAir.hlsli"

#define DROPS 160
#define PUFFS 12 // the last of the drops' quads: mist round a hard hit
#define QUADS (DROPS + 1)

float sprayHash(float n) {
    return frac(sin(n * 12.9898f + 4.1414f) * 43758.5453f);
}

float sprayNoise(float2 p) {
    const float2 i = floor(p);
    const float2 u = frac(p) * frac(p) * (3.0f - 2.0f * frac(p));
    const float a = sprayHash(i.x * 127.1f + i.y * 311.7f);
    const float b = sprayHash((i.x + 1.0f) * 127.1f + i.y * 311.7f);
    const float c = sprayHash(i.x * 127.1f + (i.y + 1.0f) * 311.7f);
    const float d = sprayHash((i.x + 1.0f) * 127.1f + (i.y + 1.0f) * 311.7f);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

#ifdef SPRAY_VS
void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION, out float4 oColor : COLOR0, out float2 oUV : TEXCOORD0,
    out nointerpolation float oKind : TEXCOORD1) {
    const JfgFrame f = jfgFrame[0];
    const uint quad = id / 6;
    const uint which = quad / QUADS;
    const uint k = quad % QUADS;
    const float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, -1), float2(1, 1), float2(-1, 1) };
    const float2 corner = corners[id % 6];
    const float3 right = f.viewToWorld[0].xyz;
    const float3 upView = f.viewToWorld[1].xyz;
    const float3 eye = f.viewToWorld[3].xyz;

    float3 centre = eye;
    float3 axisX = right, axisY = upView;
    float2 halfSize = 0.0f;
    float4 color = 0.0f;
    float kind = 0.0f;
    if ((float(which) < min(f.hifi21.x, float(JFG_RIPPLES))) && (f.hifi21.y > 0.0f)) {
        const float4 ring = jfgRipples[which * 2]; // where (y = the water's surface), and how long ago
        const float4 heading = jfgRipples[which * 2 + 1]; // the way its maker went and how fast (0: a ring), and how hard
        const float strength = heading.w;
        const bool wake = heading.z > 0.0f; // a piece of the wake of something moving through the water
        const float age = ring.w;
        // By place, so a disturbance keeps its drops while the list around it changes.
        const float seed = floor(sprayHash(ring.x * 0.37f + ring.z * 0.71f) * 997.0f) * 131.0f + float(k);
        // Water in the air shows the sky and the sun in every drop.
        const float sunPeak = max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b));
        const float3 sun = (f.sunDir.w > 0.5f) ? pow(f.sunColor.rgb / max(sunPeak, 1e-3f), 2.2f) * f.hifi.x * saturate(f.sunDir.y * 3.0f) : float3(0.0f, 0.0f, 0.0f);
        const float3 light = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y + sun * 0.3f;
        // A hard hit (a landing, a jump out, a shot): a splash, not a sprinkle. As first built a jump's landing threw fifteen
        // beads to the knee, which nobody saw. How hard, from a hop (0) to the hardest landing (1):
        const bool hard = !wake && (strength >= 1.2f);
        const float force = saturate((strength - 1.2f) / 2.3f);
        if (hard && (k >= DROPS - PUFFS) && (k < DROPS)) {
            // Mist thrown up with the crown: a ring of puffs that rise, spread and thin out.
            const float Life = 0.75f + 0.35f * force;
            if (age < Life) {
                const float hp = sprayHash(seed * 2.3f + 3.0f);
                const float angle = (float(k - (DROPS - PUFFS)) + hp) * (6.2831853f / float(PUFFS));
                const float radius = 3.0f + 6.0f * force + age * (14.0f + 16.0f * force);
                const float size = (4.0f + 15.0f * age) * (0.8f + 0.8f * force);
                centre = ring.xyz + float3(cos(angle) * radius, 2.5f + age * (11.0f + 16.0f * force) - 9.0f * age * age, sin(angle) * radius);
                halfSize = float2(size, size * 0.7f);
                color = float4(light * 0.9f, 0.4f * saturate(strength - 0.9f) * saturate(age * 18.0f) * (1.0f - age / Life));
                kind = 1.0f + hp;
            }
        }
        else if (k < DROPS) {
            // How many: none for a body only standing there, a few from each piece of a runner's wake, a few for a step into the
            // water, and from two fifths to all of them for a hard hit.
            const float share = saturate((strength - 0.3f) / 3.7f);
            const float count = wake ? clamp(heading.z / 60.0f - 0.5f, 0.0f, 5.0f) :
                (hard ? (float(DROPS - PUFFS) * lerp(0.4f, 1.0f, force)) : (share * share * 96.0f));
            if (float(k) < count) {
                const float h1 = sprayHash(seed * 1.7f);
                const float h2 = sprayHash(seed * 3.1f + 5.0f);
                const float h3 = sprayHash(seed * 5.3f + 11.0f);
                const float h4 = sprayHash(seed * 7.9f + 17.0f);
                const float Gravity = 170.0f; // world units a second squared: slower than real, as the game's own jumps are
                // How hard: spurts to the ankle from legs pushing through, up to the chest from the hardest landing.
                // (To the thigh from a jump's landing, over the head from the hardest.)
                const float thrown = wake ? (24.0f + heading.z * 0.06f) : (hard ? lerp(62.0f, 150.0f, force) : lerp(34.0f, 60.0f, saturate((strength - 0.8f) / 0.4f)));
                // Over half of a hard hit's drops leave together as a crown, a ring of them rising and falling as one; some
                // follow a moment later as a jet from the middle, where the water closes again and shoots up; the rest, and
                // all of a step's, fly every which way.
                const float part = float(k) / max(count, 1.0f);
                const bool crown = hard && (part < 0.55f);
                const bool jet = hard && !crown && (part < 0.7f);
                const float up0 = thrown * (crown ? (0.8f + 0.25f * h3) : (jet ? (1.05f + 0.45f * h3) : (0.4f + 0.75f * h3)));
                const float out0 = thrown * (crown ? (0.28f + 0.14f * h2) : (jet ? (0.02f + 0.08f * h2) : (0.15f + 0.6f * h2)));
                const float a = age - h4 * 0.08f - (jet ? 0.14f : 0.0f); // not all in the same instant
                const float flight = 2.0f * up0 / Gravity;
                if ((a > 0.0f) && (a < flight)) {
                    const float2 dir = float2(cos(h1 * 6.2831853f), sin(h1 * 6.2831853f));
                    const float reach = (jet ? (0.3f + h4) : (1.5f + (2.5f + 3.0f * force) * h4)) + out0 * a; // from the middle of the disturbance
                    // What a runner's legs throw up goes on with them a way.
                    const float2 carried = wake ? (heading.xy * heading.z * 0.3f) : float2(0.0f, 0.0f);
                    centre = float3(ring.x + dir.x * reach + carried.x * a, ring.y + up0 * a - 0.5f * Gravity * a * a, ring.z + dir.y * reach + carried.y * a);
                    // A bead stretched a little along its flight, facing the camera.
                    const float3 velocity = float3(dir.x * out0 + carried.x, up0 - Gravity * a, dir.y * out0 + carried.y);
                    const float speed = length(velocity);
                    axisY = velocity / max(speed, 0.01f);
                    const float3 side = cross(axisY, normalize(eye - centre));
                    axisX = (dot(side, side) > 1e-6f) ? normalize(side) : right;
                    // Small, and drawn out along its flight as the eye sees a fast drop; a hard hit throws some big ones too.
                    const float hs = sprayHash(seed * 11.3f + 23.0f);
                    const float size = hard ? ((0.22f + 0.6f * hs * hs * hs) * (1.0f + 0.5f * force)) : (0.17f + 0.23f * hs);
                    halfSize = float2(size, size * (1.0f + speed * 0.045f));
                    color = float4(light * (hard ? 1.25f : 1.0f), (hard ? 0.8f : 0.7f) * saturate(a * 30.0f) * saturate((flight - a) * 12.0f));
                }
            }
        }
        else if (!wake && (strength > 1.4f)) {
            // Mist from a hard landing: one soft puff over the spot, spreading and thinning out.
            const float Life = 0.7f + 0.3f * force;
            if (age < Life) {
                const float size = (7.0f + 28.0f * age) * min(strength / 2.0f, 1.8f);
                centre = ring.xyz + float3(0.0f, 2.5f + age * (9.0f + 8.0f * force), 0.0f);
                halfSize = float2(size, size * 0.55f);
                color = float4(light * 0.9f, 0.6f * saturate(strength - 1.1f) * saturate(age * 20.0f) * (1.0f - age / Life));
                kind = 1.0f + sprayHash(seed);
            }
        }
    }

    const float3 world = centre + axisX * corner.x * halfSize.x + axisY * corner.y * halfSize.y;
    const float3 v = f.worldToView[0].xyz * world.x + f.worldToView[1].xyz * world.y + f.worldToView[2].xyz * world.z + f.worldToView[3].xyz;
    const float aspect = asfloat(gConstants.padding.x);
    const float tanHalf = asfloat(gConstants.padding.z);
    const float n = gConstants.screenScale.x;
    const float fr = gConstants.screenScale.y;
    const float zv = -v.z;
    // Depth as the scene's draws have it: z / w x the viewport's depth scale + its offset (screenOffset.xy; 511 / 1024 each
    // in this game, not a half: with a half this was tested against the scene as if it were further off than it is).
    const float depthScale = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.x : 0.5f;
    const float depthOffset = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.y : 0.5f;
    const float zClip = (((fr + n) * zv - 2.0f * n * fr) / (fr - n)) * depthScale + zv * depthOffset;
    oPosition = (all(halfSize > 0.0f)) ? float4(v.x / (aspect * tanHalf), v.y / tanHalf, zClip, zv) : float4(0.0f, 0.0f, -1.0f, 1.0f);
    oColor = color;
    oUV = corner;
    oKind = kind;
}
#else
float4 PSMain(in float4 pos : SV_POSITION, in float4 color : COLOR0, in float2 uv : TEXCOORD0, in nointerpolation float kind : TEXCOORD1) : SV_TARGET {
    const float r2 = dot(uv, uv);
    if (r2 >= 1.0f) {
        discard;
    }

    const JfgFrame f = jfgFrame[0];
    uint width = 1, height = 1;
    jfgWaterPicture.GetDimensions(width, height);
    const int2 last = int2(width, height) - 1;
    const float4 air = jfgAirAt(pos.xy, float2(width, height), pos.w, f);
    const float sunPeak = max(f.sunColor.r, max(f.sunColor.g, f.sunColor.b));
    const float3 sun = (f.sunDir.w > 0.5f) ? pow(f.sunColor.rgb / max(sunPeak, 1e-3f), 2.2f) * f.hifi.x : float3(0.0f, 0.0f, 0.0f);
    if (kind < 0.5f) {
        // A drop: what's behind it seen through it, upside down (its radius in pixels from how fast uv runs across the screen).
        const float radius = min(1.0f / max(fwidth(uv.x), 1e-3f), 48.0f);
        const float3 behind = jfgWaterPicture.Load(int3(clamp(int2(pos.xy + float2(-uv.x, uv.y) * radius * 0.7f), int2(0, 0), last), 0)).rgb;
        // The sun's glint, on the side of the bead towards it (its way across the screen), brighter with the sun behind the drop.
        const float3 sunView = f.worldToView[0].xyz * f.sunDir.x + f.worldToView[1].xyz * f.sunDir.y + f.worldToView[2].xyz * f.sunDir.z;
        const float2 towards = (dot(sunView.xy, sunView.xy) > 1e-6f) ? normalize(sunView.xy) : float2(0.0f, 1.0f);
        const float2 g = uv - towards * 0.45f;
        const float glint = exp(-dot(g, g) * 30.0f) * (0.25f + 1.5f * pow(saturate(-sunView.z), 6.0f));
        const float rim = r2 * r2;
        // Most of a drop's light is what's behind it; it shows by being lighter and whiter than that (the sky it reflects all
        // round), and mostly opaque but at its rim.
        const float alpha = saturate(color.a * 1.25f) * (1.0f - smoothstep(0.7f, 1.0f, r2));
        const float behindLuma = dot(behind, float3(0.2126f, 0.7152f, 0.0722f));
        const float3 whiter = (behindLuma * 1.9f).xxx + color.rgb * 0.3f;
        const float3 rgb = lerp(behind * (1.35f + 0.6f * rim), whiter, 0.45f) + sun * glint * 0.1f * air.a;
        return float4(rgb * alpha, alpha);
    }

    // Mist: a lumpy puff, a lighter veil over what's behind it.
    const float lumps = sprayNoise(uv * 2.4f + kind * 37.0f) * 0.6f + sprayNoise(uv * 5.5f + kind * 13.0f) * 0.4f;
    const float alpha = saturate(color.a * 1.5f * saturate((1.0f - r2) * 1.3f) * saturate(lumps * 1.6f - 0.2f));
    const float3 behind = jfgWaterPicture.Load(int3(clamp(int2(pos.xy), int2(0, 0), last), 0)).rgb;
    const float behindLuma = dot(behind, float3(0.2126f, 0.7152f, 0.0722f));
    return float4((lerp(behind * 1.25f, (behindLuma * 1.6f).xxx, 0.4f) + (color.rgb * air.a + air.rgb) * 0.15f) * alpha, alpha);
}
#endif
