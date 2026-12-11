//
// RT64 - JFG PORT: High Fidelity's embers, smoke and heat haze over each fire (jfgFrame's fires: the port finds them by
// their flickering warm lights). submitRasterScene draws them right before the effects, after the grass, with no vertex
// buffers: the vertex number says which fire, which quad and which corner. Everything moves with the time in hifi4.x, so
// a fixed JFG_HIFI_TIME gives the same picture, and leans with the Sky page's wind (hifi5.xy direction, hifi4.w speed).
// Output is premultiplied (ONE, INV_SRC_ALPHA): embers and the haze add (alpha 0), smoke covers.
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

#include "JfgAir.hlsli"

#define EMBERS 64
#define PUFFS 32
#define QUADS (EMBERS + PUFFS + 1)

float fireHash(float n) {
    return frac(sin(n * 12.9898f + 4.1414f) * 43758.5453f);
}

float fireNoise(float2 p) {
    const float2 i = floor(p);
    const float2 u = frac(p) * frac(p) * (3.0f - 2.0f * frac(p));
    const float2 k = float2(127.1f, 311.7f);
    const float a = frac(sin(dot(i, k)) * 43758.5453f);
    const float b = frac(sin(dot(i + float2(1.0f, 0.0f), k)) * 43758.5453f);
    const float c = frac(sin(dot(i + float2(0.0f, 1.0f), k)) * 43758.5453f);
    const float d = frac(sin(dot(i + float2(1.0f, 1.0f), k)) * 43758.5453f);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// The wind's push (world units a second at full strength).
float3 fireWind(JfgFrame f) {
    return float3(f.hifi5.x, 0.0f, f.hifi5.y) * (f.hifi4.w / 60.0f);
}

float fireFlicker(JfgFrame f, uint i) {
    const float4 row = f.fireFlicker[min(i, 7u) / 4];
    const uint c = i % 4;
    return (c == 0) ? row.x : ((c == 1) ? row.y : ((c == 2) ? row.z : row.w));
}

#ifdef FIRE_VS
// An ember's place at an age (seconds): up from the flames, slowing, carried off by the wind with a little swirl.
float3 emberAt(float3 start, float age, float h, float3 wind) {
    const float rise = 38.0f + 34.0f * h;
    const float up = rise * age - 7.0f * age * age;
    const float3 swirl = float3(sin(age * 4.3f + h * 17.0f), 0.0f, cos(age * 3.7f + h * 11.0f)) * (5.0f * age);
    return start + float3(0.0f, up, 0.0f) + wind * (age * (9.0f + 8.0f * h)) + swirl;
}

void VSMain(in uint id : SV_VertexID, out float4 oPosition : SV_POSITION, out float4 oColor : COLOR0, out float2 oUV : TEXCOORD0,
    out nointerpolation float2 oKind : TEXCOORD1) {
    const JfgFrame f = jfgFrame[0];
    const uint quad = id / 6;
    const uint fire = quad / QUADS;
    const uint k = quad % QUADS;
    const uint cornerIndex = id % 6;
    const float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, -1), float2(1, 1), float2(-1, 1) };
    const float2 corner = corners[cornerIndex];
    const float4 flames = f.fires[min(fire, 7u)];
    const float3 base = flames.xyz; // the bottom of the flames
    const float tall = clamp(flames.w, 10.0f, 200.0f);
    const float flicker = fireFlicker(f, fire);
    const float t = f.hifi4.x;
    const float3 wind = fireWind(f);
    const float3 right = f.viewToWorld[0].xyz;
    const float3 upView = f.viewToWorld[1].xyz;

    float3 centre = base;
    float3 axisX = right, axisY = upView;
    float2 halfSize = 0.0f;
    float4 color = 0.0f;
    float kind = 0.0f;
    const float seed = floor(fireHash(base.x * 0.013f + base.z * 0.029f) * 997.0f) * 131.0f + float(k); // by place, so a fire keeps its pattern when the list reorders
    if (float(fire) >= f.hifi13.x) {
        // no such fire: nothing
    }
    else if (k < EMBERS) {
        // Embers: a third of them at 100 %, all at 300 %.
        if (float(k) < saturate(f.hifi14.x / 3.0f) * EMBERS) {
            const float life = 1.3f + 1.5f * fireHash(seed * 3.1f);
            const float cycle = t / life + fireHash(seed);
            const float phase = frac(cycle);
            const float age = phase * life;
            const float c = floor(cycle) * 7.31f + seed;
            const float3 start = base + float3((fireHash(c + 1.0f) - 0.5f) * tall * 0.45f, tall * (0.15f + fireHash(c + 2.0f) * 0.45f), (fireHash(c + 3.0f) - 0.5f) * tall * 0.45f);
            const float h = fireHash(c + 4.0f);
            centre = emberAt(start, age, h, wind);
            const float3 ahead = emberAt(start, age + 0.04f, h, wind) - centre;
            const float speed = length(ahead) / 0.04f;
            // A short streak along its motion, facing the camera.
            const float3 toCamera = normalize(f.camera.xyz - centre);
            axisY = (speed > 0.01f) ? normalize(ahead) : upView;
            axisX = normalize(cross(axisY, toCamera));
            halfSize = float2(0.9f, 0.9f + speed * 0.03f);
            const float cool = phase;
            const float3 hot = lerp(float3(7.0f, 2.6f, 0.6f), float3(2.2f, 0.35f, 0.05f), cool);
            const float twinkle = 0.7f + 0.3f * sin(t * 9.0f + seed * 5.0f); // an ember twinkles about 1.4 times a second (was 3.7; photosensitivity)
            color = float4(hot * pow(1.0f - cool, 0.8f) * twinkle * flicker, 0.0f);
            kind = 0.0f;
        }
    }
    else if (k < EMBERS + PUFFS) {
        const float j = float(k - EMBERS);
        if (j < saturate(f.hifi14.y / 3.0f) * PUFFS * 1.5f) {
            const float life = 7.0f;
            const float cycle = t / life + j / 11.0f + fireHash(seed) * 0.08f;
            const float phase = frac(cycle);
            const float age = phase * life;
            const float c = floor(cycle) * 5.17f + seed;
            const float h = fireHash(c + 1.0f);
            const float rise = 16.0f + 6.0f * h;
            // Starts above the flames, rises, slows a little, spreads and leans more and more with the wind.
            centre = base + float3((h - 0.5f) * 10.0f, tall * 0.9f + rise * age - 0.4f * age * age, (fireHash(c + 2.0f) - 0.5f) * 10.0f) +
                wind * (age * 5.0f + age * age * 1.6f) + float3(sin(age * 0.9f + h * 9.0f), 0.0f, cos(age * 0.7f + h * 7.0f)) * (4.0f * age);
            const float size = tall * 0.18f + age * 6.0f;
            const float spin = h * 6.2831853f + age * (h - 0.5f) * 0.6f;
            axisX = right * cos(spin) + upView * sin(spin);
            axisY = -right * sin(spin) + upView * cos(spin);
            halfSize = float2(size, size);
            const float alpha = f.hifi14.y * 0.17f * smoothstep(0.0f, 0.15f, phase) * pow(1.0f - phase, 1.4f);
            // Lit by the fire from below while it's low, by the sky above.
            const float3 sky = pow(max(f.sky.rgb, 0.0f), 2.2f) * f.hifi.y;
            const float3 glow = float3(1.6f, 0.55f, 0.15f) * flicker * saturate(1.0f - age / 1.2f) * 0.1f;
            color = float4(float3(0.035f, 0.033f, 0.031f) + sky * 0.25f + glow, alpha);
            kind = 1.0f + h; // 1 to 2: smoke, with its own noise
        }
    }
    else if (f.hifi14.z > 0.0f) {
        // Heat haze: one card facing the camera, upright, from the flames' base (the emitter) to 2.3 of their height: round
        // the flames and on up above them. Over the tips only, it showed above the flame and not round it (owner,
        // 2026-12-10: "It only distorts above the flame, not around it from emitter point"); earlier, from a third of the
        // way up at 12 pixels, it was "ontop of the flame and too strong".
        centre = base + float3(0.0f, tall * 1.1f, 0.0f);
        axisX = normalize(float3(right.x, 0.0f, right.z) + 1e-4f);
        axisY = float3(0.0f, 1.0f, 0.0f);
        halfSize = float2(tall * 0.6f, tall * 1.2f);
        color = float4(f.hifi14.z, 0.0f, 0.0f, 0.0f);
        kind = 3.0f;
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
    oKind = float2(kind, seed);
}
#else
float4 PSMain(in float4 pos : SV_POSITION, in float4 color : COLOR0, in float2 uv : TEXCOORD0, in nointerpolation float2 kind : TEXCOORD1) : SV_TARGET {
    const JfgFrame f = jfgFrame[0];
    const float r2 = dot(uv, uv);
    const float depth = pos.w; // distance along the view
    const bool picture = f.hifi12.w > 0.5f;
    uint width = 1, height = 1;
    jfgWaterPicture.GetDimensions(width, height);
    const int2 pixel = int2(pos.xy);
    const float sceneDepth = picture ? jfgWaterPicture.Load(int3(pixel, 0)).a : 1e9f;
    if (kind.x < 0.5f) {
        // An ember: a hot point with a soft glow.
        const float core = exp(-r2 * 5.0f);
        const float4 air = jfgAirAt(pos.xy, float2(width, height), depth, f);
        return float4(color.rgb * core * air.a, 0.0f);
    }
    else if (kind.x < 2.5f) {
        // Smoke: a soft, lumpy puff, fading where it meets the ground and close to the camera.
        if (r2 >= 1.0f) {
            discard;
        }

        const float t = f.hifi4.x;
        const float lumps = fireNoise(uv * 2.2f + kind.x * 37.0f + float2(0.0f, -t * 0.15f)) * 0.65f + fireNoise(uv * 5.0f + kind.x * 13.0f) * 0.35f;
        const float shape = saturate((1.0f - r2) * 1.4f) * saturate(lumps * 1.6f - 0.25f);
        const float soft = saturate((sceneDepth - depth) / max(30.0f * f.hifi13.w, 0.01f));
        const float nearFade = saturate((depth - 25.0f) / 60.0f);
        const float alpha = saturate(color.a * shape * ((f.hifi13.w > 0.0f) ? soft : 1.0f) * nearFade);
        const float4 air = jfgAirAt(pos.xy, float2(width, height), depth, f);
        return float4((color.rgb * air.a + air.rgb) * alpha, alpha);
    }
    else {
        // Heat haze: what is behind, shifted by rising wobbles, strongest in the middle and fading out at the edges and
        // towards the top. Only the difference is added, so what is drawn there already (the flames) stays.
        // From the emitter (uv.y -1 is a tenth of the flames' height below their base, full by their base), as wide as the
        // flames there and widening as it rises (a cone of hot air), fading out from their tips' height up.
        const float rise = saturate((uv.y + 1.0f) * 0.5f);
        const float wide = lerp(0.6f, 1.0f, rise);
        const float across = uv.x / wide;
        const float mask = saturate(1.0f - across * across) * smoothstep(-1.0f, -0.88f, uv.y) * (1.0f - smoothstep(0.0f, 1.0f, uv.y));
        if (f.hifi12.y == 20.0f) { // JFG_HIFI_WATER_DEBUG=20: where the haze is (red), green when the scene's copy is there
            return float4(mask * 0.5f, picture ? 0.5f : 0.0f, 0.0f, 0.0f);
        }

        if (!picture) {
            discard;
        }

        const float t = f.hifi4.x;
        // Fine ripples rising quickly: the shift changes over a few pixels, as hot air does.
        const float2 p = uv * float2(9.0f, 6.0f) + float2(0.0f, -t * 4.5f);
        const float2 wobble = float2(fireNoise(p) - fireNoise(p + float2(0.37f, 0.0f)), fireNoise(p + float2(7.1f, 3.3f)) - fireNoise(p + float2(7.1f, 3.67f))) * 4.0f;
        // At 100 %: 4 and 5 pixels a thousand rows showed nothing on a dark cave wall, 12 was too strong (2026-12-10): 8.
        const float pixels = color.r * 8.0f * mask * float(height) / 1000.0f;
        const int2 shifted = clamp(pixel + int2(round(wobble * pixels)), int2(0, 0), int2(width, height) - 1);
        const float4 behind = jfgWaterPicture.Load(int3(shifted, 0));
        const float4 here = jfgWaterPicture.Load(int3(pixel, 0));
        if ((behind.a < depth) || (here.a < depth)) {
            discard; // something in front of the haze
        }

        return float4((behind.rgb - here.rgb) * mask, 0.0f);
    }
}
#endif
