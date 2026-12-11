//
// RT64 - JFG PORT: bloom for Jet Force Gemini.
//
// Three full-screen passes (FullScreenVS) run when the game finishes its 3D scene and starts drawing the HUD, so the
// HUD does not glow:
//   BLOOM_EXTRACT    scene colour -> small bloom buffer: box-averaged down to about 270 lines, keeping only what is
//                    brighter than the threshold (soft knee).
//   BLOOM_BLUR       bloom buffer -> bloom buffer: one direction of a separable gaussian.
//   BLOOM_COMPOSITE  bloom buffer -> scene colour: bilinear upscale, added with an additive blend. Under High Fidelity also
//                    the sun's shafts and lens flare (sunFade > 0), from the same buffer: the bright sky round the sun,
//                    with whatever stands in front of it cut out.
// SSAO_BLUR is the second pass of the ambient occlusion (see SsaoPS.hlsl), here for the bloom passes' layout.
//

#include "shared/rt64_jfg_bloom.h"

[[vk::push_constant]] ConstantBuffer<BloomCB> gConstants : register(b0);

#if (defined(BLOOM_EXTRACT) || defined(BLOOM_MEASURE)) && defined(MULTISAMPLING)
Texture2DMS<float4> gInput : register(t1);
float3 loadInput(int2 p) { return gInput.Load(p, 0).rgb; }
void inputSize(out uint w, out uint h) { uint s; gInput.GetDimensions(w, h, s); }
#else
Texture2D<float4> gInput : register(t1);
float3 loadInput(int2 p) { return gInput.Load(int3(p, 0)).rgb; }
void inputSize(out uint w, out uint h) { gInput.GetDimensions(w, h); }
#endif

float3 hifiLinearToSrgb(float3 c) {
    c = saturate(c);
    return lerp(c * 12.92f, 1.055f * pow(max(c, 1e-5f), 1.0f / 2.4f) - 0.055f, step(0.0031308f, c));
}

// The same curve carried on past 1 (HDR output's highlights; HdrPresentPS undoes it).
float3 hifiLinearToSrgbWide(float3 c) {
    c = max(c, 0.0f);
    return lerp(c * 12.92f, 1.055f * pow(max(c, 1e-5f), 1.0f / 2.4f) - 0.055f, step(0.0031308f, c));
}

// Stephen Hill's fit of the ACES RRT and sRGB ODT, in linear sRGB.
float3 hifiAces(float3 c) {
    const float3x3 toAces = float3x3(0.59719f, 0.35458f, 0.04823f, 0.07600f, 0.90834f, 0.01566f, 0.02840f, 0.13383f, 0.83777f);
    const float3x3 fromAces = float3x3(1.60475f, -0.53108f, -0.07367f, -0.10208f, 1.10813f, -0.00605f, -0.00327f, -0.07276f, 1.07602f);
    c = mul(toAces, c);
    c = (c * (c + 0.0245786f) - 0.000090537f) / (c * (0.983729f * c + 0.4329510f) + 0.238081f);
    return saturate(mul(fromAces, c));
}

// The game's colours as they are, as without High Fidelity: only light past 0.6 (linear) is rolled off towards white, the
// colour kept, and light far past white (a flame's core, the sun) goes white. ACES halved a quarter-bright colour and took
// a third off a half-bright one, and lit only by its own lights (level 168 at Level ambient 0, where the exposure doesn't
// brighten) the level came out dark and dull next to High Fidelity off (owner, 2026-12-10: "Lighting looks better than high
// fidelity. Its more vivid").
float3 hifiVivid(float3 c) {
    c = max(c, 0.0f);
    const float m = max(c.r, max(c.g, c.b));
    const float k = 0.6f;
    if (m <= k) {
        return c;
    }

    const float t = k + (1.0f - k) * (1.0f - exp(-(m - k) / (1.0f - k)));
    return lerp(c * (t / m), t.xxx, 0.8f * saturate((m - 1.0f) / 3.0f));
}

// The tone curve: film 0 the game's colours (hifiVivid), 1 ACES, between the two blended (the lighting tool's Film look).
float3 hifiTone(float3 c, float film) {
    if (film <= 0.0f) {
        return hifiVivid(c);
    }

    return (film >= 1.0f) ? hifiAces(c) : lerp(hifiVivid(c), hifiAces(c), film);
}

#if defined(BLOOM_COMPOSITE)
// The bloom buffer at a place on the screen (0-1), bilinear.
float3 bloomAt(float2 at, int2 maxP) {
    const float2 src = at * float2(maxP + 1) - 0.5f;
    const int2 i0 = int2(floor(src));
    const float2 f = src - float2(i0);
    return lerp(lerp(loadInput(clamp(i0, int2(0, 0), maxP)), loadInput(clamp(i0 + int2(1, 0), int2(0, 0), maxP)), f.x),
        lerp(loadInput(clamp(i0 + int2(0, 1), int2(0, 0), maxP)), loadInput(clamp(i0 + int2(1, 1), int2(0, 0), maxP)), f.x), f.y);
}

// JFG PORT: High Fidelity's sun shafts and lens flare, added over the picture (exposed light, 1 = paper white).
// Shafts: each pixel gathers the bright buffer along the way towards the sun, nearer samples counting more and only the sky
// round the sun giving light, so what stands in front of it (an island, a pillar, a character) leaves dark gaps in the light
// streaming past (screen-space light shafts, after Mitchell's in GPU Gems 3). Flare: what a camera's lenses do with a bright
// light, as much as the sun shows (the bright buffer at the sun itself): a streak across it, a faint star, ghosts in the
// lenses' colours along the line from the sun through the middle of the picture, and a halo.
float3 sunRays(float2 uv, int2 maxP) {
    const float aspect = gConstants.aspect;
    const float2 sun = float2(gConstants.sunU, gConstants.sunV);
    const float3 hue = float3(gConstants.sunR, gConstants.sunG, gConstants.sunB);
    float3 added = float3(0.0f, 0.0f, 0.0f);
    if (gConstants.shafts > 0.0f) {
        const int Steps = 40;
        const float2 step = (sun - uv) * (gConstants.shaftLength / float(Steps));
        // Each pixel's samples start a little further on than its neighbours', so the steps don't show as bands.
        const float dither = frac(52.9829189f * frac(dot(uv * float2(maxP + 1) * 4.0f, float2(0.06711056f, 0.00583715f))));
        float2 at = uv + step * dither;
        float weight = 1.0f;
        float3 sum = float3(0.0f, 0.0f, 0.0f);
        float weights = 0.0f;
        for (int i = 0; i < Steps; i++) {
            const float2 d = (at - sun) * float2(aspect, 1.0f);
            sum += bloomAt(at, maxP) * exp(-dot(d, d) * 9.0f) * weight;
            weights += weight;
            weight *= 0.96f;
            at += step;
        }

        added += sum / max(weights, 1e-4f) * gConstants.shafts * 1.5f;
    }

    if (gConstants.flare > 0.0f) {
        // How much of the sun shows: the bright buffer at its disc, against what an unblocked sun leaves there.
        float3 at = float3(0.0f, 0.0f, 0.0f);
        const float2 r = float2(0.006f / aspect, 0.006f);
        at += bloomAt(sun, maxP) * 2.0f;
        at += bloomAt(sun + float2(r.x, 0.0f), maxP) + bloomAt(sun - float2(r.x, 0.0f), maxP);
        at += bloomAt(sun + float2(0.0f, r.y), maxP) + bloomAt(sun - float2(0.0f, r.y), maxP);
        const float seen = smoothstep(0.3f, 3.0f, dot(at / 6.0f, float3(0.2126f, 0.7152f, 0.0722f)));
        if (seen > 0.0f) {
            const float strength = gConstants.flare * seen;
            const float2 d = (uv - sun) * float2(aspect, 1.0f);
            const float away = length(d);
            // The streak across the sun and a faint six-pointed star.
            const float streak = exp(-abs(d.y) * 260.0f) * exp(-abs(d.x) * 2.8f);
            const float angle = atan2(d.y, d.x);
            const float star = pow(abs(cos(angle * 3.0f)), 60.0f) * exp(-away * 9.0f) + exp(-away * 40.0f) * 0.6f;
            added += hue * strength * (streak * gConstants.flareStreak * 1.2f + star * 0.5f);
            // Ghosts: soft discs, rimmed, tinted as coated lenses tint them, along the line from the sun through the middle.
            const float2 through = float2(0.5f, 0.5f) - sun;
            const float Place[6] = { 0.45f, 0.75f, 1.2f, 1.45f, 1.75f, 2.2f };
            const float Size[6] = { 0.035f, 0.02f, 0.07f, 0.03f, 0.11f, 0.17f };
            const float Share[6] = { 0.45f, 0.7f, 0.3f, 0.55f, 0.22f, 0.12f };
            const float3 Tint[6] = { float3(1.0f, 0.75f, 0.35f), float3(0.45f, 1.0f, 0.55f), float3(0.55f, 0.55f, 1.0f),
                float3(1.0f, 0.5f, 0.55f), float3(0.5f, 0.85f, 1.0f), float3(0.85f, 0.6f, 1.0f) };
            float3 ghosts = float3(0.0f, 0.0f, 0.0f);
            for (int g = 0; g < 6; g++) {
                const float2 at2 = (uv - (sun + through * Place[g])) * float2(aspect, 1.0f);
                const float r2 = length(at2) / Size[g];
                const float disc = (1.0f - smoothstep(0.75f, 1.0f, r2)) * (0.35f + 0.65f * smoothstep(0.4f, 0.95f, r2));
                ghosts += Tint[g] * Share[g] * disc;
            }

            // The halo: a faint ring round the middle, on the side away from the sun.
            const float2 c = (uv - 0.5f) * float2(aspect, 1.0f);
            const float ring = exp(-pow((length(c) - 0.42f) / 0.025f, 2.0f)) * saturate(dot(normalize(c + 1e-5f), normalize(-through * float2(aspect, 1.0f) + 1e-5f)));
            ghosts += float3(0.7f, 0.8f, 1.0f) * ring * 0.15f;
            // Fewer, fainter ghosts as the sun nears the middle: the line through it gets short and they pile up there.
            const float spread = saturate(length(through * float2(aspect, 1.0f)) * 4.0f);
            added += hue * ghosts * strength * gConstants.flareGhosts * 0.35f * spread;
        }
    }

    return added * gConstants.sunFade;
}
#endif

float4 PSMain(in float4 pos : SV_Position, in float2 uv : TEXCOORD0) : SV_TARGET {
    uint width, height;
    inputSize(width, height);
    const int2 maxP = int2(width - 1, height - 1);
    const int2 p = int2(pos.xy);

#if defined(BLOOM_EXTRACT)
    // Average a 4x4 grid spread over the block of source pixels this bloom pixel covers.
    const int scale = int(max(gConstants.scale, 1u));
    const int2 base = p * scale;
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    [unroll]
    for (int y = 0; y < 4; y++) {
        [unroll]
        for (int x = 0; x < 4; x++) {
            const int2 o = int2(((x * 2 + 1) * scale) / 8, ((y * 2 + 1) * scale) / 8);
            // A sky shown as painted (HifiSkyPS) has colours deeper than light alone gives (a channel below zero): it
            // doesn't glow, as the painted skies it copies never did.
            const float3 source = loadInput(min(base + o, maxP));
            sum += (min(source.r, min(source.g, source.b)) < -0.01f) ? float3(0.0f, 0.0f, 0.0f) : source;
        }
    }

    const float3 color = max(sum / 16.0f, 0.0f);
    const float brightness = max(color.r, max(color.g, color.b));
    const float knee = max(gConstants.knee, 1e-4f);
    float soft = clamp(brightness - gConstants.threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / (4.0f * knee);
    const float contribution = max(soft, brightness - gConstants.threshold) / max(brightness, 1e-4f);
    return float4(color * contribution, 1.0f);
#elif defined(BLOOM_MEASURE)
    // The picture's average log brightness from a 16 x 16 grid, blended into the 1 x 1 target over time (eye adaptation).
    // A sky shown as painted (a channel below zero, HifiSkyPS) is left out: it is made for the exposure, not lit, and
    // counted it would drag the exposure down and itself up with it.
    float sum = 0.0f;
    float count = 0.0f;
    [unroll]
    for (int y = 0; y < 16; y++) {
        [unroll]
        for (int x = 0; x < 16; x++) {
            const float3 c = loadInput(int2((x * 2 + 1) * width / 32, (y * 2 + 1) * height / 32));
            const float counted = (min(c.r, min(c.g, c.b)) < -0.01f) ? 0.0f : 1.0f;
            sum += log(max(dot(c, float3(0.2126f, 0.7152f, 0.0722f)), 1e-3f)) * counted;
            count += counted;
        }
    }

    // All painted sky: the exposure for middle grey at 0.3 (HifiSkyPS takes the same when it has no measurement).
    const float average = (count > 0.5f) ? (sum / count) : log(0.3f);
    return float4(average.xxx, gConstants.intensity);
#elif defined(BLOOM_EXPOSE)
    // Multiplied into the scene: middle grey at the average, within limits so dark and bright places keep their mood.
    // Brightening at most threshold times (1 to 2.5, less as the level ambient is turned down: the renderer's exposure pass).
    const float exposure = pow(clamp(0.18f / exp(loadInput(int2(0, 0)).r), 0.35f, clamp(gConstants.threshold, 1.0f, 2.5f)), saturate(gConstants.autoExposure)) * gConstants.exposureBias;
    return float4(exposure.xxx, 1.0f);
#elif defined(BLOOM_TONEMAP)
    // Scene light -> display colour; the HUD then draws over it as it always did.
    const float3 scene = loadInput(p);
    const float film = gConstants.padding4;
    float3 c = hifiTone(scene, film);
    const float sdrLuma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    // Sharpening after the temporal anti-aliasing (padding2: 0-1), which softens textures a little: contrast-adaptive, the
    // way AMD's CAS does it, so edges that are already sharp and flat areas are left as they are.
    if (gConstants.padding2 > 0.0f) {
        const float3 north = hifiTone(loadInput(clamp(p + int2(0, -1), int2(0, 0), maxP)), film);
        const float3 south = hifiTone(loadInput(clamp(p + int2(0, 1), int2(0, 0), maxP)), film);
        const float3 west = hifiTone(loadInput(clamp(p + int2(-1, 0), int2(0, 0), maxP)), film);
        const float3 east = hifiTone(loadInput(clamp(p + int2(1, 0), int2(0, 0), maxP)), film);
        const float3 lo = min(c, min(min(north, south), min(west, east)));
        const float3 hi = max(c, max(max(north, south), max(west, east)));
        const float3 room = saturate(min(lo, 1.0f - hi) / max(hi, 1e-4f));
        const float3 weight = sqrt(room) * (-1.0f / lerp(8.0f, 5.0f, saturate(gConstants.padding2)));
        c = saturate((c + (north + south + west + east) * weight) / (1.0f + 4.0f * weight));
    }
    c = c * float3(gConstants.gainR, gConstants.gainG, gConstants.gainB) + float3(gConstants.liftR, gConstants.liftG, gConstants.liftB) * (1.0f - c);
    const float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    c = max(lerp(luma.xxx, c, gConstants.saturation), 0.0f);
    c = pow(saturate(c), 1.0f / max(gConstants.gamma, 0.1f));
    // HDR output (padding3: the display's peak over paper white). The same curve stretched to the peak (k * curve(x / k))
    // gives nearly what the SDR one does around a lit white (scene 1: both about 0.62) and is darker below, brighter
    // above: the brighter of the two, eased in from the upper mid-tones, so everything up to there looks as in SDR and only
    // the highlights (the sun, glints, fire, lamps) go past paper white. The grade's colour is kept: its brightness is
    // scaled by as much.
    if (gConstants.padding3 > 1.0f) {
        const float k = gConstants.padding3;
        const float wideLuma = dot(hifiTone(scene / k, film) * k, float3(0.2126f, 0.7152f, 0.0722f));
        const float lift = max(wideLuma / max(sdrLuma, 1e-4f), 1.0f);
        c *= lerp(1.0f, lift, smoothstep(0.45f, 0.75f, sdrLuma));
        return float4(hifiLinearToSrgbWide(c), 1.0f);
    }
    return float4(hifiLinearToSrgb(c), 1.0f);
#elif defined(BLOOM_BLUR)
    const float sigma = max(gConstants.sigma, 0.5f);
    const int taps = int(ceil(sigma * 3.0f));
    const int2 dir = int2(gConstants.directionX, gConstants.directionY);
    const float k = -0.5f / (sigma * sigma);
    float3 sum = loadInput(p);
    float weightSum = 1.0f;
    for (int i = 1; i <= taps; i++) {
        const float w = exp(float(i * i) * k);
        sum += (loadInput(clamp(p + dir * i, int2(0, 0), maxP)) + loadInput(clamp(p - dir * i, int2(0, 0), maxP))) * w;
        weightSum += 2.0f * w;
    }

    return float4(sum / weightSum, 1.0f);
#elif defined(SSAO_BLUR)
    // Ambient occlusion buffer (SsaoPS.hlsl: r occlusion, g distance, 0 for nothing drawn) -> multiplied into the scene.
    // A 7x7 gaussian that leaves out neighbours more than a few percent nearer or farther, so the occlusion of one
    // surface does not bleed onto another across an edge.
    const float2 centre = gInput.Load(int3(p, 0)).rg;
    if (centre.y <= 0.0f) {
        return float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    const float tolerance = 0.04f * centre.y;
    float sum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for (int y = -3; y <= 3; y++) {
        [unroll]
        for (int x = -3; x <= 3; x++) {
            const float2 s = gInput.Load(int3(clamp(p + int2(x, y), int2(0, 0), maxP), 0)).rg;
            const float spatial = exp(-float(x * x + y * y) / 8.0f);
            const float dz = abs(s.y - centre.y);
            const float w = spatial * saturate(1.0f - dz / tolerance) * ((s.y > 0.0f) ? 1.0f : 0.0f);
            sum += s.x * w;
            weightSum += w;
        }
    }

    const float ao = (weightSum > 1e-4f) ? (sum / weightSum) : centre.x;
    return float4(ao, ao, ao, 1.0f);
#elif defined(BLOOM_COMPOSITE)
    // Bilinear sample of the bloom buffer at this full-resolution pixel.
    const float scale = float(max(gConstants.scale, 1u));
    const float2 src = (pos.xy / scale) - 0.5f;
    const int2 i0 = int2(floor(src));
    const float2 f = src - float2(i0);
    const float3 c00 = loadInput(clamp(i0, int2(0, 0), maxP));
    const float3 c10 = loadInput(clamp(i0 + int2(1, 0), int2(0, 0), maxP));
    const float3 c01 = loadInput(clamp(i0 + int2(0, 1), int2(0, 0), maxP));
    const float3 c11 = loadInput(clamp(i0 + int2(1, 1), int2(0, 0), maxP));
    const float3 bloom = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    float3 added = bloom * gConstants.intensity;
    if (gConstants.sunFade > 0.0f) {
        added += sunRays(uv, maxP);
    }

    return float4(added, 0.0f);
#else
    return float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}
