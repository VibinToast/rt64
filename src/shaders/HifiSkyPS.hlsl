//
// RT64 - JFG PORT: High Fidelity's sky, in place of the game's dome (FramebufferRenderer::submitRasterScene). A full-screen
// pass at half size into a float buffer, then scaled onto the picture before the level is drawn over it: an atmosphere
// integrated along the view (Rayleigh and Mie, with a term for the light scattered more than once), a sun with a darkened
// limb, stars and a moon when the sun is down, and ray-marched clouds (the weather from JfgSky.hlsli, carved by 3D noise;
// two-lobed phase, the powder effect, approximate multiple scattering). All of it follows the level's sun.
//
// Parameters (RasterParams): padding.x = aspect, padding.z = tan(half the vertical field of view) as floats,
// screenScale.xy = this buffer's size.
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

#include "FbRendererCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);
StructuredBuffer<JfgFrame> jfgFrame : register(t70, space0);

#include "JfgSky.hlsli"

// The air's and the haze's scattering: the real ones, times the Sky tab's strengths and colours (set in PSMain).
static const float3 RealBetaR = float3(5.8e-3f, 13.5e-3f, 33.1e-3f);
static const float RealBetaM = 21e-3f;
static float3 BetaR = RealBetaR;
static float3 BetaM = RealBetaM.xxx;
static float HazeLean = 0.76f;
static const float EarthRadius = 6360.0f;
static const float TopRadius = 6420.0f;

float sphereExit(float3 o, float3 d, float r) {
    const float b = dot(o, d);
    return -b + sqrt(max(b * b - dot(o, o) + r * r, 0.0f));
}

float phaseHG(float c, float g) {
    const float g2 = g * g;
    return (1.0f - g2) / (12.566371f * pow(max(1.0f + g2 - 2.0f * g * c, 1e-3f), 1.5f));
}

float3 opticalToSun(float3 p, float3 sun) {
    const float len = sphereExit(p, sun, TopRadius) / 4.0f;
    float r = 0.0f;
    float m = 0.0f;
    for (int i = 0; i < 4; i++) {
        const float h = length(p + sun * ((float(i) + 0.5f) * len)) - EarthRadius;
        r += exp(-max(h, 0.0f) / 8.0f);
        m += exp(-max(h, 0.0f) / 1.2f);
    }

    return BetaR * r * len + BetaM * 1.1f * m * len;
}

float3 atmosphere(float3 dir, float3 sun, float horizon) {
    const float3 origin = float3(0.0f, EarthRadius + 0.2f, 0.0f);
    const float3 d = normalize(float3(dir.x, max(dir.y, horizon), dir.z));
    const float len = sphereExit(origin, d, TopRadius) / 12.0f;
    const float c = dot(d, sun);
    float3 sumR = 0.0f;
    float3 sumM = 0.0f;
    float3 ambient = 0.0f;
    float odR = 0.0f;
    float odM = 0.0f;
    for (int i = 0; i < 12; i++) {
        const float3 p = origin + d * ((float(i) + 0.5f) * len);
        const float h = max(length(p) - EarthRadius, 0.0f);
        const float dR = exp(-h / 8.0f) * len;
        const float dM = exp(-h / 1.2f) * len;
        odR += dR;
        odM += dM;
        const float3 view = BetaR * odR + BetaM * 1.1f * odM;
        const float3 t = exp(-(view + opticalToSun(p, sun)));
        sumR += t * dR;
        sumM += t * dM;
        ambient += exp(-view) * (BetaR * dR + BetaM * dM);
    }

    const float sunUp = saturate(sun.y * 2.5f + 0.15f);
    const float3 single = sumR * BetaR * (0.059683f * (1.0f + c * c)) + sumM * BetaM * phaseHG(c, HazeLean);
    return (single * 20.0f + ambient * 0.7f * sunUp) * 1.0f;
}

float cloudDensity(float3 p, float weather, float thickness, JfgFrame f, bool detail) {
    const float height = saturate((p.y - f.hifi6.z) / thickness);
    const float shape = smoothstep(0.0f, 0.12f, height) * smoothstep(1.0f, 0.45f, height);
    const float cloudScale = 1100.0f * f.hifi6.w;
    float3 q = p / cloudScale;
    q.xz -= f.hifi5.xy * f.hifi4.w * f.hifi4.x / cloudScale * 1.15f;
    q.y -= f.hifi4.x * 0.01f; // they change as they go
    float n = jfgNoise3(q) * 0.55f + jfgNoise3(q * 2.3f) * 0.30f + jfgNoise3(q * 5.1f) * 0.15f;
    float base = saturate((weather * shape * 1.5f - (1.0f - n) * 1.0f) * 3.5f);
    if (detail && (base > 0.0f)) {
        // Billows bitten out of the edges, more towards the bottom.
        const float bite = jfgNoise3(q * 11.0f) * 0.6f + jfgNoise3(q * 23.0f) * 0.4f;
        base = saturate(base - (1.0f - base) * (1.0f - bite) * lerp(1.1f, 0.6f, height));
    }

    return base;
}

float4 PSMain(in float4 pos : SV_Position, in float2 uv : TEXCOORD0) : SV_TARGET {
    const JfgFrame f = jfgFrame[0];
    const float aspect = asfloat(gConstants.padding.x);
    const float tanHalf = asfloat(gConstants.padding.z);
    const float2 ndc = float2((pos.x / gConstants.screenScale.x) * 2.0f - 1.0f, 1.0f - (pos.y / gConstants.screenScale.y) * 2.0f);
    const float3 viewDir = float3(ndc.x * aspect * tanHalf, ndc.y * tanHalf, -1.0f);
    // padding.y 1: the probe, the whole sky round the camera (longitude across, latitude down: jfgSkyProbeAt in RasterPS), for
    // the water's mirror; without the sun's disc (the water has its own glints of it).
    const bool probe = gConstants.padding.y == 1u;
    float3 dir = normalize(f.viewToWorld[0].xyz * viewDir.x + f.viewToWorld[1].xyz * viewDir.y + f.viewToWorld[2].xyz * viewDir.z);
    if (probe) {
        const float lon = (pos.x / gConstants.screenScale.x) * 6.2831853f - 3.1415927f;
        const float lat = (0.5f - pos.y / gConstants.screenScale.y) * 3.1415927f;
        dir = float3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    }
    const float3 sun = f.sunDir.xyz;
    const float3 camera = f.camera.xyz;
    const float c = dot(dir, sun);
    BetaR = RealBetaR * f.skyAir.x * f.skyAirColor.rgb;
    BetaM = RealBetaM * f.skyAir.y * f.skyHazeColor.rgb;
    HazeLean = f.skyAir.z;

    float3 color = atmosphere(dir, sun, f.hifi6.y) * f.hifi6.x * f.hifi8.rgb;
    // The painted sky over it (Godot's procedural sky), as much as the Sky tab says.
    if (f.skyAir.w > 0.0f) {
        color = lerp(color, jfgPaintedSky(dir, sun, f) * f.hifi6.x, f.skyAir.w);
    }
    const float night = saturate(-sun.y * 5.0f + 0.3f);
    if (night > 0.0f) {
        const float3 cell = floor(dir * 170.0f);
        const float star = jfgHash3(cell);
        color += step(0.992f, star) * jfgHash3(cell + 7.0f) * 1.5f * night * saturate(dir.y * 6.0f);
        const float moon = dot(dir, -sun);
        color += float3(0.75f, 0.8f, 0.9f) * smoothstep(0.99945f, 0.9996f, moon) * 1.6f * night;
    }

    // The sun's disc, darker towards its limb, and not through the ground's haze.
    const float SunEdge = 0.99985f;
    if ((c > SunEdge) && (dir.y > 0.0f) && !probe) {
        const float r = saturate((1.0f - c) / (1.0f - SunEdge));
        const float limb = 1.0f - 0.6f * (1.0f - sqrt(1.0f - r));
        color += float3(1.0f, 0.93f, 0.82f) * 45.0f * f.hifi7.z * limb * saturate(sun.y * 6.0f);
    }

    // Clouds: from where the view enters the layer to where it leaves, near ones first.
    if ((f.hifi4.y > 0.0f) && (dir.y > 0.02f)) {
        const float thickness = f.hifi4.z;
        const float start = (f.hifi6.z - camera.y) / dir.y;
        const float end = (f.hifi6.z + thickness - camera.y) / dir.y;
        const int Steps = 40;
        const float stepLength = (end - start) / float(Steps);
        const float grain = frac(52.9829189f * frac(dot(pos.xy, float2(0.06711056f, 0.00583715f))));
        float transmittance = 1.0f;
        float3 scattered = 0.0f;
        const float sunUp = saturate(sun.y * 4.0f);
        const float3 sunTint = exp(-opticalToSun(float3(0.0f, EarthRadius + 3.0f, 0.0f), normalize(float3(sun.x, max(sun.y, 0.02f), sun.z)))) * 7.0f * sunUp;
        const float3 overhead = lerp(atmosphere(float3(0.0f, 1.0f, 0.0f), sun, f.hifi6.y) * f.hifi8.rgb, jfgPaintedSky(float3(0.0f, 1.0f, 0.0f), sun, f), f.skyAir.w);
        const float3 skyTint = overhead * f.hifi6.x * 1.1f + float3(0.02f, 0.02f, 0.03f);
        const float phase = lerp(phaseHG(c, -0.15f), phaseHG(c, 0.75f), 0.35f) * 12.566371f;
        for (int i = 0; (i < Steps) && (transmittance > 0.02f); i++) {
            const float3 p = camera + dir * (start + (float(i) + grain) * stepLength);
            const float weather = jfgCloudWeather(p.xz, f);
            if (weather <= 0.01f) {
                continue;
            }

            const float density = cloudDensity(p, weather, thickness, f, transmittance > 0.3f);
            if (density > 0.001f) {
                float towardsSun = 0.0f;
                for (int l = 1; l <= 4; l++) {
                    const float3 s = p + sun * (float(l * l) * 90.0f);
                    towardsSun += cloudDensity(s, jfgCloudWeather(s.xz, f), thickness, f, false);
                }

                const float depth = towardsSun * 0.9f;
                const float beer = max(exp(-depth), exp(-depth * 0.25f) * 0.7f); // what's scattered many times gets further
                const float powder = 1.0f - exp(-depth * 2.0f - density * 2.0f);
                const float height = saturate((p.y - f.hifi6.z) / thickness);
                const float3 light = sunTint * beer * lerp(0.5f, 1.0f, powder) * phase * 0.42f + skyTint * lerp(0.3f, 0.9f, height);
                const float extinction = density * stepLength * 0.0035f * f.hifi7.y;
                const float through = exp(-extinction);
                scattered += transmittance * light * f.hifi7.x * (1.0f - through);
                transmittance *= through;
            }
        }

        // Far off, the clouds melt into the air.
        const float haze = saturate(exp(-max(start, 0.0f) / 90000.0f) * smoothstep(0.02f, 0.12f, dir.y));
        color = lerp(color, color * transmittance + scattered, haze);
    }

    return float4(min(color, 60.0f), 1.0f);
}
