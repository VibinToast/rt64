//
// RT64 - JFG PORT: High Fidelity's sky layers (HifiSkyPS.hlsl), from JfgFrame skyLayers (rt64_jfg_light.h has the layout):
// stars that never twinkle, a galaxy band, nebulae, two planets, moons or suns (phases, rocky or banded, rings, a rim of
// air), a cloud sea below a level that stands above the clouds, and ridges of far mountains or mesas round the horizon.
// They replace the game's painted domes (low-poly, a few low-resolution textures) with a sky drawn for every pixel.
// Needs JfgSky.hlsli. pixel: how wide a pixel is (radians), so small things stay at least a pixel wide and don't sparkle.
//

#pragma once

float jfgFbm2(float2 p, int octaves) {
    float sum = 0.0f;
    float amp = 0.5f;
    float total = 0.0f;
    for (int i = 0; i < octaves; i++) {
        sum += amp * jfgNoise2(p);
        total += amp;
        p = p * 2.03f + 17.1f;
        amp *= 0.5f;
    }

    return sum / total;
}

float jfgFbm3(float3 p, int octaves) {
    float sum = 0.0f;
    float amp = 0.5f;
    float total = 0.0f;
    for (int i = 0; i < octaves; i++) {
        sum += amp * jfgNoise3(p);
        total += amp;
        p = p * 2.03f + 17.1f;
        amp *= 0.5f;
    }

    return sum / total;
}

// The light that BloomPS's tone map (Stephen Hill's ACES fit) turns into this display colour (linear, 0-1): its matrices
// inverted and its curve solved per channel. May be a little below zero in a channel, which the tone map needs to give a
// deep colour back exactly.
float3 jfgUntonemap(float3 shown) {
    const float3x3 fromAcesInv = float3x3(0.643038f, 0.311187f, 0.045775f, 0.059269f, 0.931436f, 0.009295f, 0.005962f, 0.063929f, 0.930118f);
    const float3x3 toAcesInv = float3x3(1.764741f, -0.675778f, -0.088963f, -0.147028f, 1.160252f, -0.013224f, -0.036337f, -0.162436f, 1.198773f);
    const float3 y = clamp(mul(fromAcesInv, max(shown, 0.0f)), 0.0f, 0.98f);
    const float3 a = 1.0f - y * 0.983729f;
    const float3 b = 0.0245786f - y * 0.4329510f;
    const float3 c = -(0.000090537f + y * 0.238081f);
    const float3 x = (-b + sqrt(max(b * b - 4.0f * a * c, 0.0f))) / (2.0f * a);
    return max(mul(toAcesInv, x), -2.0f);
}

// ... and for BloomPS's hifiTone at a Film look (0 the game's colours: hifiVivid, the identity below 0.6 and its shoulder
// undone above; 1 ACES; between, the two blended).
float3 jfgUntone(float3 shown, float film) {
    shown = max(shown, 0.0f);
    const float m = max(shown.r, max(shown.g, shown.b));
    const float k = 0.6f;
    float3 vivid = shown;
    if (m > k) {
        const float x = k - (1.0f - k) * log(max(1.0f - (min(m, 0.99f) - k) / (1.0f - k), 1e-4f));
        vivid = shown * (x / m);
    }

    return (film <= 0.0f) ? vivid : (film >= 1.0f) ? jfgUntonemap(shown) : lerp(vivid, jfgUntonemap(shown), film);
}

float jfgSmooth01(float x) {
    x = saturate(x);
    return x * x * (3.0f - 2.0f * x);
}

// Stars: one in some cells of a grid round the sky, at a random place in it, most faint and a few bright, white with
// some blue and some orange. Never smaller than a pixel (a star smaller than one would come and go as the view turns).
float3 skyStars(float3 dir, float cells, float share, float pixel, float seed) {
    const float3 g = dir * cells;
    const float3 cell = floor(g);
    const float3 key = cell + seed;
    if (jfgHash3(key) < 1.0f - share) {
        return 0.0f;
    }

    const float3 at = normalize(cell + float3(jfgHash3(key + 1.7f), jfgHash3(key + 3.1f), jfgHash3(key + 5.3f)));
    const float away = length(cross(dir, at)); // radians
    const float magnitude = pow(jfgHash3(key + 9.1f), 7.0f);
    const float size = 0.0004f + 0.0010f * magnitude;
    const float seen = max(size, pixel * 0.6f);
    const float brightness = (0.3f + 3.5f * magnitude) * (size * size) / (seen * seen);
    const float t = jfgHash3(key + 11.3f);
    const float3 tint = (t < 0.2f) ? float3(0.7f, 0.8f, 1.0f) : ((t > 0.85f) ? float3(1.0f, 0.82f, 0.6f) : float3(1.0f, 0.97f, 0.92f));
    return tint * brightness * exp(-2.0f * (away * away) / (seen * seen));
}

// A planet, moon or second sun (rows: skyLayers[row] to [row + 3]). Opaque: it hides what's behind it.
void skyBody(float3 dir, float3 sun, int row, float pixel, JfgFrame f, inout float3 color) {
    const float4 a = f.skyLayers[row];
    if (a.w <= 0.0f) {
        return;
    }

    const float4 b = f.skyLayers[row + 1];
    const float4 c = f.skyLayers[row + 2];
    const float4 d = f.skyLayers[row + 3];
    const float3 centre = normalize(a.xyz);
    const float radius = sin(a.w);
    const float3 helper = (abs(centre.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 u = normalize(cross(helper, centre));
    const float3 v = cross(centre, u);
    const float toward = dot(dir, centre);
    if (toward <= 0.0f) {
        return;
    }

    // Where the view's ray meets the plane through the body facing it, in body radii from its middle.
    const float2 xy = float2(dot(dir, u), dot(dir, v)) / toward / tan(a.w);
    const float rDist = length(xy);
    const float edgeWidth = max(pixel / a.w, 1e-4f) * 1.2f;
    const bool lit = c.x > 0.5f;

    // Rings: the plane through the middle tilted from edge-on by their tilt; behind the body or in front of it.
    float ringAlpha = 0.0f;
    float3 ringColor = 0.0f;
    bool ringInFront = false;
    if (c.z > 0.0f) {
        const float3 axis = normalize(v * cos(c.w) - centre * sin(c.w));
        const float across = dot(dir, axis);
        if (abs(across) > 1e-5f) {
            const float t = dot(centre, axis) / across;
            const float rho = length(dir * t - centre) / radius;
            if ((rho > 1.25f) && (rho < 2.5f)) {
                const float grooves = 0.55f + 0.45f * jfgNoise2(float2(rho * 23.0f, 3.7f)) * (0.6f + 0.4f * sin(rho * 61.0f));
                ringAlpha = c.z * jfgSmooth01((rho - 1.25f) / 0.12f) * jfgSmooth01((2.5f - rho) / 0.2f) * grooves;
                const float sunOnRing = lit ? (0.25f + 0.75f * abs(dot(axis, sun))) : 1.0f;
                ringColor = b.rgb * 0.85f * (lit ? 2.2f : 4.0f) * sunOnRing;
                ringInFront = t < 1.0f;
            }
        }
    }

    if (!ringInFront) {
        color = lerp(color, ringColor, ringAlpha);
    }

    // The disc.
    const float cover = jfgSmooth01((1.0f - rDist) / edgeWidth + 0.5f);
    if (cover > 0.0f) {
        const float2 on = xy / max(rDist, 1.0f);
        const float z = sqrt(saturate(1.0f - dot(on, on)));
        const float3 n = normalize(on.x * u + on.y * v - z * centre); // its surface, facing the view
        float3 albedo = b.rgb;
        if (c.y > 0.5f && c.y < 1.5f) {
            albedo *= lerp(0.6f, 1.15f, jfgFbm3(n * 5.0f + 7.0f, 5));
            albedo *= 1.0f - 0.35f * jfgSmooth01((jfgFbm3(n * 1.7f + 3.0f, 3) - 0.52f) * 8.0f); // darker seas
        }
        else if (c.y > 1.5f) {
            const float lat = dot(n, v) + (jfgFbm3(n * 3.0f + 5.0f, 3) - 0.5f) * 0.25f;
            albedo *= lerp(0.72f, 1.12f, 0.5f + 0.5f * sin(lat * 19.0f)) * lerp(0.9f, 1.05f, jfgNoise3(n * 9.0f));
        }

        float3 surface;
        if (lit) {
            const float light = jfgSmooth01((dot(n, sun) + 0.08f) / 0.3f) * saturate(dot(n, sun) * 0.8f + 0.2f);
            surface = albedo * (light * 2.4f + 0.015f);
        }
        else {
            surface = albedo * 5.0f * (1.0f - 0.45f * (1.0f - z)); // a sun's limb is darker
        }

        color = lerp(color, surface, cover);
    }

    // Its rim of air and its glow, outside the disc.
    if (rDist > 0.6f) {
        const float2 side = xy / max(rDist, 1e-4f);
        const float sunSide = lit ? saturate(dot(side.x * u + side.y * v, sun) * 0.8f + 0.35f) : 1.0f;
        if (d.w > 0.0f) {
            const float rim = exp(-abs(rDist - 1.0f) * 22.0f) * ((rDist < 1.0f) ? jfgSmooth01((rDist - 0.75f) / 0.25f) : 1.0f);
            color += d.rgb * rim * d.w * 1.6f * sunSide;
        }

        if ((b.w > 0.0f) && (rDist > 1.0f)) {
            color += b.rgb * exp(-(rDist - 1.0f) * 2.2f) * b.w * (lit ? 0.25f * sunSide : 1.2f);
        }
    }

    if (ringInFront) {
        color = lerp(color, ringColor, ringAlpha);
    }
}

// Stars, the galaxy band and nebulae, behind everything else; in a bright sky the stars fade out.
float3 skySpace(float3 dir, float pixel, float3 under, bool probe, JfgFrame f) {
    const float4 s = f.skyLayers[17];
    float3 add = 0.0f;
    const float dark = (s.w > 0.5f) ? 1.0f : saturate(1.0f - dot(under, float3(0.2126f, 0.7152f, 0.0722f)) * 6.0f);
    const float4 pole = f.skyLayers[18];
    const float4 galaxy = f.skyLayers[19];
    float band = 0.0f;
    if (s.z > 0.0f) {
        const float off = dot(dir, normalize(pole.xyz)) / max(sin(pole.w), 1e-3f);
        band = exp(-off * off);
        const float mottle = jfgFbm3(dir * 7.0f + 3.1f, 4);
        const float lane = 1.0f - 0.65f * exp(-off * off * 18.0f) * jfgSmooth01((jfgFbm3(dir * 11.0f + 9.0f, 3) - 0.4f) * 4.0f);
        add += galaxy.rgb * band * lane * lerp(0.25f, 1.0f, jfgSmooth01((mottle - 0.3f) * 2.5f)) * s.z * 0.22f;
    }

    if (galaxy.w > 0.0f) {
        const float4 na = f.skyLayers[20];
        const float4 nb = f.skyLayers[21];
        const float3 q = dir * (2.4f / max(na.w, 0.05f)) + nb.w * 0.1371f;
        const float n1 = jfgFbm3(q, 5);
        const float n2 = jfgFbm3(q * 1.7f + 11.0f, 4);
        const float gas = jfgSmooth01((n1 - 0.45f) / 0.38f);
        const float dust = 1.0f - 0.6f * jfgSmooth01((jfgFbm3(q * 2.6f + 5.0f, 4) - 0.55f) * 5.0f);
        add += lerp(na.rgb, nb.rgb, saturate(n2 * 1.6f - 0.3f)) * gas * (0.45f + n2 * n2) * dust * galaxy.w * 0.35f;
    }

    if ((s.x > 0.0f) && !probe) {
        // About 4000 stars all round at 100% (a grid of n cells meets the sphere in about 4.4 n squared of them), most faint.
        const float share = 0.012f * s.y;
        float3 stars = skyStars(dir, 150.0f, saturate(share), pixel, 0.0f) + skyStars(dir, 340.0f, saturate(share * 0.5f), pixel, 41.0f) * 0.5f;
        if (band > 0.0f) {
            stars += skyStars(dir, 520.0f, saturate(0.02f * band * s.z), pixel, 83.0f) * 0.45f;
        }

        add += stars * s.x;
    }

    return add * dark;
}

// Wisps: thin streaks of high cloud across the sky, like a painted sky's brushstrokes: long round the horizon, short up
// and down (noise on the sky's sphere, squeezed upwards), so they lie in bands as on a painted dome; fading at the horizon.
void skyWisps(float3 dir, float pixel, JfgFrame f, inout float3 color) {
    const float4 w = f.skyLayers[22];
    const float4 q = f.skyLayers[23];
    if ((w.w <= 0.0f) || (dir.y <= 0.0f)) {
        return;
    }

    const float c = cos(q.z);
    const float s = sin(q.z);
    const float seed = floor(q.w / 10.0f);
    const float cover = q.w - seed * 10.0f;
    const float scale = 3.0f * q.x;
    float3 p = float3(c * dir.x - s * dir.z, dir.y * q.y, s * dir.x + c * dir.z) * scale + seed * 0.731f;
    // Fewer octaves where a pixel covers more of the pattern, so the streaks don't shimmer.
    const float footprint = pixel * scale * q.y;
    const int octaves = (footprint > 0.25f) ? 2 : ((footprint > 0.06f) ? 3 : 5);
    const float n = jfgFbm3(p, octaves);
    const float thin = jfgFbm3(p * float3(2.0f, 3.0f, 2.0f) + 7.3f, (octaves > 2) ? 3 : 1);
    const float streak = jfgSmooth01((n - (1.0f - cover) * 0.75f) / 0.22f) * lerp(0.5f, 1.0f, thin);
    const float fade = jfgSmooth01(dir.y * 6.0f);
    const float lum = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
    color = lerp(color, w.rgb * max(lum * 1.4f, 0.05f) + w.rgb * 0.1f, saturate(streak * fade * w.w));
}

// The cloud sea under the camera, its billows lit by the sun, melting into the horizon's colour far off.
void skyCloudSea(float3 dir, float3 sun, float3 camera, float pixel, float3 horizonColor, JfgFrame f, inout float3 color) {
    const float4 top = f.skyLayers[2];
    const float4 hollow = f.skyLayers[3];
    const float4 p = f.skyLayers[4];
    if ((top.w <= 0.0f) || (dir.y > -1e-4f) || (camera.y <= hollow.w)) {
        return;
    }

    const float t = (hollow.w - camera.y) / dir.y;
    const float3 at = camera + dir * t;
    const float2 q = (at.xz - f.hifi5.xy * f.hifi4.w * f.hifi4.x * 0.6f) / p.x;
    // How big a pixel is down there, in billows: the finer octaves fade out where they would be smaller than a pixel.
    const float footprint = t * pixel / max(-dir.y, 0.02f) / p.x;
    const int octaves = (footprint < 0.02f) ? 6 : ((footprint < 0.08f) ? 5 : ((footprint < 0.3f) ? 4 : 3));
    const float n = jfgFbm2(q, octaves);
    const float e = max(0.04f, footprint);
    const float nx = jfgFbm2(q + float2(e, 0.0f), octaves) - n;
    const float nz = jfgFbm2(q + float2(0.0f, e), octaves) - n;
    const float3 normal = normalize(float3(-nx / e * 0.9f, 1.0f, -nz / e * 0.9f));
    const float sunUp = saturate(sun.y * 4.0f + 0.25f);
    const float light = saturate(dot(normal, sun) * 0.75f + 0.35f) * sunUp;
    float3 sea = lerp(hollow.rgb, top.rgb, light * lerp(0.7f, 1.0f, n)) * p.w;
    sea += jfgSunGlow(dir * float3(1.0f, -1.0f, 1.0f), sun, f) * 0.35f; // the glow under the sun lights the tops towards it
    const float cover = jfgSmooth01((n - (1.0f - p.y) + 0.1f) / 0.25f) * lerp(1.0f, 0.0f, saturate(footprint - 0.5f));
    const float far = 1.0f - exp(-t / p.z);
    sea = lerp(sea, horizonColor, far);
    color = lerp(color, sea, saturate(max(cover, far * 0.85f)) * top.w);
}

// Ridges round the horizon: a silhouette whose height follows noise round a circle (so it closes on itself), faded
// towards the horizon's colour, lighter low down and on the sun's side.
void skyRidge(float3 dir, float3 sun, int row, float pixel, float3 horizonColor, JfgFrame f, inout float3 color) {
    const float4 c = f.skyLayers[row];
    const float4 s = f.skyLayers[row + 1];
    if (c.w <= 0.0f) {
        return;
    }

    const float elevation = asin(clamp(dir.y, -1.0f, 1.0f));
    if ((elevation > c.w) || (elevation < -0.03f)) {
        return;
    }

    const float azimuth = atan2(dir.x, dir.z);
    float h;
    if (s.x > 40.5f) {
        // Over 40: a treeline, that many crowns round the horizon on a slowly rolling top (noise at that count still read
        // as mountains, never as a forest's edge, 2026-12-06). Each crown a round top (sharp 0) to a pointed one (100,
        // firs); neighbours overlap so the line has no gaps.
        const float count = floor(s.x);
        const float u = (azimuth / 6.2831853f + 0.5f) * count;
        const float cell = floor(u);
        float crowns = 0.0f;
        for (int k = -1; k <= 1; k++) {
            const float id = fmod(cell + float(k) + count, count) + s.w * 131.0f;
            const float centre = cell + float(k) + 0.5f + (jfgHash2(float2(id, 3.1f)) - 0.5f) * 0.6f;
            const float radius = 0.65f + 0.45f * jfgHash2(float2(id, 7.7f));
            const float x = saturate(abs(u - centre) / radius);
            const float profile = lerp(sqrt(1.0f - x * x), 1.0f - x, s.y);
            crowns = max(crowns, profile * (0.55f + 0.45f * jfgHash2(float2(id, 1.3f))));
        }

        const float2 qe = float2(cos(azimuth), sin(azimuth)) * (5.0f / 6.2831853f) + s.w * 7.31f;
        const float roll = jfgFbm2(qe, 3);
        h = saturate(0.55f + 0.6f * (roll - 0.5f) + 0.45f * crowns);
    }
    else {
        const float r = s.x / 6.2831853f;
        const float2 q = float2(cos(azimuth), sin(azimuth)) * r + s.w * 7.31f;
        const float n = jfgFbm2(q, 5);
        const float ridged = 1.0f - abs(2.0f * n - 1.0f);
        h = lerp(n, ridged * ridged, s.y);
        h = saturate(h * 1.35f - 0.12f);
    }
    const float height = c.w * h;
    const float cover = jfgSmooth01((height - elevation) / max(pixel * 1.5f, 1e-4f));
    if (cover <= 0.0f) {
        return;
    }

    const float2 flatDir = normalize(dir.xz + 1e-5f);
    const float2 flatSun = normalize(sun.xz + 1e-5f);
    const float sunSide = 0.8f + 0.35f * dot(flatDir, flatSun) * saturate(sun.y * 3.0f + 0.3f);
    const float low = 1.0f - saturate(elevation / max(height, 1e-4f));
    float3 ridge = c.rgb * sunSide;
    if (s.x > 40.5f) {
        // A treeline's leaves: dappled light and shade, about a crown's size and smaller.
        const float crownsAround = floor(s.x) / 6.2831853f;
        const float2 leaf = float2(azimuth, elevation) * crownsAround * 2.5f + s.w * 3.7f;
        ridge *= 0.8f + 0.4f * jfgFbm2(leaf, 3);
    }
    ridge = lerp(ridge, horizonColor, saturate(s.z * (0.7f + 0.3f * low)));
    color = lerp(color, ridge, cover);
}
