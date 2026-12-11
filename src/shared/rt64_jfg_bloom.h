//
// RT64 - JFG PORT: parameters of the bloom passes (BloomPS.hlsl, FramebufferRenderer::submitRasterScene).
//

#pragma once

#include "shared/rt64_hlsl.h"

#ifdef HLSL_CPU
namespace interop {
#endif
    struct BloomCB {
        float threshold;    // extract: brightness where bloom starts (0..1)
        float knee;         // extract: width of the soft start above the threshold
        float intensity;    // composite: amount added back
        float sigma;        // blur: gaussian sigma in bloom-buffer pixels
        uint scale;         // extract: full-resolution pixels per bloom-buffer pixel; composite: same
        uint directionX;    // blur: 1 for the horizontal pass
        uint directionY;    // blur: 1 for the vertical pass
        float autoExposure; // expose: how much the view adapts to its brightness (0-1; 0: the exposure is the bias alone)
        // High Fidelity (BLOOM_EXPOSE, BLOOM_TONEMAP). measure uses intensity as its blend amount.
        float exposureBias; // expose: a multiplier on the adapted exposure
        float saturation;   // tone map: colour grade
        float gamma;        // tone map: colour grade, 1 = none
        float padding2;     // tone map: sharpening after the temporal anti-aliasing (0-1, 0 = none)
        float liftR, liftG, liftB, padding3; // tone map: added to the shadows; padding3: HDR output, peak over paper white (0: SDR)
        float gainR, gainG, gainB, padding4; // tone map: multiplied; padding4: Film look (0 the game's colours, 1 ACES)
        // High Fidelity's sun shafts and lens flare (composite). 128 bytes in all: the most push constants Vulkan promises.
        float sunU, sunV, sunFade, aspect;   // the sun on the screen (0-1 across and down), how much it counts (0: off the
                                             // screen, behind the camera, or not High Fidelity), the picture's width over height
        float shafts, shaftLength, flare, flareGhosts; // shafts' strength, how far towards the sun each pixel gathers (0-1 of
                                             // the way); the lens flare's strength and its ghosts' share
        float sunR, sunG, sunB, flareStreak; // the sun's hue (linear light), the flare's streak's share
    };
#ifdef HLSL_CPU
};
#endif
