//
// RT64 - JFG PORT: High Fidelity's water reads what is under it from a copy of the scene (FramebufferRenderer
// submitHifiWaterPicture). This pass writes each pixel's distance along the view direction into that copy's alpha;
// RasterPS's jfgHifiWater uses it to tell what of the copy is under the water (refraction), and for the water's depth
// where there is no ray tracing; fire, air and rain read it too.
//
// Parameters (RasterParams): screenScale.xy = near, far; screenOffset.xy = the viewport's depth scale and offset (the depth
// buffer holds z / w x scale + offset; the game's viewport gives 511 / 1024 for both, not a half: taking a half made every
// distance too near, by 2 % at 100 units, a sixth at 1000 and half at 5000); padding.x = 1: the farthest of a pixel's
// samples, not its first (the view from under water: a pixel shared by something near and what is far behind it is fogged
// as the far thing, or the far thing's part of it, drawn without any fog, stays as a bright outline round the near one).
// Where nothing was drawn (the depth still as it was cleared: the sky) the distance is JFG_PICTURE_NOTHING, further than
// anything, whatever the far plane: near and far here come from the game's projection matrix, and the far plane comes out
// up to 1 % different from frame to frame while the camera moves, too unsteady to tell the sky by.
//

#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_light.h"

[[vk::push_constant]] ConstantBuffer<RasterParams> gConstants : register(b0, space0);

#if defined(MULTISAMPLING)
Texture2DMS<float> gBackgroundDepth : register(t2, space3);
float loadDepth(int2 p, bool farthest) {
    float depth = gBackgroundDepth.Load(p, 0);
    if (farthest) {
        uint width, height, samples;
        gBackgroundDepth.GetDimensions(width, height, samples);
        for (uint i = 1; i < samples; i++) {
            depth = max(depth, gBackgroundDepth.Load(p, i));
        }
    }

    return depth;
}
#else
Texture2D<float> gBackgroundDepth : register(t2, space3);
float loadDepth(int2 p, bool farthest) {
    return gBackgroundDepth.Load(int3(p, 0));
}
#endif

float4 PSMain(in float4 pos : SV_POSITION) : SV_TARGET {
    const float n = gConstants.screenScale.x;
    const float f = gConstants.screenScale.y;
    const float scale = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.x : 0.5f;
    const float offset = (gConstants.screenOffset.x > 1e-6f) ? gConstants.screenOffset.y : 0.5f;
    const float depth = loadDepth(int2(pos.xy), gConstants.padding.x != 0);
    if (depth >= 0.99999f) {
        return float4(0.0f, 0.0f, 0.0f, JFG_PICTURE_NOTHING);
    }

    const float ndcZ = min((depth - offset) / scale, 1.0f);
    return float4(0.0f, 0.0f, 0.0f, (2.0f * n * f) / ((f + n) - ndcZ * (f - n)));
}
