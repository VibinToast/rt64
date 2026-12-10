//
// RT64
//

#pragma once

#include <stdint.h>

#include "render/rt64_shader_common.h"
#include "shared/rt64_rsp_vertex_test_z.h"

namespace RT64 {
    struct InstanceDrawCall {
        enum class Type {
            Unknown,
            Raytracing,
            IndexedTriangles,
            RawTriangles,
            RegularRect,
            FillRect,
            VertexTestZ
        };

        Type type;

        union {
            struct {
                uint32_t hitGroupIndex;
                uint32_t queryMask;
                bool cullDisable;
            } raytracing;
            
            struct {
                ShaderDescription shaderDesc;
                const RenderPipeline *pipeline;
                const RenderPipeline *jfgDepthPipeline; // JFG PORT: the same, writing depth: a see-through draw under High Fidelity's water
                interop::float2 screenScale;
                interop::float2 screenOffset;
                RenderRect scissor;
                uint32_t indexStart;
                uint32_t faceCount;
                bool vertexTestZ : 1;
                bool postBlendDitherNoise : 1;
                bool postBlendDitherNoiseNegative : 1;
                // JFG PORT: the draw's perspective projection, for the ambient occlusion pass (SsaoPS.hlsl): tan(half the vertical
                // field of view), near and far plane. All 0 for orthographic and rectangle draws.
                float jfgTanHalfFovY;
                float jfgNear;
                float jfgFar;
                // ... and how its viewport lays depth over that range: depth = z / w x scale + offset (the scene's copy turns
                // the depth buffer into distances with these).
                float jfgDepthScale;
                float jfgDepthOffset;
                bool jfgLevel; // JFG PORT: the level's own geometry (DrawCall::jfgLevel): gets the per-pixel level lighting
                bool jfgSky; // JFG PORT: the game's sky dome, replaced by High Fidelity's sky
                bool jfgGameSky; // JFG PORT: ... or kept (Keep the game's sky): High Fidelity's sky is then made from it
                bool jfgUnlit; // JFG PORT: a solid 3D draw outside the level through the level's camera (RASTER_JFG_UNLIT)
                bool jfgShaft; // JFG PORT: one of the game's painted light shafts (rt64_jfg_shaft_textures): RASTER_JFG_SHAFT
                bool jfgUnderSheet; // JFG PORT: a see-through draw that may lie under High Fidelity's water: gets its two turns (drawOrder)
            } triangles;

            struct {
                RenderRect rect;

                union {
                    RenderColor color;
                    float depth;
                };
            } clearRect;

            interop::RSPVertexTestZCB vertexTestZ;
        };

        InstanceDrawCall() {
            type = Type::Unknown;
        }

        ~InstanceDrawCall() { }
    };
};