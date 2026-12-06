//
// RT64
//

#pragma once

#include <string>
#include <vector>
#include <unordered_map>

#include "common/rt64_common.h"
#include "common/rt64_plume.h"

#include "rt64_sampler_library.h"

namespace RT64 {
    struct BicubicScalingDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInput;
        uint32_t gOutput;
        uint32_t gSampler;

        BicubicScalingDescriptorSet(const SamplerLibrary &samplerLibrary, RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(1);
            gOutput = builder.addReadWriteTexture(2);
            gSampler = builder.addImmutableSampler(3, samplerLibrary.nearest.clampClamp.get());
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct BoxFilterDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInput;
        uint32_t gOutput;

        BoxFilterDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(1);
            gOutput = builder.addReadWriteTexture(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferClearChangesDescriptorSet : RenderDescriptorSetBase {
        uint32_t gOutputCount;

        FramebufferClearChangesDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gOutputCount = builder.addReadWriteStructuredBuffer(0);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferDrawChangesDescriptorSet : RenderDescriptorSetBase {
        uint32_t gColor;
        uint32_t gDepth;
        uint32_t gBoolean;

        FramebufferDrawChangesDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gColor = builder.addTexture(1);
            gDepth = builder.addTexture(2);
            gBoolean = builder.addTexture(3);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferReadChangesDescriptorBufferSet : RenderDescriptorSetBase {
        uint32_t gNewInput;
        uint32_t gCurInput;
        uint32_t gOutputCount;

        FramebufferReadChangesDescriptorBufferSet(RenderDevice *device = nullptr) {
            builder.begin();
            gNewInput = builder.addFormattedBuffer(1);
            gCurInput = builder.addFormattedBuffer(2);
            gOutputCount = builder.addReadWriteStructuredBuffer(3);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferReadChangesDescriptorChangesSet : RenderDescriptorSetBase {
        uint32_t gOutputChangeColor;
        uint32_t gOutputChangeDepth;
        uint32_t gOutputChangeBoolean;

        FramebufferReadChangesDescriptorChangesSet(RenderDevice *device = nullptr) {
            builder.begin();
            gOutputChangeColor = builder.addReadWriteTexture(0);
            gOutputChangeDepth = builder.addReadWriteTexture(1);
            gOutputChangeBoolean = builder.addReadWriteTexture(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferWriteDescriptorBufferSet : RenderDescriptorSetBase {
        uint32_t gOutput;

        FramebufferWriteDescriptorBufferSet(RenderDevice *device = nullptr) {
            builder.begin();
            gOutput = builder.addReadWriteFormattedBuffer(1);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferWriteDescriptorTextureSet : RenderDescriptorSetBase {
        uint32_t gInput;

        FramebufferWriteDescriptorTextureSet(RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(0);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferRendererDescriptorCommonSet : RenderDescriptorSetBase {
        uint32_t FrParams;
        uint32_t instanceRDPParams;
        uint32_t RDPTiles;
        uint32_t GPUTiles;
        uint32_t instanceRenderIndices;
        uint32_t DynamicRenderParams;
        uint32_t jfgWorldPos; // JFG PORT: see below
        uint32_t jfgLights;
        uint32_t jfgFrame;
        uint32_t jfgWorldNorm;
        uint32_t jfgObjects;
        uint32_t jfgShadowMap;
        uint32_t jfgScene;
        uint32_t jfgProbes;
        uint32_t jfgPicture;
        uint32_t jfgGrass;
        uint32_t jfgWaterPicture;
        uint32_t jfgFog;
        uint32_t jfgSceneIndices;
        uint32_t jfgCutTiles;
        uint32_t jfgSceneTexcoords;
        uint32_t jfgScenePositions;
        uint32_t jfgSceneColors;
        uint32_t jfgRipples;
        uint32_t jfgTaaHistory;
        uint32_t jfgPrevWorldPos;
        uint32_t jfgMotion;
        uint32_t jfgSkyProbe;
        uint32_t jfgGameSky;
        uint32_t jfgExposure;
        uint32_t gLinearWrapWrapSampler;
        uint32_t gLinearWrapMirrorSampler;
        uint32_t gLinearWrapClampSampler;
        uint32_t gLinearMirrorWrapSampler;
        uint32_t gLinearMirrorMirrorSampler;
        uint32_t gLinearMirrorClampSampler;
        uint32_t gLinearClampWrapSampler;
        uint32_t gLinearClampMirrorSampler;
        uint32_t gLinearClampClampSampler;
        uint32_t gNearestWrapWrapSampler;
        uint32_t gNearestWrapMirrorSampler;
        uint32_t gNearestWrapClampSampler;
        uint32_t gNearestMirrorWrapSampler;
        uint32_t gNearestMirrorMirrorSampler;
        uint32_t gNearestMirrorClampSampler;
        uint32_t gNearestClampWrapSampler;
        uint32_t gNearestClampMirrorSampler;
        uint32_t gNearestClampClampSampler;
        uint32_t RtParams;
        uint32_t SceneBVH;
        uint32_t posBuffer;
        uint32_t normBuffer;
        uint32_t velBuffer;
        uint32_t genTexCoordBuffer;
        uint32_t shadedColBuffer;
        uint32_t srcFogIndices;
        uint32_t srcLightIndices;
        uint32_t srcLightCounts;
        uint32_t indexBuffer;
        uint32_t RSPFogVector;
        uint32_t RSPLightVector;
        uint32_t instanceExtraParams;
        uint32_t SceneLights;
        uint32_t interleavedRasters;
        uint32_t gHitVelocityDistance;
        uint32_t gHitColor;
        uint32_t gHitNormalFog;
        uint32_t gHitInstanceId;
        uint32_t gViewDirection;
        uint32_t gShadingPosition;
        uint32_t gShadingNormal;
        uint32_t gShadingSpecular;
        uint32_t gDiffuse;
        uint32_t gInstanceId;
        uint32_t gDirectLightAccum;
        uint32_t gIndirectLightAccum;
        uint32_t gReflection;
        uint32_t gRefraction;
        uint32_t gTransparent;
        uint32_t gFlow;
        uint32_t gReactiveMask;
        uint32_t gLockMask;
        uint32_t gNormalRoughness;
        uint32_t gDepth;
        uint32_t gPrevNormalRoughness;
        uint32_t gPrevDepth;
        uint32_t gPrevDirectLightAccum;
        uint32_t gPrevIndirectLightAccum;
        uint32_t gFilteredDirectLight;
        uint32_t gFilteredIndirectLight;
        uint32_t gBlueNoise;

        FramebufferRendererDescriptorCommonSet(const SamplerLibrary &samplerLibrary, bool raytracing, RenderDevice *device = nullptr) {
            builder.begin();
            FrParams = builder.addConstantBuffer(1);
            instanceRDPParams = builder.addStructuredBuffer(2);
            RDPTiles = builder.addStructuredBuffer(3);
            GPUTiles = builder.addStructuredBuffer(4);
            instanceRenderIndices = builder.addStructuredBuffer(5);
            DynamicRenderParams = builder.addStructuredBuffer(6);

            // JFG PORT: the world position of every vertex for the raster shaders (RasterVS). Added before the immutable
            // samplers on purpose: plume's D3D12 descriptor set counts immutable samplers as view descriptors while its
            // root signature leaves them out of the view table, so every view added after them lands 18 descriptors
            // away from where the shaders read it (posBuffer at 27 read zeros). Binding 68 keeps it unique for Vulkan.
            jfgWorldPos = builder.addByteAddressBuffer(68);
            jfgLights = builder.addStructuredBuffer(69); // the frame's lights (RasterPS)
            jfgFrame = builder.addStructuredBuffer(70); // what the lighting needs once per frame (RasterPS)
            jfgWorldNorm = builder.addByteAddressBuffer(71); // characters' normals in the world (RasterVS)
            jfgObjects = builder.addStructuredBuffer(72); // how the frame's characters are lit (RasterPS)
            jfgShadowMap = builder.addTexture(73); // the lights' shadow cubes, one atlas (RasterPS, JfgShadow.hlsli)
            jfgScene = raytracing ? builder.addAccelerationStructure(74) : 0; // the shadow casters for ray-traced shadows (RasterPS)
            jfgProbes = raytracing ? builder.addStructuredBuffer(75) : 0; // the indirect light's probes (RasterPS, JfgProbes.hlsli)
            jfgPicture = raytracing ? builder.addTexture(76) : 0; // the last frame's 3D picture, for ray-traced reflections (RasterPS)
            jfgSceneIndices = raytracing ? builder.addByteAddressBuffer(77) : 0; // High Fidelity's shadows through holes (RasterPS)
            jfgCutTiles = raytracing ? builder.addByteAddressBuffer(78) : 0;
            jfgSceneTexcoords = raytracing ? builder.addByteAddressBuffer(79) : 0;
            jfgScenePositions = raytracing ? builder.addByteAddressBuffer(80) : 0;
            jfgGrass = builder.addStructuredBuffer(81); // High Fidelity's blades (HifiGrass.hlsl)
            jfgWaterPicture = builder.addTexture(82); // the scene under High Fidelity's water, its depth in alpha (RasterPS)
            jfgFog = builder.addStructuredBuffer(83); // High Fidelity's air: the fog grid, light and what's left of the view (JfgFogCS.hlsl)
            jfgSceneColors = raytracing ? builder.addByteAddressBuffer(84) : 0; // the scene's vertex colours, for what water's reflection rays hit (RasterPS)
            jfgRipples = builder.addStructuredBuffer(85); // what disturbed High Fidelity's water lately (RasterPS, HifiSpray.hlsl)
            jfgTaaHistory = builder.addTexture(86); // what High Fidelity's anti-aliasing gave last frame (HifiTaa.hlsl)
            jfgPrevWorldPos = builder.addByteAddressBuffer(87); // where each vertex was in the world the frame before (RasterVS)
            jfgMotion = builder.addReadWriteTexture(88); // how far the pixels of moving things moved (RasterPS writes, HifiTaa.hlsl reads)
            jfgSkyProbe = builder.addTexture(89); // High Fidelity's sky as drawn, all round (HifiSkyPS's probe mode; the water's mirror)
            jfgGameSky = builder.addTexture(90); // the game's sky dome as drawn this frame, when a level keeps it (HifiSkyPS's game mode)
            jfgExposure = builder.addTexture(91); // High Fidelity's 1 x 1 brightness measurement, last frame's (HifiSkyPS: a sky shown as painted)
            gLinearWrapWrapSampler = builder.addImmutableSampler(7, samplerLibrary.linear.wrapWrap.get());
            gLinearWrapMirrorSampler = builder.addImmutableSampler(8, samplerLibrary.linear.wrapMirror.get());
            gLinearWrapClampSampler = builder.addImmutableSampler(9, samplerLibrary.linear.wrapClamp.get());
            gLinearMirrorWrapSampler = builder.addImmutableSampler(10, samplerLibrary.linear.mirrorWrap.get());
            gLinearMirrorMirrorSampler = builder.addImmutableSampler(11, samplerLibrary.linear.mirrorMirror.get());
            gLinearMirrorClampSampler = builder.addImmutableSampler(12, samplerLibrary.linear.mirrorClamp.get());
            gLinearClampWrapSampler = builder.addImmutableSampler(13, samplerLibrary.linear.clampWrap.get());
            gLinearClampMirrorSampler = builder.addImmutableSampler(14, samplerLibrary.linear.clampMirror.get());
            gLinearClampClampSampler = builder.addImmutableSampler(15, samplerLibrary.linear.clampClamp.get());
            gNearestWrapWrapSampler = builder.addImmutableSampler(16, samplerLibrary.nearest.wrapWrap.get());
            gNearestWrapMirrorSampler = builder.addImmutableSampler(17, samplerLibrary.nearest.wrapMirror.get());
            gNearestWrapClampSampler = builder.addImmutableSampler(18, samplerLibrary.nearest.wrapClamp.get());
            gNearestMirrorWrapSampler = builder.addImmutableSampler(19, samplerLibrary.nearest.mirrorWrap.get());
            gNearestMirrorMirrorSampler = builder.addImmutableSampler(20, samplerLibrary.nearest.mirrorMirror.get());
            gNearestMirrorClampSampler = builder.addImmutableSampler(21, samplerLibrary.nearest.mirrorClamp.get());
            gNearestClampWrapSampler = builder.addImmutableSampler(22, samplerLibrary.nearest.clampWrap.get());
            gNearestClampMirrorSampler = builder.addImmutableSampler(23, samplerLibrary.nearest.clampMirror.get());
            gNearestClampClampSampler = builder.addImmutableSampler(24, samplerLibrary.nearest.clampClamp.get());
            RtParams = builder.addConstantBuffer(25);
            SceneBVH = raytracing ? builder.addAccelerationStructure(26) : 0;
            posBuffer = builder.addByteAddressBuffer(27);
            normBuffer = builder.addByteAddressBuffer(28);
            velBuffer = builder.addByteAddressBuffer(29);
            genTexCoordBuffer = builder.addByteAddressBuffer(30);
            shadedColBuffer = builder.addByteAddressBuffer(31);
            srcFogIndices = builder.addByteAddressBuffer(32);
            srcLightIndices = builder.addByteAddressBuffer(33);
            srcLightCounts = builder.addByteAddressBuffer(34);
            indexBuffer = builder.addByteAddressBuffer(35);
            RSPFogVector = builder.addStructuredBuffer(36);
            RSPLightVector = builder.addStructuredBuffer(37);
            instanceExtraParams = builder.addStructuredBuffer(38);
            SceneLights = builder.addStructuredBuffer(39);
            interleavedRasters = builder.addStructuredBuffer(40);
            gHitVelocityDistance = builder.addReadWriteFormattedBuffer(41);
            gHitColor = builder.addReadWriteFormattedBuffer(42);
            gHitNormalFog = builder.addReadWriteFormattedBuffer(43);
            gHitInstanceId = builder.addReadWriteFormattedBuffer(44);
            gViewDirection = builder.addReadWriteTexture(45);
            gShadingPosition = builder.addReadWriteTexture(46);
            gShadingNormal = builder.addReadWriteTexture(47);
            gShadingSpecular = builder.addReadWriteTexture(48);
            gDiffuse = builder.addReadWriteTexture(49);
            gInstanceId = builder.addReadWriteTexture(50);
            gDirectLightAccum = builder.addReadWriteTexture(51);
            gIndirectLightAccum = builder.addReadWriteTexture(52);
            gReflection = builder.addReadWriteTexture(53);
            gRefraction = builder.addReadWriteTexture(54);
            gTransparent = builder.addReadWriteTexture(55);
            gFlow = builder.addReadWriteTexture(56);
            gReactiveMask = builder.addReadWriteTexture(57);
            gLockMask = builder.addReadWriteTexture(58);
            gNormalRoughness = builder.addReadWriteTexture(59);
            gDepth = builder.addReadWriteTexture(60);
            gPrevNormalRoughness = builder.addReadWriteTexture(61);
            gPrevDepth = builder.addReadWriteTexture(62);
            gPrevDirectLightAccum = builder.addReadWriteTexture(63);
            gPrevIndirectLightAccum = builder.addReadWriteTexture(64);
            gFilteredDirectLight = builder.addReadWriteTexture(65);
            gFilteredIndirectLight = builder.addReadWriteTexture(66);
            gBlueNoise = builder.addTexture(67);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferRendererDescriptorTextureSet : RenderDescriptorSetBase {
        static const int UpperRange = 8192;

        uint32_t textureCacheSize = 0;
        uint32_t gTextures;
        uint32_t gTMEM;

        FramebufferRendererDescriptorTextureSet(RenderDevice *device = nullptr, uint32_t textureCacheSize = 0) {
            this->textureCacheSize = textureCacheSize;

            builder.begin();
            gTextures = builder.addTexture(0, UpperRange);
            gTMEM = gTextures;
            builder.end(true, textureCacheSize);

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct FramebufferRendererDescriptorFramebufferSet : RenderDescriptorSetBase {
        uint32_t FbParams;
        uint32_t gBackgroundColor;
        uint32_t gBackgroundDepth;

        FramebufferRendererDescriptorFramebufferSet(RenderDevice *device = nullptr) {
            builder.begin();
            FbParams = builder.addConstantBuffer(0);
            gBackgroundColor = builder.addTexture(1);
            gBackgroundDepth = builder.addTexture(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct GaussianFilterDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInput;
        uint32_t gOutput;
        uint32_t gSampler;

        GaussianFilterDescriptorSet(const SamplerLibrary &samplerLibrary, RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(1);
            gOutput = builder.addReadWriteTexture(2);
            gSampler = builder.addImmutableSampler(3, samplerLibrary.nearest.clampClamp.get());
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct HistogramAverageDescriptorSet : RenderDescriptorSetBase {
        uint32_t LuminanceHistogram;
        uint32_t LuminanceOutput;

        HistogramAverageDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            LuminanceHistogram = builder.addByteAddressBuffer(1);
            LuminanceOutput = builder.addReadWriteTexture(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct HistogramClearDescriptorSet : RenderDescriptorSetBase {
        uint32_t LuminanceHistogram;

        HistogramClearDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            LuminanceHistogram = builder.addReadWriteByteAddressBuffer(0);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct HistogramSetDescriptorSet : RenderDescriptorSetBase {
        uint32_t LuminanceOutput;

        HistogramSetDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            LuminanceOutput = builder.addReadWriteTexture(1);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct LuminanceHistogramDescriptorSet : RenderDescriptorSetBase {
        uint32_t HDRTexture;
        uint32_t LuminanceHistogram;

        LuminanceHistogramDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            HDRTexture = builder.addTexture(1);
            LuminanceHistogram = builder.addReadWriteByteAddressBuffer(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct PostProcessDescriptorSet : RenderDescriptorSetBase {
        uint32_t RtParams;
        uint32_t gInput;
        uint32_t gFlow;
        uint32_t gLumaAvg;
        uint32_t gSampler;

        PostProcessDescriptorSet(const SamplerLibrary &samplerLibrary, RenderDevice *device = nullptr) {
            builder.begin();
            RtParams = builder.addConstantBuffer(0);
            gInput = builder.addTexture(1);
            gFlow = builder.addTexture(2);
            gLumaAvg = builder.addTexture(3);
            gSampler = builder.addImmutableSampler(4, samplerLibrary.linear.clampClamp.get());
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RaytracingComposeDescriptorSet : RenderDescriptorSetBase {
        uint32_t gSampler;
        uint32_t gFlow;
        uint32_t gDiffuse;
        uint32_t gDirectLight;
        uint32_t gIndirectLight;
        uint32_t gReflection;
        uint32_t gRefraction;
        uint32_t gTransparent;

        RaytracingComposeDescriptorSet(const SamplerLibrary &samplerLibrary, RenderDevice *device = nullptr) {
            builder.begin();
            gSampler = builder.addImmutableSampler(0, samplerLibrary.linear.clampClamp.get());
            gFlow = builder.addTexture(1);
            gDiffuse = builder.addTexture(2);
            gDirectLight = builder.addTexture(3);
            gIndirectLight = builder.addTexture(4);
            gReflection = builder.addTexture(5);
            gRefraction = builder.addTexture(6);
            gTransparent = builder.addTexture(7);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct ReinterpretDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInputColor;
        uint32_t gInputTLUT;
        uint32_t gOutput;

        ReinterpretDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gInputColor = builder.addTexture(1);
            gInputTLUT = builder.addTexture(2);
            gOutput = builder.addReadWriteTexture(3);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RenderTargetCopyDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInput;

        RenderTargetCopyDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(1);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RSPModifyDescriptorSet : RenderDescriptorSetBase {
        uint32_t srcModifyPos;
        uint32_t screenPos;

        RSPModifyDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            srcModifyPos = builder.addFormattedBuffer(1);
            screenPos = builder.addReadWriteStructuredBuffer(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    // JFG PORT: the ray-traced indirect light's probe update (JfgProbeCS.hlsl).
    // JFG PORT: High Fidelity's air (JfgFogCS.hlsl): the fog grid in front of the camera.
    struct JfgFogDescriptorSet : RenderDescriptorSetBase {
        uint32_t scene;
        uint32_t frame;
        uint32_t fog;
        uint32_t lights;

        JfgFogDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            scene = builder.addAccelerationStructure(1);
            frame = builder.addStructuredBuffer(2);
            fog = builder.addReadWriteStructuredBuffer(3);
            lights = builder.addStructuredBuffer(4);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    // JFG PORT: ... the same without the scene (JfgFogPlainCS: no ray tracing).
    struct JfgFogPlainDescriptorSet : RenderDescriptorSetBase {
        uint32_t frame;
        uint32_t fog;
        uint32_t lights;

        JfgFogPlainDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            frame = builder.addStructuredBuffer(2);
            fog = builder.addReadWriteStructuredBuffer(3);
            lights = builder.addStructuredBuffer(4);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct JfgProbeDescriptorSet : RenderDescriptorSetBase {
        uint32_t scene;
        uint32_t lights;
        uint32_t frame;
        uint32_t worldPos;
        uint32_t indices;
        uint32_t probes;

        JfgProbeDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            scene = builder.addAccelerationStructure(1);
            lights = builder.addStructuredBuffer(2);
            frame = builder.addStructuredBuffer(3);
            worldPos = builder.addByteAddressBuffer(4);
            indices = builder.addByteAddressBuffer(5);
            probes = builder.addReadWriteStructuredBuffer(6);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RSPProcessDescriptorSet : RenderDescriptorSetBase {
        uint32_t srcPos;
        uint32_t srcVel;
        uint32_t srcTc;
        uint32_t srcTcVel;
        uint32_t srcCol;
        uint32_t srcNorm;
        uint32_t srcViewProjIndices;
        uint32_t srcWorldIndices;
        uint32_t srcFogIndices;
        uint32_t srcLightIndices;
        uint32_t srcLightCounts;
        uint32_t srcLookAtIndices;
        uint32_t rspViewportVector;
        uint32_t rspFogVector;
        uint32_t rspLightVector;
        uint32_t rspLookAtVector;
        uint32_t viewProjTransforms;
        uint32_t worldTransforms;
        uint32_t dstPos;
        uint32_t dstTc;
        uint32_t dstCol;
        uint32_t dstWorldPos; // JFG PORT: see RSPProcessCS
        uint32_t srcJfgNormals;
        uint32_t dstWorldNorm;
        uint32_t prevWorldTransforms; // JFG PORT: the matrices at the frame before's weight, for each vertex's position then
        uint32_t dstPrevWorldPos;

        RSPProcessDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            srcPos = builder.addFormattedBuffer(1);
            srcVel = builder.addFormattedBuffer(2);
            srcTc = builder.addFormattedBuffer(3);
            srcTcVel = builder.addFormattedBuffer(4);
            srcCol = builder.addFormattedBuffer(5);
            srcNorm = builder.addFormattedBuffer(6);
            srcViewProjIndices = builder.addFormattedBuffer(7);
            srcWorldIndices = builder.addFormattedBuffer(8);
            srcFogIndices = builder.addFormattedBuffer(9);
            srcLightIndices = builder.addFormattedBuffer(10);
            srcLightCounts = builder.addFormattedBuffer(11);
            srcLookAtIndices = builder.addFormattedBuffer(12);
            rspViewportVector = builder.addStructuredBuffer(13);
            rspFogVector = builder.addStructuredBuffer(14);
            rspLightVector = builder.addStructuredBuffer(15);
            rspLookAtVector = builder.addStructuredBuffer(16);
            viewProjTransforms = builder.addStructuredBuffer(17);
            worldTransforms = builder.addStructuredBuffer(18);
            dstPos = builder.addReadWriteStructuredBuffer(19);
            dstTc = builder.addReadWriteStructuredBuffer(20);
            dstCol = builder.addReadWriteStructuredBuffer(21);
            dstWorldPos = builder.addReadWriteStructuredBuffer(22);
            srcJfgNormals = builder.addFormattedBuffer(23);
            dstWorldNorm = builder.addReadWriteStructuredBuffer(24);
            prevWorldTransforms = builder.addStructuredBuffer(25);
            dstPrevWorldPos = builder.addReadWriteStructuredBuffer(26);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RSPSmoothNormalDescriptorSet : RenderDescriptorSetBase {
        uint32_t srcWorldPos;
        uint32_t srcCol;
        uint32_t srcFaceIndices;
        uint32_t dstWorldNorm;

        RSPSmoothNormalDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            srcWorldPos = builder.addStructuredBuffer(1);
            srcCol = builder.addStructuredBuffer(2);
            srcFaceIndices = builder.addStructuredBuffer(3);
            dstWorldNorm = builder.addReadWriteStructuredBuffer(4);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RSPVertexTestZDescriptorSet : RenderDescriptorSetBase {
        uint32_t screenPos;
        uint32_t srcFaceIndices;
        uint32_t dstFaceIndices;

        RSPVertexTestZDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            screenPos = builder.addStructuredBuffer(1);
            srcFaceIndices = builder.addStructuredBuffer(2);
            dstFaceIndices = builder.addReadWriteStructuredBuffer(3);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct RSPWorldDescriptorSet : RenderDescriptorSetBase {
        uint32_t srcPos;
        uint32_t srcVel;
        uint32_t srcNorm;
        uint32_t srcIndices;
        uint32_t worldMats;
        uint32_t invTWorldMats;
        uint32_t prevWorldMats;
        uint32_t dstPos;
        uint32_t dstNorm;
        uint32_t dstVel;

        RSPWorldDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            srcPos = builder.addFormattedBuffer(1);
            srcVel = builder.addFormattedBuffer(2);
            srcNorm = builder.addFormattedBuffer(3);
            srcIndices = builder.addFormattedBuffer(4);
            worldMats = builder.addStructuredBuffer(5);
            invTWorldMats = builder.addStructuredBuffer(6);
            prevWorldMats = builder.addStructuredBuffer(7);
            dstPos = builder.addReadWriteStructuredBuffer(8);
            dstNorm = builder.addReadWriteStructuredBuffer(9);
            dstVel = builder.addReadWriteStructuredBuffer(10);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct TextureCopyDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInput;

        TextureCopyDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(1);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct TextureDecodeDescriptorSet : RenderDescriptorSetBase {
        uint32_t TMEM;
        uint32_t RGBA32;

        TextureDecodeDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            TMEM = builder.addTexture(1);
            RGBA32 = builder.addReadWriteTexture(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    // JFG PORT: HDR output (HdrPresentPS.hlsl).
    struct HdrPresentDescriptorSet : RenderDescriptorSetBase {
        uint32_t gScene;
        uint32_t gUi;

        HdrPresentDescriptorSet(RenderDevice *device = nullptr) {
            builder.begin();
            gScene = builder.addTexture(1);
            gUi = builder.addTexture(2);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };

    struct VideoInterfaceDescriptorSet : RenderDescriptorSetBase {
        uint32_t gInput;
        uint32_t gSampler;

        VideoInterfaceDescriptorSet(const RenderSampler *sampler, RenderDevice *device = nullptr) {
            builder.begin();
            gInput = builder.addTexture(1);
            gSampler = builder.addImmutableSampler(2, &sampler);
            builder.end();

            if (device != nullptr) {
                create(device);
            }
        }
    };
};
