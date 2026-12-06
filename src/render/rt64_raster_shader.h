//
// RT64
//

#pragma once

#include "rt64_shader_common.h"

#include <condition_variable>
#include <mutex>
#include <thread>

#include "re-spirv/re-spirv.h"

#include "plume_render_interface.h"
#include "shared/rt64_blender.h"
#include "shared/rt64_color_combiner.h"
#include "shared/rt64_other_mode.h"

#include "rt64_shader_library.h"
#include "rt64_shader_compiler.h"

// Require the use of sample locations for MSAA.
#define SAMPLE_LOCATIONS_REQUIRED 1

namespace RT64 {
    struct OptimizerCacheSPIRV {
        respv::Shader rasterVS;
        respv::Shader rasterVSFlat;
        respv::Shader rasterPS;
        respv::Shader rasterPSMS;
        respv::Shader rasterPSDepth;
        respv::Shader rasterPSDepthMS;
        respv::Shader rasterPSFlatDepth;
        respv::Shader rasterPSFlatDepthMS;
        respv::Shader rasterPSFlat;
        respv::Shader rasterPSFlatMS;

        void initialize();
    };

    struct PipelineCreation {
        RenderDevice *device;
        const RenderPipelineLayout *pipelineLayout;
        const RenderShader *vertexShader;
        const RenderShader *pixelShader;
        bool alphaBlend;
        bool culling;
        bool NoN;
        bool zCmp;
        bool zUpd;
        bool cvgAdd;
        bool usesHDR;
        std::vector<RenderSpecConstant> specConstants;
        RenderMultisampling multisampling;
    };

    struct RasterShaderText {
        std::string vertexShader;
        std::string pixelShader;
    };

    struct RasterShader {
        ShaderDescription desc;
        RenderDevice *device;
        std::unique_ptr<RenderPipeline> pipeline;

        RasterShader(RenderDevice *device, const ShaderDescription &desc, const RenderPipelineLayout *pipelineLayout, RenderShaderFormat shaderFormat, const RenderMultisampling &multisampling, 
            const ShaderCompiler *shaderCompiler, const OptimizerCacheSPIRV *optimizerCacheSPIRV);

        ~RasterShader();
        static RasterShaderText generateShaderText(const ShaderDescription &desc, bool multisampling);
        static std::unique_ptr<RenderPipeline> createPipeline(const PipelineCreation &c);
        static RenderMultisampling generateMultisamplingPattern(uint32_t sampleCount, bool sampleLocationsSupported);
    };

    struct RasterShaderUber {
        static const uint64_t RasterVSLibraryHash;
        static const uint64_t RasterPSLibraryHash;

        std::unique_ptr<RenderPipeline> pipelines[8];
        std::unique_ptr<RenderPipeline> postBlendDitherNoiseAddPipeline;
        std::unique_ptr<RenderPipeline> postBlendDitherNoiseSubPipeline;
        std::unique_ptr<RenderPipeline> postBlendDitherNoiseSubNegativePipeline;
        std::unique_ptr<RenderPipeline> ssaoPipeline; // JFG PORT
        std::unique_ptr<RenderPipeline> ssaoRayPipeline; // JFG PORT: ray-traced, when the device has inline ray queries
        std::unique_ptr<RenderPipeline> jfgShadowPipeline; // JFG PORT: the lights' shadow maps (JfgShadowVS)
        std::unique_ptr<RenderPipeline> ssaoBlurPipeline; // JFG PORT: bloom layout
        std::unique_ptr<RenderPipeline> hifiGrassPipeline; // the renderer's layout
        std::unique_ptr<RenderPipeline> hifiGrassRayPipeline; // ... with the sun's shadows
        std::unique_ptr<RenderPipeline> hifiSkyPipeline; // the renderer's layout, into a float buffer
        std::unique_ptr<RenderPipeline> hifiSkyFillPipeline; // ... into the sky probe where nothing was seen yet (its alpha 0)
        std::unique_ptr<RenderPipeline> hifiSkyCompositePipeline; // bloom layout
        std::unique_ptr<RenderPipeline> hifiWaterDepthPipeline; // the renderer's layout
        std::unique_ptr<RenderPipeline> hifiFirePipeline; // JFG PORT: embers, smoke and heat haze over the fires (HifiFire.hlsl)
        std::unique_ptr<RenderPipeline> hifiSprayPipeline; // JFG PORT: drops and mist over disturbed water (HifiSpray.hlsl)
        std::unique_ptr<RenderPipeline> hifiUnderPipeline; // JFG PORT: the view from under water (HifiUnder.hlsl)
        std::unique_ptr<RenderPipeline> hifiTaaPipeline; // JFG PORT: temporal anti-aliasing (HifiTaa.hlsl)
        std::unique_ptr<RenderPipeline> hifiAirPipeline; // JFG PORT: the air over the picture (HifiAir.hlsl)
        std::unique_ptr<RenderPipeline> hifiRainPipeline; // JFG PORT: rain and splashes (HifiRain.hlsl)
        std::unique_ptr<RenderPipeline> hifiRainRayPipeline; // ... none under cover (ray queries)
        std::unique_ptr<RenderPipeline> hifiMeasurePipeline; // JFG PORT: High Fidelity, bloom layout
        std::unique_ptr<RenderPipeline> hifiExposePipeline;
        std::unique_ptr<RenderPipeline> hifiTonemapPipeline;
        std::unique_ptr<RenderPipeline> fogPipeline; // JFG PORT
        std::unique_ptr<RenderPipeline> vignettePipeline; // JFG PORT
        std::unique_ptr<RenderPipelineLayout> bloomPipelineLayout; // JFG PORT
        std::unique_ptr<RenderPipeline> bloomExtractPipeline;
        std::unique_ptr<RenderPipeline> bloomBlurPipeline;
        std::unique_ptr<RenderPipeline> bloomCompositePipeline;
        static const RenderFormat BloomBufferFormat = RenderFormat::R16G16B16A16_FLOAT;
        std::mutex firstPipelineMutex;
        std::condition_variable firstPipelineCondition;
        bool pipelinesCreated = false;
        std::unique_ptr<RenderPipelineLayout> pipelineLayout;
        std::vector<std::vector<PipelineCreation>> pipelineThreadCreations;
        std::vector<std::unique_ptr<std::thread>> pipelineThreads;
        std::unique_ptr<RenderShader> vertexShader;
        std::unique_ptr<RenderShader> pixelShader;

        // JFG PORT: the ubershader with ray-traced shadows (RasterPSDynamicRQ), when the device has inline ray queries;
        // its pipelines are made the first time each is asked for.
        std::unique_ptr<RenderShader> jfgRayPixelShader;
        PipelineCreation jfgRayCreation;
        mutable std::mutex jfgRayMutex;
        mutable std::unique_ptr<RenderPipeline> jfgRayPipelines[8];

        RasterShaderUber(RenderDevice *device, RenderShaderFormat shaderFormat, const RenderMultisampling &multisampling, const ShaderLibrary *shaderLibrary, uint32_t threadCount);
        ~RasterShaderUber();
        void threadCreatePipelines(uint32_t threadIndex);
        void waitForPipelineCreation();
        uint32_t pipelineStateIndex(bool zCmp, bool zUpd, bool cvgAdd) const;
        const RenderPipeline *getPipeline(bool zCmp, bool zUpd, bool cvgAdd) const;
        bool jfgRayAvailable() const;
        const RenderPipeline *getJfgRayPipeline(bool zCmp, bool zUpd, bool cvgAdd) const;
    };
};
