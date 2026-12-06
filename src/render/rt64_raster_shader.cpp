//
// RT64
//

#include "rt64_raster_shader.h"

#include "xxHash/xxh3.h"

#include "shaders/RenderParams.hlsli.rw.h"
#include "shaders/RasterPSDynamic.hlsl.spirv.h"
#include "shaders/RasterPSDynamicMS.hlsl.spirv.h"
#include "shaders/RasterPSDynamicRQ.hlsl.spirv.h"
#include "shaders/RasterPSDynamicRQMS.hlsl.spirv.h"
#include "shaders/SsaoPSRQ.hlsl.spirv.h"
#include "shaders/SsaoPSRQMS.hlsl.spirv.h"
#include "shaders/RasterPSSpecConstant.hlsl.spirv.h"
#include "shaders/RasterPSSpecConstantMS.hlsl.spirv.h"
#include "shaders/RasterPSSpecConstantFlat.hlsl.spirv.h"
#include "shaders/RasterPSSpecConstantFlatMS.hlsl.spirv.h"
#include "shaders/RasterVSDynamic.hlsl.spirv.h"
#include "shaders/RasterVSSpecConstant.hlsl.spirv.h"
#include "shaders/RasterVSSpecConstantFlat.hlsl.spirv.h"
#include "shaders/PostBlendDitherNoiseAddPS.hlsl.spirv.h"
#include "shaders/PostBlendDitherNoiseSubPS.hlsl.spirv.h"
#include "shaders/PostBlendDitherNoiseSubNegativePS.hlsl.spirv.h"
#include "shaders/FullScreenVS.hlsl.spirv.h"
#include "shaders/JfgShadowVS.hlsl.spirv.h"
#include "shaders/SsaoPS.hlsl.spirv.h"
#include "shaders/SsaoPSMS.hlsl.spirv.h"
#include "shaders/FogPS.hlsl.spirv.h"
#include "shaders/HifiGrassVS.hlsl.spirv.h"
#include "shaders/HifiGrassPS.hlsl.spirv.h"
#include "shaders/HifiFireVS.hlsl.spirv.h"
#include "shaders/HifiFirePS.hlsl.spirv.h"
#include "shaders/HifiSprayVS.hlsl.spirv.h"
#include "shaders/HifiSprayPS.hlsl.spirv.h"
#include "shaders/HifiUnderVS.hlsl.spirv.h"
#include "shaders/HifiUnderPS.hlsl.spirv.h"
#include "shaders/HifiTaaVS.hlsl.spirv.h"
#include "shaders/HifiTaaPS.hlsl.spirv.h"
#include "shaders/HifiAirVS.hlsl.spirv.h"
#include "shaders/HifiAirPS.hlsl.spirv.h"
#include "shaders/HifiRainVS.hlsl.spirv.h"
#include "shaders/HifiRainPS.hlsl.spirv.h"
#include "shaders/HifiRainPSRQ.hlsl.spirv.h"
#include "shaders/HifiGrassPSRQ.hlsl.spirv.h"
#include "shaders/HifiSkyPS.hlsl.spirv.h"
#include "shaders/HifiWaterDepthPS.hlsl.spirv.h"
#include "shaders/HifiWaterDepthPSMS.hlsl.spirv.h"
#include "shaders/FogPSMS.hlsl.spirv.h"
#include "shaders/VignettePS.hlsl.spirv.h"
#include "shaders/BloomExtractPS.hlsl.spirv.h"
#include "shaders/BloomExtractPSMS.hlsl.spirv.h"
#include "shaders/BloomBlurPS.hlsl.spirv.h"
#include "shaders/BloomCompositePS.hlsl.spirv.h"
#include "shaders/SsaoBlurPS.hlsl.spirv.h"
#include "shaders/HifiMeasurePS.hlsl.spirv.h"
#include "shaders/HifiMeasurePSMS.hlsl.spirv.h"
#include "shaders/HifiExposePS.hlsl.spirv.h"
#include "shaders/HifiTonemapPS.hlsl.spirv.h"
#ifdef _WIN32
#   include "shaders/RasterPSLibrary.hlsl.dxil.h"
#   include "shaders/RasterPSLibraryMS.hlsl.dxil.h"
#   include "shaders/RasterVSLibrary.hlsl.dxil.h"
#   include "shaders/RasterPSDynamic.hlsl.dxil.h"
#   include "shaders/RasterPSDynamicMS.hlsl.dxil.h"
#   include "shaders/RasterPSDynamicRQ.hlsl.dxil.h"
#   include "shaders/RasterPSDynamicRQMS.hlsl.dxil.h"
#   include "shaders/SsaoPSRQ.hlsl.dxil.h"
#   include "shaders/SsaoPSRQMS.hlsl.dxil.h"
#   include "shaders/RasterVSDynamic.hlsl.dxil.h"
#   include "shaders/PostBlendDitherNoiseAddPS.hlsl.dxil.h"
#   include "shaders/PostBlendDitherNoiseSubPS.hlsl.dxil.h"
#   include "shaders/PostBlendDitherNoiseSubNegativePS.hlsl.dxil.h"
#   include "shaders/FullScreenVS.hlsl.dxil.h"
#   include "shaders/JfgShadowVS.hlsl.dxil.h"
#   include "shaders/SsaoPS.hlsl.dxil.h"
#   include "shaders/SsaoPSMS.hlsl.dxil.h"
#   include "shaders/FogPS.hlsl.dxil.h"
#   include "shaders/HifiGrassVS.hlsl.dxil.h"
#   include "shaders/HifiGrassPS.hlsl.dxil.h"
#   include "shaders/HifiFireVS.hlsl.dxil.h"
#   include "shaders/HifiFirePS.hlsl.dxil.h"
#   include "shaders/HifiSprayVS.hlsl.dxil.h"
#   include "shaders/HifiSprayPS.hlsl.dxil.h"
#   include "shaders/HifiUnderVS.hlsl.dxil.h"
#   include "shaders/HifiUnderPS.hlsl.dxil.h"
#   include "shaders/HifiTaaVS.hlsl.dxil.h"
#   include "shaders/HifiTaaPS.hlsl.dxil.h"
#   include "shaders/HifiAirVS.hlsl.dxil.h"
#   include "shaders/HifiAirPS.hlsl.dxil.h"
#   include "shaders/HifiRainVS.hlsl.dxil.h"
#   include "shaders/HifiRainPS.hlsl.dxil.h"
#   include "shaders/HifiRainPSRQ.hlsl.dxil.h"
#   include "shaders/HifiGrassPSRQ.hlsl.dxil.h"
#   include "shaders/HifiSkyPS.hlsl.dxil.h"
#   include "shaders/HifiWaterDepthPS.hlsl.dxil.h"
#   include "shaders/HifiWaterDepthPSMS.hlsl.dxil.h"
#   include "shaders/FogPSMS.hlsl.dxil.h"
#   include "shaders/VignettePS.hlsl.dxil.h"
#   include "shaders/BloomExtractPS.hlsl.dxil.h"
#   include "shaders/BloomExtractPSMS.hlsl.dxil.h"
#   include "shaders/BloomBlurPS.hlsl.dxil.h"
#   include "shaders/BloomCompositePS.hlsl.dxil.h"
#   include "shaders/SsaoBlurPS.hlsl.dxil.h"
#   include "shaders/HifiMeasurePS.hlsl.dxil.h"
#   include "shaders/HifiMeasurePSMS.hlsl.dxil.h"
#   include "shaders/HifiExposePS.hlsl.dxil.h"
#   include "shaders/HifiTonemapPS.hlsl.dxil.h"
#elif defined(__APPLE__)
#   include "shaders/RasterPSDynamic.hlsl.metal.h"
#   include "shaders/RasterPSDynamicMS.hlsl.metal.h"
#   include "shaders/RasterPSSpecConstant.hlsl.metal.h"
#   include "shaders/RasterPSSpecConstantMS.hlsl.metal.h"
#   include "shaders/RasterPSSpecConstantFlat.hlsl.metal.h"
#   include "shaders/RasterPSSpecConstantFlatMS.hlsl.metal.h"
#   include "shaders/RasterVSDynamic.hlsl.metal.h"
#   include "shaders/RasterVSSpecConstant.hlsl.metal.h"
#   include "shaders/RasterVSSpecConstantFlat.hlsl.metal.h"
#   include "shaders/PostBlendDitherNoiseAddPS.hlsl.metal.h"
#   include "shaders/PostBlendDitherNoiseSubPS.hlsl.metal.h"
#   include "shaders/PostBlendDitherNoiseSubNegativePS.hlsl.metal.h"
#   include "shaders/FullScreenVS.hlsl.metal.h"
#   include "shaders/JfgShadowVS.hlsl.metal.h"
#   include "shaders/SsaoPS.hlsl.metal.h"
#   include "shaders/SsaoPSMS.hlsl.metal.h"
#   include "shaders/FogPS.hlsl.metal.h"
#   include "shaders/HifiGrassVS.hlsl.metal.h"
#   include "shaders/HifiGrassPS.hlsl.metal.h"
#   include "shaders/HifiFireVS.hlsl.metal.h"
#   include "shaders/HifiFirePS.hlsl.metal.h"
#   include "shaders/HifiSprayVS.hlsl.metal.h"
#   include "shaders/HifiSprayPS.hlsl.metal.h"
#   include "shaders/HifiUnderVS.hlsl.metal.h"
#   include "shaders/HifiUnderPS.hlsl.metal.h"
#   include "shaders/HifiTaaVS.hlsl.metal.h"
#   include "shaders/HifiTaaPS.hlsl.metal.h"
#   include "shaders/HifiAirVS.hlsl.metal.h"
#   include "shaders/HifiAirPS.hlsl.metal.h"
#   include "shaders/HifiRainVS.hlsl.metal.h"
#   include "shaders/HifiRainPS.hlsl.metal.h"
#   include "shaders/HifiSkyPS.hlsl.metal.h"
#   include "shaders/HifiWaterDepthPS.hlsl.metal.h"
#   include "shaders/HifiWaterDepthPSMS.hlsl.metal.h"
#   include "shaders/FogPSMS.hlsl.metal.h"
#   include "shaders/VignettePS.hlsl.metal.h"
#   include "shaders/BloomExtractPS.hlsl.metal.h"
#   include "shaders/BloomExtractPSMS.hlsl.metal.h"
#   include "shaders/BloomBlurPS.hlsl.metal.h"
#   include "shaders/BloomCompositePS.hlsl.metal.h"
#   include "shaders/SsaoBlurPS.hlsl.metal.h"
#   include "shaders/HifiMeasurePS.hlsl.metal.h"
#   include "shaders/HifiMeasurePSMS.hlsl.metal.h"
#   include "shaders/HifiExposePS.hlsl.metal.h"
#   include "shaders/HifiTonemapPS.hlsl.metal.h"
#endif
#include "shared/rt64_raster_params.h"
#include "shared/rt64_jfg_bloom.h"

#include "rt64_descriptor_sets.h"
#include "rt64_render_target.h"

namespace RT64 {
    static const RenderFormat RasterPositionFormat = RenderFormat::R32G32B32A32_FLOAT;
    static const RenderFormat RasterTexcoordFormat = RenderFormat::R32G32_FLOAT;
    static const RenderFormat RasterColorFormat = RenderFormat::R32G32B32A32_FLOAT;

    static const RenderInputSlot RasterInputSlots[3] = {
        RenderInputSlot(0, RenderFormatSize(RasterPositionFormat)),
        RenderInputSlot(1, RenderFormatSize(RasterTexcoordFormat)),
        RenderInputSlot(2, RenderFormatSize(RasterColorFormat))
    };

    static const RenderInputElement RasterInputElements[3] = {
        RenderInputElement("POSITION", 0, 0, RasterPositionFormat, 0, 0),
        RenderInputElement("TEXCOORD", 0, 1, RasterTexcoordFormat, 1, 0),
        RenderInputElement("COLOR", 0, 2, RasterColorFormat, 2, 0)
    };

    // OptimizerCacheSPIRV

    void OptimizerCacheSPIRV::initialize() {
        rasterVS.parse(RasterVSSpecConstantBlobSPIRV, std::size(RasterVSSpecConstantBlobSPIRV));
        rasterVSFlat.parse(RasterVSSpecConstantFlatBlobSPIRV, std::size(RasterVSSpecConstantFlatBlobSPIRV));
        rasterPS.parse(RasterPSSpecConstantBlobSPIRV, std::size(RasterPSSpecConstantBlobSPIRV));
        rasterPSMS.parse(RasterPSSpecConstantMSBlobSPIRV, std::size(RasterPSSpecConstantMSBlobSPIRV));
        rasterPSFlat.parse(RasterPSSpecConstantFlatBlobSPIRV, std::size(RasterPSSpecConstantFlatBlobSPIRV));
        rasterPSFlatMS.parse(RasterPSSpecConstantFlatMSBlobSPIRV, std::size(RasterPSSpecConstantFlatMSBlobSPIRV));
        assert(!rasterVS.empty());
        assert(!rasterVSFlat.empty());
        assert(!rasterPS.empty());
        assert(!rasterPSMS.empty());
        assert(!rasterPSFlat.empty());
        assert(!rasterPSFlatMS.empty());
    }

    // RasterShader

    RasterShader::RasterShader(RenderDevice *device, const ShaderDescription &desc, const RenderPipelineLayout *pipelineLayout, RenderShaderFormat shaderFormat, const RenderMultisampling &multisampling, 
        const ShaderCompiler *shaderCompiler, const OptimizerCacheSPIRV *optimizerCacheSPIRV)
    {
        assert(device != nullptr);

        this->device = device;
        this->desc = desc;
        
        const bool useMSAA = (multisampling.sampleCount > 1);
        std::unique_ptr<RenderShader> vertexShader;
        std::unique_ptr<RenderShader> pixelShader;
#ifdef __APPLE__
        std::vector<RenderSpecConstant> specConstants;
#endif
        if (shaderFormat == RenderShaderFormat::SPIRV) {
            // Choose the pre-compiled shader permutations.
            const respv::Shader *VS = nullptr;
            const respv::Shader *PS = nullptr;
            VS = desc.flags.smoothShade ? &optimizerCacheSPIRV->rasterVS : &optimizerCacheSPIRV->rasterVSFlat;

            // Pick the correct SPIR-V based on the configuration.
            if (desc.flags.smoothShade) {
                PS = useMSAA ? &optimizerCacheSPIRV->rasterPSMS : &optimizerCacheSPIRV->rasterPS;
            }
            else {
                PS = useMSAA ? &optimizerCacheSPIRV->rasterPSFlatMS : &optimizerCacheSPIRV->rasterPSFlat;
            }

            thread_local std::vector<respv::SpecConstant> specConstants;
            thread_local bool specConstantsSetup = false;
            thread_local std::vector<uint8_t> optimizedVS;
            thread_local std::vector<uint8_t> optimizedPS;
            if (!specConstantsSetup) {
                for (uint32_t i = 0; i < 5; i++) {
                    specConstants.push_back(respv::SpecConstant(i, { 0 }));
                }

                specConstantsSetup = true;
            }
            
            specConstants[0].values[0] = desc.otherMode.L;
            specConstants[1].values[0] = desc.otherMode.H;
            specConstants[2].values[0] = desc.colorCombiner.L;
            specConstants[3].values[0] = desc.colorCombiner.H;
            specConstants[4].values[0] = desc.flags.value;
            
            bool vsRun = respv::Optimizer::run(*VS, specConstants.data(), uint32_t(specConstants.size()), optimizedVS);
            bool psRun = respv::Optimizer::run(*PS, specConstants.data(), uint32_t(specConstants.size()), optimizedPS);
            assert(vsRun && psRun && "Shader optimization must always succeed as the inputs are always the same.");

            vertexShader = device->createShader(optimizedVS.data(), optimizedVS.size(), "VSMain", shaderFormat);
            pixelShader = device->createShader(optimizedPS.data(), optimizedPS.size(), "PSMain", shaderFormat);
        }
        else if (shaderFormat == RenderShaderFormat::METAL) {
#       ifdef __APPLE__
            // Choose the pre-compiled shader permutations.
            const void *VSBlob = nullptr;
            const void *PSBlob = nullptr;
            uint32_t VSBlobSize = 0;
            uint32_t PSBlobSize = 0;
            if (desc.flags.smoothShade) {
                VSBlob = RasterVSSpecConstantBlobMSL;
                VSBlobSize = uint32_t(std::size(RasterVSSpecConstantBlobMSL));
            }
            else {
                VSBlob = RasterVSSpecConstantFlatBlobMSL;
                VSBlobSize = uint32_t(std::size(RasterVSSpecConstantFlatBlobMSL));
            }

            // Pick the correct MSL based on the configuration.
            if (desc.flags.smoothShade) {
                PSBlob = useMSAA ? RasterPSSpecConstantMSBlobMSL : RasterPSSpecConstantBlobMSL;
                PSBlobSize = uint32_t(useMSAA ? std::size(RasterPSSpecConstantMSBlobMSL) : std::size(RasterPSSpecConstantBlobMSL));
            }
            else {
                PSBlob = useMSAA ? RasterPSSpecConstantFlatMSBlobMSL : RasterPSSpecConstantFlatBlobMSL;
                PSBlobSize = uint32_t(useMSAA ? std::size(RasterPSSpecConstantFlatMSBlobMSL) : std::size(RasterPSSpecConstantFlatBlobMSL));
            }

            vertexShader = device->createShader(VSBlob, VSBlobSize, "VSMain", shaderFormat);
            pixelShader = device->createShader(PSBlob, PSBlobSize, "PSMain", shaderFormat);

            // Spec constants should replace the constants embedded in the shader directly.
            specConstants.emplace_back(0, desc.otherMode.L);
            specConstants.emplace_back(1, desc.otherMode.H);
            specConstants.emplace_back(2, desc.colorCombiner.L);
            specConstants.emplace_back(3, desc.colorCombiner.H);
            specConstants.emplace_back(4, desc.flags.value);
#       else
            assert(false && "This platform does not support METAL shaders.");
#       endif
        }
        else {
#       if defined(_WIN32)
            RasterShaderText shaderText = generateShaderText(desc, useMSAA);

            // Compile both shaders from text with the constants hard-coded in.
            static const wchar_t *blobVSLibraryNames[] = { L"RasterVSEntry", L"RasterVSLibrary" };
            static const wchar_t *blobPSLibraryNames[] = { L"RasterPSEntry", L"RasterPSLibrary" };
            IDxcBlob *blobVSLibraries[] = { nullptr, nullptr };
            IDxcBlob *blobPSLibraries[] = { nullptr, nullptr };
            shaderCompiler->dxcUtils->CreateBlobFromPinned(RasterVSLibraryBlobDXIL, sizeof(RasterVSLibraryBlobDXIL), DXC_CP_ACP, (IDxcBlobEncoding **)(&blobVSLibraries[1]));

            const void *PSLibraryBlob = useMSAA ? RasterPSLibraryMSBlobDXIL : RasterPSLibraryBlobDXIL;
            uint32_t PSLibraryBlobSize = useMSAA ? sizeof(RasterPSLibraryMSBlobDXIL) : sizeof(RasterPSLibraryBlobDXIL);
            shaderCompiler->dxcUtils->CreateBlobFromPinned(PSLibraryBlob, PSLibraryBlobSize, DXC_CP_ACP, (IDxcBlobEncoding **)(&blobPSLibraries[1]));
                
            // Compile both the vertex and pixel shader functions as libraries.
            const std::wstring VertexShaderName = L"VSMain";
            const std::wstring PixelShaderName = L"PSMain";
            shaderCompiler->compile(shaderText.vertexShader, VertexShaderName, L"lib_6_3", shaderFormat, &blobVSLibraries[0]);
            shaderCompiler->compile(shaderText.pixelShader, PixelShaderName, L"lib_6_3", shaderFormat, &blobPSLibraries[0]);

            // Link the vertex and pixel shaders with the libraries that define their main functions.
            IDxcBlob *blobVS = nullptr;
            IDxcBlob *blobPS = nullptr;
            shaderCompiler->link(VertexShaderName, L"vs_6_3", blobVSLibraries, blobVSLibraryNames, std::size(blobVSLibraries), &blobVS);
            shaderCompiler->link(PixelShaderName, L"ps_6_3", blobPSLibraries, blobPSLibraryNames, std::size(blobPSLibraries), &blobPS);

            vertexShader = device->createShader(blobVS->GetBufferPointer(), blobVS->GetBufferSize(), "VSMain", shaderFormat);
            pixelShader = device->createShader(blobPS->GetBufferPointer(), blobPS->GetBufferSize(), "PSMain", shaderFormat);

            // Blobs can be discarded once the shaders are created.
            blobVSLibraries[0]->Release();
            blobVSLibraries[1]->Release();
            blobPSLibraries[0]->Release();
            blobPSLibraries[1]->Release();
            blobPS->Release();
            blobVS->Release();
#       else
            assert(false && "This platform does not support runtime shader compilation.");
#       endif
        }
        
        // Create root signature and PSO.
        const bool copyMode = (desc.otherMode.cycleType() == G_CYC_COPY);
        PipelineCreation creation;
        creation.device = device;
        creation.pipelineLayout = pipelineLayout;
        creation.vertexShader = vertexShader.get();
        creation.pixelShader = pixelShader.get();
        creation.alphaBlend = !copyMode && interop::Blender::usesAlphaBlend(desc.otherMode);
        creation.culling = !copyMode && desc.flags.culling;
        creation.zCmp = !copyMode && desc.otherMode.zCmp() && (desc.otherMode.zMode() != ZMODE_DEC);
        creation.zUpd = !copyMode && desc.otherMode.zUpd();
        creation.cvgAdd = (desc.otherMode.cvgDst() == CVG_DST_WRAP) || (desc.otherMode.cvgDst() == CVG_DST_SAVE);
        creation.NoN = desc.flags.NoN;
        creation.usesHDR = desc.flags.usesHDR;
#ifdef __APPLE__
        creation.specConstants = specConstants;
#endif
        creation.multisampling = multisampling;
        pipeline = createPipeline(creation);
    }

    RasterShader::~RasterShader() { }

    RasterShaderText RasterShader::generateShaderText(const ShaderDescription &desc, bool multisampling) {
        const std::string renderParamsCode = desc.toShader();

        // Generate vertex shader.
        std::stringstream vss;
        vss << std::string_view(RenderParamsText, sizeof(RenderParamsText));
        vss << "RenderParams getRenderParams() {" + renderParamsCode + "; return rp; }";
        vss <<
            "void RasterVS(const RenderParams, in float4, in float2, in float4, in uint, out float4, out float2, out float4, out float4, out float4, out float4, out float4);"
            "[shader(\"vertex\")]"
            "void VSMain("
            "   in float4 iPosition : POSITION,"
            "   in float2 iUV : TEXCOORD,"
            "   in float4 iColor : COLOR,"
            "   in uint iVertexId : SV_VertexID,"
            "   out float4 oPosition : SV_POSITION,"
            "   out float2 oUV : TEXCOORD,"
            "   out float4 oSmoothColor : COLOR0";

        if (!desc.flags.smoothShade) {
            vss << ", out float4 oFlatColor : COLOR1";
        }

        // JFG PORT: the world position (RasterVS), last so the interface locations match the pixel shader's.
        vss << ", out float4 oWorldPos : TEXCOORD1, out float4 oWorldNorm : TEXCOORD2, out float4 oPrevWorldPos : TEXCOORD3) {";
        if (desc.flags.smoothShade) {
            vss << " float4 oFlatColor;";
        }

        vss <<
            "   RasterVS(getRenderParams(), iPosition, iUV, iColor, iVertexId, oPosition, oUV, oSmoothColor, oFlatColor, oWorldPos, oWorldNorm, oPrevWorldPos);"
            "}";

        // Generate pixel shader.
        std::stringstream pss;
        pss << std::string_view(RenderParamsText, sizeof(RenderParamsText));
        pss << "RenderParams getRenderParams() {" + renderParamsCode + "; return rp; }";
        pss <<
            "bool RasterPS(const RenderParams, float4, float2, float4, float4, float4, float4, bool, out float4, out float4);"
            "void RasterMotion(float4, float4, float4);"
            "[shader(\"pixel\")]"
            "void PSMain("
            "  in float4 vertexPosition : SV_POSITION"
            ", in float2 vertexUV : TEXCOORD"
            ", in float4 vertexSmoothColor : COLOR0";

        if (!desc.flags.smoothShade) {
            pss << ", nointerpolation in float4 vertexFlatColor : COLOR1";
        }

        pss << ", in float4 vertexWorldPos : TEXCOORD1, in float4 vertexWorldNorm : TEXCOORD2, in float4 vertexPrevWorldPos : TEXCOORD3"; // JFG PORT: see RasterVS
        pss <<
            ", out float4 pixelColor : SV_TARGET0"
            ", out float4 pixelAlpha : SV_TARGET1"
            ") {";

        if (desc.flags.smoothShade) {
            pss << "float4 vertexFlatColor = vertexSmoothColor;";
        }
        
        pss <<
            "   float4 resultColor;"
            "   float4 resultAlpha;"
            "   if (!RasterPS(getRenderParams(), vertexPosition, vertexUV, vertexSmoothColor, vertexFlatColor, vertexWorldPos, vertexWorldNorm, false, resultColor, resultAlpha)) discard;"
            "   RasterMotion(vertexPosition, vertexWorldPos, vertexPrevWorldPos);"
            "   pixelColor = resultColor;"
            "   pixelAlpha = resultAlpha;"
            "}";

        return { vss.str(), pss.str() };
    }
    
    std::unique_ptr<RenderPipeline> RasterShader::createPipeline(const PipelineCreation &c) {
        RenderGraphicsPipelineDesc pipelineDesc;
        pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(c.usesHDR);
        pipelineDesc.renderTargetCount = 1;
        pipelineDesc.cullMode = c.culling ? RenderCullMode::FRONT : RenderCullMode::NONE;
        pipelineDesc.depthClipEnabled = !c.NoN;
        pipelineDesc.depthEnabled = c.zCmp || c.zUpd;
        pipelineDesc.depthFunction = c.zCmp ? RenderComparisonFunction::LESS : RenderComparisonFunction::ALWAYS;
        pipelineDesc.depthWriteEnabled = c.zUpd;
        pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
        pipelineDesc.multisampling = c.multisampling;
        pipelineDesc.inputSlots = RasterInputSlots;
        pipelineDesc.inputSlotsCount = uint32_t(std::size(RasterInputSlots));
        pipelineDesc.inputElements = RasterInputElements;
        pipelineDesc.inputElementsCount = uint32_t(std::size(RasterInputElements));
        pipelineDesc.pipelineLayout = c.pipelineLayout;
        pipelineDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
        pipelineDesc.vertexShader = c.vertexShader;
        pipelineDesc.pixelShader = c.pixelShader;
        pipelineDesc.specConstants = c.specConstants.data();
        pipelineDesc.specConstantsCount = uint32_t(c.specConstants.size());

        // Alpha blending is performed by using dual source blending. The blending factor will be in the secondary output.
        RenderBlendDesc &targetBlend = pipelineDesc.renderTargetBlend[0];
        if (c.alphaBlend) {
            targetBlend.blendEnabled = true;
            targetBlend.srcBlend = RenderBlend::SRC1_ALPHA;
            targetBlend.dstBlend = RenderBlend::INV_SRC1_ALPHA;
            targetBlend.blendOp = RenderBlendOperation::ADD;
        }

        // Emulating coverage wrap requires turning the alpha blending into an additive mode.
        if (c.cvgAdd) {
            targetBlend.blendEnabled = true;
            targetBlend.dstBlendAlpha = RenderBlend::ONE;
        }

        return c.device->createGraphicsPipeline(pipelineDesc);
    }
    
    RenderMultisampling RasterShader::generateMultisamplingPattern(RenderSampleCounts sampleCount, bool sampleLocationsSupported) {
#   if SAMPLE_LOCATIONS_REQUIRED
        if (!sampleLocationsSupported) {
            return RenderMultisampling();
        }
#   endif

        RenderMultisampling multisampling;
        multisampling.sampleCount = sampleCount;

        if ((sampleCount > 1) && sampleLocationsSupported) {
            multisampling.sampleLocationsEnabled = true;
            
            // These were roughly translated from this article (https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ne-d3d11-d3d11_standard_multisample_quality_levels)
            // into the bottom right corner of the pixel area to account for the half pixel offset problem.
            auto &locations = multisampling.sampleLocations;
            switch (sampleCount) {
            case 2:
                locations[0] = { 2, 2 };
                locations[1] = { 6, 6 };
                break;
            case 4:
                locations[0] = { 3, 1 };
                locations[1] = { 7, 3 };
                locations[2] = { 1, 5 };
                locations[3] = { 5, 7 };
                break;
            case 8:
                locations[0] = { 4, 2 };
                locations[1] = { 3, 5 };
                locations[2] = { 6, 4 };
                locations[3] = { 2, 1 };
                locations[4] = { 1, 6 };
                locations[5] = { 0, 3 };
                locations[6] = { 5, 7 };
                locations[7] = { 7, 0 };
                break;
            default:
                assert(false && "Unknown sample count.");
                break;
            }
        }

        return multisampling;
    }

    // RasterShaderUber

#if defined(_WIN32)
    const uint64_t RasterShaderUber::RasterVSLibraryHash = XXH3_64bits(RasterVSLibraryBlobDXIL, sizeof(RasterVSLibraryBlobDXIL));
    const uint64_t RasterShaderUber::RasterPSLibraryHash = XXH3_64bits(RasterPSLibraryBlobDXIL, sizeof(RasterPSLibraryBlobDXIL));
#else
    // Shader hashes are not required in other platforms as they don't use a shader cache.
    const uint64_t RasterShaderUber::RasterVSLibraryHash = 0;
    const uint64_t RasterShaderUber::RasterPSLibraryHash = 0;
#endif

    RasterShaderUber::RasterShaderUber(RenderDevice *device, RenderShaderFormat shaderFormat, const RenderMultisampling &multisampling, const ShaderLibrary *shaderLibrary, uint32_t threadCount) {
        assert(device != nullptr);

        // Create the shaders.
        const void *VSBlob = nullptr;
        const void *PSBlob = nullptr;
        uint32_t VSBlobSize = 0;
        uint32_t PSBlobSize = 0;
        const bool useMSAA = (multisampling.sampleCount > 1);
        switch (shaderFormat) {
#   ifdef _WIN32
        case RenderShaderFormat::DXIL:
            VSBlob = RasterVSDynamicBlobDXIL;
            PSBlob = useMSAA ? RasterPSDynamicMSBlobDXIL : RasterPSDynamicBlobDXIL;
            VSBlobSize = uint32_t(std::size(RasterVSDynamicBlobDXIL));
            PSBlobSize = uint32_t(useMSAA ? std::size(RasterPSDynamicMSBlobDXIL) : std::size(RasterPSDynamicBlobDXIL));
            break;
#   endif
        case RenderShaderFormat::SPIRV:
            VSBlob = RasterVSDynamicBlobSPIRV;
            PSBlob = useMSAA ? RasterPSDynamicMSBlobSPIRV : RasterPSDynamicBlobSPIRV;
            VSBlobSize = uint32_t(std::size(RasterVSDynamicBlobSPIRV));
            PSBlobSize = uint32_t(useMSAA ? std::size(RasterPSDynamicMSBlobSPIRV) : std::size(RasterPSDynamicBlobSPIRV));
            break;
#   ifdef __APPLE__
        case RenderShaderFormat::METAL:
            VSBlob = RasterVSDynamicBlobMSL;
            PSBlob = useMSAA ? RasterPSDynamicMSBlobMSL : RasterPSDynamicBlobMSL;
            VSBlobSize = uint32_t(std::size(RasterVSDynamicBlobMSL));
            PSBlobSize = uint32_t(useMSAA ? std::size(RasterPSDynamicMSBlobMSL) : std::size(RasterPSDynamicBlobMSL));
            break;
#   endif
        default:
            assert(false && "Unknown shader format.");
            return;
        }

        vertexShader = device->createShader(VSBlob, VSBlobSize, "VSMain", shaderFormat);
        pixelShader = device->createShader(PSBlob, PSBlobSize, "PSMain", shaderFormat);

        FramebufferRendererDescriptorCommonSet descriptorCommonSet(shaderLibrary->samplerLibrary, device->getCapabilities().raytracing);
        FramebufferRendererDescriptorTextureSet descriptorTextureSet;
        FramebufferRendererDescriptorFramebufferSet descriptorFramebufferSet;
        RenderPipelineLayoutBuilder layoutBuilder;
        layoutBuilder.begin(false, true);
        layoutBuilder.addPushConstant(0, 0, sizeof(interop::RasterParams), RenderShaderStageFlag::VERTEX | RenderShaderStageFlag::PIXEL);
        layoutBuilder.addDescriptorSet(descriptorCommonSet);
        layoutBuilder.addDescriptorSet(descriptorTextureSet);
        layoutBuilder.addDescriptorSet(descriptorTextureSet);
        layoutBuilder.addDescriptorSet(descriptorFramebufferSet);
        layoutBuilder.end();
        pipelineLayout = layoutBuilder.create(device);

        // Generate all possible combinations of pipeline creations and assign them to each thread. Skip the ones that are invalid.
        uint32_t pipelineCount = uint32_t(std::size(pipelines));
        pipelineThreadCreations.clear();
        pipelineThreadCreations.resize(std::min(threadCount, pipelineCount));

        PipelineCreation creation;
        creation.device = device;
        creation.pipelineLayout = pipelineLayout.get();
        creation.vertexShader = vertexShader.get();
        creation.pixelShader = pixelShader.get();
        creation.alphaBlend = true;
        creation.culling = false;
        creation.NoN = true;
        creation.usesHDR = shaderLibrary->usesHDR;
        creation.multisampling = multisampling;

        // JFG PORT: the ubershader with ray-traced lighting (getJfgRayPipeline).
        if (device->getCapabilities().rayQuery) {
#   ifdef _WIN32
            if (shaderFormat == RenderShaderFormat::DXIL) {
                jfgRayPixelShader = useMSAA ? device->createShader(RasterPSDynamicRQMSBlobDXIL, std::size(RasterPSDynamicRQMSBlobDXIL), "PSMain", shaderFormat)
                    : device->createShader(RasterPSDynamicRQBlobDXIL, std::size(RasterPSDynamicRQBlobDXIL), "PSMain", shaderFormat);
            }
#   endif
            if (shaderFormat == RenderShaderFormat::SPIRV) {
                jfgRayPixelShader = useMSAA ? device->createShader(RasterPSDynamicRQMSBlobSPIRV, std::size(RasterPSDynamicRQMSBlobSPIRV), "PSMain", shaderFormat)
                    : device->createShader(RasterPSDynamicRQBlobSPIRV, std::size(RasterPSDynamicRQBlobSPIRV), "PSMain", shaderFormat);
            }

            if (jfgRayPixelShader != nullptr) {
                jfgRayCreation = creation;
                jfgRayCreation.pixelShader = jfgRayPixelShader.get();
            }
        }

        uint32_t threadIndex = 0;
        for (uint32_t i = 0; i < pipelineCount; i++) {
            creation.zCmp = i & (1 << 0);
            creation.zUpd = i & (1 << 1);
            creation.cvgAdd = i & (1 << 2);

            pipelineThreadCreations[threadIndex].emplace_back(creation);
            threadIndex = (threadIndex + 1) % threadCount;
        }

        // Spawn the threads that will compile all the pipelines.
        pipelineThreads.clear();
        pipelineThreads.resize(pipelineThreadCreations.size());
        for (uint32_t i = 0; i < uint32_t(pipelineThreads.size()); i++) {
            pipelineThreads[i] = std::make_unique<std::thread>(&RasterShaderUber::threadCreatePipelines, this, i);
        }

        // Create the pipelines for post blend operations.
        std::unique_ptr<RenderShader> postBlendAddPixelShader;
        std::unique_ptr<RenderShader> postBlendSubPixelShader;
        std::unique_ptr<RenderShader> postBlendSubNegativePixelShader;
        switch (shaderFormat) {
#   ifdef _WIN32
        case RenderShaderFormat::DXIL:
            postBlendAddPixelShader = device->createShader(PostBlendDitherNoiseAddPSBlobDXIL, std::size(PostBlendDitherNoiseAddPSBlobDXIL), "PSMain", shaderFormat);
            postBlendSubPixelShader = device->createShader(PostBlendDitherNoiseSubPSBlobDXIL, std::size(PostBlendDitherNoiseSubPSBlobDXIL), "PSMain", shaderFormat);
            postBlendSubNegativePixelShader = device->createShader(PostBlendDitherNoiseSubNegativePSBlobDXIL, std::size(PostBlendDitherNoiseSubNegativePSBlobDXIL), "PSMain", shaderFormat);
            break;
#   endif
        case RenderShaderFormat::SPIRV:
            postBlendAddPixelShader = device->createShader(PostBlendDitherNoiseAddPSBlobSPIRV, std::size(PostBlendDitherNoiseAddPSBlobSPIRV), "PSMain", shaderFormat);
            postBlendSubPixelShader = device->createShader(PostBlendDitherNoiseSubPSBlobSPIRV, std::size(PostBlendDitherNoiseSubPSBlobSPIRV), "PSMain", shaderFormat);
            postBlendSubNegativePixelShader = device->createShader(PostBlendDitherNoiseSubNegativePSBlobSPIRV, std::size(PostBlendDitherNoiseSubNegativePSBlobSPIRV), "PSMain", shaderFormat);
            break;
#   ifdef __APPLE__
        case RenderShaderFormat::METAL:
            postBlendAddPixelShader = device->createShader(PostBlendDitherNoiseAddPSBlobMSL, std::size(PostBlendDitherNoiseAddPSBlobMSL), "PSMain", shaderFormat);
            postBlendSubPixelShader = device->createShader(PostBlendDitherNoiseSubPSBlobMSL, std::size(PostBlendDitherNoiseSubPSBlobMSL), "PSMain", shaderFormat);
            postBlendSubNegativePixelShader = device->createShader(PostBlendDitherNoiseSubNegativePSBlobMSL, std::size(PostBlendDitherNoiseSubNegativePSBlobMSL), "PSMain", shaderFormat);
            break;
#   endif
        default:
            assert(false && "Unknown shader format.");
            return;
        }

        RenderGraphicsPipelineDesc postBlendDesc;
        postBlendDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        postBlendDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
        postBlendDesc.renderTargetCount = 1;
        postBlendDesc.cullMode = RenderCullMode::NONE;
        postBlendDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
        postBlendDesc.multisampling = multisampling;
        postBlendDesc.inputSlots = RasterInputSlots;
        postBlendDesc.inputSlotsCount = uint32_t(std::size(RasterInputSlots));
        postBlendDesc.inputElements = RasterInputElements;
        postBlendDesc.inputElementsCount = uint32_t(std::size(RasterInputElements));
        postBlendDesc.pipelineLayout = pipelineLayout.get();
        postBlendDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
        postBlendDesc.vertexShader = vertexShader.get();
        postBlendDesc.pixelShader = postBlendAddPixelShader.get();

        RenderBlendDesc &targetBlend = postBlendDesc.renderTargetBlend[0];
        targetBlend.blendEnabled = true;
        targetBlend.srcBlend = RenderBlend::ONE;
        targetBlend.dstBlend = RenderBlend::ONE;
        targetBlend.blendOp = RenderBlendOperation::ADD;
        targetBlend.srcBlendAlpha = RenderBlend::ZERO;
        targetBlend.dstBlendAlpha = RenderBlend::ONE;
        targetBlend.blendOpAlpha = RenderBlendOperation::ADD;

        postBlendDitherNoiseAddPipeline = device->createGraphicsPipeline(postBlendDesc);

        postBlendDesc.pixelShader = postBlendSubPixelShader.get();
        targetBlend.blendOp = RenderBlendOperation::REV_SUBTRACT;
        postBlendDitherNoiseSubPipeline = device->createGraphicsPipeline(postBlendDesc);

        postBlendDesc.pixelShader = postBlendSubNegativePixelShader.get();
        postBlendDitherNoiseSubNegativePipeline = device->createGraphicsPipeline(postBlendDesc);

        // JFG PORT: screen-space ambient occlusion pass. A full-screen triangle that reads the scene depth and writes the
        // occlusion into its own buffer, blurred onto the colour target by ssaoBlurPipeline (see SsaoPS.hlsl and submitRasterScene).
        std::unique_ptr<RenderShader> ssaoVertexShader;
        std::unique_ptr<RenderShader> ssaoPixelShader;
        switch (shaderFormat) {
#   ifdef _WIN32
        case RenderShaderFormat::DXIL:
            ssaoVertexShader = device->createShader(FullScreenVSBlobDXIL, std::size(FullScreenVSBlobDXIL), "VSMain", shaderFormat);
            ssaoPixelShader = useMSAA ? device->createShader(SsaoPSMSBlobDXIL, std::size(SsaoPSMSBlobDXIL), "PSMain", shaderFormat) : device->createShader(SsaoPSBlobDXIL, std::size(SsaoPSBlobDXIL), "PSMain", shaderFormat);
            break;
#   endif
        case RenderShaderFormat::SPIRV:
            ssaoVertexShader = device->createShader(FullScreenVSBlobSPIRV, std::size(FullScreenVSBlobSPIRV), "VSMain", shaderFormat);
            ssaoPixelShader = useMSAA ? device->createShader(SsaoPSMSBlobSPIRV, std::size(SsaoPSMSBlobSPIRV), "PSMain", shaderFormat) : device->createShader(SsaoPSBlobSPIRV, std::size(SsaoPSBlobSPIRV), "PSMain", shaderFormat);
            break;
#   ifdef __APPLE__
        case RenderShaderFormat::METAL:
            ssaoVertexShader = device->createShader(FullScreenVSBlobMSL, std::size(FullScreenVSBlobMSL), "VSMain", shaderFormat);
            ssaoPixelShader = useMSAA ? device->createShader(SsaoPSMSBlobMSL, std::size(SsaoPSMSBlobMSL), "PSMain", shaderFormat) : device->createShader(SsaoPSBlobMSL, std::size(SsaoPSBlobMSL), "PSMain", shaderFormat);
            break;
#   endif
        default:
            break;
        }

        if ((ssaoVertexShader != nullptr) && (ssaoPixelShader != nullptr)) {
            // Written into the occlusion buffer (BloomBufferFormat, one sample per pixel); ssaoBlurPipeline puts it on the scene.
            RenderGraphicsPipelineDesc ssaoDesc;
            ssaoDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            ssaoDesc.renderTargetFormat[0] = BloomBufferFormat;
            ssaoDesc.renderTargetCount = 1;
            ssaoDesc.cullMode = RenderCullMode::NONE;
            ssaoDesc.depthEnabled = false;
            ssaoDesc.depthWriteEnabled = false;
            ssaoDesc.pipelineLayout = pipelineLayout.get();
            ssaoDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
            ssaoDesc.vertexShader = ssaoVertexShader.get();
            ssaoDesc.pixelShader = ssaoPixelShader.get();
            ssaoPipeline = device->createGraphicsPipeline(ssaoDesc);

            // JFG PORT: High Fidelity's sky, the same way into a float buffer (HifiSkyPS.hlsl).
            std::unique_ptr<RenderShader> hifiSkyShader;
#   ifdef _WIN32
            if (shaderFormat == RenderShaderFormat::DXIL) {
                hifiSkyShader = device->createShader(HifiSkyPSBlobDXIL, std::size(HifiSkyPSBlobDXIL), "PSMain", shaderFormat);
            }
#   endif
            if (shaderFormat == RenderShaderFormat::SPIRV) {
                hifiSkyShader = device->createShader(HifiSkyPSBlobSPIRV, std::size(HifiSkyPSBlobSPIRV), "PSMain", shaderFormat);
            }
#   ifdef __APPLE__
            if (shaderFormat == RenderShaderFormat::METAL) {
                hifiSkyShader = device->createShader(HifiSkyPSBlobMSL, std::size(HifiSkyPSBlobMSL), "PSMain", shaderFormat);
            }
#   endif
            if (hifiSkyShader != nullptr) {
                RenderGraphicsPipelineDesc skyDesc = ssaoDesc;
                skyDesc.pixelShader = hifiSkyShader.get();
                hifiSkyPipeline = device->createGraphicsPipeline(skyDesc);

                // The game's sky kept: the probe's parts not seen yet take a guess, the seen ones (alpha 1) stay.
                RenderBlendDesc &fillBlend = skyDesc.renderTargetBlend[0];
                fillBlend.blendEnabled = true;
                fillBlend.srcBlend = RenderBlend::INV_DEST_ALPHA;
                fillBlend.dstBlend = RenderBlend::DEST_ALPHA;
                fillBlend.blendOp = RenderBlendOperation::ADD;
                fillBlend.srcBlendAlpha = RenderBlend::ZERO;
                fillBlend.dstBlendAlpha = RenderBlend::ONE;
                fillBlend.blendOpAlpha = RenderBlendOperation::ADD;
                hifiSkyFillPipeline = device->createGraphicsPipeline(skyDesc);
            }

            // JFG PORT: the distance of each pixel into the alpha of the scene's copy under High Fidelity's water (HifiWaterDepthPS.hlsl).
            std::unique_ptr<RenderShader> hifiWaterDepthShader;
#   ifdef _WIN32
            if (shaderFormat == RenderShaderFormat::DXIL) {
                hifiWaterDepthShader = useMSAA ? device->createShader(HifiWaterDepthPSMSBlobDXIL, std::size(HifiWaterDepthPSMSBlobDXIL), "PSMain", shaderFormat) : device->createShader(HifiWaterDepthPSBlobDXIL, std::size(HifiWaterDepthPSBlobDXIL), "PSMain", shaderFormat);
            }
#   endif
            if (shaderFormat == RenderShaderFormat::SPIRV) {
                hifiWaterDepthShader = useMSAA ? device->createShader(HifiWaterDepthPSMSBlobSPIRV, std::size(HifiWaterDepthPSMSBlobSPIRV), "PSMain", shaderFormat) : device->createShader(HifiWaterDepthPSBlobSPIRV, std::size(HifiWaterDepthPSBlobSPIRV), "PSMain", shaderFormat);
            }
#   ifdef __APPLE__
            if (shaderFormat == RenderShaderFormat::METAL) {
                hifiWaterDepthShader = useMSAA ? device->createShader(HifiWaterDepthPSMSBlobMSL, std::size(HifiWaterDepthPSMSBlobMSL), "PSMain", shaderFormat) : device->createShader(HifiWaterDepthPSBlobMSL, std::size(HifiWaterDepthPSBlobMSL), "PSMain", shaderFormat);
            }
#   endif
            if (hifiWaterDepthShader != nullptr) {
                RenderGraphicsPipelineDesc waterDesc = ssaoDesc;
                waterDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                waterDesc.pixelShader = hifiWaterDepthShader.get();
                RenderBlendDesc &waterBlend = waterDesc.renderTargetBlend[0];
                waterBlend.blendEnabled = true;
                waterBlend.srcBlend = RenderBlend::ZERO; // the copy's colours stay
                waterBlend.dstBlend = RenderBlend::ONE;
                waterBlend.blendOp = RenderBlendOperation::ADD;
                waterBlend.srcBlendAlpha = RenderBlend::ONE;
                waterBlend.dstBlendAlpha = RenderBlend::ZERO;
                waterBlend.blendOpAlpha = RenderBlendOperation::ADD;
                hifiWaterDepthPipeline = device->createGraphicsPipeline(waterDesc);
            }

            // JFG PORT: the same pass with ray-traced occlusion (SsaoPS with JFG_RAY_QUERY).
            if (device->getCapabilities().rayQuery) {
                std::unique_ptr<RenderShader> ssaoRayPixelShader;
#   ifdef _WIN32
                if (shaderFormat == RenderShaderFormat::DXIL) {
                    ssaoRayPixelShader = useMSAA ? device->createShader(SsaoPSRQMSBlobDXIL, std::size(SsaoPSRQMSBlobDXIL), "PSMain", shaderFormat)
                        : device->createShader(SsaoPSRQBlobDXIL, std::size(SsaoPSRQBlobDXIL), "PSMain", shaderFormat);
                }
#   endif
                if (shaderFormat == RenderShaderFormat::SPIRV) {
                    ssaoRayPixelShader = useMSAA ? device->createShader(SsaoPSRQMSBlobSPIRV, std::size(SsaoPSRQMSBlobSPIRV), "PSMain", shaderFormat)
                        : device->createShader(SsaoPSRQBlobSPIRV, std::size(SsaoPSRQBlobSPIRV), "PSMain", shaderFormat);
                }

                if (ssaoRayPixelShader != nullptr) {
                    ssaoDesc.pixelShader = ssaoRayPixelShader.get();
                    ssaoRayPipeline = device->createGraphicsPipeline(ssaoDesc);
                }
            }
        }

        // JFG PORT: High Fidelity's grass: into the picture, tested against the depth buffer, no vertex buffers.
        {
            std::unique_ptr<RenderShader> grassVS, grassPS, grassRayPS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
            grassVS = device->createShader(HifiGrassVSBlobDXIL, std::size(HifiGrassVSBlobDXIL), "VSMain", shaderFormat);
            grassPS = device->createShader(HifiGrassPSBlobDXIL, std::size(HifiGrassPSBlobDXIL), "PSMain", shaderFormat);
            if (device->getCapabilities().rayQuery) {
                grassRayPS = device->createShader(HifiGrassPSRQBlobDXIL, std::size(HifiGrassPSRQBlobDXIL), "PSMain", shaderFormat);
            }
                break;
#   endif
            case RenderShaderFormat::SPIRV:
            grassVS = device->createShader(HifiGrassVSBlobSPIRV, std::size(HifiGrassVSBlobSPIRV), "VSMain", shaderFormat);
            grassPS = device->createShader(HifiGrassPSBlobSPIRV, std::size(HifiGrassPSBlobSPIRV), "PSMain", shaderFormat);
            if (device->getCapabilities().rayQuery) {
                grassRayPS = device->createShader(HifiGrassPSRQBlobSPIRV, std::size(HifiGrassPSRQBlobSPIRV), "PSMain", shaderFormat);
            }
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
            grassVS = device->createShader(HifiGrassVSBlobMSL, std::size(HifiGrassVSBlobMSL), "VSMain", shaderFormat);
            grassPS = device->createShader(HifiGrassPSBlobMSL, std::size(HifiGrassPSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((grassVS != nullptr) && (grassPS != nullptr)) {
                RenderGraphicsPipelineDesc grassDesc;
                grassDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
                // A far blade narrower than a pixel is drawn wider and covers that much less of each pixel's samples
                // (HifiGrass.hlsl): no shimmer from blades that are there one frame and gone the next. The alpha it
                // gives for that isn't written.
                grassDesc.renderTargetBlend[0].renderTargetWriteMask = uint8_t(RenderColorWriteEnable::RED) | uint8_t(RenderColorWriteEnable::GREEN) | uint8_t(RenderColorWriteEnable::BLUE);
                grassDesc.alphaToCoverageEnabled = (multisampling.sampleCount > 1);
                grassDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                grassDesc.renderTargetCount = 1;
                grassDesc.cullMode = RenderCullMode::NONE;
                grassDesc.depthEnabled = true;
                grassDesc.depthWriteEnabled = true; // or the blades paint over each other in the order of the grid
                grassDesc.depthFunction = RenderComparisonFunction::LESS_EQUAL;
                grassDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                grassDesc.multisampling = multisampling;
                grassDesc.pipelineLayout = pipelineLayout.get();
                grassDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                grassDesc.vertexShader = grassVS.get();
                grassDesc.pixelShader = grassPS.get();
                hifiGrassPipeline = device->createGraphicsPipeline(grassDesc);
                if (grassRayPS != nullptr) {
                    grassDesc.pixelShader = grassRayPS.get();
                    hifiGrassRayPipeline = device->createGraphicsPipeline(grassDesc);
                }
            }
        }

        // JFG PORT: High Fidelity's embers, smoke and heat haze: premultiplied (embers add, smoke covers), tested against the
        // depth buffer without writing it, no vertex buffers.
        {
            std::unique_ptr<RenderShader> fireVS, firePS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
                fireVS = device->createShader(HifiFireVSBlobDXIL, std::size(HifiFireVSBlobDXIL), "VSMain", shaderFormat);
                firePS = device->createShader(HifiFirePSBlobDXIL, std::size(HifiFirePSBlobDXIL), "PSMain", shaderFormat);
                break;
#   endif
            case RenderShaderFormat::SPIRV:
                fireVS = device->createShader(HifiFireVSBlobSPIRV, std::size(HifiFireVSBlobSPIRV), "VSMain", shaderFormat);
                firePS = device->createShader(HifiFirePSBlobSPIRV, std::size(HifiFirePSBlobSPIRV), "PSMain", shaderFormat);
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
                fireVS = device->createShader(HifiFireVSBlobMSL, std::size(HifiFireVSBlobMSL), "VSMain", shaderFormat);
                firePS = device->createShader(HifiFirePSBlobMSL, std::size(HifiFirePSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((fireVS != nullptr) && (firePS != nullptr)) {
                RenderGraphicsPipelineDesc fireDesc;
                RenderBlendDesc &fireBlend = fireDesc.renderTargetBlend[0];
                fireBlend.blendEnabled = true;
                fireBlend.srcBlend = RenderBlend::ONE;
                fireBlend.dstBlend = RenderBlend::INV_SRC_ALPHA;
                fireBlend.blendOp = RenderBlendOperation::ADD;
                fireBlend.srcBlendAlpha = RenderBlend::ZERO;
                fireBlend.dstBlendAlpha = RenderBlend::ONE;
                fireBlend.blendOpAlpha = RenderBlendOperation::ADD;
                fireDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                fireDesc.renderTargetCount = 1;
                fireDesc.cullMode = RenderCullMode::NONE;
                fireDesc.depthEnabled = true;
                fireDesc.depthWriteEnabled = false;
                fireDesc.depthFunction = RenderComparisonFunction::LESS_EQUAL;
                fireDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                fireDesc.multisampling = multisampling;
                fireDesc.pipelineLayout = pipelineLayout.get();
                fireDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                fireDesc.vertexShader = fireVS.get();
                fireDesc.pixelShader = firePS.get();
                hifiFirePipeline = device->createGraphicsPipeline(fireDesc);
            }
        }

        // JFG PORT: High Fidelity's spray over the water (HifiSpray.hlsl): as the fire's embers and smoke are drawn, premultiplied,
        // tested against the depth buffer without writing it, no vertex buffers.
        {
            std::unique_ptr<RenderShader> sprayVS, sprayPS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
                sprayVS = device->createShader(HifiSprayVSBlobDXIL, std::size(HifiSprayVSBlobDXIL), "VSMain", shaderFormat);
                sprayPS = device->createShader(HifiSprayPSBlobDXIL, std::size(HifiSprayPSBlobDXIL), "PSMain", shaderFormat);
                break;
#   endif
            case RenderShaderFormat::SPIRV:
                sprayVS = device->createShader(HifiSprayVSBlobSPIRV, std::size(HifiSprayVSBlobSPIRV), "VSMain", shaderFormat);
                sprayPS = device->createShader(HifiSprayPSBlobSPIRV, std::size(HifiSprayPSBlobSPIRV), "PSMain", shaderFormat);
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
                sprayVS = device->createShader(HifiSprayVSBlobMSL, std::size(HifiSprayVSBlobMSL), "VSMain", shaderFormat);
                sprayPS = device->createShader(HifiSprayPSBlobMSL, std::size(HifiSprayPSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((sprayVS != nullptr) && (sprayPS != nullptr)) {
                RenderGraphicsPipelineDesc sprayDesc;
                RenderBlendDesc &sprayBlend = sprayDesc.renderTargetBlend[0];
                sprayBlend.blendEnabled = true;
                sprayBlend.srcBlend = RenderBlend::ONE;
                sprayBlend.dstBlend = RenderBlend::INV_SRC_ALPHA;
                sprayBlend.blendOp = RenderBlendOperation::ADD;
                sprayBlend.srcBlendAlpha = RenderBlend::ZERO;
                sprayBlend.dstBlendAlpha = RenderBlend::ONE;
                sprayBlend.blendOpAlpha = RenderBlendOperation::ADD;
                sprayDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                sprayDesc.renderTargetCount = 1;
                sprayDesc.cullMode = RenderCullMode::NONE;
                sprayDesc.depthEnabled = true;
                sprayDesc.depthWriteEnabled = false;
                sprayDesc.depthFunction = RenderComparisonFunction::LESS_EQUAL;
                sprayDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                sprayDesc.multisampling = multisampling;
                sprayDesc.pipelineLayout = pipelineLayout.get();
                sprayDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                sprayDesc.vertexShader = sprayVS.get();
                sprayDesc.pixelShader = sprayPS.get();
                hifiSprayPipeline = device->createGraphicsPipeline(sprayDesc);
            }
        }

        // JFG PORT: High Fidelity's view from under water (HifiUnder.hlsl): a full-screen triangle whose second output says how
        // much of each colour of the picture gets through (ONE, SRC1_COLOR), no depth.
        {
            std::unique_ptr<RenderShader> underVS, underPS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
                underVS = device->createShader(HifiUnderVSBlobDXIL, std::size(HifiUnderVSBlobDXIL), "VSMain", shaderFormat);
                underPS = device->createShader(HifiUnderPSBlobDXIL, std::size(HifiUnderPSBlobDXIL), "PSMain", shaderFormat);
                break;
#   endif
            case RenderShaderFormat::SPIRV:
                underVS = device->createShader(HifiUnderVSBlobSPIRV, std::size(HifiUnderVSBlobSPIRV), "VSMain", shaderFormat);
                underPS = device->createShader(HifiUnderPSBlobSPIRV, std::size(HifiUnderPSBlobSPIRV), "PSMain", shaderFormat);
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
                underVS = device->createShader(HifiUnderVSBlobMSL, std::size(HifiUnderVSBlobMSL), "VSMain", shaderFormat);
                underPS = device->createShader(HifiUnderPSBlobMSL, std::size(HifiUnderPSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((underVS != nullptr) && (underPS != nullptr)) {
                RenderGraphicsPipelineDesc underDesc;
                RenderBlendDesc &underBlend = underDesc.renderTargetBlend[0];
                underBlend.blendEnabled = true;
                underBlend.srcBlend = RenderBlend::ONE;
                underBlend.dstBlend = RenderBlend::SRC1_COLOR;
                underBlend.blendOp = RenderBlendOperation::ADD;
                underBlend.srcBlendAlpha = RenderBlend::ZERO;
                underBlend.dstBlendAlpha = RenderBlend::ONE;
                underBlend.blendOpAlpha = RenderBlendOperation::ADD;
                underDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                underDesc.renderTargetCount = 1;
                underDesc.cullMode = RenderCullMode::NONE;
                underDesc.depthEnabled = false;
                underDesc.depthWriteEnabled = false;
                underDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                underDesc.multisampling = multisampling;
                underDesc.pipelineLayout = pipelineLayout.get();
                underDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                underDesc.vertexShader = underVS.get();
                underDesc.pixelShader = underPS.get();
                hifiUnderPipeline = device->createGraphicsPipeline(underDesc);
            }
        }

        // JFG PORT: High Fidelity's temporal anti-aliasing (HifiTaa.hlsl): a full-screen triangle written over the scene, its
        // colour only (the alpha stays as the scene left it), no depth.
        {
            std::unique_ptr<RenderShader> taaVS, taaPS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
                taaVS = device->createShader(HifiTaaVSBlobDXIL, std::size(HifiTaaVSBlobDXIL), "VSMain", shaderFormat);
                taaPS = device->createShader(HifiTaaPSBlobDXIL, std::size(HifiTaaPSBlobDXIL), "PSMain", shaderFormat);
                break;
#   endif
            case RenderShaderFormat::SPIRV:
                taaVS = device->createShader(HifiTaaVSBlobSPIRV, std::size(HifiTaaVSBlobSPIRV), "VSMain", shaderFormat);
                taaPS = device->createShader(HifiTaaPSBlobSPIRV, std::size(HifiTaaPSBlobSPIRV), "PSMain", shaderFormat);
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
                taaVS = device->createShader(HifiTaaVSBlobMSL, std::size(HifiTaaVSBlobMSL), "VSMain", shaderFormat);
                taaPS = device->createShader(HifiTaaPSBlobMSL, std::size(HifiTaaPSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((taaVS != nullptr) && (taaPS != nullptr)) {
                RenderGraphicsPipelineDesc taaDesc;
                taaDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
                taaDesc.renderTargetBlend[0].renderTargetWriteMask = uint8_t(RenderColorWriteEnable::RED) | uint8_t(RenderColorWriteEnable::GREEN) | uint8_t(RenderColorWriteEnable::BLUE);
                taaDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                taaDesc.renderTargetCount = 1;
                taaDesc.cullMode = RenderCullMode::NONE;
                taaDesc.depthEnabled = false;
                taaDesc.depthWriteEnabled = false;
                taaDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                taaDesc.multisampling = multisampling;
                taaDesc.pipelineLayout = pipelineLayout.get();
                taaDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                taaDesc.vertexShader = taaVS.get();
                taaDesc.pixelShader = taaPS.get();
                hifiTaaPipeline = device->createGraphicsPipeline(taaDesc);
            }
        }

        // JFG PORT: High Fidelity's air over the picture: a full-screen triangle, the light the air adds plus what's behind times
        // how much of it gets through (ONE, SRC_ALPHA), no depth.
        {
            std::unique_ptr<RenderShader> airVS, airPS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
                airVS = device->createShader(HifiAirVSBlobDXIL, std::size(HifiAirVSBlobDXIL), "VSMain", shaderFormat);
                airPS = device->createShader(HifiAirPSBlobDXIL, std::size(HifiAirPSBlobDXIL), "PSMain", shaderFormat);
                break;
#   endif
            case RenderShaderFormat::SPIRV:
                airVS = device->createShader(HifiAirVSBlobSPIRV, std::size(HifiAirVSBlobSPIRV), "VSMain", shaderFormat);
                airPS = device->createShader(HifiAirPSBlobSPIRV, std::size(HifiAirPSBlobSPIRV), "PSMain", shaderFormat);
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
                airVS = device->createShader(HifiAirVSBlobMSL, std::size(HifiAirVSBlobMSL), "VSMain", shaderFormat);
                airPS = device->createShader(HifiAirPSBlobMSL, std::size(HifiAirPSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((airVS != nullptr) && (airPS != nullptr)) {
                RenderGraphicsPipelineDesc airDesc;
                RenderBlendDesc &airBlend = airDesc.renderTargetBlend[0];
                airBlend.blendEnabled = true;
                airBlend.srcBlend = RenderBlend::ONE;
                airBlend.dstBlend = RenderBlend::SRC_ALPHA;
                airBlend.blendOp = RenderBlendOperation::ADD;
                airBlend.srcBlendAlpha = RenderBlend::ZERO;
                airBlend.dstBlendAlpha = RenderBlend::ONE;
                airBlend.blendOpAlpha = RenderBlendOperation::ADD;
                airDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                airDesc.renderTargetCount = 1;
                airDesc.cullMode = RenderCullMode::NONE;
                airDesc.depthEnabled = false;
                airDesc.depthWriteEnabled = false;
                airDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                airDesc.multisampling = multisampling;
                airDesc.pipelineLayout = pipelineLayout.get();
                airDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                airDesc.vertexShader = airVS.get();
                airDesc.pixelShader = airPS.get();
                hifiAirPipeline = device->createGraphicsPipeline(airDesc);
            }
        }

        // JFG PORT: High Fidelity's rain: added on (alpha 0 with ONE, INV_SRC_ALPHA), tested against the depth without writing it.
        {
            std::unique_ptr<RenderShader> rainVS, rainPS, rainRayPS;
            switch (shaderFormat) {
#   ifdef _WIN32
            case RenderShaderFormat::DXIL:
                rainVS = device->createShader(HifiRainVSBlobDXIL, std::size(HifiRainVSBlobDXIL), "VSMain", shaderFormat);
                rainPS = device->createShader(HifiRainPSBlobDXIL, std::size(HifiRainPSBlobDXIL), "PSMain", shaderFormat);
                if (device->getCapabilities().rayQuery) {
                    rainRayPS = device->createShader(HifiRainPSRQBlobDXIL, std::size(HifiRainPSRQBlobDXIL), "PSMain", shaderFormat);
                }
                break;
#   endif
            case RenderShaderFormat::SPIRV:
                rainVS = device->createShader(HifiRainVSBlobSPIRV, std::size(HifiRainVSBlobSPIRV), "VSMain", shaderFormat);
                rainPS = device->createShader(HifiRainPSBlobSPIRV, std::size(HifiRainPSBlobSPIRV), "PSMain", shaderFormat);
                if (device->getCapabilities().rayQuery) {
                    rainRayPS = device->createShader(HifiRainPSRQBlobSPIRV, std::size(HifiRainPSRQBlobSPIRV), "PSMain", shaderFormat);
                }
                break;
#   ifdef __APPLE__
            case RenderShaderFormat::METAL:
                rainVS = device->createShader(HifiRainVSBlobMSL, std::size(HifiRainVSBlobMSL), "VSMain", shaderFormat);
                rainPS = device->createShader(HifiRainPSBlobMSL, std::size(HifiRainPSBlobMSL), "PSMain", shaderFormat);
                break;
#   endif
            default:
                break;
            }

            if ((rainVS != nullptr) && (rainPS != nullptr)) {
                RenderGraphicsPipelineDesc rainDesc;
                RenderBlendDesc &rainBlend = rainDesc.renderTargetBlend[0];
                rainBlend.blendEnabled = true;
                rainBlend.srcBlend = RenderBlend::ONE;
                rainBlend.dstBlend = RenderBlend::INV_SRC_ALPHA;
                rainBlend.blendOp = RenderBlendOperation::ADD;
                rainBlend.srcBlendAlpha = RenderBlend::ZERO;
                rainBlend.dstBlendAlpha = RenderBlend::ONE;
                rainBlend.blendOpAlpha = RenderBlendOperation::ADD;
                rainDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
                rainDesc.renderTargetCount = 1;
                rainDesc.cullMode = RenderCullMode::NONE;
                rainDesc.depthEnabled = true;
                rainDesc.depthWriteEnabled = false;
                rainDesc.depthFunction = RenderComparisonFunction::LESS_EQUAL;
                rainDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
                rainDesc.multisampling = multisampling;
                rainDesc.pipelineLayout = pipelineLayout.get();
                rainDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
                rainDesc.vertexShader = rainVS.get();
                rainDesc.pixelShader = rainPS.get();
                hifiRainPipeline = device->createGraphicsPipeline(rainDesc);
                if (rainRayPS != nullptr) {
                    rainDesc.pixelShader = rainRayPS.get();
                    hifiRainRayPipeline = device->createGraphicsPipeline(rainDesc);
                }
            }
        }

        // JFG PORT: the faces of the lights' shadow cubes (JfgShadowVS.hlsl, FramebufferRenderer::recordJfgShadows):
        // depth only, into the shadow atlas, both sides of every triangle (the game's models are often one-sided).
        std::unique_ptr<RenderShader> jfgShadowVertexShader;
        switch (shaderFormat) {
#   ifdef _WIN32
        case RenderShaderFormat::DXIL:
            jfgShadowVertexShader = device->createShader(JfgShadowVSBlobDXIL, std::size(JfgShadowVSBlobDXIL), "VSMain", shaderFormat);
            break;
#   endif
        case RenderShaderFormat::SPIRV:
            jfgShadowVertexShader = device->createShader(JfgShadowVSBlobSPIRV, std::size(JfgShadowVSBlobSPIRV), "VSMain", shaderFormat);
            break;
#   ifdef __APPLE__
        case RenderShaderFormat::METAL:
            jfgShadowVertexShader = device->createShader(JfgShadowVSBlobMSL, std::size(JfgShadowVSBlobMSL), "VSMain", shaderFormat);
            break;
#   endif
        default:
            break;
        }

        if (jfgShadowVertexShader != nullptr) {
            RenderGraphicsPipelineDesc shadowDesc;
            shadowDesc.renderTargetCount = 0;
            shadowDesc.cullMode = RenderCullMode::NONE;
            shadowDesc.depthEnabled = true;
            shadowDesc.depthWriteEnabled = true;
            shadowDesc.depthClipEnabled = true;
            shadowDesc.depthFunction = RenderComparisonFunction::LESS;
            shadowDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            shadowDesc.pipelineLayout = pipelineLayout.get();
            shadowDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
            shadowDesc.vertexShader = jfgShadowVertexShader.get();
            jfgShadowPipeline = device->createGraphicsPipeline(shadowDesc);
        }

        // JFG PORT: depth-based fog (blends towards the fog colour by the shader's alpha) and vignette (multiplies, as the
        // ambient occlusion does). Full-screen triangles like the ambient occlusion pass; see FogPS.hlsl / VignettePS.hlsl.
        std::unique_ptr<RenderShader> fogPixelShader;
        std::unique_ptr<RenderShader> vignettePixelShader;
        switch (shaderFormat) {
#   ifdef _WIN32
        case RenderShaderFormat::DXIL:
            fogPixelShader = useMSAA ? device->createShader(FogPSMSBlobDXIL, std::size(FogPSMSBlobDXIL), "PSMain", shaderFormat) : device->createShader(FogPSBlobDXIL, std::size(FogPSBlobDXIL), "PSMain", shaderFormat);
            vignettePixelShader = device->createShader(VignettePSBlobDXIL, std::size(VignettePSBlobDXIL), "PSMain", shaderFormat);
            break;
#   endif
        case RenderShaderFormat::SPIRV:
            fogPixelShader = useMSAA ? device->createShader(FogPSMSBlobSPIRV, std::size(FogPSMSBlobSPIRV), "PSMain", shaderFormat) : device->createShader(FogPSBlobSPIRV, std::size(FogPSBlobSPIRV), "PSMain", shaderFormat);
            vignettePixelShader = device->createShader(VignettePSBlobSPIRV, std::size(VignettePSBlobSPIRV), "PSMain", shaderFormat);
            break;
#   ifdef __APPLE__
        case RenderShaderFormat::METAL:
            fogPixelShader = useMSAA ? device->createShader(FogPSMSBlobMSL, std::size(FogPSMSBlobMSL), "PSMain", shaderFormat) : device->createShader(FogPSBlobMSL, std::size(FogPSBlobMSL), "PSMain", shaderFormat);
            vignettePixelShader = device->createShader(VignettePSBlobMSL, std::size(VignettePSBlobMSL), "PSMain", shaderFormat);
            break;
#   endif
        default:
            break;
        }

        if (ssaoVertexShader != nullptr) {
            RenderGraphicsPipelineDesc effectDesc;
            effectDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            effectDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
            effectDesc.renderTargetCount = 1;
            effectDesc.cullMode = RenderCullMode::NONE;
            effectDesc.depthEnabled = false;
            effectDesc.depthWriteEnabled = false;
            effectDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            effectDesc.multisampling = multisampling;
            effectDesc.pipelineLayout = pipelineLayout.get();
            effectDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
            effectDesc.vertexShader = ssaoVertexShader.get();

            RenderBlendDesc &effectBlend = effectDesc.renderTargetBlend[0];
            effectBlend.blendEnabled = true;
            effectBlend.blendOp = RenderBlendOperation::ADD;
            effectBlend.srcBlendAlpha = RenderBlend::ZERO;
            effectBlend.dstBlendAlpha = RenderBlend::ONE;
            effectBlend.blendOpAlpha = RenderBlendOperation::ADD;
            if (fogPixelShader != nullptr) {
                effectDesc.pixelShader = fogPixelShader.get();
                effectBlend.srcBlend = RenderBlend::SRC_ALPHA;
                effectBlend.dstBlend = RenderBlend::INV_SRC_ALPHA;
                fogPipeline = device->createGraphicsPipeline(effectDesc);
            }

            if (vignettePixelShader != nullptr) {
                effectDesc.pixelShader = vignettePixelShader.get();
                effectBlend.srcBlend = RenderBlend::ZERO;
                effectBlend.dstBlend = RenderBlend::SRC_COLOR;
                vignettePipeline = device->createGraphicsPipeline(effectDesc);
            }
        }

        // JFG PORT: bloom passes (see BloomPS.hlsl and submitRasterScene). Own layout: BloomCB + one input texture.
        std::unique_ptr<RenderShader> bloomExtractShader;
        std::unique_ptr<RenderShader> bloomBlurShader;
        std::unique_ptr<RenderShader> bloomCompositeShader;
        std::unique_ptr<RenderShader> ssaoBlurShader;
        std::unique_ptr<RenderShader> hifiMeasureShader;
        std::unique_ptr<RenderShader> hifiExposeShader;
        std::unique_ptr<RenderShader> hifiTonemapShader;
        switch (shaderFormat) {
#   ifdef _WIN32
        case RenderShaderFormat::DXIL:
            bloomExtractShader = useMSAA ? device->createShader(BloomExtractPSMSBlobDXIL, std::size(BloomExtractPSMSBlobDXIL), "PSMain", shaderFormat) : device->createShader(BloomExtractPSBlobDXIL, std::size(BloomExtractPSBlobDXIL), "PSMain", shaderFormat);
            bloomBlurShader = device->createShader(BloomBlurPSBlobDXIL, std::size(BloomBlurPSBlobDXIL), "PSMain", shaderFormat);
            bloomCompositeShader = device->createShader(BloomCompositePSBlobDXIL, std::size(BloomCompositePSBlobDXIL), "PSMain", shaderFormat);
            ssaoBlurShader = device->createShader(SsaoBlurPSBlobDXIL, std::size(SsaoBlurPSBlobDXIL), "PSMain", shaderFormat);
            hifiMeasureShader = useMSAA ? device->createShader(HifiMeasurePSMSBlobDXIL, std::size(HifiMeasurePSMSBlobDXIL), "PSMain", shaderFormat) : device->createShader(HifiMeasurePSBlobDXIL, std::size(HifiMeasurePSBlobDXIL), "PSMain", shaderFormat);
            hifiExposeShader = device->createShader(HifiExposePSBlobDXIL, std::size(HifiExposePSBlobDXIL), "PSMain", shaderFormat);
            hifiTonemapShader = device->createShader(HifiTonemapPSBlobDXIL, std::size(HifiTonemapPSBlobDXIL), "PSMain", shaderFormat);
            break;
#   endif
        case RenderShaderFormat::SPIRV:
            bloomExtractShader = useMSAA ? device->createShader(BloomExtractPSMSBlobSPIRV, std::size(BloomExtractPSMSBlobSPIRV), "PSMain", shaderFormat) : device->createShader(BloomExtractPSBlobSPIRV, std::size(BloomExtractPSBlobSPIRV), "PSMain", shaderFormat);
            bloomBlurShader = device->createShader(BloomBlurPSBlobSPIRV, std::size(BloomBlurPSBlobSPIRV), "PSMain", shaderFormat);
            bloomCompositeShader = device->createShader(BloomCompositePSBlobSPIRV, std::size(BloomCompositePSBlobSPIRV), "PSMain", shaderFormat);
            ssaoBlurShader = device->createShader(SsaoBlurPSBlobSPIRV, std::size(SsaoBlurPSBlobSPIRV), "PSMain", shaderFormat);
            hifiMeasureShader = useMSAA ? device->createShader(HifiMeasurePSMSBlobSPIRV, std::size(HifiMeasurePSMSBlobSPIRV), "PSMain", shaderFormat) : device->createShader(HifiMeasurePSBlobSPIRV, std::size(HifiMeasurePSBlobSPIRV), "PSMain", shaderFormat);
            hifiExposeShader = device->createShader(HifiExposePSBlobSPIRV, std::size(HifiExposePSBlobSPIRV), "PSMain", shaderFormat);
            hifiTonemapShader = device->createShader(HifiTonemapPSBlobSPIRV, std::size(HifiTonemapPSBlobSPIRV), "PSMain", shaderFormat);
            break;
#   ifdef __APPLE__
        case RenderShaderFormat::METAL:
            bloomExtractShader = useMSAA ? device->createShader(BloomExtractPSMSBlobMSL, std::size(BloomExtractPSMSBlobMSL), "PSMain", shaderFormat) : device->createShader(BloomExtractPSBlobMSL, std::size(BloomExtractPSBlobMSL), "PSMain", shaderFormat);
            bloomBlurShader = device->createShader(BloomBlurPSBlobMSL, std::size(BloomBlurPSBlobMSL), "PSMain", shaderFormat);
            bloomCompositeShader = device->createShader(BloomCompositePSBlobMSL, std::size(BloomCompositePSBlobMSL), "PSMain", shaderFormat);
            ssaoBlurShader = device->createShader(SsaoBlurPSBlobMSL, std::size(SsaoBlurPSBlobMSL), "PSMain", shaderFormat);
            hifiMeasureShader = useMSAA ? device->createShader(HifiMeasurePSMSBlobMSL, std::size(HifiMeasurePSMSBlobMSL), "PSMain", shaderFormat) : device->createShader(HifiMeasurePSBlobMSL, std::size(HifiMeasurePSBlobMSL), "PSMain", shaderFormat);
            hifiExposeShader = device->createShader(HifiExposePSBlobMSL, std::size(HifiExposePSBlobMSL), "PSMain", shaderFormat);
            hifiTonemapShader = device->createShader(HifiTonemapPSBlobMSL, std::size(HifiTonemapPSBlobMSL), "PSMain", shaderFormat);
            break;
#   endif
        default:
            break;
        }

        if ((ssaoVertexShader != nullptr) && (bloomExtractShader != nullptr) && (bloomBlurShader != nullptr) && (bloomCompositeShader != nullptr)) {
            RenderTargetCopyDescriptorSet bloomDescriptorSet;
            RenderPipelineLayoutBuilder bloomLayoutBuilder;
            bloomLayoutBuilder.begin();
            bloomLayoutBuilder.addPushConstant(0, 0, sizeof(interop::BloomCB), RenderShaderStageFlag::PIXEL);
            bloomLayoutBuilder.addDescriptorSet(bloomDescriptorSet);
            bloomLayoutBuilder.end();
            bloomPipelineLayout = bloomLayoutBuilder.create(device);

            RenderGraphicsPipelineDesc bloomDesc;
            bloomDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            bloomDesc.renderTargetFormat[0] = BloomBufferFormat;
            bloomDesc.renderTargetCount = 1;
            bloomDesc.cullMode = RenderCullMode::NONE;
            bloomDesc.pipelineLayout = bloomPipelineLayout.get();
            bloomDesc.primitiveTopology = RenderPrimitiveTopology::TRIANGLE_LIST;
            bloomDesc.vertexShader = ssaoVertexShader.get();
            bloomDesc.pixelShader = bloomExtractShader.get();
            bloomExtractPipeline = device->createGraphicsPipeline(bloomDesc);

            bloomDesc.pixelShader = bloomBlurShader.get();
            bloomBlurPipeline = device->createGraphicsPipeline(bloomDesc);

            // JFG PORT: High Fidelity's 1 x 1 average brightness, blended over time.
            if (hifiMeasureShader != nullptr) {
                RenderGraphicsPipelineDesc measureDesc = bloomDesc;
                measureDesc.pixelShader = hifiMeasureShader.get();
                RenderBlendDesc &measureBlend = measureDesc.renderTargetBlend[0];
                measureBlend.blendEnabled = true;
                measureBlend.srcBlend = RenderBlend::SRC_ALPHA;
                measureBlend.dstBlend = RenderBlend::INV_SRC_ALPHA;
                measureBlend.blendOp = RenderBlendOperation::ADD;
                measureBlend.srcBlendAlpha = RenderBlend::ONE;
                measureBlend.dstBlendAlpha = RenderBlend::ZERO;
                measureBlend.blendOpAlpha = RenderBlendOperation::ADD;
                hifiMeasurePipeline = device->createGraphicsPipeline(measureDesc);
            }

            // Composite: into the scene's colour target (with its read-only depth bound), added to what is there.
            bloomDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(shaderLibrary->usesHDR);
            bloomDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            bloomDesc.multisampling = multisampling;
            bloomDesc.pixelShader = bloomCompositeShader.get();
            RenderBlendDesc &bloomBlend = bloomDesc.renderTargetBlend[0];
            bloomBlend.blendEnabled = true;
            bloomBlend.srcBlend = RenderBlend::ONE;
            bloomBlend.dstBlend = RenderBlend::ONE;
            bloomBlend.blendOp = RenderBlendOperation::ADD;
            bloomBlend.srcBlendAlpha = RenderBlend::ZERO;
            bloomBlend.dstBlendAlpha = RenderBlend::ONE;
            bloomBlend.blendOpAlpha = RenderBlendOperation::ADD;
            bloomCompositePipeline = device->createGraphicsPipeline(bloomDesc);

            // Ambient occlusion blur: the occlusion buffer, blurred, multiplies the scene's colour target.
            if (ssaoBlurShader != nullptr) {
                bloomDesc.pixelShader = ssaoBlurShader.get();
                bloomBlend.srcBlend = RenderBlend::ZERO;
                bloomBlend.dstBlend = RenderBlend::SRC_COLOR;
                ssaoBlurPipeline = device->createGraphicsPipeline(bloomDesc);
            }

            // JFG PORT: High Fidelity: exposure multiplies the scene (as the occlusion does); the tone map replaces its colour.
            if (hifiExposeShader != nullptr) {
                bloomDesc.pixelShader = hifiExposeShader.get();
                hifiExposePipeline = device->createGraphicsPipeline(bloomDesc);
            }

            if (hifiTonemapShader != nullptr) {
                bloomDesc.pixelShader = hifiTonemapShader.get();
                bloomBlend.srcBlend = RenderBlend::ONE;
                bloomBlend.dstBlend = RenderBlend::ZERO;
                hifiTonemapPipeline = device->createGraphicsPipeline(bloomDesc);

                // The sky's float buffer scaled onto the picture, replacing what's there.
                bloomDesc.pixelShader = bloomCompositeShader.get();
                hifiSkyCompositePipeline = device->createGraphicsPipeline(bloomDesc);
            }
        }
    }

    RasterShaderUber::~RasterShaderUber() {
        waitForPipelineCreation();
    }

    void RasterShaderUber::threadCreatePipelines(uint32_t threadIndex) {
        // Delay the creation of all other pipelines until the first pipeline is created. This can help the
        // driver reuse its shader cache between pipelines and achieve a much lower creation time than if
        // all threads started at the same time.
        if (threadIndex > 0) {
            std::unique_lock<std::mutex> lock(firstPipelineMutex);
            firstPipelineCondition.wait(lock, [this]() {
                return (pipelines[0] != nullptr);
            });
        }

        for (const PipelineCreation &creation : pipelineThreadCreations[threadIndex]) {
            uint32_t pipelineIndex = pipelineStateIndex(creation.zCmp, creation.zUpd, creation.cvgAdd);

            if (pipelineIndex == 0) {
                firstPipelineMutex.lock();
                pipelines[pipelineIndex] = RasterShader::createPipeline(creation);
                firstPipelineMutex.unlock();
                firstPipelineCondition.notify_all();
            }
            else {
                pipelines[pipelineIndex] = RasterShader::createPipeline(creation);
            }
        }
    }

    void RasterShaderUber::waitForPipelineCreation() {
        if (!pipelinesCreated) {
            for (std::unique_ptr<std::thread> &thread : pipelineThreads) {
                thread->join();
            }

            pipelineThreads.clear();
            pipelineThreadCreations.clear();
            if (jfgRayPixelShader == nullptr) {
                vertexShader.reset(); // JFG PORT: kept for the ray-traced shadows' pipelines, made later (getJfgRayPipeline)
            }

            pixelShader.reset();
            pipelinesCreated = true;
        }
    }

    uint32_t RasterShaderUber::pipelineStateIndex(bool zCmp, bool zUpd, bool cvgAdd) const {
        return
            (uint32_t(zCmp)         << 0) |
            (uint32_t(zUpd)         << 1) |
            (uint32_t(cvgAdd)       << 2);
    }

    const RenderPipeline *RasterShaderUber::getPipeline(bool zCmp, bool zUpd, bool cvgAdd) const {
        return pipelines[pipelineStateIndex(zCmp, zUpd, cvgAdd)].get();
    }

    bool RasterShaderUber::jfgRayAvailable() const {
        return jfgRayPixelShader != nullptr;
    }

    const RenderPipeline *RasterShaderUber::getJfgRayPipeline(bool zCmp, bool zUpd, bool cvgAdd) const {
        std::scoped_lock<std::mutex> lock(jfgRayMutex);
        std::unique_ptr<RenderPipeline> &pipeline = jfgRayPipelines[pipelineStateIndex(zCmp, zUpd, cvgAdd)];
        if (pipeline == nullptr) {
            PipelineCreation creation = jfgRayCreation;
            creation.zCmp = zCmp;
            creation.zUpd = zUpd;
            creation.cvgAdd = cvgAdd;
            pipeline = RasterShader::createPipeline(creation);
        }

        return pipeline.get();
    }
};
