//
// RT64
//

#pragma once

#include <deque>

#include <stdint.h>

#include "common/rt64_emulator_configuration.h"
#include "common/rt64_filesystem.h" // JFG PORT: material maps in texture packs
#include "common/rt64_user_configuration.h"
#include "hle/rt64_framebuffer_manager.h"
#include "hle/rt64_workload.h"
#include "preset/rt64_preset_scene.h"
#include "shared/rt64_frame_params.h"
#include "shared/rt64_gpu_tile.h"
#include "shared/rt64_jfg_light.h"
#include "shared/rt64_render_indices.h"
#include "shared/rt64_render_params.h"

#include "rt64_buffer_uploader.h"
#include "rt64_descriptor_sets.h"
#include "rt64_framebuffer_renderer_call.h"
#include "rt64_raster_shader_cache.h"
#include "rt64_render_target.h"
#include "rt64_rsp_processor.h"
#include "rt64_vertex_processor.h"

#if RT_ENABLED
#   include "rt64_raytracing_resources.h"
#   include "rt64_raytracing_shader_cache.h"
#endif

namespace RT64 {
    struct JfgMaterialQueue; // JFG PORT: a renderer's decoded material maps waiting for upload (the .cpp)

    struct DynamicTextureView {
        const RenderTexture *texture = nullptr;
        uint32_t dstIndex = 0;
        const RenderTextureView *textureView = nullptr;
    };

    struct RasterScene {
        std::vector<uint32_t> instanceIndices;

        RasterScene();
    };

    struct RenderTargetDrawCall {
        typedef std::pair<uint32_t, bool> SceneIndexPair;

        RenderFramebufferStorage *fbStorage = nullptr;
        std::vector<RasterScene> rasterScenes;
        std::vector<SceneIndexPair> sceneIndices;
#   if RT_ENABLED
        std::vector<RaytracingScene> rtScenes;
#   endif
    };

    struct RSPSmoothNormalGenerationCB {
        uint32_t indexStart;
        uint32_t indexCount;
    };

    struct FramebufferRenderer {
        std::vector<uint32_t> textureCacheVersions;
        std::vector<Texture *> textureCacheTextures;
        std::vector<Texture *> textureCacheTextureReplacements;
        std::vector<uint32_t> textureCacheFreeSpaces;
        uint32_t textureCacheSize = 0;
        uint32_t textureCacheGlobalVersion = 0;
        bool textureCacheReplacementMapEnabled = false;
        std::vector<InstanceDrawCall> instanceDrawCallVector;
        std::vector<RenderPipelineProgram> hitGroupVector;
        std::vector<interop::RenderIndices> renderIndicesVector;
        std::vector<DynamicTextureView> dynamicTextureViewVector;
        std::vector<RenderTextureBarrier> dynamicTextureBarrierVector;
        std::unique_ptr<BufferUploader> shaderUploader;
        std::vector<RSPSmoothNormalGenerationCB> rspSmoothNormalVector;
        std::array<RenderInputSlot, 3> vertexInputSlots;
        std::array<RenderVertexBufferView, 3> indexedVertexViews;
        std::array<RenderVertexBufferView, 3> rawVertexViews;
        RenderIndexBufferView indexBufferView;
        RenderBuffer *testZIndexBuffer = nullptr;
        RenderIndexBufferView testZIndexBufferView;
        BufferPair renderIndicesBuffer;
        BufferPair interleavedRastersBuffer;
        uint32_t interleavedRastersCount = 0;
        // JFG PORT: the frame's lights for the per-pixel level lighting (setJfgLights, RasterPS); never empty for the
        // upload, jfgLightCount is how many are real.
        std::vector<interop::JfgLight> jfgLights;
        uint32_t jfgLightCount = 0;
        uint32_t jfgRemoverCount = 0; // after them: level lights switched off, which take their painted glow away
        BufferPair jfgLightsBuffer;
        std::vector<interop::JfgFrame> jfgFrameData; // one: camera, directional light, materials, shadow fade
        std::vector<interop::JfgObjectLight> jfgObjects; // by slot; never empty
        BufferPair jfgObjectsBuffer;
        BufferPair hifiGrassBuffer; // High Fidelity's blades, three float4 each (HifiGrass.hlsl)
        std::vector<hlslpp::float4> hifiGrassData;
        BufferPair jfgRippleBuffer; // what disturbed High Fidelity's water lately, two float4 each (JFG_RIPPLES at most)
        std::vector<hlslpp::float4> jfgRippleData;
        uint32_t hifiGrassCount = 0;
        BufferPair jfgFrameBuffer;
        BufferPair frameParamsBuffer;
        RenderPipelineLayout *rendererPipelineLayout = nullptr;
        RenderPipeline *postBlendDitherNoiseAddPipeline = nullptr;
        RenderPipeline *postBlendDitherNoiseSubPipeline = nullptr;
        RenderPipeline *postBlendDitherNoiseSubNegativePipeline = nullptr;
        RenderPipeline *ssaoPipeline = nullptr; // JFG PORT
        RenderPipeline *ssaoBlurPipeline = nullptr; // JFG PORT: bloom layout
        RenderPipeline *hifiGrassPipeline = nullptr;
        RenderPipeline *hifiGrassRayPipeline = nullptr;
        RenderPipeline *hifiSkyPipeline = nullptr;
        RenderPipeline *hifiSkyCompositePipeline = nullptr;
        RenderPipeline *hifiSkyFillPipeline = nullptr;
        RenderPipeline *hifiWaterDepthPipeline = nullptr;
        RenderPipeline *hifiFirePipeline = nullptr; // JFG PORT: embers, smoke and heat haze (HifiFire.hlsl)
        RenderPipeline *hifiSprayPipeline = nullptr; // JFG PORT: drops and mist over disturbed water (HifiSpray.hlsl)
        RenderPipeline *hifiUnderPipeline = nullptr; // JFG PORT: the view from under water (HifiUnder.hlsl)
        RenderPipeline *hifiTaaPipeline = nullptr; // JFG PORT: temporal anti-aliasing (HifiTaa.hlsl)
        bool hifiUnderWater = false; // ... this frame's eye is under the water the port found over it
        static const uint32_t HifiSprayQuadsPerRing = 161; // 160 drops (the last 12 are mist round a hard hit), 1 puff of mist over it (as in HifiSpray.hlsl)
        uint32_t hifiSprayRings = 0; // how many disturbances this frame carries (JfgFrame's ripples)
        RenderPipeline *hifiAirPipeline = nullptr; // JFG PORT: the air over the picture (HifiAir.hlsl)
        RenderPipeline *hifiRainPipeline = nullptr; // JFG PORT: rain and splashes (HifiRain.hlsl)
        RenderPipeline *hifiRainRayPipeline = nullptr;
        static const uint32_t HifiRainQuads = 8000 + 2400; // drops and ripples (as in HifiRain.hlsl)
        static const uint32_t HifiAirWidth = 160, HifiAirHeight = 90, HifiAirDepth = 64; // the fog grid (JfgFogCS.hlsl)
        std::unique_ptr<RenderBuffer> hifiAirBuffer; // its cells: light the air adds on the way (rgb), what's left of the view (a)
        std::unique_ptr<JfgFogDescriptorSet> hifiAirSet; // with ray tracing
        std::unique_ptr<JfgFogPlainDescriptorSet> hifiAirPlainSet; // ... and without
        uint32_t hifiAirFrame = 0;
        float hifiAirAspect = 16.0f / 9.0f;
        static const uint32_t HifiFireQuadsPerFire = 97; // 64 embers, 32 smoke puffs, 1 haze (as in HifiFire.hlsl)
        RenderPipeline *hifiMeasurePipeline = nullptr; // JFG PORT: High Fidelity, bloom layout
        RenderPipeline *hifiExposePipeline = nullptr;
        RenderPipeline *hifiTonemapPipeline = nullptr;
        RenderPipeline *fogPipeline = nullptr; // JFG PORT
        RenderPipeline *vignettePipeline = nullptr; // JFG PORT
        // JFG PORT: shadow maps for the nearest lights (recordJfgShadows, JfgShadow.hlsli). The level's and the
        // characters' triangles of the frame (from the draws' ranges of the shared index list), the lights given a
        // cube (lifted position, far; one atlas row each) and the atlas: six tiles a row, JfgShadowRows rows.
        static const uint32_t JfgShadowRows = 4;
        RenderPipeline *jfgShadowPipeline = nullptr;
        std::vector<uint32_t> jfgShadowIndices;
        std::vector<uint32_t> jfgShadowCutIndices; // High Fidelity: alpha-tested casters, after the objects' (endFramebuffers)
        std::vector<uint32_t> jfgShadowCutTiles;   // ... and each of their triangles' tile
        // High Fidelity: every triangle's tile, in jfgShadowIndices' order (the level's, the objects', the cut-outs'), so a
        // ray can tell what it hit looks like (water's reflections). Bits 0-27 the tile (JfgNoTile: untextured), 28-29 its
        // draw's palette mode (the other mode's textLUT), 30 a see-through surface of the level (water, light shafts).
        static const uint32_t JfgNoTile = 0x0FFFFFFFU;
        static const uint32_t JfgSeeThroughTile = 0x40000000U;
        std::vector<uint32_t> jfgShadowTiles;
        std::vector<uint32_t> jfgShadowObjectTiles;
        uint32_t jfgShadowObjectIndexCount = 0;    // how many of jfgShadowIndices are the objects'
        std::vector<uint32_t> jfgShadowObjectIndices; // characters' and objects' casters, put after the level's (endFramebuffers)
        uint32_t jfgShadowLevelIndexCount = 0; // ... how many of jfgShadowIndices are the level's
        struct JfgShadowCandidate {
            uint32_t start, end, transformsIndex;
            bool level;
            bool cut = false; // High Fidelity: alpha-tested
            uint32_t tile = 0; // as jfgShadowTiles holds it
        };
        std::vector<JfgShadowCandidate> jfgShadowCandidates; // one framebuffer's (addFramebuffer)
        BufferPair jfgShadowIndicesBuffer;
        BufferPair jfgShadowCutTilesBuffer; // jfgShadowTiles: every triangle's
        RenderIndexBufferView jfgShadowIndexView;
        std::vector<hlslpp::float4> jfgShadowLights; // xyz = where the shadows are thrown from, w = far
        hlslpp::float4 jfgSunShadow = { 0.0f, 0.0f, 0.0f, 0.0f }; // the directional light's map: centre, half size (0 = none)
        float jfgSunRange = 4000.0f; // ... its depth half range
        uint32_t jfgShadowTile = 0;
        bool jfgShadowAtlasReadable = false;
        // JFG PORT: ray-traced shadows (recordJfgScene): on for this frame, and the acceleration structures' buffers.
        bool jfgRayFrame = false;
        bool jfgFrameHasCamera = false; // JFG PORT: this frame sent the level's camera (setJfgLights)
        RenderPipeline *ssaoRayPipeline = nullptr; // ray-traced ambient occlusion (SsaoPS with JFG_RAY_QUERY)
        const DrawData *jfgViewDrawData = nullptr; // the level's camera this frame (endFramebuffers)
        bool jfgNoDepthGround = false; // the level drew ground without any depth this frame (JfgFrame skyGround.w; endFramebuffers)
        uint32_t jfgViewTransforms = UINT32_MAX;
        float jfgFrameWeight = 1.0f;
        std::unique_ptr<RenderBuffer> jfgProbeBuffer; // the indirect light's probes (recordJfgProbes)
        std::unique_ptr<RenderBuffer> jfgProbeZeros;  // ... zeros it's filled with when made (kept for the copy)
        void recordJfgFog(RenderWorker *worker); // JFG PORT: High Fidelity's air (JfgFogCS.hlsl)
        bool hifiAirReady() const; // ... when it can be made this frame
        std::unique_ptr<JfgProbeDescriptorSet> jfgProbeSet;
        uint32_t jfgProbeFrame = 0;
        float jfgViewTanHalfFovY = 0.0f; // the level camera's (endFramebuffers)
        std::unique_ptr<RenderTexture> hifiPicture; // JFG PORT: High Fidelity: the scene's light, read by the tone map
        uint32_t hifiPictureWidth = 0;
        uint32_t hifiPictureHeight = 0;
        RenderTexture *hifiMeasured = nullptr; // the 1 x 1 target that holds a measurement
        RenderTexture *hifiExposureBound = nullptr; // ... as bound to the sky (t91)
        std::unique_ptr<RenderTexture> jfgReflectPicture; // the last frame's 3D picture for ray-traced reflections (t76)
        uint32_t jfgReflectWidth = 0, jfgReflectHeight = 0;
        RenderFormat jfgReflectFormat = RenderFormat::UNKNOWN;
        std::unique_ptr<RenderTexture> hifiWaterPicture; // the scene under High Fidelity's water, its depth in alpha (t82)
        // High Fidelity's temporal anti-aliasing (HifiTaa.hlsl): its result kept for the next frame (t86), this frame's jitter
        // (pixels), and the camera of the frame before.
        std::unique_ptr<RenderTexture> hifiTaaHistory;
        static const uint32_t HifiSkyProbeWidth = 256, HifiSkyProbeHeight = 128; // JFG PORT: the sky probe, longitude by latitude
        std::unique_ptr<RenderTexture> hifiSkyProbe; // JFG PORT: High Fidelity's sky all round (HifiSkyPS probe mode, the water's mirror)
        std::unique_ptr<RenderTextureView> hifiSkyProbeView;
        std::unique_ptr<RenderFramebuffer> hifiSkyProbeFramebuffer;
        uint32_t hifiSkyProbeFrame = 0; // jfgFrame it was last drawn in (0: never)
        std::unique_ptr<RenderTexture> hifiGameSkyPicture; // JFG PORT: the game's dome as drawn, when a level keeps it (t90)
        uint32_t hifiGameSkyWidth = 0, hifiGameSkyHeight = 0;
        uint32_t hifiGameSkyFrame = 0; // jfgFrame the probe was last filled from the game's dome in (0: never)
        std::unique_ptr<RenderTexture> hifiTaaMotion; // how far moving things' pixels moved (u88: RasterPS writes, HifiTaa.hlsl reads and clears)
        float hifiTaaAspect = 0.0f; // the main picture's aspect, for RasterMotion (JfgFrame.taa2.z)
        uint32_t hifiTaaWidth = 0;
        uint32_t hifiTaaHeight = 0;
        bool hifiTaaActive = false;
        bool hifiTaaWritten = false; // the history was written by the frame before
        uint64_t hifiTaaMainArea = 0; // the biggest picture High Fidelity drew last frame: only that one gets the anti-aliasing
        uint64_t hifiTaaAreaSeen = 0; // ... and this frame so far
        uint32_t hifiTaaIndex = 0;
        float hifiTaaJitter[2] = { 0.0f, 0.0f };
        float hifiTaaPrevView[16] = {};
        float hifiTaaPrevTanHalf = 0.0f;
        float hifiTaaPrevEye[3] = { 0.0f, 0.0f, 0.0f };
        bool hifiTaaPrevValid = false;
        std::unique_ptr<RenderFramebuffer> hifiWaterFramebuffer;
        std::vector<std::unique_ptr<RenderFramebuffer>> hifiWaterFramebufferRetired;
        uint32_t hifiWaterWidth = 0, hifiWaterHeight = 0;
        std::unique_ptr<RenderBuffer> jfgBottomBuffer, jfgBottomScratch, jfgTopBuffer, jfgTopScratch, jfgInstancesBuffer;
        uint64_t jfgBottomCapacity = 0, jfgBottomScratchCapacity = 0, jfgTopCapacity = 0, jfgTopScratchCapacity = 0;
        std::unique_ptr<RenderAccelerationStructure> jfgBottomAS, jfgTopAS;
        uint64_t jfgSceneFrame = 0;
        std::deque<std::pair<uint64_t, std::unique_ptr<RenderBuffer>>> jfgRetired; // outgrown, freed some frames later
        std::deque<std::pair<uint64_t, std::unique_ptr<RenderAccelerationStructure>>> jfgRetiredAS;
        std::unique_ptr<RenderTexture> jfgShadowAtlas;
        std::unique_ptr<RenderTextureView> jfgShadowAtlasView;
        std::unique_ptr<RenderFramebuffer> jfgShadowFramebuffer;
        std::vector<std::unique_ptr<RenderTexture>> jfgShadowRetired;
        std::vector<std::unique_ptr<RenderTextureView>> jfgShadowRetiredViews;
        std::vector<std::unique_ptr<RenderFramebuffer>> jfgShadowRetiredFramebuffers;
        // JFG PORT: authored material maps (<hash>_n.png, _s.png, in materials/ next to the game or in the texture
        // packs): the files found (path, and the pack's file system index or -1 for the folder), the slots of the ones
        // loaded (by texture hash), their textures and upload buffers by slot, and the slots still to be put in the
        // texture descriptor set. Scanned again when the packs change (jfgMaterialPacks: their file systems).
        struct JfgMaterialFile {
            std::string path[3];                // _n, _s, _e
            int fileSystem[3] = { -1, -1, -1 };
        };

        std::mutex jfgMaterialMutex;
        std::shared_ptr<JfgMaterialQueue> jfgMaterialQueue; // its own: there is more than one renderer
        bool jfgMaterialsScanned = false;
        std::vector<const FileSystem *> jfgMaterialPacks;
        std::unordered_map<uint64_t, JfgMaterialFile> jfgMaterialFiles;
        std::unordered_map<uint64_t, uint32_t> jfgMaterialSlots;
        std::unordered_set<uint64_t> jfgMaterialRequested;
        std::vector<std::unique_ptr<Texture>> jfgMaterialTextures;
        std::vector<std::unique_ptr<RenderBuffer>> jfgMaterialUploads;
        std::vector<uint32_t> jfgMaterialPending;
        // JFG PORT: bloom. Two small buffers per bloom-buffer size (kept: sizes rarely change, and a buffer may still
        // be referenced by the command list being recorded), and the descriptor sets made while recording one workload.
        struct BloomBuffers {
            uint32_t width = 0;
            uint32_t height = 0;
            std::unique_ptr<RenderTexture> texture[2];
            std::unique_ptr<RenderTextureView> textureView[2];
            std::unique_ptr<RenderFramebuffer> framebuffer[2];
        };
        std::vector<std::unique_ptr<BloomBuffers>> bloomBuffers;
        std::vector<std::unique_ptr<BloomBuffers>> bloomBuffersRetired;
        std::vector<std::unique_ptr<BloomBuffers>> ssaoBuffers; // JFG PORT: ambient occlusion buffer (texture[0] only), full size
        std::vector<std::unique_ptr<RenderTargetCopyDescriptorSet>> bloomDescriptorSets;
        // JFG PORT: the scene as it was just before the glow was added, kept so that the next frame can start from it. Without
        // this, the parts of the screen the game does not draw again (the sides in widescreen, what the camera sees beyond the
        // level) keep last frame's glow and get it added again, every frame, until they are white. The game draws into
        // two (or more) colour buffers in turn, so each one has its own copy.
        struct BloomSnapshot {
            std::unique_ptr<RenderTexture> texture;
            const RenderTarget *target = nullptr;
            const RenderTexture *targetTexture = nullptr; // a target that was recreated is a different picture
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t samples = 0;
            RenderFormat format = RenderFormat::UNKNOWN;
            uint32_t frame = 0;
            bool valid = false;
        };
        std::vector<std::unique_ptr<BloomSnapshot>> bloomSnapshots;
        std::vector<std::unique_ptr<RenderTexture>> bloomSnapshotRetired;
        uint32_t jfgFrame = 0;
        uint32_t jfgSkyDrawnFrame = 0; // JFG PORT: jfgFrame the game last drew a sky in (0: never); no sky, no sky light
        const RenderTarget *jfgSidesClearedTarget = nullptr; // the colour buffer whose widescreen sides were cleared in jfgSidesClearedFrame
        uint32_t jfgSidesClearedFrame = 0;
        std::vector<std::pair<const RenderTarget *, uint32_t>> jfgTargetsTouched; // colour buffer and the frame it was last drawn into
        RenderPipelineLayout *bloomPipelineLayout = nullptr;
        RenderPipeline *bloomExtractPipeline = nullptr;
        RenderPipeline *bloomBlurPipeline = nullptr;
        RenderPipeline *bloomCompositePipeline = nullptr;
        BloomBuffers *getBloomBuffers(RenderWorker *worker, uint32_t width, uint32_t height, bool ssao = false);
        void updateJfgShadowAtlas(RenderWorker *worker); // JFG PORT
        uint32_t jfgMaterialFor(uint64_t hash, TextureCache *textureCache); // JFG PORT: a texture's material map slots for its GPU tile
        void scanJfgMaterials(const TextureCache *textureCache); // JFG PORT
        void uploadJfgMaterials(RenderWorker *worker); // JFG PORT
        void recordJfgShadows(RenderWorker *worker); // JFG PORT
        void recordJfgScene(RenderWorker *worker, const OutputBuffers *outputBuffers); // JFG PORT: ray-traced shadows
        void recordJfgProbes(RenderWorker *worker, const OutputBuffers *outputBuffers); // JFG PORT: ray-traced indirect light
        RenderDescriptorSet *makeBloomDescriptorSet(RenderWorker *worker, RenderTexture *texture, RenderTextureView *textureView);
        std::unique_ptr<FramebufferRendererDescriptorCommonSet> descCommonSet;
        std::unique_ptr<FramebufferRendererDescriptorTextureSet> descTextureSet;
        std::unique_ptr<RenderTexture> dummyColorTarget;
        std::unique_ptr<RenderTexture> dummyDepthTarget;
        std::unique_ptr<RenderTextureView> dummyColorTargetView;
        std::unique_ptr<RenderTextureView> dummyDepthTargetView;
        bool dummyColorTargetTransitioned = false;
        bool dummyDepthTargetTransitioned = false;
        std::vector<uint32_t> descriptorTextureVersions;
        uint32_t descriptorTextureGlobalVersion = 0;
        bool descriptorTextureReplacementMapEnabled = false;
        std::unique_ptr<RSPSmoothNormalDescriptorSet> smoothDescSet;
        std::unique_ptr<RSPVertexTestZDescriptorSet> vertexTestZSet;
        interop::FrameParams frameParams;
        const ShaderLibrary *shaderLibrary = nullptr;

#   if RT_ENABLED
        const RenderTexture *blueNoiseTexture = nullptr;
        const RaytracingState *rtState = nullptr;
        const RenderPipelineLayout *rtPipelineLayout = nullptr;
        std::unique_ptr<RaytracingResources> rtResources;
        bool rtSupport = false;
#   endif

        struct Framebuffer {
            std::unique_ptr<RenderBuffer> paramsBuffer;
            std::unique_ptr<FramebufferRendererDescriptorFramebufferSet> descRealFbSet;
            std::unique_ptr<FramebufferRendererDescriptorFramebufferSet> descDummyFbSet;
            std::set<RenderTarget *> transitionRenderTargetSet;
            RenderTargetDrawCall renderTargetDrawCall;
            RenderViewport viewport;
        };

        std::vector<Framebuffer> framebufferVector;
        std::vector<BufferUploader *> pendingUploaders;
        uint32_t framebufferCount = 0;

        struct DrawParams {
            RenderWorker *worker;
            RenderFramebufferStorage *fbStorage;
            const Workload *curWorkload;
            uint32_t fbPairIndex;
            uint32_t fbWidth;
            uint32_t fbHeight;
            uint32_t targetWidth;
            uint32_t targetHeight;
            RasterShaderCache *rasterShaderCache;
            hlslpp::float2 resolutionScale;
            float aspectRatioSource;
            float aspectRatioTarget;
            float extAspectPercentage;
            float horizontalMisalignment;
            PresetScene presetScene;
            bool rtEnabled;
            uint64_t submissionFrame;
            float deltaTimeMs;
            bool ubershadersOnly;
            bool postBlendNoise;
            bool postBlendNoiseNegative;
            uint32_t maxGameCall;
        };

        FramebufferRenderer(RenderWorker *worker, bool rtSupport, UserConfiguration::GraphicsAPI graphicsAPI, const ShaderLibrary *shaderLibrary);
        ~FramebufferRenderer();
        void resetFramebuffers(RenderWorker *worker, bool ubershadersVisible, float ditherNoiseStrength, const RenderMultisampling &multisampling);
        void updateTextureCache(TextureCache *textureCache);
        void createGPUTiles(const DrawCallTile *callTiles, uint32_t callTileCount, interop::GPUTile *dstGPUTiles, const FramebufferManager *fbManager, TextureCache *textureCache, uint64_t submissionFrame);
        uint32_t getDestinationIndex();
        uint32_t getTextureIndex(RenderTarget *renderTarget);
        uint32_t getTextureIndex(const FramebufferManager::TileCopy &tileCopy);
        void updateMultisampling();
        void updateShaderDescriptorSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool raytracingEnabled);
        void updateRSPSmoothNormalSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers);
        void updateRSPVertexTestZSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers);
        void updateShaderViews(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool raytracingEnabled);
        void submitRSPSmoothNormalCompute(RenderWorker *worker, const OutputBuffers *outputBuffers);
        bool submitDepthAccess(RenderWorker *worker, RenderFramebufferStorage *fbStorage, bool readOnly, bool &depthState);
        void submitRasterScene(RenderWorker *worker, const Framebuffer &framebuffer, RenderFramebufferStorage *fbStorage, const RasterScene &rasterScene, bool &depthState);
        void addFramebuffer(const DrawParams &p);
        void endFramebuffers(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool rtEnabled);
        void setJfgLights(const std::vector<interop::PointLight> &lights, const std::vector<interop::PointLight> &points,
            const std::vector<interop::JfgObjectLight> &objects, float curFrameWeight); // JFG PORT: before endFramebuffers
        void recordSetup(RenderWorker *worker, std::vector<BufferUploader *> bufferUploaders, RSPProcessor *rspProcessor, VertexProcessor *vertexProcessor, const OutputBuffers *outputBuffers, bool rtEnabled);
        void recordFramebuffer(RenderWorker *worker, uint32_t framebufferIndex);
        void waitForUploaders();
        void advanceFrame(bool rtEnabled);

#   if RT_ENABLED
        void resetRaytracing(RaytracingShaderCache *rtShaderCache, const RenderTexture *blueNoiseTexture);
        void updateRaytracingScene(RenderWorker *worker, const RaytracingScene &rtScene);
        void submitRaytracingScene(RenderWorker *worker, RenderTarget *colorTarget, const RaytracingScene &rtScene);
        void setRaytracingConfig(const RaytracingConfiguration &rtConfig, bool resolutionChanged);
#   endif
    };
};