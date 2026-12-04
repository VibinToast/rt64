//
// RT64
//

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "rt64_present_queue.h"

#include "common/rt64_thread.h"
#include "rhi/rt64_render_hooks.h"

#include "rt64_workload_queue.h"

// JFG PORT: number of frames handed to the swap chain, read by the "Show FPS" display (src/jfg/jfg_frame_rate.cpp).
std::atomic<uint32_t> rt64_jfg_present_count{ 0 };

// JFG PORT: the frame being presented, for the render hook (src/jfg/jfg_cpu_layer.cpp draws the game's CPU-drawn reticles
// on every presented frame). Written by the present thread right before the hook runs, on the same thread.
struct RT64JfgPresentInfo {
    uint32_t fbAddress;  // the framebuffer the VI shows (the game frame this present belongs to)
    float weight;        // how far from the game frame before it to this one: (i + 1) / frames presented, 1 without in-between frames
    float viewX, viewY, viewWidth, viewHeight; // where the framebuffer lands in the window, in pixels
    uint32_t fbWidth, fbHeight; // 0 when nothing is shown
    float frameWeight;   // the weight RT64 rendered this frame with (between the game frame before and this one)
};
RT64JfgPresentInfo rt64_jfg_present_info{};

namespace RT64 {
    // PresentQueue

    PresentQueue::PresentQueue() {
        reset();
    }

    PresentQueue::~PresentQueue() {
        presentThreadRunning = false;
        cursorCondition.notify_all();

        if (presentThread != nullptr) {
            presentThread->join();
            delete presentThread;
        }

        presentIdCondition.notify_all();
    }

    void PresentQueue::reset() {
        threadCursor = 0;
        writeCursor = 0;
        barrierCursor = 0;
        presentId = 0;
    }

    void PresentQueue::advanceToNextPresent() {
        int nextWriteCursor = (writeCursor + 1) % presents.size();

        // Stall the thread until the barrier is lifted if we're trying to write on a present being used by the GPU.
        bool waitForBarrier;
        do {
            const std::scoped_lock lock(cursorMutex);
            waitForBarrier = (nextWriteCursor == barrierCursor);
        } while (waitForBarrier);

        // Modify the cursor and notify anything waiting on the queue.
        {
            const std::scoped_lock lock(cursorMutex);
            writeCursor = nextWriteCursor;
        }

        cursorCondition.notify_all();
    }

    void PresentQueue::repeatLastPresent() {
        {
            const std::scoped_lock lock(cursorMutex);
            threadCursor = previousWriteCursor();
        }

        cursorCondition.notify_all();
    }

    uint32_t PresentQueue::previousWriteCursor() const {
        if (writeCursor > 0) {
            return writeCursor - 1;
        }
        else {
            return uint32_t(presents.size()) - 1;
        }
    }

    void PresentQueue::waitForIdle() {
        std::unique_lock<std::mutex> threadLock(threadMutex);
    }

    void PresentQueue::waitForPresentId(uint64_t waitId) {
        std::unique_lock<std::mutex> presentLock(presentIdMutex);
        presentIdCondition.wait(presentLock, [&]() {
            return (waitId <= presentId) || !presentThreadRunning;
        });
    }

    void PresentQueue::setup(const External &ext) {
        this->ext = ext;

        viRenderer = std::make_unique<VIRenderer>();

        presentThreadRunning = true;
        presentThread = new std::thread(&PresentQueue::threadLoop, this);
    }

    void PresentQueue::threadPresent(const Present &present, bool &swapChainValid) {
        FramebufferManager &fbManager = ext.sharedResources->framebufferManager;
        RenderTargetManager &targetManager = ext.sharedResources->renderTargetManager;
        const bool usingMSAA = (targetManager.multisampling.sampleCount > 1);
        hlslpp::float2 resolutionScale;
        EnhancementConfiguration::Presentation::Mode presentationMode;
        bool removeBlackBorders;
        UserConfiguration::RefreshRate refreshRate;
        UserConfiguration::Filtering filtering;
        uint32_t viOriginalRate;
        uint32_t targetRate;
        {
            std::scoped_lock<std::mutex> configurationLock(ext.sharedResources->configurationMutex);
            resolutionScale = ext.sharedResources->resolutionScale;
            presentationMode = ext.sharedResources->enhancementConfig.presentation.mode;
            removeBlackBorders = ext.sharedResources->enhancementConfig.presentation.removeBlackBorders;
            refreshRate = ext.sharedResources->userConfig.refreshRate;
            filtering = ext.sharedResources->userConfig.filtering;
            viOriginalRate = ext.sharedResources->viOriginalRate;
            targetRate = ext.sharedResources->targetRate;
        }

        RenderTarget *colorTarget = nullptr;
        int32_t framesToPresent = 1;
        bool lockedWorkloadMutex = false;
        InterpolatedFrameCounters &frameCounters = ext.sharedResources->interpolatedFrames[ext.sharedResources->interpolatedFramesIndex];

        // TODO: There's a possible race condition interactions that can happen while the workload
        // queue is rendering extra frames and the present event is processed while it's generating
        // interpolated frames. When the framebuffer manager or the render target manager maps are
        // modified while the present queue is retrieving the framebuffer or the target. These can
        // likely be solved by locking the access to the managers during modification.
        
        // Perform any external write operations indicated by the event.
        if (!present.fbOperations.empty()) {
            const std::scoped_lock lock(screenFbChangePoolMutex);
            {
                RenderWorkerExecution workerExecution(ext.presentGraphicsWorker);
                fbManager.performOperations(ext.presentGraphicsWorker, &screenFbChangePool, nullptr, ext.shaderLibrary, nullptr,
                    present.fbOperations, targetManager, resolutionScale, 0, 0, nullptr);
            }
        }

        // Present the VI specified by the event.
        // Attempt to find the matching framebuffer for the VI based on the origin address.
        // If that fails, we look at the shared storage.
        const bool viVisible = present.screenVI.visible();
        hlslpp::uint2 fbSize = viVisible ? present.screenVI.fbSize() : hlslpp::uint2();
        if (viVisible && (fbSize.x > 0) && (fbSize.y > 0)) {
            Framebuffer *viFb = nullptr;
            if (!viewRDRAM) {
                viFb = fbManager.find(present.screenVI.fbAddress());
            }

            Framebuffer *presentFb = viFb;
            
            // Show the framebuffer the debugger has requested instead.
            if (present.debuggerFramebuffer.view) {
                Framebuffer *candidateFb = fbManager.find(present.debuggerFramebuffer.address);
                if (candidateFb != nullptr) {
                    presentFb = candidateFb;
                }
            }
            
            if ((presentFb != nullptr) && (viFb != nullptr)) {
                for (uint32_t colorAddress : ext.sharedResources->colorImageAddressVector) {
                    Framebuffer *colorFb = fbManager.find(colorAddress);
                    if (colorFb == nullptr) {
                        continue;
                    }

                    // Always default to interpolation being disabled for all modified framebuffers.
                    colorFb->interpolationEnabled = false;
                    
                    // When the skip buffering option is on, we check the video history to find if any of the framebuffers that
                    // were drawn in this frame have been previously used for presentation. This is ignored when the debugger
                    // has forced viewing a particular framebuffer.
                    if (!present.debuggerFramebuffer.view && (presentationMode == EnhancementConfiguration::Presentation::Mode::SkipBuffering)) {
                        for (size_t h = 0; h < viHistory.history.size(); h++) {
                            const VIHistory::Present &entry = viHistory.history[h];
                            if ((colorFb->addressStart == entry.vi.fbAddress()) && (colorFb->width == entry.fbWidth) && (colorFb->siz == entry.vi.fbSiz()) && entry.vi.compatibleWith(present.screenVI)) {
                                presentFb = colorFb;
                                break;
                            }
                        }
                    }

                    // Present early (or games that behave like it) will make it so that the presented image is a color image
                    // that the workload modified. We run a basic check to see if that holds true to indicate it was presented
                    // so interpolation is possible.
                    if (colorFb == presentFb) {
                        presentFb->interpolationEnabled = true;
                        break;
                    }
                }

                if (presentFb->interpolationEnabled) {
                    framesToPresent = frameCounters.count;
                }
                else {
                    lockedWorkloadMutex = true;
                    ext.sharedResources->workloadMutex.lock();
                }

                RenderTargetKey colorTargetKey(presentFb->addressStart, presentFb->width, presentFb->siz, Framebuffer::Type::Color);
                colorTarget = &targetManager.get(colorTargetKey, true);
                RenderTarget::jfgPresentBegin(colorTarget); // JFG PORT: until this frame is drawn (see jfgPresentBegin)
                if (!colorTarget->isEmpty()) {
                    // If a depth framebuffer is about to be shown, convert it to color.
                    if (presentFb->isLastWriteDifferent(Framebuffer::Type::Color)) {
                        RenderTargetKey otherColorTargetKey(presentFb->addressStart, presentFb->width, presentFb->siz, presentFb->lastWriteType);
                        RenderTarget &otherColorTarget = targetManager.get(otherColorTargetKey, true);
                        if (!otherColorTarget.isEmpty()) {
                            const FixedRect &r = presentFb->lastWriteRect;
                            RenderWorkerExecution workerExecution(ext.presentGraphicsWorker);
                            colorTarget->copyFromTarget(ext.presentGraphicsWorker, &otherColorTarget, r.left(false), r.top(false), r.width(false, true), r.height(false, true), ext.shaderLibrary);
                        }
                    }
                }
                else {
                    colorTarget = nullptr;
                }

                if (!present.paused && (viHistory.top().vi != present.screenVI)) {
                    viHistory.pushVI(present.screenVI, viFb->width);
                }
            }
            else {
                uint32_t fbAddress = present.screenVI.fbAddress();

                // Use a scratch framebuffer to upload the RAM to the render target.
                scratchFb.addressStart = fbAddress;
                scratchFb.width = fbSize.x;
                scratchFb.height = fbSize.y;
                scratchFb.siz = present.screenVI.fbSiz();

                lockedWorkloadMutex = true;
                ext.sharedResources->workloadMutex.lock();

                RenderTargetKey colorTargetKey(fbAddress, scratchFb.width, scratchFb.siz, Framebuffer::Type::Color);
                colorTarget = &targetManager.get(colorTargetKey, true);
                RenderTarget::jfgPresentBegin(colorTarget); // JFG PORT: until this frame is drawn (see jfgPresentBegin)
                colorTarget->resize(ext.presentGraphicsWorker, scratchFb.width, scratchFb.height);
                colorTarget->resolutionScale = { 1.0f, 1.0f };
                colorTarget->downsampleMultiplier = 1;

                scratchFb.nativeTarget.resetBufferHistory();

                {
                    RenderWorkerExecution workerExecution(ext.presentGraphicsWorker);
                    colorTarget->clearColorTarget(ext.presentGraphicsWorker);
                    FramebufferChange *colorFbChange = scratchFb.readChangeFromBytes(ext.presentGraphicsWorker, scratchFbChangePool, Framebuffer::Type::Color,
                        G_IM_FMT_RGBA, present.storage.data(), 0, scratchFb.height, ext.shaderLibrary);

                    if (colorFbChange != nullptr) {
                        colorTarget->copyFromChanges(ext.presentGraphicsWorker, *colorFbChange, scratchFb.width, scratchFb.height, 0, ext.shaderLibrary);
                    }
                }

                scratchFbChangePool.reset();

                if (!present.paused && (viHistory.top().vi != present.screenVI)) {
                    viHistory.pushVI(present.screenVI, fbSize.x);
                }
            }
        }

        // JFG PORT: HDR output's two textures, at the swap chain's size.
        const bool jfgHdr = ext.swapChain->isHdr();
        if (jfgHdr && ((hdrSceneTexture == nullptr) || (hdrWidth != ext.swapChain->getWidth()) || (hdrHeight != ext.swapChain->getHeight()))) {
            hdrWidth = ext.swapChain->getWidth();
            hdrHeight = ext.swapChain->getHeight();
            hdrSceneFramebuffer.reset();
            hdrUiFramebuffer.reset();
            hdrSceneTexture = ext.device->createTexture(RenderTextureDesc::ColorTarget(hdrWidth, hdrHeight, RenderFormat::R16G16B16A16_FLOAT));
            hdrSceneTexture->setName("JFG HDR Picture");
            hdrUiTexture = ext.device->createTexture(RenderTextureDesc::ColorTarget(hdrWidth, hdrHeight, RenderFormat::B8G8R8A8_UNORM));
            hdrUiTexture->setName("JFG HDR UI");
            const RenderTexture *sceneTexture = hdrSceneTexture.get();
            hdrSceneFramebuffer = ext.device->createFramebuffer(RenderFramebufferDesc(&sceneTexture, 1));
            const RenderTexture *uiTexture = hdrUiTexture.get();
            hdrUiFramebuffer = ext.device->createFramebuffer(RenderFramebufferDesc(&uiTexture, 1));
            if (hdrDescriptorSet == nullptr) {
                hdrDescriptorSet = std::make_unique<HdrPresentDescriptorSet>(ext.device);
            }

            hdrDescriptorSet->setTexture(hdrDescriptorSet->gScene, hdrSceneTexture.get(), RenderTextureLayout::SHADER_READ);
            hdrDescriptorSet->setTexture(hdrDescriptorSet->gUi, hdrUiTexture.get(), RenderTextureLayout::SHADER_READ);
        }

        // Create the framebuffers if necessary.
        if (swapChainFramebuffers.empty()) {
            uint32_t textureCount = ext.swapChain->getTextureCount();
            swapChainFramebuffers.resize(textureCount);
            for (uint32_t i = 0; i < textureCount; i++) {
                const RenderTexture *swapChainTexture = ext.swapChain->getTexture(i);
                swapChainFramebuffers[i] = ext.device->createFramebuffer(RenderFramebufferDesc(&swapChainTexture, 1));
            }
        }
        
        for (int32_t i = 0; i < framesToPresent; i++) {
            uint32_t frameCountersNextPresented = 0;
            if ((framesToPresent > 1) && (usingMSAA || (i > 0))) {
                // JFG PORT: the target before is no longer drawn from; the workload queue may need it to make this one.
                RenderTarget::jfgPresentEnd();

                // Stall until the interpolated color target is available.
                const uint32_t targetIndex = usingMSAA ? i : (i - 1);
                std::unique_lock<std::mutex> interpolatedLock(ext.sharedResources->interpolatedMutex);
                ext.sharedResources->interpolatedCondition.wait(interpolatedLock, [&]() {
                    return (frameCounters.available > targetIndex) || ((frameCounters.available == targetIndex) && frameCounters.skipped);
                });

                // Do not present any more frames after this one after reaching the last available frame if the workload was skipped.
                if ((frameCounters.available == targetIndex) && frameCounters.skipped) {
                    framesToPresent = std::min(int(frameCounters.available), i + 1);
                    frameCountersNextPresented = frameCounters.count;
                }
                else {
                    frameCountersNextPresented = frameCounters.presented + 1;
                }

                // JFG PORT: marked as drawn from while the lock is held, so it can't be released in between (jfgPresentBegin);
                // the list is emptied when the screen size changes.
                const auto &interpolatedTargets = ext.sharedResources->interpolatedColorTargets;
                if ((i < framesToPresent) && (targetIndex < interpolatedTargets.size())) {
                    colorTarget = interpolatedTargets[targetIndex].get();
                    RenderTarget::jfgPresentBegin(colorTarget);
                }
                else {
                    colorTarget = nullptr;
                }
            }
            else if (framesToPresent == 1) {
                frameCountersNextPresented = frameCounters.count;
            }

            uint32_t swapChainIndex = 0;
            const bool presentFrame = (i < framesToPresent) && swapChainValid;
            if (presentFrame) {
                swapChainValid = ext.swapChain->acquireTexture(acquiredSemaphore.get(), &swapChainIndex);
            }

            if (presentFrame && swapChainValid) {
                // Draw the framebuffer with the VI renderer.
                RenderTexture *swapChainTexture = ext.swapChain->getTexture(swapChainIndex);
                RenderFramebuffer *swapChainFramebuffer = swapChainFramebuffers[swapChainIndex].get();
                RenderCommandList *commandList = ext.presentGraphicsWorker->commandList.get();
                commandList->begin();
                commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(swapChainTexture, RenderTextureLayout::COLOR_WRITE));
                
                VIRenderer::RenderParams renderParams;
                if (colorTarget != nullptr) {
                    renderParams.device = ext.device;
                    renderParams.commandList = commandList;
                    renderParams.swapChain = ext.swapChain;
                    renderParams.shaderLibrary = ext.shaderLibrary;
                    renderParams.textureFormat = colorTarget->format;
                    renderParams.resolutionScale = colorTarget->resolutionScale;
                    renderParams.downsamplingScale = 1;
                    renderParams.filtering = filtering;
                    renderParams.vi = &present.screenVI;
                    renderParams.removeBlackBorders = removeBlackBorders;

                    const bool useDownsampling = (colorTarget->downsampleMultiplier > 1);
                    if (useDownsampling) {
                        colorTarget->downsampleTarget(ext.presentGraphicsWorker, ext.shaderLibrary);
                        renderParams.texture = colorTarget->downsampledTexture.get();
                        renderParams.textureWidth = colorTarget->width / colorTarget->downsampleMultiplier;
                        renderParams.textureHeight = colorTarget->height / colorTarget->downsampleMultiplier;
                        renderParams.downsamplingScale = colorTarget->downsampleMultiplier;
                    }
                    else {
                        colorTarget->resolveTarget(ext.presentGraphicsWorker, ext.shaderLibrary);
                        renderParams.texture = colorTarget->getResolvedTexture();
                        renderParams.textureWidth = colorTarget->width;
                        renderParams.textureHeight = colorTarget->height;
                    }
                }
                
                // JFG PORT: with HDR output the picture goes to a float texture first (see hdrSceneTexture).
                if (jfgHdr) {
                    commandList->barriers(RenderBarrierStage::GRAPHICS, {
                        RenderTextureBarrier(hdrSceneTexture.get(), RenderTextureLayout::COLOR_WRITE),
                        RenderTextureBarrier(hdrUiTexture.get(), RenderTextureLayout::COLOR_WRITE)
                    });
                }

                commandList->setFramebuffer(jfgHdr ? hdrSceneFramebuffer.get() : swapChainFramebuffer);
                commandList->clearColor();

                if (renderParams.texture != nullptr) {
                    commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(renderParams.texture, RenderTextureLayout::SHADER_READ));
                    viRenderer->render(renderParams);
                }

                // JFG PORT: see rt64_jfg_present_info.
                rt64_jfg_present_info.fbWidth = 0;
                if (renderParams.texture != nullptr) {
                    RenderViewport viewport;
                    RenderRect scissor;
                    VIRenderer::getViewportAndScissor(renderParams.swapChain, *renderParams.vi, renderParams.resolutionScale, renderParams.downsamplingScale,
                        renderParams.removeBlackBorders, viewport, scissor);
                    const hlslpp::uint2 viFbSize = renderParams.vi->fbSize();
                    rt64_jfg_present_info.fbAddress = renderParams.vi->fbAddress();
                    rt64_jfg_present_info.weight = (framesToPresent > 1) ? float(i + 1) / float(framesToPresent) : 1.0f;
                    rt64_jfg_present_info.viewX = viewport.x;
                    rt64_jfg_present_info.viewY = viewport.y;
                    rt64_jfg_present_info.viewWidth = viewport.width;
                    rt64_jfg_present_info.viewHeight = viewport.height;
                    rt64_jfg_present_info.fbWidth = uint32_t(viFbSize.x);
                    rt64_jfg_present_info.fbHeight = uint32_t(viFbSize.y);
                    rt64_jfg_present_info.frameWeight = ((framesToPresent > 1) && (i < 16)) ? frameCounters.jfgWeights[i] : 1.0f;
                }

                // JFG PORT: with HDR output the UI (the hook's and the inspector's) is drawn over transparent black on its own.
                RenderFramebuffer *uiFramebuffer = swapChainFramebuffer;
                if (jfgHdr) {
                    uiFramebuffer = hdrUiFramebuffer.get();
                    commandList->setFramebuffer(uiFramebuffer);
                    commandList->clearColor(0, RenderColor(0.0f, 0.0f, 0.0f, 0.0f));
                }

                RenderHookDraw *drawHook = GetRenderHookDraw();
                if (drawHook != nullptr) {
                    drawHook(commandList, uiFramebuffer);
                }

                {
                    const std::scoped_lock lock(inspectorMutex);
                    if (inspector != nullptr) {
                        inspector->draw(commandList);
                    }

                    // JFG PORT: the picture and the UI onto the scRGB swap chain (HdrPresentPS.hlsl).
                    if (jfgHdr) {
                        commandList->barriers(RenderBarrierStage::GRAPHICS, {
                            RenderTextureBarrier(hdrSceneTexture.get(), RenderTextureLayout::SHADER_READ),
                            RenderTextureBarrier(hdrUiTexture.get(), RenderTextureLayout::SHADER_READ)
                        });

                        static const char *const paperWhiteEnv = std::getenv("JFG_HDR_PAPER_WHITE"); // for testing, over the option
                        const float hdrConstants[4] = {
                            std::clamp((paperWhiteEnv != nullptr) ? float(std::atof(paperWhiteEnv)) : rt64_jfg_hdr_paper_white.load(std::memory_order_relaxed), 80.0f, 1000.0f),
                            std::clamp(rt64_jfg_hdr_peak.load(std::memory_order_relaxed), 80.0f, 10000.0f), 0.0f, 0.0f
                        };

                        commandList->setFramebuffer(swapChainFramebuffer);
                        commandList->setPipeline(ext.shaderLibrary->hdrPresent.pipeline.get());
                        commandList->setGraphicsPipelineLayout(ext.shaderLibrary->hdrPresent.pipelineLayout.get());
                        commandList->setGraphicsDescriptorSet(hdrDescriptorSet->get(), 0);
                        commandList->setViewports(RenderViewport(0.0f, 0.0f, float(hdrWidth), float(hdrHeight)));
                        commandList->setScissors(RenderRect(0, 0, int32_t(hdrWidth), int32_t(hdrHeight)));
                        commandList->setGraphicsPushConstants(0, hdrConstants);
                        commandList->drawInstanced(3, 1, 0, 0);
                    }
                    
                    commandList->barriers(RenderBarrierStage::NONE, RenderTextureBarrier(swapChainTexture, RenderTextureLayout::PRESENT));
                    commandList->end();
                    const RenderCommandList *commandList = ext.presentGraphicsWorker->commandList.get();
                    RenderCommandSemaphore *waitSemaphore = acquiredSemaphore.get();
                    RenderCommandSemaphore *signalSemaphore = drawSemaphores[swapChainIndex].get();
                    ext.presentGraphicsWorker->commandQueue->executeCommandLists(&commandList, 1, &waitSemaphore, 1, &signalSemaphore, 1, ext.presentGraphicsWorker->commandFence.get());
                    ext.presentGraphicsWorker->wait();
                }
            }

            RenderTarget::jfgPresentEnd(); // JFG PORT: see jfgPresentBegin

            if (lockedWorkloadMutex) {
                ext.sharedResources->workloadMutex.unlock();
                lockedWorkloadMutex = false;
            }
            
            if (frameCountersNextPresented > 0) {
                {
                    std::unique_lock<std::mutex> interpolatedLock(ext.sharedResources->interpolatedMutex);
                    frameCounters.presented = frameCountersNextPresented;
                }

                ext.sharedResources->interpolatedCondition.notify_all();
            }

            // As soon as we're done with the first render target, we notify the workload queue it can proceed.
            if (i == 0) {
                notifyPresentId(present);
            }

            if (presentFrame && swapChainValid) {
                // Wait until the approximate time the next present should be at the current intended rate.
                if ((presentTimestamp != Timestamp()) && (targetRate > 0) && (targetRate > viOriginalRate)) {
                    Timer::preciseSleepUntil(presentTimestamp + std::chrono::nanoseconds(1'000'000'000 / targetRate));
                }

                if (presentWaitEnabled) {
                    ext.swapChain->wait();
                }

                RenderCommandSemaphore *waitSemaphore = drawSemaphores[swapChainIndex].get();
                presentTimestamp = Timer::current();
                swapChainValid = ext.swapChain->present(swapChainIndex, &waitSemaphore, 1);
                rt64_jfg_present_count.fetch_add(1, std::memory_order_relaxed); // JFG PORT: for the port's FPS display
                {
                    // JFG PORT: debug aid. RT64_INTERP_TRACE=1 logs every gap of more than 50 ms between two presents.
                    static const bool hitchTrace = std::getenv("RT64_INTERP_TRACE") != nullptr;
                    static std::chrono::steady_clock::time_point lastPresent;
                    const auto now = std::chrono::steady_clock::now();
                    const double gapMs = std::chrono::duration<double, std::milli>(now - lastPresent).count();
                    static uint32_t gaps[5] = {}, presents = 0;
                    if (hitchTrace && (lastPresent != std::chrono::steady_clock::time_point{})) {
                        gaps[(gapMs < 6.0) ? 0 : (gapMs < 11.0) ? 1 : (gapMs < 14.0) ? 2 : (gapMs < 20.0) ? 3 : 4]++;
                        if ((++presents % 240) == 0) {
                            fprintf(stderr, "[PRESENT] gaps: <6 ms %u, 6-11 %u, 11-14 %u, 14-20 %u, >20 %u\n", gaps[0], gaps[1], gaps[2], gaps[3], gaps[4]);
                            for (uint32_t &g : gaps) g = 0;
                        }
                    }

                    if (hitchTrace && (lastPresent != std::chrono::steady_clock::time_point{}) && (gapMs > 50.0)) {
                        fprintf(stderr, "[HITCH] %.0f ms between presents\n", gapMs);
                    }

                    lastPresent = now;
                }
                presentProfiler.logAndRestart();
            }
        }
    }

    void PresentQueue::skipInterpolation() {
        {
            std::unique_lock<std::mutex> interpolatedLock(ext.sharedResources->interpolatedMutex);
            InterpolatedFrameCounters &frameCounters = ext.sharedResources->interpolatedFrames[ext.sharedResources->interpolatedFramesIndex];
            frameCounters.presented = frameCounters.count;
        }

        ext.sharedResources->interpolatedCondition.notify_all();
    }

    void PresentQueue::notifyPresentId(const Present &present) {
        {
            std::scoped_lock<std::mutex> cursorLock(presentIdMutex);
            presentId = present.presentId;
        }

        presentIdCondition.notify_all();
    }
    
    void PresentQueue::threadAdvanceBarrier() {
        std::scoped_lock<std::mutex> cursorLock(cursorMutex);
        barrierCursor = (barrierCursor + 1) % presents.size();
    }

    void PresentQueue::threadLoop() {
        Thread::setCurrentThreadName("RT64 Present");

        // Create the semaphore the acquire method will use.
        acquiredSemaphore = ext.device->createCommandSemaphore();

        // Create as many semaphores to signal as textures there are.
        while (drawSemaphores.size() < ext.swapChain->getTextureCount()) {
            drawSemaphores.emplace_back(ext.device->createCommandSemaphore());
        }

        // Since the swap chain might not need a resize right away, detect present wait.
        presentWaitEnabled = ext.device->getCapabilities().presentWait;

        int processCursor = -1;
        bool skipPresent = false;
        uint32_t displayTimingRate = UINT32_MAX;
        const bool displayTiming = ext.device->getCapabilities().displayTiming;
        bool swapChainValid = !ext.swapChain->needsResize();
        while (presentThreadRunning) {
            {
                std::unique_lock<std::mutex> cursorLock(cursorMutex);
                cursorCondition.wait(cursorLock, [&]() {
                    return (writeCursor != threadCursor) || !presentThreadRunning;
                });

                if (presentThreadRunning) {
                    processCursor = threadCursor;
                    threadCursor = (threadCursor + 1) % presents.size();
                    skipPresent = (writeCursor != threadCursor);
                }
            }

            if (processCursor >= 0) {
                std::unique_lock<std::mutex> threadLock(threadMutex);
                const bool needsResize = ext.swapChain->needsResize() || !swapChainValid;
                if (needsResize) {
                    ext.presentGraphicsWorker->commandList->begin();
                    ext.presentGraphicsWorker->commandList->end();
                    ext.presentGraphicsWorker->execute();
                    ext.presentGraphicsWorker->wait();
                    swapChainValid = ext.swapChain->resize();
                    swapChainFramebuffers.clear();

                    if (swapChainValid) {
                        ext.sharedResources->setSwapChainSize(ext.swapChain->getWidth(), ext.swapChain->getHeight());
                        
                        // Texture count could've changed after resize, so new semaphores are needed.
                        while (drawSemaphores.size() < ext.swapChain->getTextureCount()) {
                            drawSemaphores.emplace_back(ext.device->createCommandSemaphore());
                        }
                    }
                }

                if (needsResize || ext.appWindow->detectWindowMoved()) {
                    ext.appWindow->detectRefreshRate();
                    ext.sharedResources->setSwapChainRate(std::min(ext.appWindow->getRefreshRate(), displayTimingRate));
                }

                if (displayTiming) {
                    uint32_t newDisplayTimingRate = ext.swapChain->getRefreshRate();
                    if (newDisplayTimingRate == 0) {
                        newDisplayTimingRate = UINT32_MAX;
                    }

                    if (newDisplayTimingRate != displayTimingRate) {
                        ext.sharedResources->setSwapChainRate(std::min(ext.appWindow->getRefreshRate(), newDisplayTimingRate));
                        displayTimingRate = newDisplayTimingRate;
                    }
                }

                skipPresent = skipPresent || ext.swapChain->isEmpty();

                Present &present = presents[processCursor];
                ext.workloadQueue->waitForWorkloadId(present.workloadId, true); // JFG PORT: see jfgPresentBlocked

                if (!presentThreadRunning) {
                    continue;
                }

                if (skipPresent) {
                    skipInterpolation();
                    notifyPresentId(present);
                }
                else {
                    threadPresent(present, swapChainValid);
                }

                if (!present.paused) {
                    if (!present.fbOperations.empty()) {
                        const std::scoped_lock lock(screenFbChangePoolMutex);
                        screenFbChangePool.release(present.fbOperations.front().writeChanges.id);
                        present.fbOperations.clear();
                    }

                    threadAdvanceBarrier();
                }

                processCursor = -1;
            }
        }

        // Transition the active swap chain render target out of the present state to avoid live references to the resource.
        uint32_t swapChainIndex = 0;
        if (!ext.swapChain->isEmpty() && ext.swapChain->acquireTexture(acquiredSemaphore.get(), &swapChainIndex)) {
            RenderTexture *swapChainTexture = ext.swapChain->getTexture(swapChainIndex);
            ext.presentGraphicsWorker->commandList->begin();
            ext.presentGraphicsWorker->commandList->barriers(RenderBarrierStage::NONE, RenderTextureBarrier(swapChainTexture, RenderTextureLayout::COLOR_WRITE));
            ext.presentGraphicsWorker->commandList->end();

            const RenderCommandList *commandList = ext.presentGraphicsWorker->commandList.get();
            RenderCommandSemaphore *waitSemaphore = acquiredSemaphore.get();
            ext.presentGraphicsWorker->commandQueue->executeCommandLists(&commandList, 1, &waitSemaphore, 1, nullptr, 0, ext.presentGraphicsWorker->commandFence.get());
            ext.presentGraphicsWorker->wait();
        }
    }
};
