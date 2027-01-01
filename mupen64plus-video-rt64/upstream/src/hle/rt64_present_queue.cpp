//
// RT64
//

#include "rt64_present_queue.h"

#include "common/rt64_thread.h"
#include "rhi/rt64_render_hooks.h"

#include "rt64_workload_queue.h"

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
        lastPresentedWorkloadId = 0;
    }

    void PresentQueue::advanceToNextPresent() {
        int nextWriteCursor = (writeCursor + 1) % presents.size();

        // Stall the thread until the barrier is lifted if we're trying to write on a present being used by the GPU.
        {
            std::unique_lock<std::mutex> lock(cursorMutex);
            cursorCondition.wait(lock, [&]() {
                return (nextWriteCursor != barrierCursor) || !presentThreadRunning;
            });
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
        int presentFit;
        UserConfiguration::RefreshRate refreshRate;
        UserConfiguration::Filtering filtering;
        uint32_t viOriginalRate;
        uint32_t targetRate;
        {
            std::scoped_lock<std::mutex> configurationLock(ext.sharedResources->configurationMutex);
            resolutionScale = ext.sharedResources->resolutionScale;
            presentationMode = ext.sharedResources->enhancementConfig.presentation.mode;
            removeBlackBorders = ext.sharedResources->enhancementConfig.presentation.removeBlackBorders;
            presentFit = ext.sharedResources->enhancementConfig.presentation.presentFit;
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
        
        // [IJIM offline] Non-capture offline presents only need to keep
        // VI history and presentId in sync; skip all GPU blit/upload/readback
        // work so offline simulation runs at full speed between captures.
        if (ext.offline && !present.offlineCapture) {
            if (!present.fbOperations.empty()) {
                const std::scoped_lock lock(screenFbChangePoolMutex);
                RenderWorkerExecution workerExecution(ext.presentGraphicsWorker);
                fbManager.performOperations(ext.presentGraphicsWorker, &screenFbChangePool, nullptr, ext.shaderLibrary, nullptr,
                    present.fbOperations, targetManager, resolutionScale, 0, 0, nullptr);
            }
            const bool viVis = present.screenVI.visible();
            hlslpp::uint2 sz = viVis ? present.screenVI.fbSize() : hlslpp::uint2();
            if (viVis && (sz.x > 0) && (sz.y > 0) && !present.paused && (viHistory.top().vi != present.screenVI)) {
                viHistory.pushVI(present.screenVI, sz.x);
            }
            skipInterpolation();
            notifyPresentId(present);
            return;
        }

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
        // [IJIM fbPresent] Census latch (see patch header).
        static const bool ijimFbPresentTrace = (std::getenv("IJIM_FBPRESENT_TRACE") != nullptr);
        static uint64_t ijimFbPresentSeq = 0;
        const uint64_t ijimFbPresentThis = ++ijimFbPresentSeq;
        const bool viVisible = present.screenVI.visible();
        hlslpp::uint2 fbSize = viVisible ? present.screenVI.fbSize() : hlslpp::uint2();
        if (viVisible && (fbSize.x > 0) && (fbSize.y > 0)) {
            Framebuffer *viFb = nullptr;
            if (!viewRDRAM) {
                viFb = fbManager.find(present.screenVI.fbAddress());
            }

            Framebuffer *presentFb = viFb;

            // [IJIM fbPresent] Width-keyed presentation (see patch
            // header): find() is address-keyed only, so a DL
            // framebuffer created at a different width than the
            // live VI would be presented with mismatched
            // videoResolution/textureResolution. Treat width/siz
            // mismatch as not-found so the scratch path uploads
            // guest RAM at the live VI stride. Matching widths
            // keep the rendered path untouched.
            const bool ijimWidthMismatch = (viFb != nullptr) &&
                ((uint32_t(viFb->width) != uint32_t(fbSize.x)) || (viFb->siz != present.screenVI.fbSiz()));
            if (ijimFbPresentTrace) {
                const uint32_t ijimFbW = viFb ? uint32_t(viFb->width) : 0u;
                const uint32_t ijimFbH = viFb ? uint32_t(viFb->height) : 0u;
                const uint32_t ijimFbSiz = viFb ? uint32_t(viFb->siz) : 0u;
                const uint32_t ijimFbAddr = viFb ? uint32_t(viFb->addressStart) : 0u;
                fprintf(stderr, "[fbpresent] seq=%llu VI(origin=0x%x width=%u status=0x%x fbAddr=0x%x fbSize=%ux%u fbSiz=%u hReg=0x%x/0x%x vReg=0x%x/0x%x xT=0x%x yT=0x%x) foundFb=%s addr=0x%x w=%u h=%u siz=%u mismatch=%d branch=%s storage=%zu\n",
                    (unsigned long long)ijimFbPresentThis, uint32_t(present.screenVI.origin), uint32_t(present.screenVI.width),
                    uint32_t(present.screenVI.status.word), uint32_t(present.screenVI.fbAddress()), uint32_t(fbSize.x), uint32_t(fbSize.y),
                    uint32_t(present.screenVI.fbSiz()), uint32_t(present.screenVI.hRegion.word), uint32_t(present.screenVI.hRegion.word),
                    uint32_t(present.screenVI.vRegion.word), uint32_t(present.screenVI.vRegion.word),
                    uint32_t(present.screenVI.xTransform.word), uint32_t(present.screenVI.yTransform.word),
                    viFb ? "yes" : "no",
                    ijimFbAddr, ijimFbW, ijimFbH, ijimFbSiz, ijimWidthMismatch ? 1 : 0,
                    ijimWidthMismatch ? "scratch(width-mismatch)" : (viFb ? "rendered" : "scratch(no-fb)"),
                    present.storage.size());
                fflush(stderr);
            }
            if (ijimWidthMismatch) {
                viFb = nullptr;
                presentFb = nullptr;
            }
            
            // Show the framebuffer the debugger has requested instead.
            if (present.debuggerFramebuffer.view) {
                Framebuffer *candidateFb = fbManager.find(present.debuggerFramebuffer.address);
                if (candidateFb != nullptr) {
                    presentFb = candidateFb;
                }
            }
            
            if ((presentFb != nullptr) && (viFb != nullptr)) {
                bool viFbHasWriteChanges = false;
                thread_local std::vector<uint32_t> colorAddresses;
                {
                    std::scoped_lock<std::mutex> managerLock(ext.sharedResources->managerMutex);
                    viFbHasWriteChanges = (ext.sharedResources->writeChangesAddressSet.find(viFb->addressStart) != ext.sharedResources->writeChangesAddressSet.end());
                    colorAddresses = ext.sharedResources->colorImageAddressVector;
                }
                if (!viFbHasWriteChanges) {
                    for (const FramebufferOperation &op : present.fbOperations) {
                        if ((op.type == FramebufferOperation::Type::WriteChanges) && (op.writeChanges.address == viFb->addressStart)) {
                            viFbHasWriteChanges = true;
                            break;
                        }
                    }
                }

                for (uint32_t colorAddress : colorAddresses) {
                    Framebuffer *colorFb = fbManager.find(colorAddress);
                    if (colorFb == nullptr) {
                        continue;
                    }

                    // Always default to interpolation being disabled for all modified framebuffers.
                    colorFb->interpolationEnabled = false;
                    
                    // When the skip buffering option is on and frame interpolation is active (targetRate > 0),
                    // check the video history to find if any of the framebuffers drawn in this workload have
                    // been previously used for presentation. At original refresh rate (targetRate == 0),
                    // present viFb directly (Console order) so games whose VI_ORIGIN flip cadence fluctuates
                    // (e.g. 3-VI / 1-VI slips on triple-buffered games) never skip or duplicate frames.
                    // Also ignored when the debugger forces a framebuffer or when viFb just received CPU
                    // WriteChanges (e.g. Dr. Mario 64 falling pills composited onto the front buffer).
                    const bool allowSkipBuffering = (targetRate > 0) && (present.workloadId != lastPresentedWorkloadId);
                    if (!present.debuggerFramebuffer.view && !viFbHasWriteChanges && allowSkipBuffering && (presentationMode == EnhancementConfiguration::Presentation::Mode::SkipBuffering)) {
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
                        presentFb->interpolationEnabled = (targetRate > 0) && (present.workloadId != lastPresentedWorkloadId);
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
                // [IJIM fbPresent] Latest-rendered fallback (see patch
                // header): no DL framebuffer exists at the VI address
                // (find missed), so scratch-uploading guest RAM would
                // present whatever stale allocation previously occupied
                // that range, reinterpreted at VI stride. If another
                // framebuffer was rendered at the live VI width/siz,
                // present the most recently written such target.
                Framebuffer *ijimFallbackFb = nullptr;
                for (auto &ijimEntry : fbManager.framebuffers) {
                    Framebuffer &ijimCand = ijimEntry.second;
                    if ((uint32_t(ijimCand.width) != uint32_t(fbSize.x)) || (ijimCand.siz != present.screenVI.fbSiz())) {
                        continue;
                    }
                    if (ijimCand.isLastWriteDifferent(Framebuffer::Type::Color)) {
                        continue;
                    }
                    // Restrict to buffers the VI has actually presented
                    // (double-buffer alternates): never substitute an
                    // unrelated offscreen render target for CPU RAM.
                    bool ijimCandInHistory = false;
                    for (size_t ijimH = 0; ijimH < viHistory.history.size(); ijimH++) {
                        if (viHistory.history[ijimH].vi.fbAddress() == ijimCand.addressStart) {
                            ijimCandInHistory = true;
                            break;
                        }
                    }
                    if (!ijimCandInHistory) {
                        continue;
                    }
                    if ((ijimFallbackFb == nullptr) || (ijimCand.lastWriteTimestamp > ijimFallbackFb->lastWriteTimestamp)) {
                        ijimFallbackFb = &ijimCand;
                    }
                }
                bool ijimUseFallback = false;
                if (ijimFallbackFb != nullptr) {
                    RenderTargetKey ijimFallbackKey(ijimFallbackFb->addressStart, ijimFallbackFb->width, ijimFallbackFb->siz, Framebuffer::Type::Color);
                    RenderTarget *ijimFallbackTarget = &targetManager.get(ijimFallbackKey, true);
                    if (!ijimFallbackTarget->isEmpty() && (uint32_t(ijimFallbackTarget->width) >= uint32_t(fbSize.x))) {
                        ijimUseFallback = true;
                        colorTarget = ijimFallbackTarget;
                        lockedWorkloadMutex = true;
                        ext.sharedResources->workloadMutex.lock();
                        if (ijimFbPresentTrace) {
                            fprintf(stderr, "[fbpresent-fallback] seq=%llu VI(origin=0x%x width=%u fbAddr=0x%x fbSize=%ux%u) cand(addr=0x%x w=%u h=%u siz=%u ts=%llu) instead of scratch RAM %zu bytes\n",
                                (unsigned long long)ijimFbPresentThis, uint32_t(present.screenVI.origin), uint32_t(present.screenVI.width),
                                uint32_t(present.screenVI.fbAddress()), uint32_t(fbSize.x), uint32_t(fbSize.y),
                                uint32_t(ijimFallbackFb->addressStart), uint32_t(ijimFallbackFb->width), uint32_t(ijimFallbackFb->height),
                                uint32_t(ijimFallbackFb->siz), (unsigned long long)ijimFallbackFb->lastWriteTimestamp,
                                present.storage.size());
                            fflush(stderr);
                        }
                        if (!present.paused && (viHistory.top().vi != present.screenVI)) {
                            viHistory.pushVI(present.screenVI, ijimFallbackFb->width);
                        }
                    }
                }
                if (!ijimUseFallback) {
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
                // [IJIM titleRaster] If DL rendering already produced a
                // non-empty target for this exact VI key, present it
                // instead of clearing it and uploading stale RAM. This
                // happens when the shared FramebufferManager never
                // learned the FB (RDP-only writes generate no RAM-change
                // operations for performOperations), so find() above
                // misses even though texrects drew into this target.
                // The scratch path below keys the same target, so
                // resize+clear would destroy the rendered frame.
                bool haveRenderedTarget = !colorTarget->isEmpty() &&
                    !colorTarget->scratchRamUploaded &&
                    (uint32_t(colorTarget->width) == uint32_t(scratchFb.width));
                // [IJIM fbLifecycle fix] Scratch-seed suppression: this
                // VI buffer's RAM range lies inside an already-rendered
                // FB at different geometry (live in this manager, or
                // retired/discarded -- registry) -- uploading the RAM
                // snapshot would seed retired-mode pixels (measured:
                // alternating tan presents for the never-paired
                // 0x277000 buffer while 0x25b000 presents were clean).
                // Present the cleared target instead. Never-paired +
                // stale-range = legitimately sparse (honest), and
                // IJIM_FBLC_KEEP_STALE_RAM=1 restores upstream upload.
                bool ijimStaleScratch = false;
                {
                    static const bool ijimKeepStaleScratch = (std::getenv("IJIM_FBLC_KEEP_STALE_RAM") != nullptr);
                    if (!ijimKeepStaleScratch) {
                        for (auto &ijimE : fbManager.framebuffers) {
                            Framebuffer &ijimO = ijimE.second;
                            if (ijimE.first == fbAddress) continue;
                            if (ijimO.lastWriteType == Framebuffer::Type::None) continue;
                            const uint32_t ijimOEnd = ijimO.addressStart + ijimO.imageRowBytes(ijimO.width) * std::max(ijimO.maxHeight, ijimO.height);
                            if ((fbAddress >= ijimO.addressStart) && (fbAddress < ijimOEnd) &&
                                ((ijimO.width != scratchFb.width) || (ijimO.siz != scratchFb.siz))) {
                                ijimStaleScratch = true;
                                break;
                            }
                        }
                        if (!ijimStaleScratch) {
                            for (const FramebufferManager::IjimRetiredFb &ijimRec : fbManager.ijimRetiredFbs) {
                                if ((fbAddress >= ijimRec.start) && (fbAddress < ijimRec.end) &&
                                    ((ijimRec.width != scratchFb.width) || (ijimRec.siz != scratchFb.siz))) {
                                    ijimStaleScratch = true;
                                    break;
                                }
                            }
                        }
                        // VI-history arm (measured: in forced-F3D the
                        // present manager never learns the retired 448
                        // FB at all -- both arms above miss -- while VI
                        // history retains its presented range).
                        if (!ijimStaleScratch) {
                            for (size_t ijimH = 0; ijimH < viHistory.history.size(); ijimH++) {
                                const VIHistory::Present &ijimE = viHistory.history[ijimH];
                                const uint32_t ijimOFb = ijimE.vi.fbAddress();
                                if (ijimOFb == fbAddress) continue;
                                const uint32_t ijimOW = ijimE.fbWidth;
                                if (ijimOW == scratchFb.width) continue;
                                const uint32_t ijimOPix = (1u << ijimE.vi.fbSiz()) >> 1;
                                const uint32_t ijimOEnd = ijimOFb + ijimOW * ijimE.vi.fbSize().y * ijimOPix;
                                if ((fbAddress >= ijimOFb) && (fbAddress < ijimOEnd)) {
                                    ijimStaleScratch = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (ijimStaleScratch && ijimFbPresentTrace) {
                    fprintf(stderr, "[fblc-scratch-skip] seq=%llu fbAddr=0x%x (stale-range scratch RAM upload suppressed)\n",
                        (unsigned long long)ijimFbPresentThis, fbAddress);
                    fflush(stderr);
                }
                if (!haveRenderedTarget) {
                colorTarget->resize(ext.presentGraphicsWorker, scratchFb.width, scratchFb.height);
                colorTarget->resolutionScale = { 1.0f, 1.0f };
                colorTarget->downsampleMultiplier = 1;

                scratchFb.nativeTarget.resetBufferHistory();

                {
                    RenderWorkerExecution workerExecution(ext.presentGraphicsWorker);
                    colorTarget->clearColorTarget(ext.presentGraphicsWorker);
                    // [IJIM fbLifecycle fix] Stale-range scratch: present
                    // cleared (see ijimStaleScratch above), no RAM upload.
                    FramebufferChange *colorFbChange = nullptr;
                    if (!ijimStaleScratch) {
                        colorFbChange = scratchFb.readChangeFromBytes(ext.presentGraphicsWorker, scratchFbChangePool, Framebuffer::Type::Color,
                            G_IM_FMT_RGBA, present.storage.data(), 0, scratchFb.height, ext.shaderLibrary);
                    }

                    if (colorFbChange != nullptr) {
                        colorTarget->copyFromChanges(ext.presentGraphicsWorker, *colorFbChange, scratchFb.width, scratchFb.height, 0, ext.shaderLibrary);
                    }
                    colorTarget->scratchRamUploaded = true;
                }

                scratchFbChangePool.reset();
                }

                if (!present.paused && (viHistory.top().vi != present.screenVI)) {
                    viHistory.pushVI(present.screenVI, fbSize.x);
                }
                }
            }
        }

        // [IJIM fbPresent] Resolved color target for this present (the
        // texture VIRenderer samples with textureResolution = target
        // dims while videoResolution = VI fbSize).
        if (ijimFbPresentTrace && viVisible) {
            fprintf(stderr, "[fbpresent-target] seq=%llu target=%s addrForName=0x%x w=%u h=%u tex=%s texRev=%llu\n",
                (unsigned long long)ijimFbPresentThis,
                colorTarget ? "yes" : "no",
                colorTarget ? uint32_t(colorTarget->addressForName) : 0u,
                colorTarget ? uint32_t(colorTarget->width) : 0u,
                colorTarget ? uint32_t(colorTarget->height) : 0u,
                (colorTarget && colorTarget->texture) ? "yes" : "no",
                (unsigned long long)(colorTarget ? colorTarget->textureRevision : 0ull));
            fflush(stderr);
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

                if (i < framesToPresent) {
                    uint32_t targetIndex = usingMSAA ? i : (i - 1);
                    colorTarget = ext.sharedResources->interpolatedColorTargets[targetIndex].get();
                }
                else {
                    colorTarget = nullptr;
                }
            }
            else if (framesToPresent == 1) {
                frameCountersNextPresented = frameCounters.count;
            }

            uint32_t swapChainIndex = 0;
            // [IJIM offline] Only execute the swap-chain VI blit and VRAM
            // readback when a capture was explicitly requested on this present.
            const bool offlineSkipBlit = ext.offline && !present.offlineCapture;
            const bool presentFrame = (i < framesToPresent) && swapChainValid && !offlineSkipBlit;
            if (presentFrame && ext.offline) {
                // [IJIM offline] Manual cycle: no vkAcquireNextImageKHR
                // (it blocks with UINT64_MAX once every image is acquired
                // and none is presented) and no vkQueuePresentKHR to the
                // headless surface (FIFO headless present stalls
                // intermittently). Reuse image 0; the readback copy below
                // completes on the present worker fence before redraw.
                swapChainIndex = 0;
                swapChainValid = true;
            }
            else if (presentFrame) {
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
                    renderParams.presentFit = presentFit;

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
                
                commandList->setFramebuffer(swapChainFramebuffer);
                commandList->clearColor();

                if (renderParams.texture != nullptr) {
                    commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(renderParams.texture, RenderTextureLayout::SHADER_READ));
                    viRenderer->render(renderParams);
                }

                RenderHookDraw *drawHook = GetRenderHookDraw();
                if (drawHook != nullptr) {
                    drawHook(commandList, swapChainFramebuffer);
                }

                {
                    const std::scoped_lock lock(inspectorMutex);
#if RT64_ENABLE_INSPECTOR
                    if (inspector != nullptr) {
                        inspector->draw(commandList);
                    }
#endif
                    
                    // [IJIM offline] No acquire: nothing to wait on, and no
                    // present will consume a signal semaphore. Fence only.
                    commandList->barriers(RenderBarrierStage::NONE, RenderTextureBarrier(swapChainTexture, RenderTextureLayout::PRESENT));
                    commandList->end();
                    const RenderCommandList *commandList = ext.presentGraphicsWorker->commandList.get();
                    if (ext.offline) {
                        ext.presentGraphicsWorker->commandQueue->executeCommandLists(&commandList, 1, nullptr, 0, nullptr, 0, ext.presentGraphicsWorker->commandFence.get());
                    }
                    else {
                        RenderCommandSemaphore *waitSemaphore = acquiredSemaphore.get();
                        RenderCommandSemaphore *signalSemaphore = drawSemaphores[swapChainIndex].get();
                        ext.presentGraphicsWorker->commandQueue->executeCommandLists(&commandList, 1, &waitSemaphore, 1, &signalSemaphore, 1, ext.presentGraphicsWorker->commandFence.get());
                    }
                    ext.presentGraphicsWorker->wait();
                }

                // [IJIM offline] The final image is complete on the present
                // worker; copy it to CPU memory instead of presenting it.
                if (ext.offline) {
                    offlineReadback(swapChainTexture);
                }
            }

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

            // [IJIM offline] Never present in offline mode: the readback
            // copy above captured this frame, and with manual image
            // cycling (no acquire) there is no image to release --
            // vkQueuePresentKHR to a FIFO headless surface stalls.
            bool behindSchedule = false;
            {
                std::scoped_lock<std::mutex> cursorLock(cursorMutex);
                behindSchedule = (writeCursor != threadCursor);
            }

            if (!ext.offline && presentFrame && swapChainValid) {
                const std::chrono::nanoseconds presentPeriod = (targetRate > 0) ? std::chrono::nanoseconds(1'000'000'000 / targetRate) : std::chrono::nanoseconds(0);
                Timestamp scheduledTarget = Timestamp();
                // Wait until the approximate time the next present should be at the current intended rate.
                // Skip pacing sleep when another present is already queued (e.g., fast-forward),
                // otherwise the sleep stalls the core thread and produces erratic FPS oscillations.
                if (!behindSchedule && (presentTimestamp != Timestamp()) && (targetRate > 0) && (targetRate > viOriginalRate)) {
                    scheduledTarget = presentTimestamp + presentPeriod;
                    Timer::preciseSleepUntil(scheduledTarget);
                }

                if (ext.swapChainPresentWaitEnabled) {
                    ext.swapChain->wait();
                }

                RenderCommandSemaphore *waitSemaphore = drawSemaphores[swapChainIndex].get();
                // Phase-lock presentTimestamp to the scheduled cadence whenever we stayed within
                // one period so sub-millisecond wake jitter and swapChain->wait() overhead never
                // accumulate into monotonic drift against the 60 Hz guest VI clock.
                const Timestamp now = Timer::current();
                if ((scheduledTarget != Timestamp()) && (now < (scheduledTarget + presentPeriod))) {
                    presentTimestamp = scheduledTarget;
                }
                else {
                    presentTimestamp = now;
                }
                swapChainValid = ext.swapChain->present(swapChainIndex, &waitSemaphore, 1);
                if (swapChainValid) {
                    presentCount.fetch_add(1, std::memory_order_relaxed);
                }
                presentProfiler.logAndRestart();
            }

            // If a newer present is already queued (fast-forward / falling behind), skip any
            // remaining interpolated sub-frames for this present so the queue drains immediately.
            // Update `frameCounters` directly (not `skipInterpolation()`) because notifyPresentId()
            // above may already have allowed WorkloadQueue to flip `interpolatedFramesIndex`.
            if (behindSchedule && ((i + 1) < framesToPresent)) {
                {
                    std::unique_lock<std::mutex> interpolatedLock(ext.sharedResources->interpolatedMutex);
                    frameCounters.presented = frameCounters.count;
                }
                ext.sharedResources->interpolatedCondition.notify_all();
                break;
            }
        }

        lastPresentedWorkloadId = present.workloadId;
    }

    // [IJIM offline] Copy the completed swap chain texture (B8G8R8A8_UNORM,
    // tight rows) into SharedQueueResources for the host capture path.
    // Runs on the present thread right after the present worker's fence
    // wait, so no other queue can be touching the image.
    void PresentQueue::offlineReadback(RenderTexture *texture) {
        SharedQueueResources &shared = *ext.sharedResources;
        const uint32_t width = ext.swapChain->getWidth();
        const uint32_t height = ext.swapChain->getHeight();
        if ((texture == nullptr) || (width == 0) || (height == 0)) {
            return;
        }

        const uint64_t neededSize = uint64_t(width) * height * 4;
        if ((offlineReadbackBuffer == nullptr) || (offlineReadbackBufferSize < neededSize)) {
            offlineReadbackBuffer = ext.device->createBuffer(RenderBufferDesc::ReadbackBuffer(neededSize));
            offlineReadbackBufferSize = neededSize;
        }

        {
            RenderWorkerExecution workerExecution(ext.presentGraphicsWorker);
            RenderCommandList *commandList = ext.presentGraphicsWorker->commandList.get();
            commandList->barriers(RenderBarrierStage::COPY, RenderTextureBarrier(texture, RenderTextureLayout::COPY_SOURCE));
            commandList->copyTextureRegion(
                RenderTextureCopyLocation::PlacedFootprint(offlineReadbackBuffer.get(), ext.swapChain->getFormat(), width, height, 1, width),
                RenderTextureCopyLocation::Subresource(texture));
        }

        std::vector<uint8_t> pixels((size_t)neededSize);
        void *mapped = offlineReadbackBuffer->map();
        if (mapped == nullptr) {
            fprintf(stderr, "[RT64-offline] readback buffer map failed (%ux%u)\n", width, height);
            return;
        }
        memcpy(pixels.data(), mapped, pixels.size());
        offlineReadbackBuffer->unmap();

        {
            const std::scoped_lock lock(shared.offlineMutex);
            shared.offlinePixels = std::move(pixels);
            shared.offlineWidth = width;
            shared.offlineHeight = height;
            shared.offlineCaptureSeq++;
        }
        shared.offlineCondition.notify_all();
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
        {
            std::scoped_lock<std::mutex> cursorLock(cursorMutex);
            barrierCursor = (barrierCursor + 1) % presents.size();
        }
        cursorCondition.notify_all();
    }

    void PresentQueue::threadLoop() {
        Thread::setCurrentThreadName("RT64 Present");
        Thread::setCurrentThreadPriority(Thread::Priority::High);

        // Create the semaphore the acquire method will use.
        acquiredSemaphore = ext.device->createCommandSemaphore();

        // Create as many semaphores to signal as textures there are.
        while (drawSemaphores.size() < ext.swapChain->getTextureCount()) {
            drawSemaphores.emplace_back(ext.device->createCommandSemaphore());
        }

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
                    skipPresent = (writeCursor != threadCursor) && !presents[processCursor].offlineCapture;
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
                    // Destroy swapchain VkFramebuffers before resize() destroys their VkImageViews
                    // (strictly required by Vulkan spec and Qualcomm Adreno drivers).
                    swapChainFramebuffers.clear();
                    swapChainValid = ext.swapChain->resize();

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
                ext.workloadQueue->waitForWorkloadId(present.workloadId);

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
