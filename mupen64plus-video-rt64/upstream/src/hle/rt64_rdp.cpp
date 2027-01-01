//
// RT64
//

#include "rt64_rdp.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "../include/rt64_extended_gbi.h"

#include "common/rt64_math.h"
#include "gbi/rt64_f3d.h"

#include "rt64_color_converter.h"
#include "rt64_interpreter.h"
#include "rt64_state.h"

#ifndef NDEBUG
//#   define ASSERT_LOAD_METHODS
//#   define LOG_FILLRECT_METHODS
//#   define LOG_TEXRECT_METHODS
//#   define LOG_TILE_METHODS
//#   define LOG_COLOR_DEPTH_IMAGE_METHODS
//#   define LOG_TEXTURE_IMAGE_METHODS
//#   define LOG_LOAD_METHODS
#endif

namespace RT64 {
    // RDP
    static uint8_t getCommandLength(uint32_t commandId) {
        if (commandId == (G_TEXRECT & 0x3F) || commandId == (G_TEXRECTFLIP & 0x3F)) {
            return 2;
        }
        else if (commandId >= G_RDPTRI_BASE && commandId <= (uint32_t)RDPTriangle::MaxValue) {
            // Determine the triangle type.
            bool shaded = (commandId & (uint32_t)RDPTriangle::Shaded) != 0;
            bool textured = (commandId & (uint32_t)RDPTriangle::Textured) != 0;
            bool z_buffered = (commandId & (uint32_t)RDPTriangle::Depth) != 0;

            // Determine the length of this triangle command based on the flags it has set.
            uint8_t commandLength = triangleBaseWords;

            if (shaded) {
                commandLength += triangleShadeWords;
            }

            if (textured) {
                commandLength += triangleTexWords;
            }

            if (z_buffered) {
                commandLength += triangleDepthWords;
            }

            return commandLength;
        }
        else {
            return 1;
        }
    }

    RDP::RDP(State *state) : state(state) {
        memset(TMEM, 0, sizeof(TMEM));
        crashed = false;
        crashReason = CrashReason::None;

        // Set up the command lengths array.
        for (uint32_t commandId = 0; commandId < commandWordLengths.size(); commandId++) {
            commandWordLengths[commandId] = getCommandLength(commandId);
        }
    }

    void RDP::setGBI() {
        gbi = state->ext.interpreter->gbiManager.getGBIForRDP();
    }

    void RDP::reset() {
        colorCombinerStackSize = 1;
        envColorStackSize = 1;
        primColorStackSize = 1;
        primDepthStackSize = 1;
        blendColorStackSize = 1;
        fogColorStackSize = 1;
        fillColorStackSize = 1;
        scissorStackSize = 1;
        colorCombinerStack[0] = { 0, 0 };
        otherMode = { 0, 0 };
        envColorStack[0] = {0.0f, 0.0f, 0.0f, 0.0f};
        primColorStack[0] = { 0.0f, 0.0f, 0.0f, 0.0f };
        primLODStack[0] = { 0.0f, 0.0f };
        primDepthStack[0] = { 0.0f, 0.0f };
        fogColorStack[0] = { 0.0f, 0.0f, 0.0f, 0.0f };
        fillColorStack[0] = 0;
        blendColorStack[0] = { 0.0f, 0.0f, 0.0f, 0.0f };
        keyCenter = { 0.0f, 0.0f, 0.0f };
        keyScale = { 0.0f, 0.0f, 0.0f };
        convertK[0] = 0;
        convertK[1] = 0;
        convertK[2] = 0;
        convertK[3] = 0;
        convertK[4] = 0;
        convertK[5] = 0;
        scissorRectStack[0] = { 0, 0, 8192, 8192 };
        scissorModeStack[0] = 0;
        pendingCommandCurrentBytes = 0;
        pendingCommandRemainingBytes = 0;

        clearExtended();
    }

    void RDP::crash(CrashReason reason) {
        assert(reason != CrashReason::None);
        crashReason = reason;
        crashed = true;
        assert(false && "Crash screen not implemented.");
    }
    
    void RDP::checkFramebufferPair() {
        if (colorImage.changed || depthImage.changed) {
            state->flush();
            state->submitFramebufferPair(colorImage.changed ? FramebufferPair::FlushReason::ColorImageChanged : FramebufferPair::FlushReason::DepthImageChanged);

            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            workload.addFramebufferPair(colorImage.address, colorImage.fmt, colorImage.siz, colorImage.width, depthImage.address);
            colorImage.changed = false;
            depthImage.changed = false;

            state->updateDrawStatusAttribute(DrawAttribute::FramebufferPair);
        }
    }
    
    void RDP::checkFramebufferOverlap(uint32_t tmemStart, uint32_t tmemWords, uint32_t tmemMask, uint32_t addressStart, uint32_t addressEnd, uint32_t tileWidth, uint32_t tileHeight, bool RGBA32, bool makeTileCopy) {
        auto &fbManager = state->framebufferManager;
        Framebuffer *fb = fbManager.findMostRecentContaining(addressStart, addressEnd);
        if (fb != nullptr) {
            const bool gpuCopiesEnabled = state->ext.emulatorConfig->framebuffer.copyWithGPU;
            if (!gpuCopiesEnabled) {
                return;
            }

            FramebufferTile fbTile;
            bool couldMakeTile = false;
            if (makeTileCopy) {
                // Find the best possible fitting GPU copy to store in this TMEM region.
                couldMakeTile = fbManager.makeFramebufferTile(fb, addressStart, addressEnd, tileWidth, tileHeight, fbTile, RGBA32);
            }

            // Always tags regions in TMEM, regardless of whether it's possible to make a copy or not.
            uint32_t fbEnd = fb->addressStart + fb->imageRowBytes(fb->width) * fb->maxHeight;
            bool syncRequired = (fb->addressStart < addressEnd) && (fbEnd > addressStart);
            fbManager.insertRegionsTMEM(fb->addressStart, tmemStart, std::min(tmemWords, uint32_t(RDP_TMEM_WORDS)), tmemMask, RGBA32, syncRequired, couldMakeTile ? &regionIterators : nullptr);
            
            if (couldMakeTile) {
                // Update the timestamp so the cache is discarded if they're not a match.
                fb->tileCopyCache.update(fbManager.getUsedTimestamp(), fb->lastWriteTimestamp);

                uint64_t newTileId;
                uint64_t tileCopyHash = fbTile.hash();
                auto it = fb->tileCopyCache.tileCopies.find(tileCopyHash);
                if (it != fb->tileCopyCache.tileCopies.end()) {
                    newTileId = it->second;
                }
                else {
                    // Make a new tile copy resource.
                    const uint32_t newTileWidth = fbTile.right - fbTile.left;
                    const uint32_t newTileHeight = fbTile.bottom - fbTile.top;
                    newTileId = fbManager.findTileCopyId(newTileWidth, newTileHeight);

                    // Queue the operation to make the tile copy.
                    FramebufferOperation fbOp = fbManager.makeTileCopyTMEM(newTileId, fbTile);
                    state->drawFbOperations.emplace_back(fbOp);

                    // Store the tile copy in the map.
                    fb->tileCopyCache.tileCopies[tileCopyHash] = newTileId;
                }

                // Store the FB tile and the copy ID in the relevant regions.
                for (FramebufferManager::RegionIterator regionIt : regionIterators) {
                    regionIt->fbTile = fbTile;
                    regionIt->tileCopyId = newTileId;
                }
            }
        }
    }
    
    void RDP::checkImageOverlap(uint32_t addressStart, uint32_t addressEnd) {
        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        if (workload.fbPairCount <= workload.fbPairSubmitted) {
            return;
        }

        // If SetColorImage / SetDepthImage already switched away from the open
        // framebuffer pair, submit it now before checkFramebufferOverlap queues
        // a CreateTileCopy into state->drawFbOperations (otherwise the open pair
        // would steal the CreateTileCopy into its own startFbOperations, copying
        // pixels from BEFORE the pair rendered).
        if (colorImage.changed || depthImage.changed) {
            state->flush();
            state->submitFramebufferPair(colorImage.changed ? FramebufferPair::FlushReason::ColorImageChanged : FramebufferPair::FlushReason::DepthImageChanged);
            return;
        }

        FramebufferPair &fbPair = workload.fbPairs[workload.currentFramebufferPairIndex()];
        const FixedRect colorRect = fbPair.drawColorRect;
        const uint32_t imageWidth = fbPair.colorImage.width;
        uint32_t colorStart = UINT32_MAX;
        uint32_t colorEnd = 0;
        if (!colorRect.isEmpty()) {
            const uint32_t colorRowStart = colorRect.top(false);
            const uint32_t colorRowEnd = colorRect.bottom(true);
            const uint32_t colorBpr = imageWidth << fbPair.colorImage.siz >> 1;
            colorStart = fbPair.colorImage.address + colorRowStart * colorBpr;
            colorEnd = colorStart + (colorRowEnd - colorRowStart) * colorBpr;
        }
        if (Framebuffer *activeColorFb = state->framebufferManager.find(fbPair.colorImage.address)) {
            if (activeColorFb->addressEnd > activeColorFb->addressStart) {
                colorStart = std::min(colorStart, activeColorFb->addressStart);
                colorEnd = std::max(colorEnd, activeColorFb->addressEnd);
            }
        }
        bool overlapDetected = false;
        if ((colorEnd > colorStart) && (addressStart < colorEnd) && (addressEnd > colorStart)) {
            colorImage.changed = true;
            overlapDetected = true;
        }
        else if (fbPair.depthWrite || fbPair.depthRead) {
            const FixedRect depthRect = fbPair.drawDepthRect;
            uint32_t depthStart = UINT32_MAX;
            uint32_t depthEnd = 0;
            if (!depthRect.isEmpty()) {
                const uint32_t depthRowStart = depthRect.top(false);
                const uint32_t depthRowEnd = depthRect.bottom(true);
                const uint32_t depthBpr = imageWidth << G_IM_SIZ_16b >> 1;
                depthStart = fbPair.depthImage.address + depthRowStart * depthBpr;
                depthEnd = depthStart + (depthRowEnd - depthRowStart) * depthBpr;
            }
            if (Framebuffer *activeDepthFb = state->framebufferManager.find(fbPair.depthImage.address)) {
                if (activeDepthFb->addressEnd > activeDepthFb->addressStart) {
                    depthStart = std::min(depthStart, activeDepthFb->addressStart);
                    depthEnd = std::max(depthEnd, activeDepthFb->addressEnd);
                }
            }
            if ((depthEnd > depthStart) && (addressStart < depthEnd) && (addressEnd > depthStart)) {
                depthImage.changed = true;
                overlapDetected = true;
            }
        }

        if (overlapDetected && (colorImage.changed || depthImage.changed)) {
            state->flush();
            state->submitFramebufferPair(colorImage.changed ? FramebufferPair::FlushReason::SamplingFromColorImage : FramebufferPair::FlushReason::SamplingFromDepthImage);
        }
    }
    
    int32_t RDP::movedFromOrigin(int32_t x, uint16_t ori) {
        if (ori < G_EX_ORIGIN_NONE) {
            return x + ((ori * colorImage.width * 4) / G_EX_ORIGIN_RIGHT);
        }
        else {
            return x;
        }
    };

    constexpr uint32_t ExtendedMask = 0x80000000U;

    uint32_t RDP::maskAddress(uint32_t address) {
        if (state->extended.extendRDRAM && ((address & ExtendedMask) == ExtendedMask)) {
            return address - ExtendedMask;
        }
        else {
            return address & RDP_ADDRESS_MASK;
        }
    }

    void RDP::setColorImage(uint8_t fmt, uint8_t siz, uint16_t width, uint32_t address) {
        // Make sure the new color image is actually different. Some games will set the color image
        // multiple times despite setting the exact same parameters.
        const uint32_t newAddress = maskAddress(address);
        if ((colorImage.fmt != fmt) ||
            (colorImage.siz != siz) ||
            (colorImage.width != width) ||
            (colorImage.address != newAddress))
        {
            colorImage.fmt = fmt;
            colorImage.siz = siz;
            colorImage.width = width;
            colorImage.address = newAddress;
            colorImage.changed = true;

            // [IJIM flushGuard anatomy, env IJIM_FBTRACE=1] census of
            // SETCOLORIMAGE programming sequence (who set a given
            // color-image address, in door-walk order).
            {
                static uint64_t sciSeq = 0;
                static const bool sciTrace = (std::getenv("IJIM_FBTRACE") != nullptr && std::getenv("IJIM_FBTRACE")[0] == '1');
                if (sciTrace)
                    std::fprintf(stderr, "[fbtrace-sci] seq=%llu addr=0x%x fmt=%u siz=%u w=%u dlctr=%llu wlctr=%llu\n",
                                 (unsigned long long)++sciSeq, newAddress, fmt, siz, width,
                                 (unsigned long long)state->displayListCounter,
                                 (unsigned long long)state->workloadCounter);
            }
#       ifdef LOG_COLOR_DEPTH_IMAGE_METHODS
            RT64_LOG_PRINTF("RDP::setColorImage(fmt %u, siz %u, width %u, address 0x%08X)", fmt, siz, width, address);
#       endif
        }
    }

    void RDP::setDepthImage(uint32_t address) {
        const uint32_t newAddress = maskAddress(address);
        if (depthImage.address != newAddress) {
            depthImage.address = newAddress;
            depthImage.changed = true;

#       ifdef LOG_COLOR_DEPTH_IMAGE_METHODS
            RT64_LOG_PRINTF("RDP::setDepthImage(address 0x%08X)", address);
#       endif
        }
    }

    void RDP::setTextureImage(uint8_t fmt, uint8_t siz, uint16_t width, uint32_t address) {
        texture.fmt = fmt;
        texture.siz = siz;
        texture.width = width;
        texture.address = maskAddress(address);
        state->updateDrawStatusAttribute(DrawAttribute::Texture);

#   ifdef LOG_TEXTURE_IMAGE_METHODS
        RT64_LOG_PRINTF("RDP::setTextureImage(fmt %u, siz %u, width %u, address 0x%08X)", fmt, siz, width, address);
#   endif
    }

    void RDP::setCombine(uint64_t combine) {
        interop::uint combineL = combine & 0xFFFFFFFFULL;
        interop::uint combineH = (combine >> 32ULL) & 0xFFFFFFFFULL;
        interop::ColorCombiner &colorCombiner = colorCombinerStack[colorCombinerStackSize - 1];
        if (colorCombiner.L != combineL || colorCombiner.H != combineH) {
            colorCombiner.L = combineL;
            colorCombiner.H = combineH;
            state->updateDrawStatusAttribute(DrawAttribute::Combine);
        }
    }

    void RDP::pushCombine() {
        if (colorCombinerStackSize < RDP_EXTENDED_STACK_SIZE) {
            colorCombinerStack[colorCombinerStackSize] = colorCombinerStack[colorCombinerStackSize - 1];
            colorCombinerStackSize++;
        }
    }

    void RDP::popCombine() {
        if (colorCombinerStackSize > 1) {
            colorCombinerStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::Combine);
        }
    }

    void RDP::setTile(uint8_t tile, uint8_t fmt, uint8_t siz, uint16_t line, uint16_t tmem, uint8_t palette, uint8_t cmt, uint8_t cms, uint8_t maskt, uint8_t masks, uint8_t shiftt, uint8_t shifts) {
#ifdef LOG_TILE_METHODS
        RT64_LOG_PRINTF("RDP::setTile(tile %u, fmt %u, siz %u, line %u, tmem %u, palette %u, cmt %u, cms %u, maskt %u, masks %u, shiftt %u, shifts %u)", tile, fmt, siz, line, tmem, palette, cmt, cms, maskt, masks, shiftt, shifts);
#endif

        assert(tile < RDP_TILES);

        auto &t = tiles[tile];
        t.fmt = fmt;
        t.siz = siz;
        t.line = line;
        t.tmem = tmem;
        t.palette = palette;
        t.cmt = cmt;
        t.cms = cms;
        t.masks = masks;
        t.maskt = maskt;
        t.shifts = shifts;
        t.shiftt = shiftt;
        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }

    void RDP::setTileSize(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t lrt) {
#ifdef LOG_TILE_METHODS
        RT64_LOG_PRINTF("RDP::setTileSize(tile %u, uls %u, ult %u, lrs %u, lrt %u)", tile, uls, ult, lrs, lrt);
#endif

        assert(tile < RDP_TILES);
        auto &t = tiles[tile];
        t.uls = uls;
        t.ult = ult;
        t.lrs = lrs;
        t.lrt = lrt;
        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }

    void RDP::clearTileReplacementHash(uint8_t tile) {
        assert(tile < RDP_TILES);
        tileReplacementHashes[tile] = 0;
        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }

    void RDP::setTileReplacementHash(uint8_t tile, uint64_t replacementHash) {
        assert(tile < RDP_TILES);
        tileReplacementHashes[tile] = replacementHash;
        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }
    
    template<bool RGBA32 = false, bool TLUT = false>
    __forceinline void loadWord(uint8_t *TMEM, uint32_t tmemAddress, uint32_t tmemXorMask, const uint8_t *RDRAM, uint32_t textureAddress) {
        // Only sample the first two bytes in TLUT mode.
        uint32_t offsetMask;
        if constexpr (TLUT) {
            offsetMask = 0x1;
        }
        else {
            offsetMask = 0x7;
        }

        if constexpr (RGBA32) {
            // Split the lower and upper half of the word into the lower and upper half of TMEM.
            const uint32_t UpperTMEM = (RDP_TMEM_BYTES >> 1);
#ifdef RT64_NATIVE_LE_STRUCTS
            // [IJIM rt64Render] pc_port stores all textures/palettes in raw
            // linear big-endian byte order in RDRAM (not N64-emu swap32 ^3).
            TMEM[(tmemAddress + 0) ^ tmemXorMask] = RDRAM[textureAddress + (0 & offsetMask)];
            TMEM[(tmemAddress + 1) ^ tmemXorMask] = RDRAM[textureAddress + (1 & offsetMask)];
            TMEM[(tmemAddress + 2) ^ tmemXorMask] = RDRAM[textureAddress + (4 & offsetMask)];
            TMEM[(tmemAddress + 3) ^ tmemXorMask] = RDRAM[textureAddress + (5 & offsetMask)];
            TMEM[((tmemAddress + 0) ^ tmemXorMask) | UpperTMEM] = RDRAM[textureAddress + (2 & offsetMask)];
            TMEM[((tmemAddress + 1) ^ tmemXorMask) | UpperTMEM] = RDRAM[textureAddress + (3 & offsetMask)];
            TMEM[((tmemAddress + 2) ^ tmemXorMask) | UpperTMEM] = RDRAM[textureAddress + (6 & offsetMask)];
            TMEM[((tmemAddress + 3) ^ tmemXorMask) | UpperTMEM] = RDRAM[textureAddress + (7 & offsetMask)];
#else
            TMEM[(tmemAddress + 0) ^ tmemXorMask] = RDRAM[(textureAddress + (0 & offsetMask)) ^ 3];
            TMEM[(tmemAddress + 1) ^ tmemXorMask] = RDRAM[(textureAddress + (1 & offsetMask)) ^ 3];
            TMEM[(tmemAddress + 2) ^ tmemXorMask] = RDRAM[(textureAddress + (4 & offsetMask)) ^ 3];
            TMEM[(tmemAddress + 3) ^ tmemXorMask] = RDRAM[(textureAddress + (5 & offsetMask)) ^ 3];
            TMEM[((tmemAddress + 0) ^ tmemXorMask) | UpperTMEM] = RDRAM[(textureAddress + (2 & offsetMask)) ^ 3];
            TMEM[((tmemAddress + 1) ^ tmemXorMask) | UpperTMEM] = RDRAM[(textureAddress + (3 & offsetMask)) ^ 3];
            TMEM[((tmemAddress + 2) ^ tmemXorMask) | UpperTMEM] = RDRAM[(textureAddress + (6 & offsetMask)) ^ 3];
            TMEM[((tmemAddress + 3) ^ tmemXorMask) | UpperTMEM] = RDRAM[(textureAddress + (7 & offsetMask)) ^ 3];
#endif
        }
        else if constexpr (TLUT) {
            // Replicate the 16-bit TLUT entry 4 times into the 64-bit TMEM word
            // (symmetric across ^4 swaps).
            uint16_t p;
#ifdef RT64_NATIVE_LE_STRUCTS
            memcpy(&p, RDRAM + textureAddress, 2);
#else
            const uint8_t b0 = RDRAM[(textureAddress + 0) ^ 3];
            const uint8_t b1 = RDRAM[(textureAddress + 1) ^ 3];
            p = uint16_t(b0) | (uint16_t(b1) << 8);
#endif
            uint64_t q = uint64_t(p) | (uint64_t(p) << 16) | (uint64_t(p) << 32) | (uint64_t(p) << 48);
            memcpy(TMEM + tmemAddress, &q, 8);
        }
        else {
#ifdef RT64_NATIVE_LE_STRUCTS
            // Copy the entire 64-bit word (raw linear BE bytes in pc_port RDRAM).
            if (tmemXorMask == 0) {
                memcpy(TMEM + tmemAddress, RDRAM + textureAddress, 8);
            }
            else {
                memcpy(TMEM + (tmemAddress ^ 4u), RDRAM + textureAddress, 4);
                memcpy(TMEM + ((tmemAddress + 4u) ^ 4u), RDRAM + textureAddress + 4, 4);
            }
#else
            // Copy the entire word using standard N64-emulator swap32 (^3) byte order.
            for (uint32_t i = 0; i < 8; i++) {
                TMEM[(tmemAddress + i) ^ tmemXorMask] = RDRAM[(textureAddress + (i & offsetMask)) ^ 3];
            }
#endif
        }
    }

    template<bool RGBA32 = false, bool BLOCK = false, bool TLUT = false>
    __forceinline void loadToTMEMCommon(uint8_t *TMEM, const uint8_t *RDRAM, uint32_t textureStart, uint32_t textureStride, uint32_t tmemStart,
        uint32_t tmemStride, uint32_t wordsPerRow, uint32_t rowCount, uint32_t dxtIncrement = 0)
    {
        assert((!BLOCK || (rowCount == 1)) && "Load block must behave as if it only loads one row of data.");
        
        const uint32_t DXTSwap = 0x800;
        uint32_t textureAddress, tmemAddress, wordCount, tmemMask, tmemAdvance;
        if constexpr (RGBA32) {
            tmemMask = RDP_TMEM_MASK16;
            tmemAdvance = 0x4;
        }
        else {
            tmemMask = RDP_TMEM_MASK8;
            tmemAdvance = 0x8;
        }

        uint32_t textureAdvance;
        if constexpr (TLUT) {
            textureAdvance = 0x2;
        }
        else {
            textureAdvance = 0x8;
        }

        uint32_t tmemXorMask = 0x0;
        uint32_t dxtCounter = 0x0;
        auto loadWordStep = [&]() {
            if constexpr (BLOCK) {
                dxtCounter += dxtIncrement;
                while (dxtCounter >= DXTSwap) {
                    tmemAddress = (tmemAddress + tmemStride) & tmemMask;
                    dxtCounter -= DXTSwap;
                    tmemXorMask ^= 0x4;
                }
            }

            textureAddress += textureAdvance;
            tmemAddress = (tmemAddress + tmemAdvance) & tmemMask;
        };
        
        uint32_t textureAddressRow = textureStart;
        uint32_t tmemAddressRow = tmemStart & tmemMask;
        auto loadRowStep = [&]() {
            tmemAddressRow = (tmemAddressRow + tmemStride) & tmemMask;
            textureAddressRow += textureStride;
            tmemXorMask ^= 0x4;
        };

        // As an optimization for large texture loads that end up wrapping around in TMEM, we skip rows that have no effect in the final result.
        if ((tmemStride > 0) && ((wordsPerRow * tmemAdvance) <= tmemStride)) {
            int32_t rowsToSkip = rowCount - (tmemMask + tmemStride) / tmemStride;
            if (rowsToSkip > 0) {
                // [IJIM fbLifecycle census, R-FP1c] Executed-instance
                // census for the latent rowsToSkip '+=' bug below:
                // defective iff starting row (tmemStart&mask) != 0.
                // Env-gated prints (first 20 defective + every 1000th
                // any-skip); counters also advance silently otherwise.
                static const bool ijimFblcR = (std::getenv("IJIM_FBLC") != nullptr);
                static uint64_t ijimSkipAny = 0, ijimSkipDefect = 0;
                ijimSkipAny++;
                const bool ijimDefect = (tmemAddressRow != 0);
                if (ijimDefect) ijimSkipDefect++;
                if (ijimFblcR && (ijimSkipAny == 1 || (ijimDefect && ijimSkipDefect <= 20) || (ijimSkipAny % 1000ull) == 0)) {
                    fprintf(stderr, "[fblc-rowstoskip] any=%llu defect=%llu rowsToSkip=%d tmemStartRow=%u tmemStride=%u rowCountWas=%u defectNow=%d\n",
                        (unsigned long long)ijimSkipAny, (unsigned long long)ijimSkipDefect, rowsToSkip,
                        tmemAddressRow, tmemStride, rowCount, ijimDefect ? 1 : 0);
                    fflush(stderr);
                }
                // [IJIM fbLifecycle fix, R-FP1c] Upstream bug: '+='
                // double-adds the starting row. Census (this lane):
                // executed instances exist (first 20 skips ALL with
                // tmemAddressRow!=0, on garbage-walk operands; legit
                // loads never skip) -> assignment form per spec.
                tmemAddressRow = (tmemAddressRow + tmemStride * rowsToSkip) & tmemMask;
                textureAddressRow += textureStride * rowsToSkip;
                tmemXorMask = (rowsToSkip & 0x1) << 2;
                rowCount -= rowsToSkip;
            }
        }

        while (rowCount > 0) {
            textureAddress = textureAddressRow;
            tmemAddress = tmemAddressRow;
            wordCount = wordsPerRow;
            while (wordCount > 0) {
                loadWord<RGBA32, TLUT>(TMEM, tmemAddress, tmemXorMask, RDRAM, textureAddress);
                loadWordStep();
                wordCount--;
            }

            loadRowStep();
            rowCount--;
        }
    }

    void RDP::loadTileOperation(const LoadTile &loadTile, const LoadTexture &loadTexture, bool deferred) {
        const uint32_t bytesOffset = (loadTile.uls >> 2) << loadTexture.siz >> 1;
        const uint32_t bytesPerRow = loadTexture.width << loadTexture.siz >> 1;
        const uint32_t textureStart = loadTexture.address + bytesOffset + bytesPerRow * (loadTile.ult >> 2);
        const uint32_t rowCount = 1 + ((loadTile.lrt >> 2) - (loadTile.ult >> 2));
        const uint32_t tileWidth = ((loadTile.lrs >> 2) - (loadTile.uls >> 2));
        const uint32_t wordsPerRow = (tileWidth >> (4 - loadTile.siz)) + 1;
        // [IJIM fbResize] Inverted tile coordinates (lrt<ult or lrs<uls in
        // the giant Naboo walks) underflow rowCount/wordsPerRow to ~2^32,
        // driving loadToTMEMCommon's RDRAM reads past the mirror end
        // (host SIGSEGV at guest offset 0x80000003). Legit tiles are
        // <=1024x1024; skip absurd ranges instead of faulting.
        if ((rowCount > 0x10000u) || (wordsPerRow > 0x10000u)) {
            static const bool ijimFbzTraceL = (std::getenv("IJIM_FBRESIZE_TRACE") != nullptr);
            if (ijimFbzTraceL) { fprintf(stderr, "[fbz-bogusload] loadTileOp deferred=%d texAddr=0x%x texW=%u uls=%u ult=%u lrs=%u lrt=%u rowCount=%u wordsPerRow=%u\n", int(deferred), loadTexture.address, loadTexture.width, loadTile.uls, loadTile.ult, loadTile.lrs, loadTile.lrt, rowCount, wordsPerRow); fflush(stderr); }
            return;
        }
        const uint32_t tmemStart = loadTile.tmem << 3;
        const uint32_t tmemStride = loadTile.line << 3;
        const uint32_t textureEnd = textureStart + (rowCount - 1) * bytesPerRow + (wordsPerRow << 3);
        const bool RGBA32 = (loadTile.siz == G_IM_SIZ_32b) && (loadTile.fmt == G_IM_FMT_RGBA);
        if (deferred) {
            checkImageOverlap(textureStart, textureEnd);

            // Discard any FB regions currently loaded into TMEM within the specified range
            const uint32_t wordShift = RGBA32 ? 2 : 3;
            const uint32_t tmemMask = RGBA32 ? RDP_TMEM_MASK128 : RDP_TMEM_MASK64;
            const uint32_t tmemBytes = (rowCount - 1) * tmemStride + (wordsPerRow << wordShift);
            const uint32_t tmemEnd = tmemStart + tmemBytes;
            state->framebufferManager.discardRegionsTMEM(tmemStart >> 3, tmemBytes >> 3, tmemMask);

            // Check for any GPU copies that can be made.
            const uint32_t lineShift = RGBA32 ? 1 : 0;
            const uint32_t lineWidth = loadTile.line << ((4 + lineShift) - loadTile.siz);
            checkFramebufferOverlap(tmemStart >> 3, tmemBytes >> 3, tmemMask, textureStart, textureEnd, lineWidth, rowCount, RGBA32, true);
        }
        else {
            // Load into TMEM.
            static const bool ijimDlTexLoadT = (std::getenv("IJIM_DLTEX_LOAD") != nullptr);
            if (ijimDlTexLoadT) {
                static uint64_t ijimLoadSeqT = 0;
                fprintf(stderr, "[dltex-loadTile] seq=%llu texAddr=0x%x texW=%u texSiz=%u uls=%u ult=%u lrs=%u lrt=%u line=%u tmem=%u siz=%u fmt=%u -> rows=%u wordsPerRow=%u texStart=0x%x tmemStride=%u\n",
                    (unsigned long long)++ijimLoadSeqT, loadTexture.address, loadTexture.width, loadTexture.siz,
                    loadTile.uls, loadTile.ult, loadTile.lrs, loadTile.lrt, loadTile.line, loadTile.tmem, loadTile.siz, loadTile.fmt,
                    rowCount, wordsPerRow, textureStart, tmemStride);
                fflush(stderr);
            }
            uint8_t *TMEM8 = reinterpret_cast<uint8_t *>(TMEM);
            const uint8_t *RDRAM = state->RDRAM;
            if (RGBA32) {
                loadToTMEMCommon<true>(TMEM8, RDRAM, textureStart, bytesPerRow, tmemStart, tmemStride, wordsPerRow, rowCount);
            }
            else {
                loadToTMEMCommon<false>(TMEM8, RDRAM, textureStart, bytesPerRow, tmemStart, tmemStride, wordsPerRow, rowCount);
            }
        }
    }

    void RDP::loadBlockOperation(const LoadTile &loadTile, const LoadTexture &loadTexture, bool deferred) {
        // Deduce loading parameters for block and the texture address.
        const uint32_t bytesOffset = loadTile.uls << loadTexture.siz >> 1;
        const uint32_t bytesPerRow = loadTexture.width << loadTexture.siz >> 1;
        const uint32_t textureStart = loadTexture.address + bytesOffset + bytesPerRow * loadTile.ult;
        const uint32_t wordCount = ((loadTile.lrs - loadTile.uls) >> (4 - loadTile.siz)) + 1;
        // [IJIM fbResize] Same inverted-coordinate underflow guard as
        // loadTileOperation (lrs<uls wraps wordCount to ~2^32).
        if (wordCount > 0x10000u) {
            static const bool ijimFbzTraceB = (std::getenv("IJIM_FBRESIZE_TRACE") != nullptr);
            if (ijimFbzTraceB) { fprintf(stderr, "[fbz-bogusload] loadBlockOp deferred=%d texAddr=0x%x uls=%u lrs=%u wordCount=%u\n", int(deferred), loadTexture.address, loadTile.uls, loadTile.lrs, wordCount); fflush(stderr); }
            return;
        }
        const uint32_t tmemStart = loadTile.tmem << 3;
        const uint32_t tmemStride = loadTile.line << 3;
        const uint32_t textureEnd = textureStart + (wordCount << 3);
        const bool RGBA32 = (loadTile.siz == G_IM_SIZ_32b) && (loadTile.fmt == G_IM_FMT_RGBA);
        if (deferred) {
            checkImageOverlap(textureStart, textureEnd);

            // Discard any FB regions currently loaded into TMEM within the specified range.
            const uint32_t wordShift = RGBA32 ? 2 : 3;
            const uint32_t tmemMask = RGBA32 ? RDP_TMEM_MASK128 : RDP_TMEM_MASK64;
            const uint32_t tmemBytes = (wordCount << wordShift);
            const uint32_t tmemEnd = tmemStart + tmemBytes;
            state->framebufferManager.discardRegionsTMEM(tmemStart >> 3, tmemBytes >> 3, tmemMask);

            // Check for any GPU copies that can be made.
            checkFramebufferOverlap(tmemStart >> 3, tmemBytes >> 3, tmemMask, textureStart, textureEnd, 0, 0, RGBA32, true);
        }
        else {
            // Load into TMEM.
            static const bool ijimDlTexLoadB = (std::getenv("IJIM_DLTEX_LOAD") != nullptr);
            if (ijimDlTexLoadB) {
                static uint64_t ijimLoadSeqB = 0;
                fprintf(stderr, "[dltex-loadBlock] seq=%llu texAddr=0x%x texW=%u texSiz=%u uls=%u ult=%u lrs=%u dxt(lrt)=%u line=%u tmem=%u siz=%u fmt=%u -> words=%u texStart=0x%x tmemStride=%u\n",
                    (unsigned long long)++ijimLoadSeqB, loadTexture.address, loadTexture.width, loadTexture.siz,
                    loadTile.uls, loadTile.ult, loadTile.lrs, loadTile.lrt, loadTile.line, loadTile.tmem, loadTile.siz, loadTile.fmt,
                    wordCount, textureStart, tmemStride);
                fflush(stderr);
            }
            uint8_t *TMEM8 = reinterpret_cast<uint8_t *>(TMEM);
            const uint8_t *RDRAM = state->RDRAM;
            if (RGBA32) {
                loadToTMEMCommon<true, true>(TMEM8, RDRAM, textureStart, bytesPerRow, tmemStart, tmemStride, wordCount, 1, loadTile.lrt);
            }
            else {
                loadToTMEMCommon<false, true>(TMEM8, RDRAM, textureStart, bytesPerRow, tmemStart, tmemStride, wordCount, 1, loadTile.lrt);
            }
        }
    }

    void RDP::loadTLUTOperation(const LoadTile &loadTile, const LoadTexture &loadTexture, bool deferred) {
        // Deduce loading parameters for TLUT and the texture address.
        const uint32_t bytesOffset = (loadTile.uls >> 2) << loadTexture.siz >> 1;
        const uint32_t bytesPerRow = loadTexture.width << loadTexture.siz >> 1;
        const uint32_t textureStart = loadTexture.address + bytesOffset + bytesPerRow * (loadTile.ult >> 2);
        const uint32_t rowCount = 1 + ((loadTile.lrt >> 2) - (loadTile.ult >> 2));
        const uint32_t wordsPerRow = ((loadTile.lrs >> 2) - (loadTile.uls >> 2)) + 1;
        // [IJIM fbResize] Same inverted-coordinate underflow guard as
        // loadTileOperation. loadTLUT (unlike loadTile) has no uls>lrs
        // entry guard, so bogus ops reached replay and read RDRAM past
        // the mirror end (gdb: movzbl (%rsi) rsi=0xc0000003).
        if ((rowCount > 0x10000u) || (wordsPerRow > 0x10000u)) {
            static const bool ijimFbzTraceT = (std::getenv("IJIM_FBRESIZE_TRACE") != nullptr);
            if (ijimFbzTraceT) { fprintf(stderr, "[fbz-bogusload] loadTLUTOp deferred=%d texAddr=0x%x texW=%u siz=%d uls=%u ult=%u lrs=%u lrt=%u rowCount=%u wordsPerRow=%u textureStart=0x%x\n", int(deferred), loadTexture.address, loadTexture.width, int(loadTexture.siz), loadTile.uls, loadTile.ult, loadTile.lrs, loadTile.lrt, rowCount, wordsPerRow, textureStart); fflush(stderr); }
            return;
        }
        const uint32_t tmemStart = loadTile.tmem << 3;
        const uint32_t tmemStride = loadTile.line << 5;
        const bool RGBA32 = (loadTile.siz == G_IM_SIZ_32b) && (loadTile.fmt == G_IM_FMT_RGBA);
        if (deferred) {
            // Flush current framebuffer pair if any of the images being written to are loaded by this TLUT.
            const uint32_t textureEnd = textureStart + (rowCount - 1) * bytesPerRow + (wordsPerRow << 3);
            checkImageOverlap(textureStart, textureEnd);

            // Discard any FB regions currently loaded into TMEM within the specified range.
            const uint32_t wordShift = RGBA32 ? 0 : 1;
            const uint32_t tmemMask = RGBA32 ? RDP_TMEM_MASK128 : RDP_TMEM_MASK64;
            const uint32_t tmemBytes = (rowCount - 1) * tmemStride + (wordsPerRow << wordShift);
            const uint32_t tmemEnd = tmemStart + tmemBytes;
            state->framebufferManager.discardRegionsTMEM(tmemStart >> 3, tmemBytes >> 3, tmemMask);

            // Mark the TMEM regions with the loaded TLUT.
            const uint32_t lineShift = RGBA32 ? 1 : 0;
            const uint32_t tileWidth = loadTile.line << ((4 + lineShift) - loadTile.siz);
            checkFramebufferOverlap(tmemStart >> 3, tmemBytes >> 3, tmemMask, textureStart, textureEnd, 0, 0, RGBA32, false);
        }
        else {
            // Load into TMEM.
            uint8_t *TMEM8 = reinterpret_cast<uint8_t *>(TMEM);
            const uint8_t *RDRAM = state->RDRAM;
            if (RGBA32) {
                loadToTMEMCommon<true, false, true>(TMEM8, RDRAM, textureStart, bytesPerRow, tmemStart, tmemStride, wordsPerRow, rowCount);
            }
            else {
                loadToTMEMCommon<false, false, true>(TMEM8, RDRAM, textureStart, bytesPerRow, tmemStart, tmemStride, wordsPerRow, rowCount);
            }
        }
    }

    void RDP::loadTile(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t lrt) {
#ifdef LOG_LOAD_METHODS
        RT64_LOG_PRINTF("RDP::loadTile(tile %u, uls %u, ult %u, lrs %u, lrt %u)", tile, uls, ult, lrs, lrt);
#endif
        assert(tile < RDP_TILES);
        auto &t = tiles[tile];
        t.uls = uls;
        t.ult = ult;
        t.lrs = lrs;
        t.lrt = lrt;

        // Ignored by the hardware.
        if (t.uls > t.lrs) {
            return;
        }

#   ifdef ASSERT_LOAD_METHODS
        assert((t.uls != t.lrs) || ((t.uls & 0x3) == 0) && "Unknown and possibly undefined hardware behavior.");
        assert((t.ult != t.lrt) || ((t.ult & 0x3) == 0) && "Unknown hardware behavior.");
        assert((t.lrt <= t.lrt) && "Unknown hardware behavior.");
        assert((t.siz == texture.siz) && "Different tile and texture sizes are not currently supported.");
        assert((texture.siz != G_IM_SIZ_4b) && "4-bit texture image is not currently supported.");
        assert((t.fmt != G_IM_FMT_YUV) && "YUV is not currently supported.");
        assert(((t.siz != G_IM_SIZ_32b) || (t.fmt == G_IM_FMT_RGBA)) && "Other 32-bit formats than RGBA32 are not currently supported.");
#   endif

        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        const bool warningsEnabled = state->ext.userConfig->developerMode;
        if (warningsEnabled) {
            const uint32_t loadIndex = uint32_t(workload.drawData.loadOperations.size());
            if (t.siz != texture.siz) {
                CommandWarning warning = CommandWarning::format("Load Operation #%u: RDP::loadTile called with texture image siz %u and "
                    "tile descriptor #%u with siz %u. Pixel size mismatch might not work correctly.", loadIndex, texture.siz, tile, t.siz);

                warning.indexType = CommandWarning::IndexType::LoadIndex;
                warning.load.index = loadIndex;
                workload.commandWarnings.emplace_back(warning);
            }
        }

        // Perform the first step of the deferred operation.
        loadTileOperation(t, texture, true);

        // Store the operation.
        LoadOperation operation;
        operation.type = LoadOperation::Type::Tile;
        operation.tile = t;
        operation.texture = texture;
        auto &opTile = operation.operationTile;
        opTile.tile = tile;
        opTile.uls = uls;
        opTile.ult = ult;
        opTile.lrs = lrs;
        opTile.lrt = lrt;
        workload.drawData.loadOperations.emplace_back(operation);

        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }

    bool RDP::loadTileCopyCheck(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t lrt) {
        assert(tile < RDP_TILES);

        // Ignored by the hardware.
        if (uls > lrs) {
            return false;
        }

        const bool gpuCopiesEnabled = state->ext.emulatorConfig->framebuffer.copyWithGPU;
        if (!gpuCopiesEnabled) {
            return false;
        }

        // Current framebuffer pair must be flushed if we wish to do a tile copy with any of the bytes it uses.
        const auto &t = tiles[tile];
        const uint32_t bytesOffset = (uls >> 2) << texture.siz >> 1;
        const uint32_t bytesPerRow = texture.width << texture.siz >> 1;
        const uint32_t textureStart = texture.address + bytesOffset + bytesPerRow * (ult >> 2);
        const uint32_t rowCount = 1 + ((lrt >> 2) - (ult >> 2));
        const uint32_t tileWidth = ((lrs >> 2) - (uls >> 2));
        const uint32_t wordsPerRow = (tileWidth >> (4 - t.siz)) + 1;
        const uint32_t textureSize = (rowCount - 1) * bytesPerRow + (wordsPerRow << 3);
        const uint32_t textureEnd = textureStart + textureSize;
        checkImageOverlap(textureStart, textureEnd);

        Framebuffer *framebuffer = state->framebufferManager.findMostRecentContaining(textureStart, textureEnd);
        if (framebuffer != nullptr) {
            FramebufferTile fbTile;
            const bool RGBA32 = (t.siz == G_IM_SIZ_32b) && (t.fmt == G_IM_FMT_RGBA);
            const uint32_t lineShift = RGBA32 ? 1 : 0;
            const uint32_t lineWidth = t.line << ((4 + lineShift) - t.siz);
            return state->framebufferManager.makeFramebufferTile(framebuffer, textureStart, textureEnd, lineWidth, rowCount, fbTile, RGBA32);
        }
        else {
            return false;
        }
    }

    bool RDP::loadTileReplacementCheck(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t lrt, uint8_t imageSiz, uint8_t imageFmt, uint16_t imageLoad, uint16_t imagePal, uint64_t &replacementHash) {
        assert(tile < RDP_TILES);

        // Ignored by the hardware.
        if (uls > lrs) {
            return false;
        }

        const auto &t = tiles[tile];
        const uint32_t bytesOffset = (uls >> 2) << texture.siz >> 1;
        const uint32_t bytesPerRow = texture.width << texture.siz >> 1;
        const uint32_t textureStart = texture.address + bytesOffset + bytesPerRow * (ult >> 2);
        const uint32_t rowCount = 1 + ((lrt >> 2) - (ult >> 2));
        const uint32_t tileWidth = ((lrs >> 2) - (uls >> 2));
        const uint32_t wordsPerRow = (tileWidth >> (4 - t.siz)) + 1;
        const uint32_t textureSize = (rowCount - 1) * bytesPerRow + (wordsPerRow << 3);

        // Hash the entire texture's memory along with the parameters that affect its format.
        XXH3_state_t xxh3;
        XXH3_64bits_reset(&xxh3);
        XXH3_64bits_update(&xxh3, &state->RDRAM[textureStart], textureSize);
        XXH3_64bits_update(&xxh3, &imageSiz, sizeof(imageSiz));
        XXH3_64bits_update(&xxh3, &imageFmt, sizeof(imageFmt));
        XXH3_64bits_update(&xxh3, &imageLoad, sizeof(imageLoad));
        XXH3_64bits_update(&xxh3, &imagePal, sizeof(imagePal));
        replacementHash = XXH3_64bits_digest(&xxh3);

        // Return whether a replacement exists for this hash or not.
        return state->ext.textureCache->hasReplacement(replacementHash);
    }

    void RDP::loadBlock(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t dxt) {
#ifdef LOG_LOAD_METHODS
        RT64_LOG_PRINTF("RDP::loadBlock(tile %u, uls %u, ult %u, lrs %u, dxt %u)", tile, uls, ult, lrs, dxt);
#endif
        assert(tile < RDP_TILES);
        auto &t = tiles[tile];
        t.uls = uls;
        t.ult = ult;
        t.lrs = lrs;
        t.lrt = dxt;

        // Ignored by the hardware.
        if ((t.uls > t.lrs) || (t.lrs >= 0x800)) {
            return;
        }
        
#   ifdef ASSERT_LOAD_METHODS
        assert((t.uls != t.lrs) || ((t.uls & 0x3) == 0) && "Unknown and possibly undefined hardware behavior.");
        assert((t.siz == texture.siz) && "Different tile and texture sizes are not currently supported.");
        assert((texture.siz != G_IM_SIZ_4b) && "4-bit texture image is not currently supported.");
        assert((t.fmt != G_IM_FMT_YUV) && "YUV is not currently supported.");
        assert(((t.siz != G_IM_SIZ_32b) || (t.fmt == G_IM_FMT_RGBA)) && "Other 32-bit formats than RGBA32 are not currently supported.");
#   endif

        // Check for warnings in developer mode.
        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        const bool warningsEnabled = state->ext.userConfig->developerMode;
        if (warningsEnabled) {
            const uint32_t loadIndex = uint32_t(workload.drawData.loadOperations.size());
            if (t.siz != texture.siz) {
                CommandWarning warning = CommandWarning::format("Load Operation #%u: RDP::loadBlock called with texture image siz %u and "
                    "tile descriptor #%u with siz %u. Pixel size mismatch might not work correctly.", loadIndex, texture.siz, tile, t.siz);

                warning.indexType = CommandWarning::IndexType::LoadIndex;
                warning.load.index = loadIndex;
                workload.commandWarnings.emplace_back(warning);
            }
        }

        // Perform the first step of the deferred operation.
        loadBlockOperation(t, texture, true);

        // Store the operation.
        LoadOperation operation;
        operation.type = LoadOperation::Type::Block;
        operation.tile = t;
        operation.texture = texture;
        auto &opBlock = operation.operationBlock;
        opBlock.tile = tile;
        opBlock.uls = uls;
        opBlock.ult = ult;
        opBlock.lrs = lrs;
        opBlock.dxt = dxt;
        workload.drawData.loadOperations.emplace_back(operation);

        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }

    void RDP::loadTLUT(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t lrt) {
#ifdef LOG_LOAD_METHODS
        RT64_LOG_PRINTF("RDP::loadTLUT(tile %u, uls %u, ult %u, lrs %u, lrt %u)", tile, uls, ult, lrs, lrt);
#endif
        assert(tile < RDP_TILES);
        auto &t = tiles[tile];
        t.uls = uls;
        t.ult = ult;
        t.lrs = lrs;
        t.lrt = lrt;

#   ifdef ASSERT_LOAD_METHODS
        assert((texture.siz == G_IM_SIZ_16b) && "Non-16 bit textures are not currently supported.");
        assert((t.siz == G_IM_SIZ_4b) && "Non-4 bit tiles are not currently supported.");
#   endif
        
        // Check for warnings in developer mode.
        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        const bool warningsEnabled = state->ext.userConfig->developerMode;
        if (warningsEnabled) {
            const uint32_t loadIndex = uint32_t(workload.drawData.loadOperations.size());
            if (texture.siz != G_IM_SIZ_16b) {
                CommandWarning warning = CommandWarning::format("Load Operation #%u: RDP::loadTLUT called with incorrect texture image siz %u. "
                    "Loading TLUTs that don't use 16-bit formats might not work correctly.", loadIndex, texture.siz);

                warning.indexType = CommandWarning::IndexType::LoadIndex;
                warning.load.index = loadIndex;
                workload.commandWarnings.emplace_back(warning);
            }
            
            if (t.siz != G_IM_SIZ_4b) {
                CommandWarning warning = CommandWarning::format("Load Operation #%u: RDP::loadTLUT called with incorrect tile descriptor #%u with siz %u. "
                    "Loading TLUTs that don't use 4-bit formats as their tile size might not work correctly.", loadIndex, tile, t.siz);

                warning.indexType = CommandWarning::IndexType::LoadIndex;
                warning.load.index = loadIndex;
                workload.commandWarnings.emplace_back(warning);
            }
        }

        // Perform the first step of the deferred operation.
        loadTLUTOperation(t, texture, true);

        // Store the operation.
        LoadOperation operation;
        operation.type = LoadOperation::Type::TLUT;
        operation.tile = t;
        operation.texture = texture;
        auto &opTLUT = operation.operationTLUT;
        opTLUT.tile = tile;
        opTLUT.uls = uls;
        opTLUT.ult = ult;
        opTLUT.lrs = lrs;
        opTLUT.lrt = lrt;
        workload.drawData.loadOperations.emplace_back(operation);

        state->updateDrawStatusAttribute(DrawAttribute::Texture);
    }

    void RDP::setEnvColor(uint32_t color) {
        hlslpp::float4 &envColor = envColorStack[envColorStackSize - 1];
        envColor.x = ((color >> 24) & 0xFF) / 255.0f;
        envColor.y = ((color >> 16) & 0xFF) / 255.0f;
        envColor.z = ((color >> 8) & 0xFF) / 255.0f;
        envColor.w = ((color >> 0) & 0xFF) / 255.0f;
        state->updateDrawStatusAttribute(DrawAttribute::EnvColor);
    }

    void RDP::pushEnvColor() {
        if (envColorStackSize < RDP_EXTENDED_STACK_SIZE) {
            envColorStack[envColorStackSize] = envColorStack[envColorStackSize - 1];
            envColorStackSize++;
        }
    }

    void RDP::popEnvColor() {
        if (envColorStackSize > 1) {
            envColorStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::EnvColor);
        }
    }
    
    void RDP::setPrimColor(uint8_t lodFrac, uint8_t lodMin, uint32_t color) {
        hlslpp::float2 &primLOD = primLODStack[primColorStackSize - 1];
        primLOD.x = lodFrac / 256.0f;
        primLOD.y = lodMin / 32.0f;

        hlslpp::float4 &primColor = primColorStack[primColorStackSize - 1];
        primColor.x = ((color >> 24) & 0xFF) / 255.0f;
        primColor.y = ((color >> 16) & 0xFF) / 255.0f;
        primColor.z = ((color >> 8) & 0xFF) / 255.0f;
        primColor.w = ((color >> 0) & 0xFF) / 255.0f;
        state->updateDrawStatusAttribute(DrawAttribute::PrimColor);
    }

    void RDP::pushPrimColor() {
        if (primColorStackSize < RDP_EXTENDED_STACK_SIZE) {
            primColorStack[primColorStackSize] = primColorStack[primColorStackSize - 1];
            primLODStack[primColorStackSize] = primLODStack[primColorStackSize - 1];
            primColorStackSize++;
        }
    }

    void RDP::popPrimColor() {
        if (primColorStackSize > 1) {
            primColorStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::PrimColor);
        }
    }

    void RDP::setBlendColor(uint32_t color) {
        hlslpp::float4 &blendColor = blendColorStack[blendColorStackSize - 1];
        blendColor.x = ((color >> 24) & 0xFF) / 255.0f;
        blendColor.y = ((color >> 16) & 0xFF) / 255.0f;
        blendColor.z = ((color >> 8) & 0xFF) / 255.0f;
        blendColor.w = ((color >> 0) & 0xFF) / 255.0f;
        state->updateDrawStatusAttribute(DrawAttribute::BlendColor);
    }

    void RDP::pushBlendColor() {
        if (blendColorStackSize < RDP_EXTENDED_STACK_SIZE) {
            blendColorStack[blendColorStackSize] = blendColorStack[blendColorStackSize - 1];
            blendColorStackSize++;
        }
    }

    void RDP::popBlendColor() {
        if (blendColorStackSize > 1) {
            blendColorStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::BlendColor);
        }
    }

    void RDP::setFogColor(uint32_t color) {
        hlslpp::float4 &fogColor = fogColorStack[fogColorStackSize - 1];
        fogColor.x = ((color >> 24) & 0xFF) / 255.0f;
        fogColor.y = ((color >> 16) & 0xFF) / 255.0f;
        fogColor.z = ((color >> 8) & 0xFF) / 255.0f;
        fogColor.w = ((color >> 0) & 0xFF) / 255.0f;
        state->updateDrawStatusAttribute(DrawAttribute::FogColor);
    }

    void RDP::pushFogColor() {
        if (fogColorStackSize < RDP_EXTENDED_STACK_SIZE) {
            fogColorStack[fogColorStackSize] = fogColorStack[fogColorStackSize - 1];
            fogColorStackSize++;
        }
    }

    void RDP::popFogColor() {
        if (fogColorStackSize > 1) {
            fogColorStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::FogColor);
        }
    }

    void RDP::setFillColor(uint32_t color) {
        fillColorStack[fillColorStackSize - 1] = color;
        state->updateDrawStatusAttribute(DrawAttribute::FillColor);
    }

    void RDP::pushFillColor() {
        if (fillColorStackSize < RDP_EXTENDED_STACK_SIZE) {
            fillColorStack[fillColorStackSize] = fillColorStack[fillColorStackSize - 1];
            fillColorStackSize++;
        }
    }

    void RDP::popFillColor() {
        if (fillColorStackSize > 1) {
            fillColorStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::FillColor);
        }
    }

    void RDP::setOtherMode(uint32_t high, uint32_t low) {
        if (otherMode.H != high || otherMode.L != low) {
            otherMode.H = high;
            otherMode.L = low;
            state->updateDrawStatusAttribute(DrawAttribute::OtherMode);
        }
    }
    
    void RDP::setPrimDepth(uint16_t z, uint16_t dz) {
        const float Fixed15ToFloat = 1.0f / 32767.0f;
        const float Fixed16ToFloat = 1.0f / 65535.0f;
        hlslpp::float2 &primDepth = primDepthStack[primDepthStackSize - 1];
        primDepth.x = (z & 0x7FFFU) * Fixed15ToFloat;
        primDepth.y = (dz & 0xFFFFU) * Fixed16ToFloat;
        state->updateDrawStatusAttribute(DrawAttribute::PrimDepth);
    }

    void RDP::setScissor(uint8_t mode, int32_t ulx, int32_t uly, int32_t lrx, int32_t lry) {
        setScissor(mode, ulx, uly, lrx, lry, extended.global.scissor);
    }
    
    void RDP::setScissor(uint8_t mode, int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, const ExtendedAlignment &extAlignment) {
        FixedRect &scissorRect = scissorRectStack[scissorStackSize - 1];
        scissorRect.ulx = std::clamp(movedFromOrigin(ulx + extAlignment.leftOffset, extAlignment.leftOrigin), extAlignment.leftBound, extAlignment.rightBound);
        scissorRect.uly = std::clamp(uly + extAlignment.topOffset, extAlignment.topBound, extAlignment.bottomBound);
        scissorRect.lrx = std::clamp(movedFromOrigin(lrx + extAlignment.rightOffset, extAlignment.rightOrigin), extAlignment.leftBound, extAlignment.rightBound);
        scissorRect.lry = std::clamp(lry + extAlignment.bottomOffset, extAlignment.topBound, extAlignment.bottomBound);
        scissorModeStack[scissorStackSize - 1] = mode;
        extended.scissorLeftOriginStack[scissorStackSize - 1] = extAlignment.leftOrigin;
        extended.scissorRightOriginStack[scissorStackSize - 1] = extAlignment.rightOrigin;
        state->updateDrawStatusAttribute(DrawAttribute::Scissor);
    }

    void RDP::pushScissor() {
        if (scissorStackSize < RDP_EXTENDED_STACK_SIZE) {
            scissorRectStack[scissorStackSize] = scissorRectStack[scissorStackSize - 1];
            scissorModeStack[scissorStackSize] = scissorModeStack[scissorStackSize - 1];
            extended.scissorLeftOriginStack[scissorStackSize] = extended.scissorLeftOriginStack[scissorStackSize - 1];
            extended.scissorRightOriginStack[scissorStackSize] = extended.scissorRightOriginStack[scissorStackSize - 1];
            scissorStackSize++;
        }
    }

    void RDP::popScissor() {
        if (scissorStackSize > 1) {
            scissorStackSize--;
            state->updateDrawStatusAttribute(DrawAttribute::Scissor);
        }
    }

    FixedRect RDP::getEffectiveScissorRect() const {
        FixedRect scissorRect = scissorRectStack[scissorStackSize - 1];
        if (!scissorRect.isNull() && state->ext.enhancementConfig->rect.fixRectLR) {
            // Some games pass inclusive (width - 1, height - 1) to G_SETSCISSOR
            // (matching G_FILLRECT's inclusive convention), relying on the N64 VI
            // hardware's horizontal edge blanking to hide the unrendered final column.
            // Because RT64 presents the full framebuffer width without VI edge blanking,
            // snap a full-width scissor within 1 pixel of colorImage.width (and its
            // paired odd-height bottom edge) up to the exclusive boundary.
            const uint16_t leftOrigin = extended.scissorLeftOriginStack[scissorStackSize - 1];
            const uint16_t rightOrigin = extended.scissorRightOriginStack[scissorStackSize - 1];
            if ((leftOrigin == G_EX_ORIGIN_NONE) && (rightOrigin == G_EX_ORIGIN_NONE) && (colorImage.width >= 256)) {
                const int32_t ciWidthFixed = int32_t(colorImage.width) * 4;
                if ((scissorRect.ulx == 0) && (scissorRect.lrx < ciWidthFixed) && ((ciWidthFixed - scissorRect.lrx) <= 4)) {
                    const int32_t padX = ciWidthFixed - scissorRect.lrx;
                    scissorRect.lrx = ciWidthFixed;
                    if ((scissorRect.uly == 0) && (scissorRect.lry >= 120 * 4) && ((scissorRect.lry & 3) == 0) && (((scissorRect.lry >> 2) & 1) == 1)) {
                        scissorRect.lry += padX;
                    }
                }
            }
        }
        return scissorRect;
    }

    void RDP::setConvert(int32_t k0, int32_t k1, int32_t k2, int32_t k3, int32_t k4, int32_t k5) {
        convertK[0] = k0;
        convertK[1] = k1;
        convertK[2] = k2;
        convertK[3] = k3;
        convertK[4] = k4;
        convertK[5] = k5;
        state->updateDrawStatusAttribute(DrawAttribute::Convert);
    }

    void RDP::setKeyR(uint32_t cR, uint32_t sR, uint32_t wR) {
        // Width is ignored until its exact purpose is understood on the chroma keying process.
        keyCenter.x = cR / 255.0f;
        keyScale.x = sR / 255.0f;
        state->updateDrawStatusAttribute(DrawAttribute::Key);
    }

    void RDP::setKeyGB(uint32_t cG, uint32_t sG, uint32_t wG, uint32_t cB, uint32_t sB, uint32_t wB) {
        // Width is ignored until its exact purpose is understood on the chroma keying process.
        keyCenter.y = cG / 255.0f;
        keyCenter.z = cB / 255.0f;
        keyScale.y = sG / 255.0f;
        keyScale.z = sB / 255.0f;
        state->updateDrawStatusAttribute(DrawAttribute::Key);
    }

    void RDP::fillRect(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry) {
        fillRect(ulx, uly, lrx, lry, extended.global.rect);
    }

    void RDP::fillRect(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, const ExtendedAlignment &extAlignment) {
#   ifdef LOG_FILLRECT_METHODS
        RT64_LOG_PRINTF("RDP::fillRect(ulx %d, uly %d, lrx %d, lry %d)", ulx, uly, lrx, lry);
#   endif

        // Filter out incorrect rectangles.
        if ((lrx < ulx) || (lry < uly)) {
            return;
        }

        int32_t mode = (otherMode.H & (3U << G_MDSFT_CYCLETYPE));
        if ((mode == G_CYC_COPY) || (mode == G_CYC_FILL)) {
            lrx |= 3;
            lry |= 3;
        }

        drawRect(ulx, uly, lrx, lry, 0, 0, 0, 0, false, extAlignment);
    }

    void RDP::setRectAlign(const ExtendedAlignment &extAlignment) {
        extended.global.rect = extAlignment;
    }

    void RDP::setScissorAlign(const ExtendedAlignment &extAlignment) {
        extended.global.scissor = extAlignment;
    }

    void RDP::setRectAspect(uint8_t aspect) {
        extended.global.rectAspect = aspect;
    }

    void RDP::setScissorAspect(uint8_t aspect) {
        extended.global.scissorAspect = aspect;
    }

    void RDP::forceUpscale2D(bool force) {
        extended.drawExtendedFlags.forceUpscale2D = force;
        state->updateDrawStatusAttribute(DrawAttribute::ExtendedFlags);
    }
    
    void RDP::forceTrueBilerp(uint8_t mode) {
        extended.drawExtendedFlags.forceTrueBilerp = mode;
        state->updateDrawStatusAttribute(DrawAttribute::ExtendedFlags);
    }

    void RDP::forceScaleLOD(bool force) {
        extended.drawExtendedFlags.forceScaleLOD = force;
        state->updateDrawStatusAttribute(DrawAttribute::ExtendedFlags);
    }

    void RDP::clearExtended() {
        extended.scissorLeftOriginStack[0] = G_EX_ORIGIN_NONE;
        extended.scissorRightOriginStack[0] = G_EX_ORIGIN_NONE;
        extended.drawExtendedFlags = {};
        extended.global.rect = ExtendedAlignment();
        extended.global.scissor = ExtendedAlignment();
        extended.global.rectAspect = G_EX_ASPECT_AUTO;
        extended.global.scissorAspect = G_EX_ASPECT_AUTO;
    }
    
    void RDP::drawTris(uint32_t triCount, const float *pos, const float *tc, const float *col, uint8_t tile, uint8_t levels) {
        // Levels is expected to be above 0 elsewhere.
        levels += 1;

        // Check if the texture needs to be updated.
        DrawCall &drawCall = state->drawCall;
        if (!drawCall.textureOn || (drawCall.textureTile != tile) || (drawCall.textureLevels != levels)) {
            drawCall.textureOn = 1;
            drawCall.textureTile = tile;
            drawCall.textureLevels = levels;
            state->updateDrawStatusAttribute(DrawAttribute::Texture);
        }

        // Check if framebuffer pair must be changed.
        checkFramebufferPair();

        // Change projection to triangles.
        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        FramebufferPair &fbPair = workload.fbPairs[workload.currentFramebufferPairIndex()];
        if (!fbPair.inProjection(0, Projection::Type::Triangle)) {
            state->flush();
            fbPair.changeProjection(0, Projection::Type::Triangle);
        }

        bool flushedState = state->checkDrawState();

        // We only change these once the draw state has been checked.
        drawCall.minWorldMatrix = 0;
        drawCall.maxWorldMatrix = 0;

        if (flushedState) {
            state->loadDrawState();
        }

        auto &triPosFloats = workload.drawData.triPosFloats;
        auto &triTcFloats = workload.drawData.triTcFloats;
        auto &triColorFloats = workload.drawData.triColorFloats;
        const uint32_t PosFloatsPerVertex = 4;
        const uint32_t TcFloatsPerVertex = 2;
        const uint32_t ColFloatsPerVertex = 4;
        const uint32_t PosFloatsPerTri = PosFloatsPerVertex * 3;
        const uint32_t TcFloatsPerTri = TcFloatsPerVertex * 3;
        const uint32_t ColFloatsPerTri = ColFloatsPerVertex * 3;
        triPosFloats.insert(triPosFloats.end(), pos, pos + triCount * PosFloatsPerTri);
        triTcFloats.insert(triTcFloats.end(), tc, tc + triCount * TcFloatsPerTri);
        triColorFloats.insert(triColorFloats.end(), col, col + triCount * ColFloatsPerTri);
        drawCall.triangleCount += triCount;

        const FixedRect scissorRect = getEffectiveScissorRect();
        if (!scissorRect.isNull()) {
            fbPair.scissorRect.merge(scissorRect);

            FixedRect drawRect;
            for (uint32_t i = 0; i < triCount * 3; i++) {
                drawRect.ulx = std::min(drawRect.ulx, int32_t(pos[i * PosFloatsPerVertex + 0] * 4.0f));
                drawRect.uly = std::min(drawRect.uly, int32_t(pos[i * PosFloatsPerVertex + 1] * 4.0f));
                drawRect.lrx = std::max(drawRect.lrx, int32_t(ceilf(pos[i * PosFloatsPerVertex + 0]) * 4.0f));
                drawRect.lry = std::max(drawRect.lry, int32_t(ceilf(pos[i * PosFloatsPerVertex + 1]) * 4.0f));
            }

            const FixedRect intRect = scissorRect.intersection(drawRect);
            if (!intRect.isNull()) {
                fbPair.drawColorRect.merge(intRect);
                if (otherMode.zUpd()) {
                    fbPair.drawDepthRect.merge(intRect);
                }
            }
        }
    }

    void RDP::drawRect(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, int16_t uls, int16_t ult, int16_t dsdx, int16_t dtdy, bool flip) {
        drawRect(ulx, uly, lrx, lry, uls, ult, dsdx, dtdy, flip, extended.global.rect);
    }
    
    void RDP::drawRect(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, int16_t uls, int16_t ult, int16_t dsdx, int16_t dtdy, bool flip, const ExtendedAlignment &extAlignment) {
        // Round down the left and top coordinates in fill mode or copy mode.
        const bool usesFillMode = (otherMode.cycleType() == G_CYC_FILL);
        const bool usesCopyMode = (otherMode.cycleType() == G_CYC_COPY);
        if (usesFillMode || usesCopyMode) {
            ulx &= ~3;
            uly &= ~3;
        }

        // Add global offsets to the coordinates.
        ulx += extAlignment.leftOffset;
        uly += extAlignment.topOffset;
        lrx += extAlignment.rightOffset;
        lry += extAlignment.bottomOffset;

        // There's a very common error in many games where rectangles are incorrectly configured with one
        // less pixel than what's required to fill out the screen because other rectangle methods under
        // different modes require adding an extra coordinate. Since this behavior often breaks detection
        // for widescreen hacks, an enhancement option to fix them is available given they're within the
        // tolerance of one pixel from the scissor coordinates.
        const FixedRect scissorRect = getEffectiveScissorRect();
        const bool fixRectLR = state->ext.enhancementConfig->rect.fixRectLR;
        if (!scissorRect.isNull() && fixRectLR) {
            if ((abs(scissorRect.lrx - lrx) <= 4) && (ulx < scissorRect.lrx)) {
                lrx = scissorRect.lrx;
            }

            if ((abs(scissorRect.lry - lry) <= 4) && (uly < scissorRect.lry)) {
                lry = scissorRect.lry;
            }
        }

        const FixedRect drawRect(movedFromOrigin(ulx, extAlignment.leftOrigin), uly, movedFromOrigin(lrx, extAlignment.rightOrigin), lry);
        if (drawRect.isEmpty()) {
            return;
        }

        // Check if framebuffer pair must be changed.
        checkFramebufferPair();

        // We always flush on any rectangle as we want to have the individual calls.
        state->flush();

        // Change projection to rectangle.
        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        FramebufferPair &fbPair = workload.fbPairs[workload.currentFramebufferPairIndex()];
        if (!fbPair.inProjection(0, Projection::Type::Rectangle)) {
            fbPair.changeProjection(0, Projection::Type::Rectangle);
        }

        if (!scissorRect.isNull()) {
            fbPair.scissorRect.merge(scissorRect);

            const FixedRect intRect = scissorRect.intersection(drawRect);
            if (!intRect.isNull()) {
                fbPair.drawColorRect.merge(intRect);
                if (otherMode.zUpd()) {
                    fbPair.drawDepthRect.merge(intRect);
                }
            }
        }
        
        bool flushedState = state->checkDrawState();

        // We only change these once the draw state has been checked.
        DrawCall &drawCall = state->drawCall;
        drawCall.minWorldMatrix = 0;
        drawCall.maxWorldMatrix = 0;
        drawCall.rect = drawRect;
        drawCall.rectDsdx = dsdx;
        drawCall.rectDtdy = dtdy;
        drawCall.rectLeftOrigin = extAlignment.leftOrigin;
        drawCall.rectRightOrigin = extAlignment.rightOrigin;
        drawCall.rectAspect = extended.global.rectAspect;
        drawCall.scissorAspect = extended.global.scissorAspect;

        if (flushedState) {
            state->loadDrawState();
        }

        auto &triPosFloats = workload.drawData.triPosFloats;
        auto &triTcFloats = workload.drawData.triTcFloats;
        auto &triColorFloats = workload.drawData.triColorFloats;
        static const float rectPosFloats[] = {
            -1.0f, 1.0f, 0.0f, 1.0f,
            1.0f, 1.0f, 0.0f, 1.0f,
            -1.0f, -1.0f, 0.0f, 1.0f,
            1.0f, -1.0f, 0.0f, 1.0f,
            1.0f, 1.0f, 0.0f, 1.0f,
            -1.0f, -1.0f, 0.0f, 1.0f
        };

        static const float rectColorFloats[] = {
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f
        };

        triPosFloats.insert(triPosFloats.end(), rectPosFloats, rectPosFloats + std::size(rectPosFloats));
        triColorFloats.insert(triColorFloats.end(), rectColorFloats, rectColorFloats + std::size(rectColorFloats));

        const int32_t rectWidth10_2 = (usesFillMode || usesCopyMode)
            ? (drawRect.width(true, true) << 2)
            : (drawRect.lrx - drawRect.ulx);
        const int32_t rectHeight10_2 = (usesFillMode || usesCopyMode)
            ? (drawRect.height(true, true) << 2)
            : (drawRect.lry - drawRect.uly);
        const int32_t uvWidth = flip ? rectHeight10_2 : rectWidth10_2;
        const int32_t uvHeight = flip ? rectWidth10_2 : rectHeight10_2;
        const int32_t lrs = ((uls << 7) + dsdx * uvWidth) >> 7;
        const int32_t lrt = ((ult << 7) + dtdy * uvHeight) >> 7;
        // [IJIM texrect_subpixel] Do not add a full-scanline vFractionOffset
        // when uly has fractional 10.2 bits: real N64 RDP renders the partial
        // top scanline floor(uly/4) at t=ult (row 0), whereas jumping v1 by a
        // full dtdy (+1.31 texels at 448x336) clips row 0..1 of tight HUD
        // sprites such as backdrop/a_3 ("HANG", 53x15).
        const float vFractionOffset = 0.0f;
        float u1 = uls / 32.0f;
        float v1 = ult / 32.0f + vFractionOffset;
        float u2 = lrs / 32.0f;
        float v2 = lrt / 32.0f + vFractionOffset;
        triTcFloats.emplace_back(u1);
        triTcFloats.emplace_back(v1);
        triTcFloats.emplace_back(flip ? u1 : u2);
        triTcFloats.emplace_back(flip ? v2 : v1);
        triTcFloats.emplace_back(flip ? u2 : u1);
        triTcFloats.emplace_back(flip ? v1 : v2);
        triTcFloats.emplace_back(u2);
        triTcFloats.emplace_back(v2);
        triTcFloats.emplace_back(flip ? u1 : u2);
        triTcFloats.emplace_back(flip ? v2 : v1);
        triTcFloats.emplace_back(flip ? u2 : u1);
        triTcFloats.emplace_back(flip ? v1 : v2);
        drawCall.triangleCount += 2;

        // Update the tracked texcoords for the used tiles. Use scissor intersection to figure out 
        // what the bounds of the real sampling will be if necessary.
        const bool computeIntersection = !scissorRect.isNull() && !scissorRect.fullyInside(drawRect);
        if (computeIntersection) {
            const FixedRect intersectionRect = scissorRect.intersection(drawRect);
            if (!intersectionRect.isNull()) {
                const int32_t leftPixels = intersectionRect.left(true) - drawRect.left(true);
                const int32_t topPixels = intersectionRect.top(true) - drawRect.top(true);
                const int32_t rightPixels = intersectionRect.right(true) - drawRect.left(true);
                const int32_t bottomPixels = intersectionRect.bottom(true) - drawRect.top(true);
                const float intU1 = (((uls << 7) + dsdx * ((flip ? topPixels : leftPixels) << 2)) >> 7) / 32.0f;
                const float intV1 = (((ult << 7) + dtdy * ((flip ? leftPixels : topPixels) << 2)) >> 7) / 32.0f + vFractionOffset;
                const float intU2 = (((uls << 7) + dsdx * ((flip ? bottomPixels : rightPixels) << 2)) >> 7) / 32.0f;
                const float intV2 = (((ult << 7) + dtdy * ((flip ? rightPixels : bottomPixels) << 2)) >> 7) / 32.0f + vFractionOffset;
                updateCallTexcoords(intU1, intV1);
                updateCallTexcoords(intU2, intV2);
            }
        }
        else {
            updateCallTexcoords(u1, v1);
            updateCallTexcoords(u2, v2);
        }
    }

    void RDP::drawTexRect(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, uint8_t tile, int16_t uls, int16_t ult, int16_t dsdx, int16_t dtdy, bool flip) {
        drawTexRect(ulx, uly, lrx, lry, tile, uls, ult, dsdx, dtdy, flip, extended.global.rect);
    }
    
    void RDP::drawTexRect(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, uint8_t tile, int16_t uls, int16_t ult, int16_t dsdx, int16_t dtdy, bool flip, const ExtendedAlignment &extAlignment) {
#   ifdef LOG_TEXRECT_METHODS
        RT64_LOG_PRINTF("RDP::drawTexRect(ulx %d, uly %d, lrx %d, lry %d, tile %u, uls %d, ult %d, dsdx %d, dtdy %d, flip %u)", ulx, uly, lrx, lry, tile, uls, ult, dsdx, dtdy, flip);
#   endif

        // [IJIM dlTexture] Texrect census (env IJIM_DLTEX_RECT=1):
        // logs rect + live tile descriptor + current texture image.
        static const bool ijimDlTexRect = (std::getenv("IJIM_DLTEX_RECT") != nullptr);
        if (ijimDlTexRect) {
            static uint64_t ijimRectSeq = 0;
            const auto &tt = tiles[tile];
            fprintf(stderr, "[dltex-rect] seq=%llu ul=(%d,%d) lr=(%d,%d) tile=%u uls=%d ult=%d dsdx=%d dtdy=%d flip=%d cyc=%u | tile fmt=%u siz=%u line=%u tmem=%u uls=%u ult=%u lrs=%u lrt=%u masks=%u maskt=%u shifts=%u shiftt=%u cms=%u cmt=%u | texImg fmt=%u siz=%u w=%u addr=0x%x | texOn=%d\n",
                (unsigned long long)++ijimRectSeq, ulx, uly, lrx, lry, tile, uls, ult, dsdx, dtdy, flip ? 1 : 0,
                uint32_t(otherMode.cycleType()),
                tt.fmt, tt.siz, tt.line, tt.tmem, tt.uls, tt.ult, tt.lrs, tt.lrt, tt.masks, tt.maskt, tt.shifts, tt.shiftt, tt.cms, tt.cmt,
                texture.fmt, texture.siz, texture.width, texture.address,
                state->drawCall.textureOn ? 1 : 0);
            fflush(stderr);
        }
        // Check if the texture needs to be updated.
        DrawCall &drawCall = state->drawCall;
        if (!drawCall.textureOn || (drawCall.textureTile != tile) || (drawCall.textureLevels != 1)) {
            drawCall.textureOn = 1;
            drawCall.textureTile = tile;
            drawCall.textureLevels = 1;
            state->updateDrawStatusAttribute(DrawAttribute::Texture);
        }
        
        // Divide dsdx by 4 and add an extra pixel to the edges if it uses copy mode.
        const bool usesCopyMode = (otherMode.cycleType() == G_CYC_COPY);
        if (usesCopyMode) {
            dsdx >>= 2;
            lrx |= 3;
            lry |= 3;
        }

        drawRect(ulx, uly, lrx, lry, uls, ult, dsdx, dtdy, flip, extAlignment);
    }

    void RDP::updateCallTexcoords(float u, float v) {
        const int workloadCursor = state->ext.workloadQueue->writeCursor;
        Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
        for (uint32_t t = 0; t < state->drawCall.tileCount; t++) {
            DrawCallTile &callTile = workload.drawData.callTiles[state->drawCall.tileIndex + t];
            callTile.minTexcoord.x = std::min(callTile.minTexcoord.x, int(u));
            callTile.minTexcoord.y = std::min(callTile.minTexcoord.y, int(v));
            callTile.maxTexcoord.x = std::max(callTile.maxTexcoord.x, int(ceilf(u)));
            callTile.maxTexcoord.y = std::max(callTile.maxTexcoord.y, int(ceilf(v)));
        }
    }
};
