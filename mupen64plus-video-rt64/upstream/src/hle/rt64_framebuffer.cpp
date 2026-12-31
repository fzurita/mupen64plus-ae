//
// RT64
//

#include "rt64_framebuffer.h"

#include <algorithm>
#include <cassert>
#include <memory.h>
#include <stdlib.h>

#include "xxHash/xxh3.h"

#include "common/rt64_common.h"
#include "common/rt64_elapsed_timer.h"
#include "gbi/rt64_f3d.h"

#include "render/rt64_render_worker.h"

#ifdef __GNUC__
#define _byteswap_ulong __builtin_bswap32
#endif

#ifndef NDEBUG
//# define DUMP_RAW_RDRAM
#endif

namespace RT64 {
    // Framebuffer

    Framebuffer::Framebuffer() {
        addressStart = 0;
        addressEnd = 0;
        siz = 0;
        width = 0;
        height = 0;
        maxHeight = 0;
        readHeight = 0;
        modifiedBytes = 0;
        RAMBytes = 0;
        RAMHash = 0;
        ditherPatterns.fill(0);
        lastWriteType = Type::None;
        lastWriteFmt = 0;
        lastWriteTimestamp = 0;
        widthChanged = false;
        sizChanged = false;
        rdramChanged = false;
        interpolationEnabled = false;
        everUsedAsDepth = false;
    }

    Framebuffer::~Framebuffer() { }

    uint32_t Framebuffer::imageRowBytes(uint32_t rowWidth) const {
        return rowWidth << siz >> 1;
    }

    bool Framebuffer::contains(uint32_t start, uint32_t end) const {
        return (start >= addressStart) && (end <= addressEnd);
    }

    bool Framebuffer::overlaps(uint32_t start, uint32_t end) const {
        return (addressStart < end) && (addressEnd > start);
    }

    void Framebuffer::discardLastWrite() {
        lastWriteType = Type::None;
        lastWriteRect.reset();
    }

    bool Framebuffer::isLastWriteDifferent(Framebuffer::Type newType) const {
        return (lastWriteType != Type::None) && (lastWriteType != newType);
    }

    uint32_t Framebuffer::copyRAMToNativeAndChanges(RenderWorker *worker, FramebufferChange &fbChange, const uint8_t *src, uint32_t rowStart, uint32_t rowCount, uint8_t fmt, bool invalidateTargets, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);
        assert(src != nullptr);

        // Swap the endianness from the source.
        const uint32_t nativeSize = NativeTarget::getNativeSize(width, rowCount, siz);
        if (nativeSwappedRAM.size() < nativeSize) {
            nativeSwappedRAM.resize(nativeSize);
        }

        const uint32_t *srcWords = reinterpret_cast<const uint32_t *>(src);
        uint32_t *dstWords = reinterpret_cast<uint32_t *>(nativeSwappedRAM.data());
        uint32_t wordsToSwap = nativeSize / sizeof(uint32_t);
        while (wordsToSwap > 0) {
            *dstWords = _byteswap_ulong(*srcWords);
            wordsToSwap--;
            srcWords++;
            dstWords++;
        }

        uint32_t differentPixels = nativeTarget.copyFromRAM(worker, fbChange, width, rowCount, rowStart, siz, fmt, nativeSwappedRAM.data(), invalidateTargets, shaderLibrary);
        return differentPixels;
    }

    FramebufferChange *Framebuffer::readChangeFromBytes(RenderWorker *worker, FramebufferChangePool &fbChangePool, Type type, uint8_t fmt, const uint8_t *src, uint32_t rowStart, uint32_t rowCount, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);
        assert(src != nullptr);
        
        FramebufferChange &changeUsed = fbChangePool.use(worker, (type == Type::Depth) ? FramebufferChange::Type::Depth : FramebufferChange::Type::Color, width, rowCount, shaderLibrary->usesHDR);
        uint32_t readPixels = copyRAMToNativeAndChanges(worker, changeUsed, src, rowStart, rowCount, fmt, true, shaderLibrary);
        if (readPixels > 0) {
            return &changeUsed;
        }
        else {
            return nullptr;
        }
    }

    FramebufferChange *Framebuffer::readChangeFromStorage(RenderWorker *worker, const FramebufferStorage &fbStorage, FramebufferChangePool &fbChangePool,
        Type type, uint8_t fmt, uint32_t maxFbPairIndex, uint32_t rowStart, uint32_t rowCount, const ShaderLibrary *shaderLibrary)
    {
        assert(worker != nullptr);

        uint32_t rowBytes = imageRowBytes(width);
        const FramebufferStorage::Handle *storageHandle = fbStorage.get(maxFbPairIndex, addressStart + rowBytes * rowStart);
        if (storageHandle != nullptr && rowBytes > 0) {
            const uint32_t maxRows = storageHandle->size / rowBytes;
            if (rowCount > maxRows) {
                rowCount = maxRows;
            }
            if (rowCount == 0) {
                return nullptr;
            }
            const uint8_t *RDRAM = fbStorage.getRDRAM(*storageHandle);
            return readChangeFromBytes(worker, fbChangePool, type, fmt, RDRAM, rowStart, rowCount, shaderLibrary);
        }
        else {
            return nullptr;
        }
    }

    void Framebuffer::copyRenderTargetToNative(RenderWorker *worker, RenderTarget *target, uint32_t dstRowWidth, uint32_t dstRowStart, uint32_t dstRowEnd, uint8_t fmt, uint32_t ditherRandomSeed, const ShaderLibrary *shaderLibrary) {
        assert(worker != nullptr);
        assert(target != nullptr);
        assert(dstRowStart < height);
        assert(dstRowEnd <= height);

        nativeTarget.copyToNative(worker, target, dstRowWidth, dstRowStart, dstRowEnd, siz, fmt, bestDitherPattern(), ditherRandomSeed, shaderLibrary);
    }

    void Framebuffer::copyNativeToRAM(uint8_t *dst, uint32_t dstRowWidth, uint32_t dstRowStart, uint32_t dstRowEnd) {
        assert(dst != nullptr);
        assert(dstRowStart < height);
        assert(dstRowEnd <= height);

        // Copy native target to RDRAM.
        uint8_t *dstBytes = dst + dstRowStart * imageRowBytes(dstRowWidth);
        uint32_t *dstWords = reinterpret_cast<uint32_t *>(dstBytes);
        uint32_t bytesToSwap = (dstRowEnd - dstRowStart) * imageRowBytes(dstRowWidth);
        uint32_t dstFirstWord = dstWords[0];
        nativeTarget.copyToRAM(dstRowStart, dstRowEnd, dstRowWidth, siz, dstBytes);

        // Write back to RDRAM by swapping every word.
        if (bytesToSwap >= sizeof(uint32_t)) {
            uint32_t wordsToSwap = (bytesToSwap) / sizeof(uint32_t);
            while (wordsToSwap > 0) {
                *dstWords = _byteswap_ulong(*dstWords);
                wordsToSwap--;
                dstWords++;
            }
        }
        // Special case when the total amount of bytes is smaller than a word.
        else {
            uint8_t *dstFirstWordU8 = reinterpret_cast<uint8_t *>(&dstFirstWord);
            for (uint32_t i = 0; i < bytesToSwap; i++) {
                dstFirstWordU8[i ^ 3] = dstBytes[i];
            }

            dstWords[0] = dstFirstWord;
        }

#   ifdef DUMP_RAW_RDRAM
        char path[1024];
        snprintf(path, sizeof(path), "dumps/FB_0x%X_W_%d_H_%d_SIZ_%d.rdram", addressStart, dstRowWidth, height, siz);
        FILE *fp = fopen(path, "wb");
        fwrite(dst, imageRowBytes(dstRowWidth) * dstRowEnd, 1, fp);
        fclose(fp);
#   endif
    }

    void Framebuffer::clearChanged() {
        widthChanged = false;
        sizChanged = false;
        rdramChanged = false;
    }

    void Framebuffer::markFBInfoWrite(uint32_t physAddr, uint32_t byteSize) {
        if ((width == 0) || (height == 0) || (byteSize == 0) ||
            (siz < G_IM_SIZ_8b) || (siz > G_IM_SIZ_32b) ||
            (physAddr < addressStart) || (physAddr >= addressEnd)) {
            return;
        }

        const uint32_t pixelCount = width * height;
        if ((fbInfoWriteMaskWidth != width) || (fbInfoWriteMaskHeight != height) || (fbInfoWriteMask.size() != pixelCount)) {
            fbInfoWriteMask.assign(pixelCount, 0);
            fbInfoWriteMaskWidth = width;
            fbInfoWriteMaskHeight = height;
            fbInfoWriteCount = 0;
        }

        auto markPixel = [&](uint32_t p) {
            if ((p < pixelCount) && (fbInfoWriteMask[p] == 0)) {
                fbInfoWriteMask[p] = 1;
                fbInfoWriteCount++;
            }
        };

        const uint32_t relOff = physAddr - addressStart;
        if (siz == G_IM_SIZ_16b) {
            if (byteSize == 2u) {
                // mupen64plus-core write_rdram_fb passes host little-endian byte offset (S16 = 2),
                // so host halfword index h corresponds to logical N64 pixel (h ^ 1).
                markPixel((relOff >> 1) ^ 1u);
            }
            else if (byteSize == 1u) {
                // Host byte offset (S8 = 3) maps to logical N64 byte (relOff ^ 3).
                markPixel((relOff ^ 3u) >> 1);
            }
            else {
                const uint32_t pStart = relOff >> 1;
                const uint32_t pEnd = std::min<uint32_t>(pixelCount, (relOff + byteSize + 1u) >> 1);
                for (uint32_t p = pStart; p < pEnd; p++) {
                    markPixel(p);
                }
            }
        }
        else if (siz == G_IM_SIZ_32b) {
            const uint32_t pStart = relOff >> 2;
            const uint32_t pEnd = std::min<uint32_t>(pixelCount, (relOff + byteSize + 3u) >> 2);
            for (uint32_t p = pStart; p < pEnd; p++) {
                markPixel(p);
            }
        }
        else if (siz == G_IM_SIZ_8b) {
            if (byteSize == 1u) {
                markPixel(relOff ^ 3u);
            }
            else if (byteSize == 2u) {
                markPixel(relOff ^ 3u);
                markPixel((relOff + 1u) ^ 3u);
            }
            else {
                const uint32_t pEnd = std::min<uint32_t>(pixelCount, relOff + byteSize);
                for (uint32_t p = relOff; p < pEnd; p++) {
                    markPixel(p);
                }
            }
        }
    }

    void Framebuffer::clearFBInfoWrites() {
        if (fbInfoWriteCount > 0) {
            std::fill(fbInfoWriteMask.begin(), fbInfoWriteMask.end(), 0);
            fbInfoWriteCount = 0;
        }
    }

    void Framebuffer::addDitherPatterns(const std::array<uint32_t, 4> &extraPatterns) {
        for (uint32_t i = 0; i < ditherPatterns.size(); i++) {
            ditherPatterns[i] += extraPatterns[i];
        }
    }
    
    uint32_t Framebuffer::bestDitherPattern() const {
        return std::max_element(ditherPatterns.begin(), ditherPatterns.end()) - ditherPatterns.begin();
    }

    // FramebufferTile

    bool FramebufferTile::valid() const {
        return (bottom > top) && (right > left);
    }

    uint64_t FramebufferTile::hash() const {
        return XXH3_64bits(this, sizeof(FramebufferTile));
    }
};