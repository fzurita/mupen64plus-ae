//
// RT64
//

#pragma once

#include <array>
#include <stdint.h>

#include "render/rt64_native_target.h"

#include "rt64_framebuffer_changes.h"
#include "rt64_framebuffer_storage.h"

namespace RT64 {
    struct RenderTarget;

    struct TileCopyCache {
        std::unordered_map<uint64_t, uint64_t> tileCopies;
        uint64_t usedTimestamp = 0;
        uint64_t writeTimestamp = 0;

        void update(uint64_t newUsedTimestamp, uint64_t newWriteTimestamp) {
            if ((usedTimestamp != newUsedTimestamp) || (writeTimestamp != newWriteTimestamp)) {
                tileCopies.clear();
                usedTimestamp = newUsedTimestamp;
                writeTimestamp = newWriteTimestamp;
            }
        }
    };

    struct Framebuffer {
        enum class Type {
            None,
            Color,
            Depth
        };

        uint32_t addressStart;
        uint32_t addressEnd;
        uint8_t siz;
        uint32_t width;
        uint32_t height;
        uint32_t maxHeight;
        uint32_t readHeight;
        NativeTarget nativeTarget;
        std::vector<uint8_t> nativeSwappedRAM;
        FixedRect lastWriteRect;
        uint8_t lastWriteFmt;
        Type lastWriteType;
        uint64_t lastWriteTimestamp;
        uint32_t modifiedBytes;
        uint32_t RAMBytes;
        uint64_t RAMHash;
        std::array<uint32_t, 4> ditherPatterns;
        TileCopyCache tileCopyCache;
        bool widthChanged;
        bool sizChanged;
        bool rdramChanged;
        bool interpolationEnabled;
        bool everUsedAsDepth;
        // [IJIM fbLifecycle fix] Set by FramebufferManager::get() on
        // width/siz change; consumed by State::fullSync's first pair
        // at the new geometry (stale-RAM upload skip). See patch.
        bool ijimWidthResetPending = false;
        // [IJIM pcPortPerf] True iff nativeTarget holds the latest GPU-written
        // pixels (copyRenderTargetToNative ran). When false, CPU RDRAM writes
        // to this range mean the buffer was repurposed and can be discarded
        // without a GPU diff round-trip.
        bool ijimNativeSynced = false;
        // [IJIM fbReadback] Set after on-demand GPU->RDRAM readback so the
        // next State::checkRDRAM() updates RAMHash without discarding the
        // live GPU RenderTarget (prevents pause-menu flicker / scratchFb).
        bool ijimIgnoreNextRamDiff = false;
        // Exact per-pixel mask of CPU writes trapped via Mupen64Plus FBWrite.
        // Lets RT64 composite CPU framebuffer draws (e.g. Dr. Mario 64 pills)
        // directly onto the high-res RenderTarget without a synchronous 1x pass.
        std::vector<uint8_t> fbInfoWriteMask;
        uint32_t fbInfoWriteMaskWidth = 0;
        uint32_t fbInfoWriteMaskHeight = 0;
        uint32_t fbInfoWriteCount = 0;
        std::unique_ptr<RenderBuffer> fbInfoPixelStaging;
        uint64_t fbInfoPixelStagingSize = 0;
        std::unique_ptr<RenderBuffer> fbInfoBoolStaging;
        uint64_t fbInfoBoolStagingSize = 0;
        // True iff the GPU has rendered into this framebuffer since the last CPU
        // readback (onFBRead) or CPU write (onFBWrite). Prevents onFBRead from
        // clobbering repurposed RDRAM (e.g. Pokemon Snap reusing a retired depth
        // buffer as heap/stack across scene transitions).
        bool fbInfoGpuDirty = false;
        uint64_t fbInfoLastWorkloadId = 0;
        // CPU-side copy of the last synced RDRAM bytes (in host RDRAM layout)
        // so State::checkRDRAM() can detect >=25% full-buffer discards (e.g.
        // bzero / repurposed memory) on the CPU without a synchronous GPU diff stall.
        std::vector<uint8_t> lastRAMSnapshot;

        Framebuffer();
        ~Framebuffer();
        void updateRAMSnapshot(const uint8_t *ramBytes, uint32_t rowStart, uint32_t rowEnd, uint32_t rowWidth);
        uint32_t countChangedPixelsCPU(const uint8_t *ramBytes, uint32_t rowCount) const;
        uint32_t imageRowBytes(uint32_t rowWidth) const;
        bool contains(uint32_t start, uint32_t end) const;
        bool overlaps(uint32_t start, uint32_t end) const;
        void discardLastWrite();
        bool isLastWriteDifferent(Framebuffer::Type newType) const;
        uint32_t copyRAMToNativeAndChanges(RenderWorker *worker, FramebufferChange &fbChange, const uint8_t *src, uint32_t rowStart, uint32_t rowCount, uint8_t fmt, bool invalidateTargets, const ShaderLibrary *shaderLibrary);
        FramebufferChange *readChangeFromBytes(RenderWorker *worker, FramebufferChangePool &fbChangePool, Type type, uint8_t fmt, const uint8_t *src, uint32_t rowStart, uint32_t rowCount, const ShaderLibrary *shaderLibrary);
        FramebufferChange *readChangeFromStorage(RenderWorker *worker, const FramebufferStorage &fbStorage, FramebufferChangePool &fbChangePool, Type type, uint8_t fmt,
            uint32_t maxFbPairIndex, uint32_t rowStart, uint32_t rowCount, const ShaderLibrary *shaderLibrary);

        void copyRenderTargetToNative(RenderWorker *worker, RenderTarget *target, uint32_t dstRowWidth, uint32_t dstRowStart, uint32_t dstRowEnd, uint8_t fmt, uint32_t ditherRandomSeed, const ShaderLibrary *shaderLibrary);
        void copyNativeToRAM(uint8_t *dst, uint32_t dstRowWidth, uint32_t dstRowStart, uint32_t dstRowEnd);
        void clearChanged();
        void markFBInfoWrite(uint32_t physAddr, uint32_t byteSize);
        void clearFBInfoWrites();
        void addDitherPatterns(const std::array<uint32_t, 4> &extraPatterns);
        uint32_t bestDitherPattern() const;
    };

    struct FramebufferTile {
        uint32_t address;
        uint8_t siz;
        uint8_t fmt;
        uint32_t left;
        uint32_t top;
        uint32_t right;
        uint32_t bottom;
        uint32_t lineWidth;
        uint32_t ditherPattern;

        bool valid() const;
        uint64_t hash() const;
    };
};