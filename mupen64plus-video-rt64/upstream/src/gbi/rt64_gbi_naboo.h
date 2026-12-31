//
// RT64
//

#pragma once

#include "rt64_gbi.h"

namespace RT64 {
    namespace GBI_F5NABOO {
        void setup(GBI *gbi);
        void beginTask(State *state, uint32_t startPhys, DisplayList **dl, DisplayList *dlEnd = nullptr);
        bool checkChunkBoundary(State *state, DisplayList **dl, bool boundedRoot = false);
        void setMatrixTag(uint32_t phys, uint32_t matrixId);
        uint32_t setCameraSegment(uint32_t camId, const float *view16, const float *proj16);
        void setMatrixSplit(uint32_t phys, uint32_t matrixId, uint32_t camSlot,
                            const float *model16, bool isWorldOffset);
        void setTexRectMode(uint32_t dlPhys, uint8_t mode);
        void setTexRectStretch(uint32_t dlPhys, bool stretch);
        void resetPersistentState();
    };
};
