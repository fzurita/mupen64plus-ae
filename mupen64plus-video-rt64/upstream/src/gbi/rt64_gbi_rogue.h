//
// RT64
//

#pragma once

#include "rt64_gbi.h"

namespace RT64 {
    namespace GBI_F5ROGUE {
        void setup(GBI *gbi);
        void beginTask(State *state, uint32_t startPhys, DisplayList **dl);
        bool checkChunkBoundary(State *state, DisplayList **dl);
        void setTexRectMode(uint32_t dlPhys, uint8_t mode);
        uint32_t setCameraSegment(uint32_t camId, const float *view16, const float *proj16);
        void setMatrixTag(uint32_t phys, uint32_t matrixId);
        void setMatrixSplit(uint32_t phys, uint32_t matrixId, uint32_t camSlot,
                            const float *model16, bool isWorldOffset);
        void resetSideband();
    };
};
