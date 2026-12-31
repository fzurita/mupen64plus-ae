//
// RT64
//
// Factor5 "Naboo" GBI (Indiana Jones and the Infernal Machine &
// Star Wars: Battle for Naboo, N64).
// IJIM pc_port implementation:
// - True Factor5 0x108-byte chunk-chain walking (8B [next,prev] header + 32
//   Gfx pairs, 0xB5 F5INDI_JumpDL, 0x06/0x07/0x58C +8 header skip, 0xB8 clean
//   halt on empty stack).
// - Verified pc_port guest memory conventions:
//     * Gfx DL words, MOVEWORD cells, matrices: host-LE uint32_t (swap32)
//     * Vertices (DMEM 0x170, RDRAM vert), g_dl_viewport, g_dl_rsp_param_vec3_s16,
//       LightPack dir/pos, RGB565 colors: native-LE int16_t/uint16_t
//     * Normals (DMEM 0x380), LightPack RGB/type (DMEM 0xB10), vertex colors
//       (DMEM 0x480 / 0xD40): raw linear bytes [0..3]
// - Full 3D vertex/lighting/triangle/billboard/particle pipeline submitting
//   native high-res geometry directly into RT64's RSP/DrawData path.

#include "rt64_gbi_naboo.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "../include/rt64_extended_gbi.h"
#include "common/rt64_common.h"
#include "rt64_f3d.h"
#include "rt64_gbi_f3d.h"
#include "rt64_gbi_rdp.h"

namespace RT64 {
    namespace GBI_F5NABOO {
        // Naboo DMEM mirror (4 KiB). Persists across tasks as real RSP DMEM does.
        // MOVEWORD / Gfx words use swap32 (rd32/wr32/rd16/rd8); DMA'd guest
        // structs (vertices, lights, normals, colors) keep their exact pc_port
        // host memory layout and are read via typed LE helpers below.
        static constexpr uint32_t NABOO_DMEM_SIZE             = 0x1000u;
        static constexpr uint32_t NABOO_DMEM_CLIP_RATIO_0     = 0x004u;
        static constexpr uint32_t NABOO_DMEM_CLIP_RATIO_1     = 0x00Cu;
        static constexpr uint32_t NABOO_DMEM_CLIP_RATIO_2     = 0x014u;
        static constexpr uint32_t NABOO_DMEM_CLIP_RATIO_3     = 0x01Cu;
        static constexpr uint32_t NABOO_DMEM_CALCST_SCALE     = 0x0ECu;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_MODE_SLOT = 0x101u;
        static constexpr uint32_t NABOO_DMEM_OTHERMODE_COND   = 0x11Cu;
        static constexpr uint32_t NABOO_DMEM_SCISSOR_BYPASS   = 0x120u;
        static constexpr uint32_t NABOO_DMEM_VTX_OFF_XY       = 0x128u;
        static constexpr uint32_t NABOO_DMEM_VTX_OFF_Z        = 0x12Cu;
        static constexpr uint32_t NABOO_DMEM_TEXTURE_CMD      = 0x148u;
        static constexpr uint32_t NABOO_DMEM_PERSPNORM        = 0x14Cu;
        static constexpr uint32_t NABOO_DMEM_VTX_BASE_ADDR    = 0x154u;
        static constexpr uint32_t NABOO_DMEM_COLOR_MOD_EVEN   = 0x158u;
        static constexpr uint32_t NABOO_DMEM_COLOR_MOD_ODD    = 0x15Cu;
        static constexpr uint32_t NABOO_DMEM_FOG_MUL          = 0x160u;
        static constexpr uint32_t NABOO_DMEM_FOG_OFF          = 0x164u;
        static constexpr uint32_t NABOO_DMEM_VTX_BUF          = 0x170u;
        static constexpr uint32_t NABOO_DMEM_GEOM_STATE_37E   = 0x37Eu;
        static constexpr uint32_t NABOO_DMEM_COLOR_LUT        = 0x380u;
        static constexpr uint32_t NABOO_DMEM_WATER_WAVE_LUT   = 0x380u;
        static constexpr uint32_t NABOO_DMEM_COLOR_IN         = 0x480u;
        static constexpr uint32_t NABOO_DMEM_SIZE_LUT         = 0x480u;
        static constexpr uint32_t NABOO_DMEM_WATER_CREST_CTR  = 0x4FFu;
        static constexpr uint32_t NABOO_DMEM_LIGHT_MODE       = 0x58Bu;
        static constexpr uint32_t NABOO_DMEM_PENDING_SUBDL    = 0x58Cu;
        static constexpr uint32_t NABOO_DMEM_MOVEWORD_590     = 0x590u;
        static constexpr uint32_t NABOO_DMEM_POST_LIGHT_TINT  = 0x5A8u;
        static constexpr uint32_t NABOO_DMEM_BONE_LIGHT_LO    = 0x5B0u;
        static constexpr uint32_t NABOO_DMEM_BONE_LIGHT_HI    = 0x5B4u;
        static constexpr uint32_t NABOO_DMEM_MP_SCALE         = 0x5C8u;
        static constexpr uint32_t NABOO_DMEM_VTX_CACHE_BASE   = 0x600u;
        static constexpr uint32_t NABOO_DMEM_LIGHT_BUF        = 0xB00u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_COL_UNLIT = 0xB78u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_COL_TEX   = 0xBF0u;
        static constexpr uint32_t NABOO_DMEM_WRAP_BASE        = 0xC00u;
        static constexpr uint32_t NABOO_DMEM_WRAP_SIZE        = 0xC08u;
        static constexpr uint32_t NABOO_DMEM_PARTICLE_STATE   = 0xC10u;
        static constexpr uint32_t NABOO_DMEM_RAND_MASK        = 0xC18u;
        static constexpr uint32_t NABOO_DMEM_RAND_OFF         = 0xC20u;
        static constexpr uint32_t NABOO_DMEM_TEXRECT_CLIP     = 0xC28u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_LUT_BASE = 0xC68u;
        static constexpr uint32_t NABOO_DMEM_COLOR_SCRATCH    = 0xD40u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_STRIDE   = 0xDBAu;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_FADE_OML = 0xE64u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_FADE_C0  = 0xE68u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_FADE_C1  = 0xE6Cu;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_WATER_OML = 0xE74u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_WATER_C0  = 0xE78u;
        static constexpr uint32_t NABOO_DMEM_TERRAIN_WATER_C1  = 0xE7Cu;
        static constexpr uint32_t NABOO_DMEM_STREAM_PTR       = 0xFD4u;
        static constexpr uint32_t NABOO_DMEM_STREAM_NEXT      = 0xFD8u;
        static constexpr uint32_t NABOO_DMEM_STREAM_REM       = 0xFDCu;
        static constexpr uint32_t NABOO_STREAM_CHUNK_BYTES    = 0x100u;
        static constexpr uint32_t NABOO_DMEM_ADDR_MASK        = 0x0FFFu;
        static constexpr uint32_t NABOO_RDRAM_ADDR_MASK       = 0x00FFFFFFu;
        static constexpr uint32_t NABOO_GEOM_USER_MASK        = 0x3FFFFFFFu;
        static constexpr uint32_t NABOO_VTX_CACHE_STRIDE      = 40u;
        static constexpr uint32_t NABOO_VTX_CACHE_SLOTS       = 32u;

        /* OtherModeH / OtherModeL bit masks. */
        static constexpr uint32_t NABOO_OMH_CYCLETYPE_MASK    = 0xFFCFFFFFu;
        static constexpr uint32_t NABOO_OMH_CYCLETYPE_2CYC    = 0x00100000u;
        static constexpr uint32_t NABOO_OML_Z_SRC_PRIM        = 0x0004u;
        static constexpr uint32_t NABOO_OML_Z_CMP             = 0x0010u;
        static constexpr uint32_t NABOO_OML_Z_UPD             = 0x0020u;
        static constexpr uint32_t NABOO_OML_CVG_X_ALPHA       = 0x1000u;
        static constexpr uint32_t NABOO_OML_FORCE_BL          = 0x4000u;

        /* BFN heightfield terrain & animated water constants (ov_0f/ov_09/ov_0c/ov_12). */
        enum NabooTerrainModeSlot : uint8_t {
            NABOO_TERRAIN_MODE_BASE       = 0u,
            NABOO_TERRAIN_MODE_FADE_2CYC  = 1u,
            NABOO_TERRAIN_MODE_WATER_1CYC = 2u
        };
        static constexpr int16_t  NABOO_TERRAIN_TILE_UNLIT    = 0x0000;
        static constexpr int16_t  NABOO_TERRAIN_TILE_TERRAIN  = 0x0078;
        static constexpr int16_t  NABOO_TERRAIN_TILE_WATER    = static_cast<int16_t>(0x8078u);
        static_assert(NABOO_TERRAIN_TILE_UNLIT == 0 && NABOO_TERRAIN_TILE_TERRAIN > 0 && NABOO_TERRAIN_TILE_WATER < 0,
                      "Terrain tileMode sign conventions");
        static constexpr uint32_t NABOO_TERRAIN_LUT_BYTES     = 0xF0u;
        static constexpr uint32_t NABOO_TERRAIN_PLANE_STRIDE  = 0x78u;
        static constexpr uint32_t NABOO_TERRAIN_COL_UNLIT_OFF = 0xF0u;
        static constexpr uint32_t NABOO_TERRAIN_COL_TEX_OFF   = 0x168u;
        static constexpr uint32_t NABOO_WATER_WAVE_LUT_BYTES  = 0x200u;
        static constexpr uint32_t NABOO_WATER_ALPHA_FULL      = 0x2FDu;
        static constexpr uint32_t NABOO_WATER_BASE_CEIL_MASK  = 0xFF00u;
        static constexpr uint32_t NABOO_TERRAIN_DRAW_BIT      = 0x0080u;
        static constexpr uint32_t NABOO_TERRAIN_MAT_BIT       = 0x8000u;
        static constexpr uint32_t NABOO_TERRAIN_DRAW_MASK     = 0x00FFu;
        static constexpr uint32_t NABOO_TERRAIN_BOTH_PLANES   = 0x8000u;
        static constexpr uint32_t NABOO_TERRAIN_COL_MASK      = 0x3Fu;
        static constexpr uint32_t NABOO_TERRAIN_SPAN_MASK     = 0x1Fu;

        /* Particle physics mode flags (0x05:27 params[5] low 16 bits). */
        static constexpr uint32_t NABOO_PARTICLE_NO_WRITEBACK = 0x0004u;
        static constexpr uint32_t NABOO_PARTICLE_WRAP_BOUNDS  = 0x0008u;
        static constexpr uint32_t NABOO_PARTICLE_COLOR_IDX    = 0x0020u;
        static constexpr uint32_t NABOO_PARTICLE_SIZE_IDX     = 0x0040u;
        static constexpr uint32_t NABOO_PARTICLE_VEL1_AGE     = 0x0080u;
        static constexpr uint32_t NABOO_PARTICLE_VEL1_DIRECT  = 0x0200u;
        static constexpr uint32_t NABOO_PARTICLE_VEL1_MASK    = 0x0380u;
        static constexpr uint32_t NABOO_PARTICLE_VEL2_AGE     = 0x0400u;
        static constexpr uint32_t NABOO_PARTICLE_VEL2_DIRECT  = 0x1000u;
        static constexpr uint32_t NABOO_PARTICLE_VEL2_MASK    = 0x1C00u;
        static constexpr uint32_t NABOO_PARTICLE_FREEZE_AGE   = 0x2000u;
        static constexpr uint32_t NABOO_PARTICLE_RESPAWN      = 0x4000u;

        /* Naboo GBI command opcodes. */
        enum NabooGbiOpcode : uint8_t {
            NABOO_OP_MOVEMEM           = 0x01,
            NABOO_OP_SETDLISTADDR      = 0x02,
            NABOO_OP_NOOP_03           = 0x03,
            NABOO_OP_NOOP_04           = 0x04,
            NABOO_OP_GEOMETRY_GEN      = 0x05,
            NABOO_OP_RUNDL             = 0x06,
            NABOO_OP_BRANCHDL          = 0x07,
            NABOO_OP_TRI2              = 0xB4,
            NABOO_OP_JUMPDL            = 0xB5,
            NABOO_OP_CLEARGEOMETRYMODE = 0xB6,
            NABOO_OP_SETGEOMETRYMODE   = 0xB7,
            NABOO_OP_ENDDL             = 0xB8,
            NABOO_OP_SETOTHERMODE_L    = 0xB9,
            NABOO_OP_SETOTHERMODE_H    = 0xBA,
            NABOO_OP_TEXTURE           = 0xBB,
            NABOO_OP_MOVEWORD          = 0xBC,
            NABOO_OP_ENDDL_ALT         = 0xBD,
            NABOO_OP_TERRAIN_RESUME    = 0xBE,
            NABOO_OP_TRI1              = 0xBF,
            NABOO_OP_TEXRECT           = 0xE4,
            NABOO_OP_TEXRECTFLIP       = 0xE5,
            NABOO_OP_SETCOMBINE        = 0xFC
        };

        static constexpr uint32_t NABOO_CMD_MOVEMEM_VP        = 0x0101300Fu;
        static constexpr uint32_t NABOO_CMD_MOVEMEM_MTX_MAIN  = 0x0105C03Fu;
        static constexpr uint32_t NABOO_CMD_MOVEMEM_MTX_SEC   = 0x010E403Fu;

        enum NabooMoveMemSub : uint32_t {
            NABOO_MM_MATRIX_VP = 0,
            NABOO_MM_VERTEX    = 1,
            NABOO_MM_LIGHTING  = 2
        };

        enum NabooGeomGenMode : uint32_t {
            NABOO_GEN_TERRAIN_STRIP       = 0x09,
            NABOO_GEN_WATER_STRIP         = 0x0C,
            NABOO_GEN_TERRAIN_INIT_OR_LOD = 0x0F,
            NABOO_GEN_SPRITE_QUAD         = 0x15,
            NABOO_GEN_VERTICES            = 0x18,
            NABOO_GEN_INDI_TEXRECT        = 0x24,
            NABOO_GEN_PARTICLES           = 0x27,
            NABOO_GEN_TERRAIN_END         = 0x4F
        };

        static uint8_t dmem[NABOO_DMEM_SIZE] = {};

        // Factor5 chunk-chain DL stack (mirrors RSP DMEM+0xFE0 stack + 0x5A0 next).
        static constexpr int F5DL_MAX_DEPTH = 64;
        struct F5DlFrame {
            uint32_t nextChunk;
            DisplayList *chunkEnd;
            DisplayList *retDl;
        };
        static F5DlFrame f5dlStack[F5DL_MAX_DEPTH] = {};
        static int f5dlDepth = 0;

        // Yield-call cell (DMEM 0x58C): set by MOVEWORD, consumed by
        // the next TEXRECT / GeometryGen (0x15/0x24) / Tri.
        static uint32_t pendingCall = 0;

        // Naboo geometryMode bit assignments (verified from gspF5Indi_Naboo IMEM):
        //   0x0001 = Z-buffer, 0x0002 = Texture, 0x1000 = NO_PERSP (NOT cull-front!),
        //   0x2000 = CULL_BACK, 0x10000 = FOG.
        // We reserve two unused high bits for RT64's smooth-shade (always on)
        // and unused cull-front sentinel so 0x1000 never triggers culling.
        static constexpr uint32_t NABOO_SMOOTH_BIT     = 0x40000000u;
        static constexpr uint32_t NABOO_CULL_FRONT_BIT = 0x80000000u;
        static constexpr uint32_t NABOO_CULL_BACK_BIT  = 0x00002000u;

        // 32-slot transformed vertex cache (addressed by (slot - 0x600) / 40).
        struct NabooVertex {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            uint16_t viewProjIdx = 0;
            uint16_t worldIdx = 0;
            hlslpp::float4 tfPos = { 0.0f, 0.0f, 0.0f, 1.0f };
            hlslpp::float3 screenPos = { 0.0f, 0.0f, 0.0f };
            bool valid = false;
        };
        static NabooVertex nabooVerts[32] = {};

        // Secondary matrix (DMEM 0xE40..0xE7F, loaded by 0x010E403F) used by
        // both F5INDI_GenVertices (0x05:18 bone skinning) and F5INDI_CalcST.
        static hlslpp::float4x4 mtxVtxGen = hlslpp::float4x4::identity();
        static uint32_t mtxVtxGenAddr = 0;
        static int32_t mtxStAdjust[16] = {};

        // [IJIM highFPS] Track the last primary matrix loaded by 0x0105C03F so
        // non-split world vertex offsets (fallback path) can fold DMEM 0x128..0x12C
        // into the matrix, and split 3D segments can share one camera Projection
        // (view * proj) while keeping each object/bone's true world-space modelMatrix
        // in RT64 worldTransforms (eliminating ZMODE_DEC shadow flicker on camera move).
        static hlslpp::float4x4 curBaseMvp = hlslpp::float4x4::identity();
        static uint32_t curBaseMvpPhys = 0;
        static bool curBaseMvpValid = false;
        static int16_t curFoldedOff[3] = { 0, 0, 0 };

        struct NabooCamEntry {
            uint32_t camSeq = 0;
            uint32_t camId = G_EX_ID_AUTO;
            float view[16] = {};
            float proj[16] = {};
        };
        static constexpr uint32_t NABOO_CAM_SLOTS = 256u;
        static NabooCamEntry nabooCams[NABOO_CAM_SLOTS] = {};
        static uint32_t nabooCamNextSeq = 1u;

        struct NabooMtxEntry {
            uint32_t matrixId = 0;
            uint32_t camSlot = 0;
            uint8_t hasSplit = 0;
            uint8_t isWorldOffset = 0;
            float model[16] = {};
        };
        // Direct-mapped sideband table mapping 64-byte aligned RDRAM matrix physical
        // addresses -> stable RT64 TransformGroup matrixId + optional split M_world/cam.
        static constexpr uint32_t NABOO_MTX_TAG_SLOTS = 0x20000u; // 8 MiB / 64 B
        static NabooMtxEntry nabooMtxTags[NABOO_MTX_TAG_SLOTS] = {};
        static std::mutex nabooSidebandMutex;

        static bool curSplitActive = false;
        static uint32_t curSplitCamSlot = 0;
        static bool curSplitIsWorldOffset = false;
        static uint32_t curPendingSplitPhys = 0;
        static uint32_t curPendingSplitId = 0;
        static int cacheWorkloadCursor = -1;
        static size_t cacheWorldCount = 0;
        static std::unordered_map<uint32_t, std::pair<uint16_t, uint32_t>> taskWorldIdxCache;

        static inline hlslpp::float4x4 float16ToMatrix(const float m[16]) {
            return hlslpp::float4x4(
                m[0],  m[1],  m[2],  m[3],
                m[4],  m[5],  m[6],  m[7],
                m[8],  m[9],  m[10], m[11],
                m[12], m[13], m[14], m[15]
            );
        }

        uint32_t setCameraSegment(uint32_t camId, const float *view16, const float *proj16) {
            std::lock_guard<std::mutex> lk(nabooSidebandMutex);
            uint32_t seq = nabooCamNextSeq++;
            if (seq == 0u) {
                seq = nabooCamNextSeq++;
            }
            NabooCamEntry &c = nabooCams[seq & (NABOO_CAM_SLOTS - 1u)];
            c.camSeq = seq;
            c.camId = camId;
            memcpy(c.view, view16, 16 * sizeof(float));
            memcpy(c.proj, proj16, 16 * sizeof(float));
            return seq;
        }

        void setMatrixTag(uint32_t phys, uint32_t matrixId) {
            const uint32_t slot = (phys & 0xFFFFFFu) >> 6;
            if (slot < NABOO_MTX_TAG_SLOTS) {
                std::lock_guard<std::mutex> lk(nabooSidebandMutex);
                NabooMtxEntry &e = nabooMtxTags[slot];
                e.matrixId = matrixId;
                e.hasSplit = 0;
                e.isWorldOffset = 0;
            }
        }

        void setMatrixSplit(uint32_t phys, uint32_t matrixId, uint32_t camSlot,
                            const float *model16, bool isWorldOffset) {
            const uint32_t slot = (phys & 0xFFFFFFu) >> 6;
            if (slot < NABOO_MTX_TAG_SLOTS) {
                std::lock_guard<std::mutex> lk(nabooSidebandMutex);
                NabooMtxEntry &e = nabooMtxTags[slot];
                e.matrixId = matrixId;
                e.camSlot = camSlot;
                e.hasSplit = 1;
                e.isWorldOffset = isWorldOffset ? 1u : 0u;
                memcpy(e.model, model16, 16 * sizeof(float));
            }
        }

        static inline bool lookupMatrixEntry(uint32_t phys, NabooMtxEntry &out) {
            const uint32_t slot = (phys & 0xFFFFFFu) >> 6;
            if (slot < NABOO_MTX_TAG_SLOTS) {
                std::lock_guard<std::mutex> lk(nabooSidebandMutex);
                out = nabooMtxTags[slot];
                return true;
            }
            return false;
        }

        static inline bool lookupCameraEntry(uint32_t camSlot, NabooCamEntry &out) {
            std::lock_guard<std::mutex> lk(nabooSidebandMutex);
            out = nabooCams[camSlot & (NABOO_CAM_SLOTS - 1u)];
            return (out.camSeq == camSlot);
        }

        static inline uint32_t lookupMatrixTag(uint32_t phys) {
            NabooMtxEntry e;
            if (lookupMatrixEntry(phys, e)) {
                const uint32_t id = e.matrixId;
                if (id != 0u && id != G_EX_ID_AUTO && id != G_EX_ID_IGNORE) {
                    return id;
                }
            }
            return G_EX_ID_AUTO;
        }

        static inline void setNabooViewProjGroupId(RSP *rsp, uint32_t id) {
            TransformGroup &tg = rsp->extended.viewProjMatrixIdStack[rsp->extended.viewProjMatrixIdStackSize - 1];
            if (id != 0u && id != G_EX_ID_AUTO && id != G_EX_ID_IGNORE) {
                tg = TransformGroup();
                tg.matrixId = id;
                tg.decompose = true;
                tg.positionInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.rotationInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.scaleInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.skewInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.perspectiveInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.aspectMode = G_EX_ASPECT_ADJUST;
            } else {
                tg = TransformGroup();
                tg.aspectMode = G_EX_ASPECT_ADJUST;
            }
            rsp->extended.viewProjMatrixIdStackChanged = true;
        }

        static inline void setNabooViewProjGroup(RSP *rsp, uint32_t phys) {
            setNabooViewProjGroupId(rsp, lookupMatrixTag(phys));
        }

        static inline void setNabooModelGroupId(RSP *rsp, uint32_t id) {
            TransformGroup &tg = rsp->extended.modelMatrixIdStack[rsp->extended.modelMatrixIdStackSize - 1];
            if (id != 0u && id != G_EX_ID_AUTO && id != G_EX_ID_IGNORE) {
                tg = TransformGroup();
                tg.matrixId = id;
                tg.decompose = true;
                tg.positionInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.rotationInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.scaleInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.skewInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.perspectiveInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.vertexInterpolation = G_EX_COMPONENT_SKIP;
                tg.texcoordInterpolation = G_EX_COMPONENT_SKIP;
                tg.ordering = G_EX_ORDER_LINEAR;
            } else {
                tg = TransformGroup();
            }
            rsp->extended.modelMatrixIdStackChanged = true;
        }

        static inline void validateWorldIdxCache(State *state) {
            const int wlCur = state->ext.workloadQueue->writeCursor;
            const size_t wCount = state->ext.workloadQueue->workloads[wlCur].drawData.worldTransforms.size();
            if (wlCur != cacheWorkloadCursor || wCount < cacheWorldCount || wCount <= 1u) {
                taskWorldIdxCache.clear();
                cacheWorkloadCursor = wlCur;
                cacheWorldCount = wCount;
            }
        }

        static inline void bindNabooSplitModel(State *state, uint32_t phys, const NabooMtxEntry &e) {
            RSP *rsp = state->rsp.get();
            validateWorldIdxCache(state);
            const int wlCur = state->ext.workloadQueue->writeCursor;
            const DrawData &dd = state->ext.workloadQueue->workloads[wlCur].drawData;
            const hlslpp::float4x4 modelMtx = float16ToMatrix(e.model);

            auto it = taskWorldIdxCache.find(phys);
            if (it != taskWorldIdxCache.end() &&
                it->second.first < dd.worldTransforms.size() &&
                it->second.second == e.matrixId) {
                const int mIdx = rsp->modelMatrixStackSize - 1;
                rsp->modelMatrixStack[mIdx] = modelMtx;
                rsp->modelMatrixSegmentedAddressStack[mIdx] = phys;
                rsp->modelMatrixPhysicalAddressStack[mIdx] = phys;
                rsp->curTransformIndex = it->second.first;
                rsp->computeModelViewProj();
                curPendingSplitPhys = 0;
                curPendingSplitId = 0;
                return;
            }

            setNabooModelGroupId(rsp, e.matrixId);
            rsp->matrixCommon(modelMtx, phys, uint8_t(rsp->loadMask));
            curPendingSplitPhys = phys;
            curPendingSplitId = e.matrixId;
        }

        static inline void mergeActiveScissor(State *state, int projIdx) {
            if (projIdx < 0 || state->rdp->scissorStackSize <= 0) {
                return;
            }
            const FixedRect &curScissor = state->rdp->scissorRectStack[state->rdp->scissorStackSize - 1];
            if (curScissor.isNull()) {
                return;
            }
            const int wlCur = state->ext.workloadQueue->writeCursor;
            Workload &wl = state->ext.workloadQueue->workloads[wlCur];
            if (wl.fbPairCount > 0) {
                FramebufferPair &fbp = wl.fbPairs[wl.fbPairCount - 1];
                if (static_cast<uint32_t>(projIdx) < fbp.projectionCount) {
                    fbp.projections[projIdx].scissorRect.merge(curScissor);
                }
            }
        }

        static uint32_t particleClock = 0;
        static std::unordered_map<uint32_t, unsigned> moveWordSeen;
        static std::unordered_map<uint32_t, unsigned> deferredSeen;

        // ---- swap32 DMEM accessors (for MOVEWORD / Gfx-encoded cells) ----

        static inline uint32_t rd32(uint32_t addr) {
            if ((addr & 3u) == 0u) {
                uint32_t v = 0;
                memcpy(&v, dmem + (addr & 0xFFCu), 4);
                return v;
            }
            return (uint32_t(dmem[((addr + 0u) & 0xFFFu) ^ 3u]) << 24) |
                   (uint32_t(dmem[((addr + 1u) & 0xFFFu) ^ 3u]) << 16) |
                   (uint32_t(dmem[((addr + 2u) & 0xFFFu) ^ 3u]) <<  8) |
                    uint32_t(dmem[((addr + 3u) & 0xFFFu) ^ 3u]);
        }

        static inline void wr32(uint32_t addr, uint32_t v) {
            if ((addr & 3u) == 0u) {
                memcpy(dmem + (addr & 0xFFCu), &v, 4);
            } else {
                // Retail RSP writes unaligned MOVEWORD (e.g. 0x0DBA terrain stride)
                // as 4 consecutive big-endian bytes in DMEM without masking to 4B alignment.
                dmem[((addr + 0u) & 0xFFFu) ^ 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
                dmem[((addr + 1u) & 0xFFFu) ^ 3u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                dmem[((addr + 2u) & 0xFFFu) ^ 3u] = static_cast<uint8_t>((v >>  8) & 0xFFu);
                dmem[((addr + 3u) & 0xFFFu) ^ 3u] = static_cast<uint8_t>( v        & 0xFFu);
            }
        }

        static inline uint16_t rd16(uint32_t addr) {
            uint16_t v = 0;
            memcpy(&v, dmem + ((addr & 0xFFEu) ^ 2u), 2);
            return v;
        }

        static inline uint8_t rd8(uint32_t addr) {
            return dmem[(addr & 0xFFFu) ^ 3u];
        }

        static inline void wr8(uint32_t addr, uint8_t v) {
            dmem[(addr & 0xFFFu) ^ 3u] = v;
        }

        // ---- guest-struct DMEM / RDRAM accessors ----
        // Under RT64_NATIVE_LE_STRUCTS (pc_port), DMA'd guest structs (vertices,
        // lights, normals, colors, viewport, particles, terrain buffers) are native
        // little-endian linear structs. On standard N64 emulators (swap32 RDRAM),
        // 16-bit halfwords are XOR'd with 2 and 8-bit bytes are XOR'd with 3.

#ifdef RT64_NATIVE_LE_STRUCTS
        static inline uint8_t rdGuest8(uint32_t addr) {
            return dmem[addr & 0xFFFu];
        }

        static inline void wrGuest8(uint32_t addr, uint8_t v) {
            dmem[addr & 0xFFFu] = v;
        }

        static inline uint16_t rdGuest16(uint32_t addr) {
            uint16_t v = 0;
            memcpy(&v, dmem + (addr & 0xFFEu), 2);
            return v;
        }

        static inline void wrGuest16(uint32_t addr, uint16_t v) {
            memcpy(dmem + (addr & 0xFFEu), &v, 2);
        }

        static inline uint32_t rdGuest32(uint32_t addr) {
            uint32_t v = 0;
            memcpy(&v, dmem + (addr & 0xFFCu), 4);
            return v;
        }

        static inline uint16_t rdGuest16RDRAM(State *state, uint32_t phys) {
            phys &= 0xFFFFFEu;
            if (phys + 2u > RDRAMSize) return 0;
            uint16_t v = 0;
            memcpy(&v, state->fromRDRAM(phys), 2);
            return v;
        }

        static inline uint8_t rdGuest8RDRAM(State *state, uint32_t phys) {
            phys &= 0xFFFFFFu;
            if (phys >= RDRAMSize) return 0;
            return state->fromRDRAM(phys)[0];
        }
#else
        static inline uint8_t rdGuest8(uint32_t addr) {
            return rd8(addr);
        }

        static inline void wrGuest8(uint32_t addr, uint8_t v) {
            wr8(addr, v);
        }

        static inline uint16_t rdGuest16(uint32_t addr) {
            return rd16(addr);
        }

        static inline void wrGuest16(uint32_t addr, uint16_t v) {
            memcpy(dmem + ((addr & 0xFFEu) ^ 2u), &v, 2);
        }

        static inline uint32_t rdGuest32(uint32_t addr) {
            return rd32(addr);
        }

        static inline uint16_t rdGuest16RDRAM(State *state, uint32_t phys) {
            const uint32_t p = (phys & 0xFFFFFEu) ^ 2u;
            if (p + 2u > RDRAMSize) return 0;
            uint16_t v = 0;
            memcpy(&v, state->fromRDRAM(p), 2);
            return v;
        }

        static inline uint8_t rdGuest8RDRAM(State *state, uint32_t phys) {
            const uint32_t p = (phys & 0xFFFFFFu) ^ 3u;
            if (p >= RDRAMSize) return 0;
            return state->fromRDRAM(p)[0];
        }
#endif

        static inline int16_t rdsGuest16(uint32_t addr) {
            return static_cast<int16_t>(rdGuest16(addr));
        }

        static inline int16_t rdsGuest16RDRAM(State *state, uint32_t phys) {
            return static_cast<int16_t>(rdGuest16RDRAM(state, phys));
        }

        static void dmaGuardDrop(const char *site, uint32_t dst, uint32_t len, uint32_t srcPhys) {
            static uint32_t seen = 0;
            ++seen;
            if (seen <= 20) {
                fprintf(stderr, "[naboo-guard] DROP %s dst=0x%x len=0x%x srcPhys=0x%x (#%u)\n",
                        site, dst, len, srcPhys, seen);
            }
        }

        static inline uint32_t rd32RDRAM(State *state, uint32_t phys) {
            phys &= 0xFFFFFFu;
            if (phys + 4u > RDRAMSize) {
                dmaGuardDrop("rd32RDRAM", phys, 4, phys);
                return 0;
            }
            uint32_t v = 0;
            memcpy(&v, state->fromRDRAM(phys), 4);
            return v;
        }

        static void logDeferred(const char *what, uint32_t w0, uint32_t w1 = 0) {
            const uint32_t key = (uint32_t(what[0]) << 24) | (uint32_t(what[1]) << 16) |
                                 (uint32_t(what[2]) << 8) | uint32_t(what[3]);
            unsigned c = ++deferredSeen[key];
            if (c <= 3 || c == 100 || c == 1000) {
                fprintf(stderr,
                        "[naboo-gbi] deferred %s #%u w0=0x%08x w1=0x%08x\n",
                        what, c, w0, w1);
            }
        }

        static void noOp(State *state, DisplayList **dl) {
            (void)state; (void)dl;
        }

        // Enter a Factor5 0x108-byte DL chunk at targetPhys (pointing to +0 next).
        static bool enterChunk(State *state, uint32_t targetPhys, DisplayList **dl, bool forHandler) {
            targetPhys &= 0xFFFFFFu;
            if (targetPhys == 0 || targetPhys + 8u > RDRAMSize) {
                *dl = nullptr;
                return false;
            }
            const uint32_t next = rd32RDRAM(state, targetPhys) & 0xFFFFFFu;
            DisplayList *base = reinterpret_cast<DisplayList *>(state->fromRDRAM(targetPhys));
            f5dlStack[f5dlDepth].nextChunk = next;
            f5dlStack[f5dlDepth].chunkEnd = base + 33; // +8 hdr + 32*8 cmds = +0x108
            *dl = forHandler ? base : (base + 1);
            return true;
        }

        static bool pushSubDl(State *state, DisplayList **dl, uint32_t targetAddr, DisplayList *retDl) {
            if (f5dlDepth + 1 >= F5DL_MAX_DEPTH) {
                fprintf(stderr, "[naboo-gbi] F5DL stack overflow at depth %d\n", f5dlDepth);
                return false;
            }
            const uint32_t phys = targetAddr & NABOO_RDRAM_ADDR_MASK;
            if (phys == 0u || phys + 8u > RDRAMSize) {
                return false;
            }
            DisplayList *savedDl = *dl;
            const int newDepth = f5dlDepth + 1;
            f5dlDepth = newDepth;
            f5dlStack[newDepth].retDl = retDl;
            if (!enterChunk(state, phys, dl, true)) {
                f5dlDepth = newDepth - 1;
                *dl = savedDl;
                return false;
            }
            return true;
        }

        // ---- Factor5 BFN Heightfield Terrain & Water HLE (0x05 modes 0x09/0x0C/0x0F/0x4F + 0xBE) ----
        // Mirrors gspF5Indi_Naboo overlays ov_0f (0x1cf0), ov_09 (terrain strip),
        // ov_0c (water strip), and ov_12 (0x1aa0 tri emitter + 0x1b08 0xBE resume).
        struct NabooTerrainState {
            bool active = false;
            bool isWater = false;
            uint16_t triLut[120] = {}; // 6 rows x 20 LE u16 (DMEM 0xC68..0xD57)

            // Frame uniforms (0x05 mode 0x0F init)
            double camFracX = 0.0;
            double camFracY = 0.0;
            double rampStart[4] = {};  // 16.16 distSq start
            double rampSlope[4] = {};  // 16.16 signed slope
            double rampMax[4] = { 32767.0, 32767.0, 32767.0, 32767.0 };
            double horizonSlope = 0.0; // fix_inv2 / 65536.0
            uint8_t fogCol0[3] = {};
            uint8_t fogCol1[3] = {};
            uint32_t waterWaveLutPhys = 0;
            uint8_t waterScrollU = 0;
            uint8_t waterScrollV = 0;
            uint16_t waterBaseH = 0;     // v8[0]: (base_h + 128) * 256
            uint16_t waterBaseHCeil = 0; // v8[4]: (v8[0] + 255) & 0xFF00
            double waterAmp0 = 0.0;      // amp0 * 2.0
            double waterAmp1 = 0.0;      // amp1 * 2.0

            // Per-LOD uniforms (0x05 mode 0x0F per-LOD + MOVEWORD 0xDBA)
            int32_t step = 1;
            int16_t rowStride = 0;       // DMEM 0xDBC
            uint16_t morphScale = 0;     // v8[3]/v8[7]: 0xB000 / 0xD000

            // Active strip state (persists across 0x05:09/0C -> DL material -> 0xBE coroutine)
            bool stripInProgress = false;
            uint16_t stripLutRowOff = 0; // offset in u16 units (slot_idx * 20)
            int8_t stripCurXOff = 0;     // DMEM 0xDA1 (start_x*2, advances by x_dir*2)
            int8_t stripXDir2 = 0;       // DMEM 0xDA5 (x_dir*2)
            uint16_t stripMask0 = 0;     // DMEM 0xDAC: (matmask0<<8) | drawmask0
            uint16_t stripMask1 = 0;     // DMEM 0xDAE: (matmask1<<8) | drawmask1
            int32_t stripRowIdx = 0;     // 0 = row 0 (0xFFF0), 1 = row 1 (0x0000)
            int16_t tileMode = 0;        // DMEM 0xDB8: 0x0000, 0x0078, or (int16_t)0x8078

            // Per-vertex S10.5 UVs in the 30-slot ring (written by 0xBE at vtx+20)
            uint32_t vertST[32] = {};

            // Base material RDP mode (slot 0), last G_SETCOMBINE seen, and currently applied override slot (0/1/2)
            uint32_t lastCombine0 = 0;
            uint32_t lastCombine1 = 0;
            uint32_t baseCombine0 = 0;
            uint32_t baseCombine1 = 0;
            uint32_t baseOtherModeH = 0;
            uint32_t baseOtherModeL = 0;
            bool baseModeSnapshotted = false;
            uint8_t activeModeSlot = 0;  // 0=base, 1=0xE60 fade, 2=0xE70 water alt
        };
        static NabooTerrainState terrain = {};

        void beginTask(State *state, uint32_t startPhys, DisplayList **dl, DisplayList *dlEnd) {
            // IJ ucode 0x1d60..0x1dbc task-init state.
            f5dlDepth = 0;
            f5dlStack[0] = { 0u, nullptr, nullptr };
            pendingCall = 0;
            terrain = NabooTerrainState{};
            curBaseMvpValid = false;
            curFoldedOff[0] = curFoldedOff[1] = curFoldedOff[2] = 0;
            curSplitActive = false;
            curSplitCamSlot = 0;
            curSplitIsWorldOffset = false;
            curPendingSplitPhys = 0;
            curPendingSplitId = 0;
            taskWorldIdxCache.clear();
            cacheWorkloadCursor = -1;
            cacheWorldCount = 0;
            wr32(0x11C, 0);
            wr32(0x120, 0);
            wr32(0x128, 0);
            wr32(0x12C, 0);
            wr32(0x158, 0xFFFFFFFFu);
            wr32(0x15C, 0xFFFFFFFFu);
            wr32(0x58C, 0);
            wr32(0x5A8, 0xFFFFFFFFu);
            wr32(0x5B0, 0);
            wr32(0x5B4, 0);
            wr8(0x58A, 0);
            wr8(0x58B, 0xFF);
            wr8(0x37E, 0);
            wr8(NABOO_DMEM_TERRAIN_MODE_SLOT, 0);
            // Default lit vertex slot 0 = white opaque for sprites/prim-shaded quads.
            dmem[0xD40] = 0xFF; dmem[0xD41] = 0xFF; dmem[0xD42] = 0xFF; dmem[0xD43] = 0xFF;
            for (auto &v : nabooVerts) v.valid = false;

            state->rsp->otherModeStack[0].H = 0;
            state->rsp->otherModeStack[0].L = 0;
            state->rdp->setOtherMode(0, 0);
            state->rsp->geometryModeStack[0] = NABOO_SMOOTH_BIT;
            state->rsp->modelMatrixStack[0] = hlslpp::float4x4::identity();
            state->rsp->viewMatrixStack[0] = hlslpp::float4x4::identity();
            state->rsp->projMatrixStack[0] = hlslpp::float4x4::identity();
            state->rsp->viewProjMatrixStack[0] = hlslpp::float4x4::identity();
            state->rsp->invViewProjMatrixStack[0] = hlslpp::float4x4::identity();
            state->rsp->projectionMatrixChanged = true;
            state->rsp->projectionMatrixInversed = true;
            state->rsp->modelViewProjChanged = true;

            f5dlStack[0].retDl = nullptr;
            if (dlEnd == nullptr) {
                enterChunk(state, startPhys, dl, false);
            } else {
                // Bounded linear span (non-zero dram_len): no 8-byte Factor5 chunk header
                // at root, but still initialize f5dlStack[0] so jumpDl/sub-DLs stay clean.
                f5dlStack[0].nextChunk = 0;
                f5dlStack[0].chunkEnd = dlEnd;
            }
        }

        bool checkChunkBoundary(State *state, DisplayList **dl, bool boundedRoot) {
            if (boundedRoot && f5dlDepth == 0) {
                return false;
            }
            if (*dl != nullptr && f5dlStack[f5dlDepth].chunkEnd != nullptr && *dl >= f5dlStack[f5dlDepth].chunkEnd) {
                const uint32_t next = f5dlStack[f5dlDepth].nextChunk;
                enterChunk(state, next, dl, false);
                return true;
            }
            return false;
        }

        // ---- Transform / Projection synchronization into RT64 DrawData ----

        static void ensureTransformAndProjection(State *state) {
            RSP *rsp = state->rsp.get();
            state->rdp->checkFramebufferPair();

            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &drawData = workload.drawData;
            validateWorldIdxCache(state);

            if (rsp->extended.modelMatrixIdStackChanged) {
                const int stackIndex = rsp->extended.modelMatrixIdStackSize - 1;
                rsp->extended.curModelMatrixIdGroupIndex = int(drawData.transformGroups.size());
                drawData.transformGroups.emplace_back(rsp->extended.modelMatrixIdStack[stackIndex]);
                rsp->extended.modelMatrixIdStackChanged = false;
            }

            if (rsp->modelViewProjChanged || drawData.worldTransforms.empty()) {
                rsp->computeModelViewProj();
                rsp->curTransformIndex = static_cast<uint16_t>(drawData.worldTransforms.size());
                drawData.worldTransforms.emplace_back(
                    hlslpp::mul(rsp->modelMatrixStack[rsp->modelMatrixStackSize - 1],
                                rsp->extended.viewProjMatrix));
                const uint32_t physicalAddress = rsp->modelMatrixPhysicalAddressStack[rsp->modelMatrixStackSize - 1];
                workload.physicalAddressTransformMap.emplace(
                    physicalAddress, uint32_t(drawData.worldTransformGroups.size()));
                drawData.worldTransformGroups.emplace_back(rsp->extended.curModelMatrixIdGroupIndex);
                drawData.worldTransformSegmentedAddresses.emplace_back(
                    rsp->modelMatrixSegmentedAddressStack[rsp->modelMatrixStackSize - 1]);
                drawData.worldTransformPhysicalAddresses.emplace_back(physicalAddress);
                drawData.worldTransformVertexIndices.emplace_back(drawData.vertexCount());
                if (curPendingSplitPhys != 0u && curPendingSplitId != 0u) {
                    taskWorldIdxCache[curPendingSplitPhys] = { rsp->curTransformIndex, curPendingSplitId };
                    curPendingSplitPhys = 0u;
                    curPendingSplitId = 0u;
                }
            }
            cacheWorldCount = drawData.worldTransforms.size();

            if ((rsp->projectionIndex < 0) || rsp->projectionMatrixChanged ||
                rsp->viewportChanged || drawData.viewTransforms.empty()) {
                state->flush();
                rsp->addCurrentProjection(rsp->getCurrentProjectionType());
            }
        }

        static inline uint16_t ensureFogIndex(State *state) {
            RSP *rsp = state->rsp.get();
            const uint32_t geom = rsp->geometryModeStack[rsp->geometryModeStackSize - 1];
            if ((geom & G_FOG) == 0) {
                rsp->curFogIndex = 0;
                return 0;
            }
            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            auto &rspFogVector = workload.drawData.rspFog;
            if (rsp->fogChanged || rspFogVector.empty()) {
                rsp->vertexFogIndex = static_cast<uint32_t>(rspFogVector.size());
                rspFogVector.emplace_back(rsp->fog);
                rsp->fogChanged = false;
            }
            rsp->curFogIndex = static_cast<uint16_t>(rsp->vertexFogIndex + 1);
            return rsp->curFogIndex;
        }

        static inline void storeNabooVertex(State *state, uint32_t slot, float x, float y, float z) {
            RSP *rsp = state->rsp.get();
            const hlslpp::float4 tfPos = hlslpp::mul(hlslpp::float4(x, y, z, 1.0f), rsp->modelViewProjMatrix);
            const float w = (tfPos.w == 0.0f) ? 1e-6f : tfPos.w;
            const interop::RSPViewport &vp = rsp->viewportStack[rsp->viewportStackSize - 1];
            NabooVertex &v = nabooVerts[slot];
            v.x = x;
            v.y = y;
            v.z = z;
            v.viewProjIdx = rsp->curViewProjIndex;
            v.worldIdx = rsp->curTransformIndex;
            v.tfPos = tfPos;
            v.screenPos = (tfPos.xyz / hlslpp::float3(w, -w, w)) * vp.scale + vp.translate;
            v.valid = true;
        }

        // ---- DMA helpers (GLideN64 F5INDI_MoveMem :527 / IJ 1C90) ----

        static void dmaDirect(State *state, uint32_t dstDMEM, uint32_t byteCount, uint32_t srcPhys) {
            srcPhys &= 0xFFFFFFu;
            uint32_t len = byteCount;
            if (dstDMEM >= 0x1000u) {
                dmaGuardDrop("dmaDirect-dst", dstDMEM, len, srcPhys);
                return;
            }
            if (dstDMEM + len > 0x1000u) len = 0x1000u - dstDMEM;
            if (srcPhys >= RDRAMSize) {
                dmaGuardDrop("dmaDirect-src", dstDMEM, len, srcPhys);
                return;
            }
            if (srcPhys + len > RDRAMSize) len = RDRAMSize - srcPhys;
            memcpy(dmem + dstDMEM, state->fromRDRAM(srcPhys), len);
        }

        static void dmaSegmented(State *state, uint32_t dstDMEM, uint32_t countByte) {
            if (countByte == 0) return;
            int32_t remCount = int32_t(countByte);
            uint32_t chunkRem = rd32(NABOO_DMEM_STREAM_REM);
            int32_t bytesToCopy = remCount + 1;
            int32_t chunkAfter = int32_t(chunkRem) - bytesToCopy;
            uint32_t dstCur = dstDMEM;
            while (chunkAfter < 0) {
                const uint32_t srcPhys = rd32(NABOO_DMEM_STREAM_PTR) & 0xFFFFFFu;
                bytesToCopy = remCount - int32_t(chunkRem);
                uint32_t len = chunkRem;
                if (dstCur >= NABOO_DMEM_SIZE) {
                    dmaGuardDrop("dmaSegmented-loop-dst", dstCur, len, srcPhys);
                    len = 0;
                } else {
                    if (dstCur + len > NABOO_DMEM_SIZE) len = NABOO_DMEM_SIZE - dstCur;
                    if (srcPhys >= RDRAMSize) {
                        dmaGuardDrop("dmaSegmented-loop-src", dstCur, len, srcPhys);
                        len = 0;
                    } else if (srcPhys + len > RDRAMSize) {
                        len = RDRAMSize - srcPhys;
                    }
                }
                if (len) memcpy(dmem + dstCur, state->fromRDRAM(srcPhys), len);
                dstCur += chunkRem;
                remCount = bytesToCopy;
                const uint32_t nextChunk = rd32(NABOO_DMEM_STREAM_NEXT) & 0xFFFFFFu;
                wr32(NABOO_DMEM_STREAM_NEXT, rd32RDRAM(state, nextChunk));
                wr32(NABOO_DMEM_STREAM_REM, NABOO_STREAM_CHUNK_BYTES);
                wr32(NABOO_DMEM_STREAM_PTR, nextChunk + 8u);
                chunkRem = rd32(NABOO_DMEM_STREAM_REM);
                bytesToCopy = remCount + 1;
                chunkAfter = int32_t(chunkRem) - bytesToCopy;
            }
            const uint32_t srcPhys = rd32(NABOO_DMEM_STREAM_PTR) & 0xFFFFFFu;
            uint32_t len = (remCount >= 0) ? (uint32_t(remCount) + 1u) : 0u;
            if (remCount < 0) dmaGuardDrop("dmaSegmented-tail-negcount", dstCur, uint32_t(remCount), srcPhys);
            if (dstCur >= NABOO_DMEM_SIZE) {
                dmaGuardDrop("dmaSegmented-tail-dst", dstCur, len, srcPhys);
                len = 0;
            } else {
                if (dstCur + len > NABOO_DMEM_SIZE) len = NABOO_DMEM_SIZE - dstCur;
                if (srcPhys >= RDRAMSize) {
                    dmaGuardDrop("dmaSegmented-tail-src", dstCur, len, srcPhys);
                    len = 0;
                } else if (srcPhys + len > RDRAMSize) {
                    len = RDRAMSize - srcPhys;
                }
            }
            if (len) memcpy(dmem + dstCur, state->fromRDRAM(srcPhys), len);
            wr32(NABOO_DMEM_STREAM_REM, uint32_t(chunkAfter));
            wr32(NABOO_DMEM_STREAM_PTR, srcPhys + uint32_t(bytesToCopy));
            if (chunkAfter == 0) {
                const uint32_t nextChunk = rd32(NABOO_DMEM_STREAM_NEXT) & 0xFFFFFFu;
                if (nextChunk != 0) {
                    wr32(NABOO_DMEM_STREAM_NEXT, rd32RDRAM(state, nextChunk));
                    wr32(NABOO_DMEM_STREAM_REM, NABOO_STREAM_CHUNK_BYTES);
                    wr32(NABOO_DMEM_STREAM_PTR, nextChunk + 8u);
                }
            }
        }

        // ---- Matrix / Vertex loaders ----

        static inline hlslpp::float4x4 flipClipY(const hlslpp::float4x4 &m) {
            // Factor5 Naboo RSP transforms vertices with +Y pointing DOWN on screen
            // (naboo_imem 0x1954-0x1964 adds +ndc.y*vscale.y; GLideN64 gSP.cpp:1602
            // negates vtx.y after MVP). Negate clip-space Y output column so RT64's
            // standard F3D/Vulkan +Y-up rasterizer and backface culling match retail.
            static const hlslpp::float4x4 kFlipY(
                1.0f,  0.0f, 0.0f, 0.0f,
                0.0f, -1.0f, 0.0f, 0.0f,
                0.0f,  0.0f, 1.0f, 0.0f,
                0.0f,  0.0f, 0.0f, 1.0f
            );
            return hlslpp::mul(m, kFlipY);
        }

        static void loadSTMatrix(State *state, uint32_t phys) {
            phys &= 0xFFFFFFu;
            if (phys + 64u <= RDRAMSize) {
                const FixedMatrix *fm = reinterpret_cast<const FixedMatrix *>(state->fromRDRAM(phys));
                mtxVtxGen = flipClipY(fm->toMatrix4x4());
                mtxVtxGenAddr = phys;
            }
            for (uint32_t i = 0; i < 16; ++i) {
                mtxStAdjust[i] = (int32_t(rd16(0xE40 + 2 * i)) << 16) |
                                 int32_t(rd16(0xE60 + 2 * i));
            }
        }

        static inline void applyWorldVertexOffsetToMatrix(State *state, int16_t sx0, int16_t sy0, int16_t sz0) {
            if (!curBaseMvpValid) {
                return;
            }
            if (sx0 == curFoldedOff[0] && sy0 == curFoldedOff[1] && sz0 == curFoldedOff[2]) {
                return;
            }
            curFoldedOff[0] = sx0;
            curFoldedOff[1] = sy0;
            curFoldedOff[2] = sz0;
            hlslpp::float4x4 shifted = curBaseMvp;
            if (sx0 != 0 || sy0 != 0 || sz0 != 0) {
                shifted[3] = curBaseMvp[3] +
                             float(sx0) * curBaseMvp[0] +
                             float(sy0) * curBaseMvp[1] +
                             float(sz0) * curBaseMvp[2];
            }
            setNabooViewProjGroup(state->rsp.get(), curBaseMvpPhys);
            state->rsp->matrixCommon(shifted, curBaseMvpPhys,
                                     uint8_t(state->rsp->projMask | state->rsp->loadMask));
        }

        static void adjustVtx(State *state, uint32_t w0, uint32_t w1) {
            (void)w0;
            // Retail IMEM 0x183c hardcodes DMEM 0x170 (NABOO_DMEM_VTX_BUF).
            const uint32_t dmemAddr = NABOO_DMEM_VTX_BUF;
            uint32_t n = (w1 >> 24) & 0x7Fu;
            if (n == 0) return;
            if (n > 32) n = 32;

            const bool hasOffset = (rd32(0x128) != 0) || (rd32(0x12C) != 0);
            const uint16_t x0 = hasOffset ? rd16(0x128) : 0u;
            const uint16_t y0 = hasOffset ? rd16(0x12A) : 0u;
            const uint16_t z0 = hasOffset ? rd16(0x12C) : 0u;
            const int16_t sx0 = static_cast<int16_t>(x0);
            const int16_t sy0 = static_cast<int16_t>(y0);
            const int16_t sz0 = static_cast<int16_t>(z0);

            if (!curSplitActive) {
                applyWorldVertexOffsetToMatrix(state, sx0, sy0, sz0);
            }
            ensureTransformAndProjection(state);
            mergeActiveScissor(state, state->rsp->projectionIndex);

            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t off = dmemAddr + i * 8u;
                if (off + 6u > 0x1000u) break;
                const int16_t x = static_cast<int16_t>(uint16_t(rdGuest16(off + 0)) + x0);
                const int16_t y = static_cast<int16_t>(uint16_t(rdGuest16(off + 2)) + y0);
                const int16_t z = static_cast<int16_t>(uint16_t(rdGuest16(off + 4)) + z0);
                storeNabooVertex(state, i,
                                 float(x) - float(sx0),
                                 float(y) - float(sy0),
                                 float(z) - float(sz0));
            }
        }

        static void loadVtx(State *state, uint32_t w0, uint32_t w1) {
            (void)w0;
            // Retail ov_2d:1d64-1d7c hardcodes DMEM 0x170 (NABOO_DMEM_VTX_BUF).
            const uint32_t dmemAddr = NABOO_DMEM_VTX_BUF;
            uint32_t n = (w1 >> 24) & 0x7Fu;
            if (n == 0) return;
            if (n > 32) n = 32;

            const uint32_t basePhys = rd32(0x154) & 0xFFFFFFu;
            const uint16_t x0 = rd16(0x128);
            const uint16_t y0 = rd16(0x12A);
            const uint16_t z0 = rd16(0x12C);
            const int16_t sx0 = static_cast<int16_t>(x0);
            const int16_t sy0 = static_cast<int16_t>(y0);
            const int16_t sz0 = static_cast<int16_t>(z0);

            if (!curSplitActive) {
                applyWorldVertexOffsetToMatrix(state, sx0, sy0, sz0);
            }
            ensureTransformAndProjection(state);
            mergeActiveScissor(state, state->rsp->projectionIndex);

            // Retail ov_2d:1d60-1dcc iterates backwards from i = n - 1 down to 0 so
            // expanding 2-byte indices at DMEM 0x170 into 8-byte {x, y, z, 0} records
            // at DMEM 0x170 + i * 8 never overwrites unread indices before transform.
            for (int32_t i = static_cast<int32_t>(n) - 1; i >= 0; --i) {
                const uint32_t idx = static_cast<uint32_t>(i);
                const uint32_t idxAddr = dmemAddr + idx * 2u;
                const uint32_t dstAddr = NABOO_DMEM_VTX_BUF + idx * 8u;
                if (idxAddr + 2u > NABOO_DMEM_SIZE || dstAddr + 8u > NABOO_DMEM_SIZE) continue;
                const uint16_t vidx = rdGuest16(idxAddr);
                const uint32_t phys = (basePhys + uint32_t(vidx) * 6u) & NABOO_RDRAM_ADDR_MASK;
                if (phys + 6u > RDRAMSize) {
                    wrGuest16(dstAddr + 0u, 0u);
                    wrGuest16(dstAddr + 2u, 0u);
                    wrGuest16(dstAddr + 4u, 0u);
                    wrGuest16(dstAddr + 6u, 0u);
                    continue;
                }
                const int16_t rawX = rdsGuest16RDRAM(state, phys + 0u);
                const int16_t rawY = rdsGuest16RDRAM(state, phys + 2u);
                const int16_t rawZ = rdsGuest16RDRAM(state, phys + 4u);
                wrGuest16(dstAddr + 0u, static_cast<uint16_t>(rawX));
                wrGuest16(dstAddr + 2u, static_cast<uint16_t>(rawY));
                wrGuest16(dstAddr + 4u, static_cast<uint16_t>(rawZ));
                wrGuest16(dstAddr + 6u, 0u);
                const int16_t x = static_cast<int16_t>(uint16_t(rawX) + x0);
                const int16_t y = static_cast<int16_t>(uint16_t(rawY) + y0);
                const int16_t z = static_cast<int16_t>(uint16_t(rawZ) + z0);
                storeNabooVertex(state, idx,
                                 float(x) - float(sx0),
                                 float(y) - float(sy0),
                                 float(z) - float(sz0));
            }
        }

        static void genVertices(State *state, uint32_t w0, uint32_t w1) {
            // 0x05 mode 0x18 (F5INDI_GenVertices): re-transform masked slots
            // from DMEM 0x170 using mtxVtxGen (0x010E403F) for 2-bone skinning.
            const uint32_t mask = (w0 & 0xFFFFu) | (w1 & 0xFFFF0000u);
            if (mask == 0) return;

            RSP *rsp = state->rsp.get();
            NabooMtxEntry eB;
            if (curSplitActive && lookupMatrixEntry(mtxVtxGenAddr, eB) && eB.hasSplit && eB.camSlot == curSplitCamSlot) {
                // Fast native path: both bones share the exact same camera Projection;
                // only swap modelMatrixStack / worldIdx for the secondary bone!
                const int mIdx = rsp->modelMatrixStackSize - 1;
                const int midIdx = rsp->extended.modelMatrixIdStackSize - 1;
                const hlslpp::float4x4 savedModel = rsp->modelMatrixStack[mIdx];
                const uint32_t savedModelSeg = rsp->modelMatrixSegmentedAddressStack[mIdx];
                const uint32_t savedModelPhys = rsp->modelMatrixPhysicalAddressStack[mIdx];
                const hlslpp::float4x4 savedMVP = rsp->modelViewProjMatrix;
                const uint16_t savedTransformIdx = rsp->curTransformIndex;
                const bool savedMVPChanged = rsp->modelViewProjChanged;
                const TransformGroup savedModelGroup = rsp->extended.modelMatrixIdStack[midIdx];
                const bool savedModelGroupChanged = rsp->extended.modelMatrixIdStackChanged;
                const int savedCurModelGroupIdx = rsp->extended.curModelMatrixIdGroupIndex;
                const uint32_t savedPendingPhys = curPendingSplitPhys;
                const uint32_t savedPendingId = curPendingSplitId;

                bindNabooSplitModel(state, mtxVtxGenAddr, eB);
                ensureTransformAndProjection(state);
                mergeActiveScissor(state, rsp->projectionIndex);

                for (uint32_t i = 0; i < 32; ++i) {
                    if ((mask & (1u << i)) == 0) continue;
                    const uint32_t off = 0x170u + i * 8u;
                    const int16_t x = rdsGuest16(off + 0);
                    const int16_t y = rdsGuest16(off + 2);
                    const int16_t z = rdsGuest16(off + 4);
                    storeNabooVertex(state, i, float(x), float(y), float(z));
                }

                rsp->modelMatrixStack[mIdx] = savedModel;
                rsp->modelMatrixSegmentedAddressStack[mIdx] = savedModelSeg;
                rsp->modelMatrixPhysicalAddressStack[mIdx] = savedModelPhys;
                rsp->modelViewProjMatrix = savedMVP;
                rsp->curTransformIndex = savedTransformIdx;
                rsp->modelViewProjChanged = savedMVPChanged;
                rsp->extended.modelMatrixIdStack[midIdx] = savedModelGroup;
                rsp->extended.modelMatrixIdStackChanged = savedModelGroupChanged;
                rsp->extended.curModelMatrixIdGroupIndex = savedCurModelGroupIdx;
                curPendingSplitPhys = savedPendingPhys;
                curPendingSplitId = savedPendingId;
                return;
            }

            const int pIdx = rsp->projectionMatrixStackSize - 1;
            const int idIdx = rsp->extended.viewProjMatrixIdStackSize - 1;
            const int mIdx = rsp->modelMatrixStackSize - 1;
            const int midIdx = rsp->extended.modelMatrixIdStackSize - 1;
            const hlslpp::float4x4 savedView = rsp->viewMatrixStack[pIdx];
            const hlslpp::float4x4 savedProj = rsp->projMatrixStack[pIdx];
            const hlslpp::float4x4 savedVP   = rsp->viewProjMatrixStack[pIdx];
            const hlslpp::float4x4 savedInvVP = rsp->invViewProjMatrixStack[pIdx];
            const hlslpp::float4x4 savedModel = rsp->modelMatrixStack[mIdx];
            const uint32_t savedModelSeg = rsp->modelMatrixSegmentedAddressStack[mIdx];
            const uint32_t savedModelPhys = rsp->modelMatrixPhysicalAddressStack[mIdx];
            const hlslpp::float4x4 savedMVP  = rsp->modelViewProjMatrix;
            const uint32_t savedSeg = rsp->projectionMatrixSegmentedAddressStack[pIdx];
            const uint32_t savedPhys = rsp->projectionMatrixPhysicalAddressStack[pIdx];
            const uint16_t savedCurVP = rsp->curViewProjIndex;
            const uint16_t savedTransformIdx = rsp->curTransformIndex;
            const int savedProjIdx = rsp->projectionIndex;
            const bool savedVPChanged = rsp->projectionMatrixChanged;
            const bool savedVPInv = rsp->projectionMatrixInversed;
            const bool savedMVPChanged = rsp->modelViewProjChanged;
            const TransformGroup savedProjGroup = rsp->extended.viewProjMatrixIdStack[idIdx];
            const bool savedProjGroupChanged = rsp->extended.viewProjMatrixIdStackChanged;
            const int savedCurProjGroupIdx = rsp->extended.curViewProjMatrixIdGroupIndex;
            const TransformGroup savedModelGroup = rsp->extended.modelMatrixIdStack[midIdx];
            const bool savedModelGroupChanged = rsp->extended.modelMatrixIdStackChanged;
            const int savedCurModelGroupIdx = rsp->extended.curModelMatrixIdGroupIndex;
            const uint32_t savedPendingPhys = curPendingSplitPhys;
            const uint32_t savedPendingId = curPendingSplitId;

            if (curSplitActive) {
                setNabooModelGroupId(rsp, G_EX_ID_AUTO);
                rsp->matrixCommon(hlslpp::float4x4::identity(), 0, uint8_t(rsp->loadMask));
                curPendingSplitPhys = 0u;
                curPendingSplitId = 0u;
            }
            setNabooViewProjGroup(rsp, mtxVtxGenAddr);
            rsp->matrixCommon(mtxVtxGen, mtxVtxGenAddr, uint8_t(rsp->projMask | rsp->loadMask));
            ensureTransformAndProjection(state);
            // [IJIM highFPS] Ensure BOTH primary and secondary bone projections
            // carry a non-null scissorRect so ProjectionProcessor interpolates
            // and aspect-adjusts both bones of every 2-bone skinned triangle in
            // lockstep (State::flush appends draw calls to the latest projection).
            mergeActiveScissor(state, savedProjIdx);
            mergeActiveScissor(state, rsp->projectionIndex);

            // Retail ov_18 (1dd8-1dfc) transforms DMEM 0x170 directly without DMEM 0x128 offset.
            for (uint32_t i = 0; i < 32; ++i) {
                if ((mask & (1u << i)) == 0) continue;
                const uint32_t off = 0x170u + i * 8u;
                const int16_t x = rdsGuest16(off + 0);
                const int16_t y = rdsGuest16(off + 2);
                const int16_t z = rdsGuest16(off + 4);
                storeNabooVertex(state, i, float(x), float(y), float(z));
            }

            rsp->viewMatrixStack[pIdx] = savedView;
            rsp->projMatrixStack[pIdx] = savedProj;
            rsp->viewProjMatrixStack[pIdx] = savedVP;
            rsp->invViewProjMatrixStack[pIdx] = savedInvVP;
            rsp->modelMatrixStack[mIdx] = savedModel;
            rsp->modelMatrixSegmentedAddressStack[mIdx] = savedModelSeg;
            rsp->modelMatrixPhysicalAddressStack[mIdx] = savedModelPhys;
            rsp->modelViewProjMatrix = savedMVP;
            rsp->projectionMatrixSegmentedAddressStack[pIdx] = savedSeg;
            rsp->projectionMatrixPhysicalAddressStack[pIdx] = savedPhys;
            rsp->curViewProjIndex = savedCurVP;
            rsp->curTransformIndex = savedTransformIdx;
            rsp->projectionMatrixChanged = savedVPChanged;
            rsp->projectionMatrixInversed = savedVPInv;
            rsp->modelViewProjChanged = savedMVPChanged;
            rsp->extended.viewProjMatrixIdStack[idIdx] = savedProjGroup;
            rsp->extended.viewProjMatrixIdStackChanged = savedProjGroupChanged;
            rsp->extended.curViewProjMatrixIdGroupIndex = savedCurProjGroupIdx;
            rsp->extended.modelMatrixIdStack[midIdx] = savedModelGroup;
            rsp->extended.modelMatrixIdStackChanged = savedModelGroupChanged;
            rsp->extended.curModelMatrixIdGroupIndex = savedCurModelGroupIdx;
            curPendingSplitPhys = savedPendingPhys;
            curPendingSplitId = savedPendingId;
        }

        // ---- Color / Lighting pipeline (all DMEM 0x480 & 0xD40 colors are raw linear RGBA) ----

        static inline void unpackFactorWord(uint32_t w, uint32_t outRGBA[4]) {
            outRGBA[0] = (w >> 24) & 0xFFu;
            outRGBA[1] = (w >> 16) & 0xFFu;
            outRGBA[2] = (w >> 8)  & 0xFFu;
            outRGBA[3] =  w        & 0xFFu;
        }

        static void rebuildAndAdjustColors(uint32_t countRaw) {
            // Retail IMEM 1be8-1c30 hardcodes DMEM 0x480 and masks count to 7 bits.
            const uint32_t addr = NABOO_DMEM_COLOR_IN;
            uint32_t count = countRaw & 0x7Fu;
            if (count == 0) return;
            const uint32_t maxCount = (0x588u - addr) >> 2;
            if (count > maxCount) count = maxCount;
            if (count > 0x162u) count = 0x162u;
            uint8_t tmp[0x162 * 4];
            for (uint32_t i = 0; i < count; ++i) {
                const uint16_t v = rdGuest16(addr + 2 * i);
                tmp[4 * i + 0] = static_cast<uint8_t>((v >> 8) & 0xF8u);
                tmp[4 * i + 1] = static_cast<uint8_t>((v & 0x7E0u) >> 3);
                tmp[4 * i + 2] = static_cast<uint8_t>((v & 0x1Fu) << 3);
                tmp[4 * i + 3] = 0xFFu;
            }
            for (uint32_t i = 0; i < count; ++i) {
                wrGuest8(addr + 4 * i + 0, tmp[4 * i + 0]);
                wrGuest8(addr + 4 * i + 1, tmp[4 * i + 1]);
                wrGuest8(addr + 4 * i + 2, tmp[4 * i + 2]);
                wrGuest8(addr + 4 * i + 3, tmp[4 * i + 3]);
            }
        }

        static void lightingBasic(uint32_t countRaw) {
            // Retail IMEM 1be8/1c48 hardcodes input color base DMEM 0x480.
            int32_t count = int32_t(countRaw & 0x7Fu);
            uint32_t fac[2][4];
            unpackFactorWord(rd32(0x158), fac[0]);
            unpackFactorWord(rd32(0x15C), fac[1]);

            uint32_t idx = 0;
            while (count > 0) {
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t dOff = NABOO_DMEM_COLOR_IN + idx * 4u;
                    const uint32_t oOff = 0xD40u + idx * 4u;
                    if (dOff + 4u > 0x1000u || oOff + 4u > 0x1000u) return;
                    const uint32_t *f = fac[idx & 1u];
                    for (uint32_t c = 0; c < 4; ++c) {
                        wrGuest8(oOff + c, static_cast<uint8_t>((uint32_t(rdGuest8(dOff + c)) * f[c]) >> 8));
                    }
                    idx++;
                }
                count -= 4;
            }
        }

        static inline uint32_t calcPointLightAtten(uint32_t lightPosAddr, uint32_t vtxDmemAddr, uint32_t attenWord) {
            if (lightPosAddr + 6u > NABOO_DMEM_SIZE || vtxDmemAddr + 6u > NABOO_DMEM_SIZE) return 0;
            const int32_t x1 = rdsGuest16(lightPosAddr + 0);
            const int32_t y1 = rdsGuest16(lightPosAddr + 2);
            const int32_t z1 = rdsGuest16(lightPosAddr + 4);
            // Retail ov_1b:1e24 / ov_21:1e7c (vsub): signed 16-bit saturating delta.
            const int32_t dx = std::clamp(int32_t(rdsGuest16(vtxDmemAddr + 0)) - x1, -32768, 32767);
            const int32_t dy = std::clamp(int32_t(rdsGuest16(vtxDmemAddr + 2)) - y1, -32768, 32767);
            const int32_t dz = std::clamp(int32_t(rdsGuest16(vtxDmemAddr + 4)) - z1, -32768, 32767);
            // Retail ov_1b:1e2c-1e68 / ov_21:1e84-1ec4: dist2 high 16 bits saturate at +32767.
            const uint64_t rawDist2 = uint64_t(int64_t(dx) * dx) +
                                      uint64_t(int64_t(dy) * dy) +
                                      uint64_t(int64_t(dz) * dz);
            const uint64_t dLo = rawDist2 & 0xFFFFULL;
            const int64_t  dHi = static_cast<int64_t>(std::min<uint64_t>(rawDist2 >> 16, 0x7FFFULL));
            // Retail ov_1b:1e70-1e8c / ov_21:1ecc-1ee4 (vmudl/vmadm/vmadn/vmadh):
            // multiply signed attenWord with saturated vmadh (clamped to [-32768, 32767])
            // so distant vertices never wrap modularly back into 0xFFFFxxxx.
            const int64_t  aHi = static_cast<int16_t>((attenWord >> 16) & 0xFFFFu);
            const uint64_t aLo = attenWord & 0xFFFFu;
            int64_t acc = static_cast<int64_t>((dLo * aLo) >> 16);
            acc += dHi * static_cast<int64_t>(aLo);
            acc += static_cast<int64_t>(dLo) * aHi;
            const int64_t midBeforeHi = acc >> 16;
            uint32_t v0;
            if (midBeforeHi > 32767) {
                v0 = 0xFFFFu;
            } else if (midBeforeHi < -32768) {
                v0 = 0x0000u;
            } else {
                v0 = static_cast<uint32_t>(acc & 0xFFFFu);
            }
            acc += (dHi * aHi) << 16;
            const int64_t v1 = std::clamp<int64_t>(acc >> 16, -32768, 32767);
            return (v1 == -1) ? v0 : 0u;
        }

        static void lightingOverlay1(uint32_t w0, uint32_t w1) {
            (void)w0;
            const uint32_t S = (((w1 >> 24) & 0x7Fu) << 2) + 4u;
            const uint32_t byteLen = std::min(S & 0xFFF8u, uint32_t(0x1000u - 0xD40u));
            memset(dmem + 0xD40u, 0, byteLen);

            uint8_t L = rd8(0x58B);
            if (L == 0) {
                wr32(0x5B0, 0);
                wr32(0x5B4, 0);
                return;
            }

            uint32_t fac[2][4];
            unpackFactorWord(rd32(0x158), fac[0]);
            unpackFactorWord(rd32(0x15C), fac[1]);
            // Retail ov_21:1dd0 hardcodes input color base DMEM 0x480.
            const uint32_t dataAddr = NABOO_DMEM_COLOR_IN;
            const uint32_t pairCount = byteLen >> 3;
            uint32_t lightAddr = 0xB10u;

            while (true) {
                if (lightAddr + 8u > 0x1000u) break;
                const uint32_t lR = rdGuest8(lightAddr + 0);
                const uint32_t lG = rdGuest8(lightAddr + 1);
                const uint32_t lB = rdGuest8(lightAddr + 2);
                const uint8_t lType = rdGuest8(lightAddr + 3);
                const uint32_t lAtten = rdGuest32(lightAddr + 4);

                if (lType == 0) {
                    for (uint32_t i = 0; i < pairCount * 2u; ++i) {
                        const uint32_t dOff = dataAddr + i * 4u;
                        const uint32_t oOff = 0xD40u + i * 4u;
                        if (dOff + 4u > 0x1000u || oOff + 4u > 0x1000u) break;
                        const uint32_t *f = fac[i & 1u];
                        wrGuest8(oOff + 0, static_cast<uint8_t>(std::min(((uint32_t(rdGuest8(dOff + 0)) * f[0] * lR) >> 16) + rdGuest8(oOff + 0), 0xFFu)));
                        wrGuest8(oOff + 1, static_cast<uint8_t>(std::min(((uint32_t(rdGuest8(dOff + 1)) * f[1] * lG) >> 16) + rdGuest8(oOff + 1), 0xFFu)));
                        wrGuest8(oOff + 2, static_cast<uint8_t>(std::min(((uint32_t(rdGuest8(dOff + 2)) * f[2] * lB) >> 16) + rdGuest8(oOff + 2), 0xFFu)));
                        wrGuest8(oOff + 3, static_cast<uint8_t>((uint32_t(rdGuest8(dOff + 3)) * f[3]) >> 8));
                    }
                } else {
                    const uint64_t boneMask = uint64_t(rd32(0x5B0)) | (uint64_t(rd32(0x5B4)) << 32);
                    for (uint32_t i = 0; i < pairCount * 2u; ++i) {
                        const uint32_t dOff = dataAddr + i * 4u;
                        const uint32_t oOff = 0xD40u + i * 4u;
                        if (dOff + 4u > 0x1000u || oOff + 4u > 0x1000u || 0x380u + i >= 0x1000u) break;
                        const uint32_t lightPosAddr = ((boneMask >> i) & 1ULL) ? (lightAddr - 0x08u) : (lightAddr - 0x10u);
                        const uint32_t vtxDmemAddr = (0x170u + uint32_t(rdGuest8(0x380u + i))) & 0xFFCu;
                        const uint32_t P1 = calcPointLightAtten(lightPosAddr, vtxDmemAddr, lAtten);

                        uint32_t D = (lR * P1) >> 16;
                        uint32_t E = (lG * P1) >> 16;
                        uint32_t F = (lB * P1) >> 16;
                        const uint32_t *f = fac[i & 1u];
                        const uint32_t A = (f[3] * uint32_t(rdGuest8(dOff + 3))) >> 8;

                        if (lType == 4) {
                            // Retail ov_21:1ef8 (vadd): direct additive unmodulated point light.
                            wrGuest8(oOff + 0, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 0)) + D, 0xFFu)));
                            wrGuest8(oOff + 1, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 1)) + E, 0xFFu)));
                            wrGuest8(oOff + 2, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 2)) + F, 0xFFu)));
                            wrGuest8(oOff + 3, static_cast<uint8_t>(A));
                        } else {
                            // Retail ov_21:1efc-1f00 (vmulf + vmadh): modulated point light accumulate.
                            const uint32_t addR = (D * uint32_t(rdGuest8(dOff + 0)) * f[0] + 0x8000u) >> 16;
                            const uint32_t addG = (E * uint32_t(rdGuest8(dOff + 1)) * f[1] + 0x8000u) >> 16;
                            const uint32_t addB = (F * uint32_t(rdGuest8(dOff + 2)) * f[2] + 0x8000u) >> 16;
                            wrGuest8(oOff + 0, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 0)) + addR, 0xFFu)));
                            wrGuest8(oOff + 1, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 1)) + addG, 0xFFu)));
                            wrGuest8(oOff + 2, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 2)) + addB, 0xFFu)));
                            wrGuest8(oOff + 3, static_cast<uint8_t>(A));
                        }
                    }
                }

                --L;
                if (L == 0) {
                    wr32(0x5B0, 0);
                    wr32(0x5B4, 0);
                    const uint32_t postW = rd32(0x5A8);
                    if (postW != 0xFFFFFFFFu) {
                        uint32_t pf[4];
                        unpackFactorWord(postW, pf);
                        const uint32_t count = byteLen >> 2;
                        for (uint32_t i = 0; i < count; ++i) {
                            const uint32_t oOff = 0xD40u + i * 4u;
                            for (uint32_t c = 0; c < 4; ++c) {
                                wrGuest8(oOff + c, static_cast<uint8_t>((uint32_t(rdGuest8(oOff + c)) * pf[c]) >> 8));
                            }
                        }
                    }
                    return;
                }
                lightAddr += 0x18u;
            }
        }

        static void lightingOverlay2(uint32_t w0, uint32_t w1) {
            (void)w0;
            const uint32_t S = (((w1 >> 24) & 0x7Fu) << 2) + 4u;
            const uint32_t byteLen = std::min(S & 0xFFF8u, uint32_t(0x1000u - 0xD40u));
            const uint32_t clearLen = std::min(byteLen + 8u, uint32_t(0x1000u - 0xD40u));
            memset(dmem + 0xD40u, 0, clearLen);

            uint8_t L = rd8(0x58B);
            if (L == 0) {
                wr32(0x5B0, 0);
                wr32(0x5B4, 0);
                return;
            }

            uint32_t fac[2][4];
            unpackFactorWord(rd32(0x158), fac[0]);
            unpackFactorWord(rd32(0x15C), fac[1]);
            // Retail ov_1b:1dcc hardcodes input color base DMEM 0x480.
            const uint32_t dataAddr = NABOO_DMEM_COLOR_IN;
            const uint32_t count = byteLen >> 2; // number of RGBA vertices
            uint32_t lightAddr = 0xB10u;

            while (true) {
                if (lightAddr + 8u > 0x1000u) break;
                const uint32_t lR = rdGuest8(lightAddr + 0);
                const uint32_t lG = rdGuest8(lightAddr + 1);
                const uint32_t lB = rdGuest8(lightAddr + 2);
                const uint8_t lType = rdGuest8(lightAddr + 3);
                const uint32_t lAtten = rdGuest32(lightAddr + 4);

                if (lType == 0) {
                    // Ambient light
                    for (uint32_t i = 0; i < count; ++i) {
                        const uint32_t dOff = dataAddr + i * 4u;
                        const uint32_t oOff = 0xD40u + i * 4u;
                        if (dOff + 4u > 0x1000u || oOff + 4u > 0x1000u) break;
                        const uint32_t *f = fac[i & 1u];
                        wrGuest8(oOff + 0, static_cast<uint8_t>(std::min(((uint32_t(rdGuest8(dOff + 0)) * f[0] * lR) >> 16) + rdGuest8(oOff + 0), 0xFFu)));
                        wrGuest8(oOff + 1, static_cast<uint8_t>(std::min(((uint32_t(rdGuest8(dOff + 1)) * f[1] * lG) >> 16) + rdGuest8(oOff + 1), 0xFFu)));
                        wrGuest8(oOff + 2, static_cast<uint8_t>(std::min(((uint32_t(rdGuest8(dOff + 2)) * f[2] * lB) >> 16) + rdGuest8(oOff + 2), 0xFFu)));
                        wrGuest8(oOff + 3, static_cast<uint8_t>((uint32_t(rdGuest8(dOff + 3)) * f[3]) >> 8));
                    }
                } else if (lType == 1) {
                    // Directional light
                    const uint64_t boneMask = uint64_t(rd32(0x5B0)) | (uint64_t(rd32(0x5B4)) << 32);
                    for (uint32_t i = 0; i < count; ++i) {
                        const uint32_t dOff = dataAddr + i * 4u;
                        const uint32_t oOff = 0xD40u + i * 4u;
                        const uint32_t nOff = 0x380u + i * 4u;
                        if (dOff + 4u > 0x1000u || oOff + 4u > 0x1000u || nOff + 4u > 0x1000u) break;
                        const uint32_t dirAddr = ((boneMask >> i) & 1ULL) ? (lightAddr - 0x08u) : (lightAddr - 0x10u);
                        const int32_t lx = rdsGuest16(dirAddr + 0);
                        const int32_t ly = rdsGuest16(dirAddr + 2);
                        const int32_t lz = rdsGuest16(dirAddr + 4);
                        const int32_t nx = static_cast<int8_t>(rdGuest8(nOff + 0));
                        const int32_t ny = static_cast<int8_t>(rdGuest8(nOff + 1));
                        const int32_t nz = static_cast<int8_t>(rdGuest8(nOff + 2));
                        uint32_t I = static_cast<uint32_t>(((lx * nx + ly * ny + lz * nz) >> 8) & 0xFFFF);
                        if ((I & 0x8000u) != 0) I = 0;
                        const uint32_t D = (lR * I) >> 8;
                        const uint32_t E = (lG * I) >> 8;
                        const uint32_t F = (lB * I) >> 8;
                        const uint32_t *f = fac[i & 1u];
                        const uint32_t G = f[0] * uint32_t(rdGuest8(dOff + 0));
                        const uint32_t H = f[1] * uint32_t(rdGuest8(dOff + 1));
                        const uint32_t J = f[2] * uint32_t(rdGuest8(dOff + 2));
                        const uint32_t K = f[3] * uint32_t(rdGuest8(dOff + 3));
                        wrGuest8(oOff + 0, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 0)) + ((D * G) >> 22), 0xFFu)));
                        wrGuest8(oOff + 1, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 1)) + ((E * H) >> 22), 0xFFu)));
                        wrGuest8(oOff + 2, static_cast<uint8_t>(std::min(uint32_t(rdGuest8(oOff + 2)) + ((F * J) >> 22), 0xFFu)));
                        wrGuest8(oOff + 3, static_cast<uint8_t>(K >> 8));
                    }
                } else {
                    // Point light
                    const uint32_t lightPosAddr = lightAddr - 0x10u;
                    for (uint32_t i = 0; i < count; ++i) {
                        const uint32_t dOff = dataAddr + i * 4u;
                        const uint32_t oOff = 0xD40u + i * 4u;
                        const uint32_t nOff = 0x380u + i * 4u;
                        if (dOff + 4u > 0x1000u || oOff + 4u > 0x1000u || nOff + 4u > 0x1000u) break;
                        const uint32_t vtxDmemAddr = (0x170u + uint32_t(rdGuest8(nOff + 3))) & 0xFFCu;
                        const uint32_t P1 = calcPointLightAtten(lightPosAddr, vtxDmemAddr, lAtten);
                        const uint32_t *f = fac[i & 1u];
                        const uint32_t lightRGB[3] = { lR, lG, lB };
                        for (uint32_t c = 0; c < 3; ++c) {
                            const uint32_t add = ((((lightRGB[c] * P1) >> 16) * uint32_t(rdGuest8(dOff + c)) * f[c] + 0x8000u) >> 16);
                            wrGuest8(oOff + c, static_cast<uint8_t>(std::min(add + uint32_t(rdGuest8(oOff + c)), 0xFFu)));
                        }
                        wrGuest8(oOff + 3, static_cast<uint8_t>((uint32_t(rdGuest8(dOff + 3)) * f[3]) >> 8));
                    }
                }

                --L;
                if (L == 0) {
                    wr32(0x5B0, 0);
                    wr32(0x5B4, 0);
                    return;
                }
                lightAddr += 0x18u;
            }
        }

        static void setViewport(State *state, uint32_t w1) {
            const uint32_t phys = w1 & 0xFFFFFFu;
            if (phys + 16u > RDRAMSize) return;
            const int16_t sx = rdsGuest16RDRAM(state, phys + 0);
            const int16_t sy = rdsGuest16RDRAM(state, phys + 2);
            const int16_t sz = rdsGuest16RDRAM(state, phys + 4);
            const int16_t sp = rdsGuest16RDRAM(state, phys + 6);
            const int16_t tx = rdsGuest16RDRAM(state, phys + 8);
            const int16_t ty = rdsGuest16RDRAM(state, phys + 10);
            const int16_t tz = rdsGuest16RDRAM(state, phys + 12);
            const int16_t tp = rdsGuest16RDRAM(state, phys + 14);
            interop::RSPViewport &viewport = state->rsp->viewportStack[state->rsp->viewportStackSize - 1];
            viewport.scale.x = float(sx) / 4.0f;
            viewport.scale.y = float(sy) / 4.0f;
            viewport.scale.z = float(sz) / 1024.0f;
            viewport.translate.x = float(tx) / 4.0f;
            viewport.translate.y = float(ty) / 4.0f;
            viewport.translate.z = float(tz) / 1024.0f;
            state->rsp->viewportChanged = true;
            wr32(0x130, (uint32_t(uint16_t(sx)) << 16) | uint16_t(sy));
            wr32(0x134, (uint32_t(uint16_t(sz)) << 16) | uint16_t(sp));
            wr32(0x138, (uint32_t(uint16_t(tx)) << 16) | uint16_t(ty));
            wr32(0x13C, (uint32_t(uint16_t(tz)) << 16) | uint16_t(tp));
        }

        void moveMem(State *state, DisplayList **dl) {
            const uint32_t w0 = (*dl)->w0;
            const uint32_t w1 = (*dl)->w1;
            const uint32_t dstDMEM = (w0 >> 8) & 0xFFFu;
            if ((w0 & 0xFFu) != 0) {
                if ((w1 & 0xFFFFFFu) != 0) {
                    const uint32_t dmaLen = ((w0 & 0xFFu) | 7u) + 1u;
                    dmaDirect(state, dstDMEM, dmaLen, w1 & 0xFFFFFFu);
                } else {
                    dmaSegmented(state, dstDMEM, w0 & 0xFFu);
                }
            }
            const uint32_t sub = (w0 >> 20) & 3u;
            switch (static_cast<NabooMoveMemSub>(sub)) {
            case NABOO_MM_MATRIX_VP:
                if (w0 == NABOO_CMD_MOVEMEM_VP) {
                    setViewport(state, w1);
                } else if (w0 == NABOO_CMD_MOVEMEM_MTX_MAIN) {
                    const uint32_t phys = w1 & 0xFFFFFFu;
                    if (phys + 64u <= RDRAMSize) {
                        NabooMtxEntry e;
                        bool usedSplit = false;
                        if (lookupMatrixEntry(phys, e) && e.hasSplit) {
                            NabooCamEntry cam;
                            if (lookupCameraEntry(e.camSlot, cam)) {
                                RSP *rsp = state->rsp.get();
                                if (!curSplitActive || curSplitCamSlot != e.camSlot) {
                                    setNabooViewProjGroupId(rsp, cam.camId);
                                    const hlslpp::float4x4 camProj = float16ToMatrix(cam.proj);
                                    const hlslpp::float4x4 camView = float16ToMatrix(cam.view);
                                    rsp->matrixCommon(camProj, phys, uint8_t(rsp->projMask | rsp->loadMask));
                                    rsp->matrixCommon(camView, phys, uint8_t(rsp->projMask));
                                    curSplitActive = true;
                                    curSplitCamSlot = e.camSlot;
                                }
                                curSplitIsWorldOffset = (e.isWorldOffset != 0u);
                                curBaseMvpValid = false;
                                curFoldedOff[0] = curFoldedOff[1] = curFoldedOff[2] = 0;
                                bindNabooSplitModel(state, phys, e);
                                usedSplit = true;
                            }
                        }
                        if (!usedSplit) {
                            RSP *rsp = state->rsp.get();
                            if (curSplitActive) {
                                setNabooModelGroupId(rsp, G_EX_ID_AUTO);
                                rsp->matrixCommon(hlslpp::float4x4::identity(), 0, uint8_t(rsp->loadMask));
                                curSplitActive = false;
                                curSplitCamSlot = 0u;
                                curSplitIsWorldOffset = false;
                                curPendingSplitPhys = 0u;
                                curPendingSplitId = 0u;
                            }
                            const FixedMatrix *fm = reinterpret_cast<const FixedMatrix *>(state->fromRDRAM(phys));
                            curBaseMvp = flipClipY(fm->toMatrix4x4());
                            curBaseMvpPhys = phys;
                            curBaseMvpValid = true;
                            curFoldedOff[0] = curFoldedOff[1] = curFoldedOff[2] = 0;
                            setNabooViewProjGroup(rsp, phys);
                            rsp->matrixCommon(curBaseMvp, phys,
                                              uint8_t(rsp->projMask | rsp->loadMask));
                        }
                    }
                } else if (w0 == NABOO_CMD_MOVEMEM_MTX_SEC) {
                    loadSTMatrix(state, w1 & 0xFFFFFFu);
                }
                break;
            case NABOO_MM_VERTEX:
                if ((w0 & 0x400000u) != 0) {
                    loadVtx(state, w0, w1);
                } else {
                    adjustVtx(state, w0, w1);
                }
                break;
            case NABOO_MM_LIGHTING: {
                if ((w0 >> 22) & 2u) {
                    rebuildAndAdjustColors((w1 >> 24) & 0xFFu);
                }
                const uint32_t c = ((w1 >> 24) & 0xFFu) | uint32_t(rd8(NABOO_DMEM_LIGHT_MODE));
                if ((c & 0x80u) == 0) {
                    if ((w0 >> 22) & 1u) {
                        lightingOverlay1(w0, w1);
                    } else {
                        lightingOverlay2(w0, w1);
                    }
                } else {
                    lightingBasic((w1 >> 24) & 0xFFu);
                }
                break;
            }
            default:
                wr8(NABOO_DMEM_LIGHT_MODE, uint8_t(w1 >> 24));
                break;
            }
        }

        void setDListAddr(State *state, DisplayList **dl) {
            const uint32_t w0 = (*dl)->w0;
            const uint32_t w1 = (*dl)->w1;
            const uint32_t phys = w1 & 0xFFFFFFu;
            wr32(NABOO_DMEM_STREAM_PTR, phys + 8u);
            wr32(NABOO_DMEM_STREAM_NEXT, rd32RDRAM(state, phys));
            wr32(NABOO_DMEM_STREAM_REM, w0 & 0x1FFu);
        }

        // ---- F5INDI_CalcST & Triangle submission (0xB4 TRI2, 0xBF TRI1) ----

        static void calcST(const uint32_t *params, uint32_t num, uint32_t outST[4]) {
            const int16_t subX = rdsGuest16(0x0F0);
            const int16_t subY = rdsGuest16(0x0F2);
            const int16_t subZ = rdsGuest16(0x0F4);
            const uint16_t mulS = rd16(0x0EC);
            const uint16_t mulT = rd16(0x0EE);

            for (uint32_t i = 0; i < num; ++i) {
                const uint32_t idx = params[i + 4] & 0xFFu;
                const uint32_t off = (0x170u + idx) & 0xFFEu;
                if (off + 6u > 0x1000u) { outST[i] = 0; continue; }
                const int64_t X = rdsGuest16(off + 0);
                const int64_t Y = rdsGuest16(off + 2);
                const int64_t Z = rdsGuest16(off + 4);
                // Retail ov_2a (1db4-1dd8): compute s16.16 product/sub in int64_t
                // to avoid signed 32-bit overflow UB, then wrap to s16.16.
                const int64_t X1 = X * int64_t(mtxStAdjust[0]) + Y * int64_t(mtxStAdjust[4]) +
                                   Z * int64_t(mtxStAdjust[8]) + int64_t(mtxStAdjust[12]) -
                                   (int64_t(subX) << 16);
                const int64_t Y1 = X * int64_t(mtxStAdjust[1]) + Y * int64_t(mtxStAdjust[5]) +
                                   Z * int64_t(mtxStAdjust[9]) + int64_t(mtxStAdjust[13]) -
                                   (int64_t(subY) << 16);
                const int64_t Z1 = X * int64_t(mtxStAdjust[2]) + Y * int64_t(mtxStAdjust[6]) +
                                   Z * int64_t(mtxStAdjust[10]) + int64_t(mtxStAdjust[14]) -
                                   (int64_t(subZ) << 16);
                // Retail ov_2a (1e0c-1e58, 1ddc-1de0): signed s16.16 dot/normalize/scale.
                const int64_t X2 = int64_t(static_cast<int32_t>(static_cast<uint32_t>(X1)));
                const int64_t Y2 = int64_t(static_cast<int32_t>(static_cast<uint32_t>(Y1)));
                const int64_t Z2 = int64_t(static_cast<int32_t>(static_cast<uint32_t>(Z1)));
                const uint64_t R = static_cast<uint64_t>(((X2 * X2) >> 16) + ((Y2 * Y2) >> 16) + ((Z2 * Z2) >> 16));
                uint32_t R1 = static_cast<uint32_t>(R);
                if (R > 0x0000FFFFFFFFULL) R1 = 0x7FFF0000u | uint32_t(R & 0xFFFFu);
                const uint32_t D0 = static_cast<uint32_t>(std::sqrt(double(R1)));
                const uint32_t denom = D0 * 0x300u;
                const int64_t D = (denom != 0) ? int64_t(0xFFFFFFFFu / denom) : 0;
                const int64_t V = (D * X2) >> 16;
                const int64_t W = (D * Y2) >> 16;
                const uint16_t S = static_cast<uint16_t>(int16_t((V * int64_t(int16_t(mulS))) >> 16));
                const uint16_t T = static_cast<uint16_t>(int16_t((W * int64_t(int16_t(mulT))) >> 16));
                outST[i] = (uint32_t(S) << 16) | uint32_t(T);
            }
        }

        static uint32_t emitDrawDataVertex(DrawData &dd, const NabooVertex &v,
                                           uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                           float s, float t, uint16_t fogIdx) {
            const uint32_t gIdx = dd.vertexCount();
            dd.posFloats.emplace_back(v.x);
            dd.posFloats.emplace_back(v.y);
            dd.posFloats.emplace_back(v.z);
            dd.velFloats.emplace_back(0.0f);
            dd.velFloats.emplace_back(0.0f);
            dd.velFloats.emplace_back(0.0f);
            dd.tcFloats.emplace_back(s);
            dd.tcFloats.emplace_back(t);
            dd.tcVelFloats.emplace_back(0.0f);
            dd.tcVelFloats.emplace_back(0.0f);
            dd.normColBytes.emplace_back(r);
            dd.normColBytes.emplace_back(g);
            dd.normColBytes.emplace_back(b);
            dd.normColBytes.emplace_back(a);
            dd.viewProjIndices.emplace_back(v.viewProjIdx);
            dd.worldIndices.emplace_back(v.worldIdx);
            dd.fogIndices.emplace_back(fogIdx);
            dd.lightIndices.emplace_back(0);
            dd.lightCounts.emplace_back(0);
            dd.lookAtIndices.emplace_back(0);
            dd.posTransformed.emplace_back(v.tfPos);
            dd.posScreen.emplace_back(v.screenPos);
            return gIdx;
        }

        static void triCommon(State *state, DisplayList **dl, bool isTri2) {
            // Execute pending material/texture sub-DL (DMEM 0x58C) before drawing.
            if (pendingCall != 0) {
                const uint32_t addr = pendingCall;
                pendingCall = 0;
                wr32(NABOO_DMEM_PENDING_SUBDL, 0);
                if (pushSubDl(state, dl, addr, *dl - 1)) {
                    return;
                }
            }

            const uint32_t *params = reinterpret_cast<const uint32_t *>(*dl);
            const uint32_t w0 = params[0];
            const uint32_t w1 = params[1];
            const uint32_t w2 = params[2];
            const uint32_t w3 = params[3];
            const bool useTex = (w0 & 0x0200u) != 0;
            const uint32_t extraPairs = 1u + (useTex ? 2u : 0u);

            // Advance DL cursor past the extra command pairs (interpreter adds +1).
            *dl = *dl + extraPairs;

            if (state->rdp->otherMode.cycleType() == G_CYC_COPY) {
                return;
            }

            const uint32_t rawSlots[4] = {
                (w1 >> 16) & 0xFFFu,
                 w1        & 0xFFFu,
                (w3 >> 16) & 0xFFFu,
                 w3        & 0xFFFu
            };
            const uint32_t count = isTri2 ? 4u : 3u;
            uint32_t vIdx[4] = {};
            for (uint32_t i = 0; i < count; ++i) {
                if (rawSlots[i] < 0x600u) return;
                vIdx[i] = (rawSlots[i] - 0x600u) / 40u;
                if (vIdx[i] >= 32u || !nabooVerts[vIdx[i]].valid) return;
            }

            const uint32_t colOff[4] = {
                (w2 >> 16) & 0xFFu,
                (w2 >> 8)  & 0xFFu,
                 w2        & 0xFFu,
                (w2 >> 24) & 0xFFu
            };

            uint32_t stCalc[4] = {};
            const uint32_t *stSrc = nullptr;
            if (useTex) {
                if ((w0 & 0x0800u) != 0) {
                    calcST(params, count, stCalc);
                    stSrc = stCalc;
                } else {
                    stSrc = params + 4;
                }
            }

            const bool persp = state->rdp->otherMode.textPersp() != 0;
            const float stScale = persp ? (1.0f / 32.0f) : (1.0f / 16.0f);

            const uint16_t fogIdx = ensureFogIndex(state);
            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &dd = workload.drawData;

            uint32_t gIdx[4] = {};
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t cAddr = 0xD40u + colOff[i];
                uint8_t r = 0xFF, g = 0xFF, b = 0xFF, a = 0xFF;
                if (cAddr + 4u <= 0x1000u) {
                    r = rdGuest8(cAddr + 0);
                    g = rdGuest8(cAddr + 1);
                    b = rdGuest8(cAddr + 2);
                    a = rdGuest8(cAddr + 3);
                }
                float s = 0.0f, t = 0.0f;
                if (useTex && stSrc != nullptr) {
                    const uint32_t st = stSrc[i];
                    s = float(static_cast<int16_t>((st >> 16) & 0xFFFFu)) * stScale;
                    t = float(static_cast<int16_t>( st        & 0xFFFFu)) * stScale;
                }
                gIdx[i] = emitDrawDataVertex(dd, nabooVerts[vIdx[i]], r, g, b, a, s, t, fogIdx);
            }

            state->rsp->drawIndexedTri(gIdx[0], gIdx[1], gIdx[2], true);
            if (isTri2) {
                state->rsp->drawIndexedTri(gIdx[0], gIdx[2], gIdx[3], true);
            }
        }

        static void tri1(State *state, DisplayList **dl) {
            triCommon(state, dl, false);
        }

        static void tri2(State *state, DisplayList **dl) {
            triCommon(state, dl, true);
        }

        // ---- 0x05 GeometryGen billboard / particle modes (0x15, 0x24, 0x27) ----

        static void spriteQuadTexrectGen(State *state, const uint32_t *params) {
            // 0x05 mode 0x15 (emit_sprite_quad in dl_renderer.c:4903 / F5Naboo_TexrectGen).
            const uint32_t vtxIdx = ((params[0] >> 5) & 0x7F8u) / 40u;
            if (vtxIdx >= 32u || !nabooVerts[vtxIdx].valid) return;
            const NabooVertex &v = nabooVerts[vtxIdx];
            if (v.tfPos.w <= 0.0f) return;

            const bool isWide = (state->ext.sharedQueueResources != nullptr) &&
                (state->ext.sharedQueueResources->resolutionScale.x > state->ext.sharedQueueResources->resolutionScale.y * 1.01f);
            const float wideScale = isWide
                ? std::max(1.0f, float(state->ext.sharedQueueResources->resolutionScale.x) / float(state->ext.sharedQueueResources->resolutionScale.y))
                : 1.0f;
            const float xClip = 2.0f * wideScale;
            const float ndcX = v.tfPos.x / v.tfPos.w;
            const float ndcY = v.tfPos.y / v.tfPos.w;
            const float ndcZ = v.tfPos.z / v.tfPos.w;
            // Retail ov_15:1d6c-1d74 checks guardband clip bits 0x4343 (2x XY + near/far Z).
            if (ndcX < -xClip || ndcX > xClip || ndcY < -2.0f || ndcY > 2.0f || ndcZ < -1.0f || ndcZ > 1.0f) return;

            const interop::RSPViewport &vp = state->rsp->viewportStack[state->rsp->viewportStackSize - 1];
            const float screenX = ndcX * vp.scale.x + vp.translate.x;
            const float screenY = -ndcY * vp.scale.y + vp.translate.y;
            const bool flip = (params[0] & 1u) != 0;

            const uint32_t w_i = std::max(1u, static_cast<uint32_t>(v.tfPos.w));
            const uint32_t vpWord = rd32(0x130);
            const uint32_t viewportX = (vpWord >> 17) & 0x7FFFu;
            const uint32_t viewportY = (vpWord >> 1)  & 0x7FFFu;

            const uint32_t perspMatrixX = (params[5] & 0xFFFF0000u) | ((params[6] >> 16) & 0xFFFFu);
            const uint32_t perspMatrixY = ((params[5] & 0xFFFFu) << 16) | (params[6] & 0xFFFFu);
            uint64_t param3X = (params[3] >> 16) & 0xFFFFu;
            uint64_t param3Y =  params[3]        & 0xFFFFu;
            if (flip) std::swap(param3X, param3Y);

            uint32_t offset_x_i = static_cast<uint32_t>(((param3X * viewportX * perspMatrixX) / w_i) >> 16);
            uint32_t offset_y_i = static_cast<uint32_t>(((param3Y * viewportY * perspMatrixY) / w_i) >> 16);
            if (offset_x_i == 0 || offset_y_i == 0) return;

            const float offset_x_f = float(offset_x_i) / 4.0f;
            const float offset_y_f = float(offset_y_i) / 4.0f;
            const float ulx = screenX - offset_x_f;
            const float lrx = screenX + offset_x_f;
            const float uly = screenY - offset_y_f;
            const float lry = screenY + offset_y_f;
            if (lrx <= ulx || lry <= uly) return;

            uint32_t param4X = params[4] & 0xFFFF0000u;
            uint32_t param4Y = (params[4] & 0xFFFFu) << 16;
            if (flip) std::swap(offset_x_i, offset_y_i);

            uint16_t dsdx_i = static_cast<uint16_t>((param4X / offset_x_i) >> 10);
            uint16_t dtdy_i = static_cast<uint16_t>((param4Y / offset_y_i) >> 10);
            uint16_t E = 0, F = 0;
            if ((params[0] & 2u) != 0) { dsdx_i = uint16_t(-int16_t(dsdx_i)); E = uint16_t(params[4] >> 16); }
            if ((params[0] & 4u) != 0) { dtdy_i = uint16_t(-int16_t(dtdy_i)); F = uint16_t(params[4] & 0xFFFFu); }
            const int16_t dsdx_s = static_cast<int16_t>(dsdx_i);
            const int16_t dtdy_s = static_cast<int16_t>(dtdy_i);

            const int32_t ulx_i = int32_t(ulx * 4.0f);
            const int32_t uly_i = int32_t(uly * 4.0f);
            const int32_t lrx_i = int32_t(lrx * 4.0f);
            const int32_t lry_i = int32_t(lry * 4.0f);
            const int32_t cl_ulx = isWide ? ulx_i : std::max(0, ulx_i);
            const int32_t cl_uly = std::max(0, uly_i);
            const int32_t cl_lrx = isWide ? lrx_i : std::max(0, lrx_i);
            const int32_t cl_lry = std::max(0, lry_i);
            if (cl_lrx <= cl_ulx || cl_lry <= cl_uly) return;

            // Retail ov_15:1e68-1ec8: -(dsdx_s << 6) * min(ul_10_2, 0) >> 16, then << 3 (swapping ulx/uly on flip).
            const int32_t neg_ulx = isWide ? 0 : std::min(0, ulx_i);
            const int32_t neg_uly = std::min(0, uly_i);
            const int32_t off_s = ((-(int64_t(dsdx_s) << 6) * (flip ? neg_uly : neg_ulx)) >> 16) << 3;
            const int32_t off_t = ((-(int64_t(dtdy_s) << 6) * (flip ? neg_ulx : neg_uly)) >> 16) << 3;
            const int16_t S = static_cast<int16_t>(int32_t(E) + off_s - 16);
            const int16_t T = static_cast<int16_t>(int32_t(F) + off_t - 16);

            const float z_f = ndcZ * vp.scale.z + vp.translate.z;
            const int32_t z_i = std::clamp(int32_t(z_f * 32768.0f), 0, 0x7FFF);
            state->rdp->setPrimDepth(uint16_t(z_i), 0);
            state->rdp->setPrimColor(0, 0, params[7]);

            // Retail ov_15:1f1c-1f40: when G_FOG is set, emit SetFogColor with params[2] RGB + vertex fog alpha.
            const uint32_t geom = state->rsp->geometryModeStack[state->rsp->geometryModeStackSize - 1];
            if ((geom & G_FOG) != 0) {
                const int32_t fa = std::clamp(int32_t(ndcZ * state->rsp->fog.mul + state->rsp->fog.offset), 0, 255);
                state->rdp->setFogColor((params[2] & 0xFFFFFF00u) | uint32_t(fa));
            }

            const uint8_t savedScissorAspect = state->rdp->extended.global.scissorAspect;
            const uint8_t savedRectAspect = state->rdp->extended.global.rectAspect;
            if (isWide) {
                state->rdp->extended.global.scissorAspect = G_EX_ASPECT_STRETCH;
                state->rdp->extended.global.rectAspect = G_EX_ASPECT_ADJUST;
            }
            state->rdp->drawTexRect(
                cl_ulx, cl_uly, cl_lrx, cl_lry,
                state->rsp->textureState.tile,
                S, T, dsdx_s, dtdy_s, flip);
            state->rdp->extended.global.scissorAspect = savedScissorAspect;
            state->rdp->extended.global.rectAspect = savedRectAspect;
        }

        static uint32_t texrectGenVertexMask(State *state, uint32_t mask, uint32_t limAddr, uint32_t vtxPhys) {
            if (limAddr + 16u > 0x1000u || vtxPhys + 256u > RDRAMSize) return mask;
            const int16_t XL = rdsGuest16(limAddr + 0);
            const int16_t YL = rdsGuest16(limAddr + 2);
            const int16_t ZL = rdsGuest16(limAddr + 4);
            const int16_t XR = rdsGuest16(limAddr + 8);
            const int16_t YR = rdsGuest16(limAddr + 10);
            const int16_t ZR = rdsGuest16(limAddr + 12);
            for (uint32_t i = 0; i < 32; ++i) {
                const int16_t x = rdsGuest16RDRAM(state, vtxPhys + i * 8u + 0u);
                const int16_t y = rdsGuest16RDRAM(state, vtxPhys + i * 8u + 2u);
                const int16_t z = rdsGuest16RDRAM(state, vtxPhys + i * 8u + 4u);
                // Retail ov_24:1db0 (vge) & 1db8 (vlt): min <= pos < max.
                if (x >= XL && x < XR && y >= YL && y < YR && z >= ZL && z < ZR) {
                    mask &= ~(1u << i);
                }
            }
            return mask;
        }

        static void indiTexrectGen(State *state, const uint32_t *params) {
            // 0x05 mode 0x24 (F5INDI_TexrectGen): batch 3D billboard particles.
            const uint32_t vpWord = rd32(0x130);
            const uint32_t vpx = (vpWord >> 17) & 0x7FFFu;
            const uint32_t vpy = (vpWord >> 1)  & 0x7FFFu;
            const uint32_t maxX = ((params[0] & 0xFFFFu) * vpx) >> 16;
            const uint32_t maxY = (((params[1] >> 16) & 0xFFFFu) * vpy) >> 16;
            const uint64_t MX = (params[4] & 0xFFFF0000u) | ((params[5] >> 16) & 0xFFFFu);
            const uint64_t xScale = MX * ((params[7] >> 16) & 0xFFFFu) * vpx;
            const uint64_t MY = ((params[4] & 0xFFFFu) << 16) | (params[5] & 0xFFFFu);
            const uint64_t yScale = MY * (params[7] & 0xFFFFu) * vpy;
            const uint32_t mp = rd32(NABOO_DMEM_MP_SCALE);
            const uint64_t Q = (params[6] & 0xFFFF0000u) | ((mp >> 16) & 0xFFFFu);
            const uint64_t R = ((params[6] & 0xFFFFu) << 16) | (mp & 0xFFFFu);
            const uint32_t colorScale = params[3];

            // Retail ov_24:1df4 calls adjustVtx (0x1838), adding DMEM[0x128..0x12D]
            // (X0, Y0, Z0) before MVP transform. Sync non-split folded matrix offset too
            // so stale curFoldedOff from prior draws is updated or unfolded.
            const bool hasOffset = (rd32(NABOO_DMEM_VTX_OFF_XY) != 0u) || (rd32(NABOO_DMEM_VTX_OFF_Z) != 0u);
            const uint16_t x0 = hasOffset ? rd16(NABOO_DMEM_VTX_OFF_XY) : 0u;
            const uint16_t y0 = hasOffset ? rd16(NABOO_DMEM_VTX_OFF_XY + 2u) : 0u;
            const uint16_t z0 = hasOffset ? rd16(NABOO_DMEM_VTX_OFF_Z) : 0u;
            const int16_t sx0 = static_cast<int16_t>(x0);
            const int16_t sy0 = static_cast<int16_t>(y0);
            const int16_t sz0 = static_cast<int16_t>(z0);

            if (!curSplitActive) {
                applyWorldVertexOffsetToMatrix(state, sx0, sy0, sz0);
            }
            const bool offsetFolded = (!curSplitActive && curBaseMvpValid) ||
                                      (curSplitActive && curSplitIsWorldOffset);

            ensureTransformAndProjection(state);
            const interop::RSPViewport &vp = state->rsp->viewportStack[state->rsp->viewportStackSize - 1];
            const bool isWide = (state->ext.sharedQueueResources != nullptr) &&
                (state->ext.sharedQueueResources->resolutionScale.x > state->ext.sharedQueueResources->resolutionScale.y * 1.01f);
            const float wideScale = isWide
                ? std::max(1.0f, float(state->ext.sharedQueueResources->resolutionScale.x) / float(state->ext.sharedQueueResources->resolutionScale.y))
                : 1.0f;
            const float xClip = 2.0f * wideScale;

            int32_t count = int32_t((params[0] >> 16) & 0xFFu);
            uint32_t vtxPhys = params[2] & 0xFFFFFFu;
            for (; count > 0; --count, vtxPhys = (vtxPhys + 0x100u) & 0xFFFFFFu) {
                if (vtxPhys + 0x100u > RDRAMSize) break;
                uint32_t K = params[8];
                uint32_t B = params[9] & 0xFFu;
                for (uint32_t b = 0; b < B; ++b) {
                    K = texrectGenVertexMask(state, K, NABOO_DMEM_TEXRECT_CLIP + b * 0x10u, vtxPhys);
                }
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t bit = K & 1u;
                    K >>= 1;
                    if (bit == 0) continue;

                    const int16_t vx16 = static_cast<int16_t>(uint16_t(rdsGuest16RDRAM(state, vtxPhys + i * 8u + 0u)) + x0);
                    const int16_t vy16 = static_cast<int16_t>(uint16_t(rdsGuest16RDRAM(state, vtxPhys + i * 8u + 2u)) + y0);
                    const int16_t vz16 = static_cast<int16_t>(uint16_t(rdsGuest16RDRAM(state, vtxPhys + i * 8u + 4u)) + z0);
                    const float vx = offsetFolded ? (float(vx16) - float(sx0)) : float(vx16);
                    const float vy = offsetFolded ? (float(vy16) - float(sy0)) : float(vy16);
                    const float vz = offsetFolded ? (float(vz16) - float(sz0)) : float(vz16);
                    // Retail ov_24:1e64 (byte +6 = size index in 0x480) & 1f3c (byte +7 = color index in 0x380).
                    const uint8_t sizeIdx = rdGuest8RDRAM(state, vtxPhys + i * 8u + 6u);
                    const uint8_t colIdx  = rdGuest8RDRAM(state, vtxPhys + i * 8u + 7u);
                    const hlslpp::float4 tfPos = hlslpp::mul(hlslpp::float4(vx, vy, vz, 1.0f), state->rsp->modelViewProjMatrix);
                    if (tfPos.w <= 0.0f) continue;
                    const float invWf = 1.0f / tfPos.w;
                    const float ndcX = tfPos.x * invWf;
                    const float ndcY = tfPos.y * invWf;
                    const float ndcZ = tfPos.z * invWf;
                    // Retail ov_24:1e48 checks guardband clip bits 0x4343 (2x clip ratio + near/far Z);
                    // scale horizontal guardband by aspect ratio in widescreen so outer-wing particles
                    // in 16:9 / 21:9 / 32:9 are not hard-culled.
                    if (ndcX < -xClip || ndcX > xClip || ndcY < -2.0f || ndcY > 2.0f || ndcZ < -1.0f || ndcZ > 1.0f) continue;

                    const float screenX = ndcX * vp.scale.x + vp.translate.x;
                    const float screenY = -ndcY * vp.scale.y + vp.translate.y;
                    const uint32_t w_i = std::max(1u, static_cast<uint32_t>(tfPos.w));
                    const uint32_t inv_w = 0xFFFFFFFFu / w_i;

                    // DMEM 0x480 holds Rs3dLoUvPair {s16 u, s16 v}.
                    const uint32_t sizeAddr = NABOO_DMEM_SIZE_LUT + uint32_t(sizeIdx);
                    if (sizeAddr + 4u > NABOO_DMEM_SIZE) continue;
                    const uint32_t A = rdGuest16(sizeAddr + 0);
                    const uint32_t C = rdGuest16(sizeAddr + 2);

                    uint64_t offset_x_i = (((xScale * inv_w) >> 32) * A) >> 32;
                    offset_x_i = std::clamp(offset_x_i, uint64_t(4), uint64_t(std::max(4u, maxX)));
                    const float offset_x_f = float(offset_x_i) / 4.0f;
                    const int32_t ulx_i = int32_t((screenX - offset_x_f) * 4.0f);
                    const int32_t lrx_i = isWide ? int32_t((screenX + offset_x_f) * 4.0f)
                                                 : std::max(0, int32_t((screenX + offset_x_f) * 4.0f));
                    const int32_t cl_ulx = isWide ? ulx_i : std::max(0, ulx_i);
                    if (lrx_i <= cl_ulx) continue;

                    uint64_t offset_y_i = (((yScale * inv_w) >> 32) * C) >> 32;
                    offset_y_i = std::clamp(offset_y_i, uint64_t(4), uint64_t(std::max(4u, maxY)));
                    const float offset_y_f = float(offset_y_i) / 4.0f;
                    const int32_t uly_i = int32_t((screenY - offset_y_f) * 4.0f);
                    const int32_t lry_i = std::max(0, int32_t((screenY + offset_y_f) * 4.0f));
                    const int32_t cl_uly = std::max(0, uly_i);
                    if (lry_i <= cl_uly) continue;

                    const uint64_t Q1 = (Q * 0x40ULL) / offset_x_i;
                    const int16_t dsdx_i = static_cast<int16_t>(uint16_t(Q1 >> 16));
                    const uint64_t R1 = (R * 0x40ULL) / offset_y_i;
                    const int16_t dtdy_i = static_cast<int16_t>(uint16_t(R1 >> 16));

                    // Retail ov_24:1ebc-1f38: S = (((-(dsdx_i << 6) * min(ulx_10_2, 0)) >> 16) - 2) * 8.
                    const int32_t G = isWide ? 0 : std::min(0, ulx_i);
                    const int32_t H = std::min(0, uly_i);
                    const int16_t S = static_cast<int16_t>(((-(int64_t(dsdx_i) << 6) * G >> 16) - 2) * 8);
                    const int16_t T = static_cast<int16_t>(((-(int64_t(dtdy_i) << 6) * H >> 16) - 2) * 8);

                    const float z_f = ndcZ * vp.scale.z + vp.translate.z;
                    const int32_t z_i = std::clamp(int32_t(z_f * 32768.0f), 0, 0x7FFF);
                    state->rdp->setPrimDepth(uint16_t(z_i), 0);

                    const uint32_t colAddr = NABOO_DMEM_COLOR_LUT + uint32_t(colIdx);
                    if (colAddr + 4u <= NABOO_DMEM_SIZE) {
                        const uint32_t r = (uint32_t(rdGuest8(colAddr + 0)) * ((colorScale >> 24) & 0xFFu)) >> 8;
                        const uint32_t g = (uint32_t(rdGuest8(colAddr + 1)) * ((colorScale >> 16) & 0xFFu)) >> 8;
                        const uint32_t b = (uint32_t(rdGuest8(colAddr + 2)) * ((colorScale >> 8)  & 0xFFu)) >> 8;
                        const uint32_t a = (uint32_t(rdGuest8(colAddr + 3)) * ( colorScale        & 0xFFu)) >> 8;
                        state->rdp->setPrimColor(0, 0, (r << 24) | (g << 16) | (b << 8) | a);
                    }

                    const uint8_t savedScissorAspect = state->rdp->extended.global.scissorAspect;
                    const uint8_t savedRectAspect = state->rdp->extended.global.rectAspect;
                    if (isWide) {
                        state->rdp->extended.global.scissorAspect = G_EX_ASPECT_STRETCH;
                        state->rdp->extended.global.rectAspect = G_EX_ASPECT_ADJUST;
                    }
                    state->rdp->drawTexRect(
                        cl_ulx, cl_uly, lrx_i, lry_i,
                        0, S, T, dsdx_i, dtdy_i, false);
                    state->rdp->extended.global.scissorAspect = savedScissorAspect;
                    state->rdp->extended.global.rectAspect = savedRectAspect;
                }
            }
        }

        static void genParticlesVertices(State *state, const uint32_t *params) {
            // 0x05 mode 0x27 (F5INDI_GenParticlesVertices): RSP-side particle physics update.
            const uint32_t statePhys = params[3] & NABOO_RDRAM_ADDR_MASK;
            const uint32_t vtxPhys = params[2] & NABOO_RDRAM_ADDR_MASK;
            const uint32_t lightPhys = (params[1] >> 8) & NABOO_RDRAM_ADDR_MASK;
            if (statePhys + 8u > RDRAMSize || vtxPhys + 256u > RDRAMSize) return;

            memcpy(dmem + NABOO_DMEM_PARTICLE_STATE, state->fromRDRAM(statePhys), 8);
            const uint32_t L = rd32(NABOO_DMEM_PARTICLE_STATE);
            if (L == 0) return;

            memcpy(dmem + NABOO_DMEM_VTX_BUF, state->fromRDRAM(vtxPhys), 256);
            const uint32_t corrector = params[0] & 0xFFFFu;
            const uint32_t M = params[5] & 0xFFFFu;

            // Retail ov_27:1de0-1f48: iterate all 32 slots and skip inactive bits ((L >> i) & 1) == 0.
            uint32_t Q = 0;
            particleClock += 137u;

            for (uint32_t count = 0; count < 32; ++count) {
                const uint32_t vtxAddr   = NABOO_DMEM_VTX_BUF + count * 8u;
                const uint32_t lightAddr = NABOO_DMEM_LIGHT_BUF + count * 8u;
                if (((L >> count) & 1u) == 0) continue;

                // Retail ov_27:1dfc-1e04 (lsv + vmadm): lightAddr+2 age rate is signed s16.
                const uint32_t ageStep = static_cast<uint32_t>(int32_t(rdsGuest16(lightAddr + 2)) * int32_t(corrector));
                uint16_t F = static_cast<uint16_t>((((uint32_t(rdGuest16(lightAddr + 0)) << 12) + ageStep) << 4) >> 16);
                bool endCycle = false;
                if ((M & NABOO_PARTICLE_FREEZE_AGE) == 0) {
                    int16_t F1;
                    int guard = 0;
                    do {
                        F = static_cast<uint16_t>((((uint32_t(rdGuest16(lightAddr + 0)) << 12) + ageStep) << 4) >> 16);
                        F1 = static_cast<int16_t>(F + 0xF000u);
                        if (F1 < 0) {
                            wrGuest16(lightAddr + 0, F);
                            // Retail ov_27:1e7c (byte +6 = size index) & 1e8c (byte +7 = color index).
                            const uint8_t idxByte = static_cast<uint8_t>((F >> 4) & 0xFCu);
                            if ((M & NABOO_PARTICLE_SIZE_IDX) != 0) wrGuest8(vtxAddr + 6, idxByte);
                            if ((M & NABOO_PARTICLE_COLOR_IDX) != 0) wrGuest8(vtxAddr + 7, idxByte);
                        } else {
                            wrGuest16(lightAddr + 0, 0);
                            if ((M & NABOO_PARTICLE_RESPAWN) != 0) {
                                // Retail ov_27:1e34-1e54: shifts are cumulative (0, >>3, >>9) + lane 3 offset.
                                const uint32_t c = (particleClock * 1664525u + count * 1013904223u);
                                wrGuest16(vtxAddr + 0, uint16_t((c & rdGuest16(NABOO_DMEM_RAND_MASK + 0)) + rdGuest16(NABOO_DMEM_RAND_OFF + 0)));
                                wrGuest16(vtxAddr + 2, uint16_t(((c >> 3) & rdGuest16(NABOO_DMEM_RAND_MASK + 2)) + rdGuest16(NABOO_DMEM_RAND_OFF + 2)));
                                wrGuest16(vtxAddr + 4, uint16_t(((c >> 9) & rdGuest16(NABOO_DMEM_RAND_MASK + 4)) + rdGuest16(NABOO_DMEM_RAND_OFF + 4)));
                                wrGuest16(vtxAddr + 6, uint16_t((rdGuest16(vtxAddr + 6) & rdGuest16(NABOO_DMEM_RAND_MASK + 6)) + rdGuest16(NABOO_DMEM_RAND_OFF + 6)));
                            } else {
                                Q |= (1u << count);
                                endCycle = true;
                                break;
                            }
                        }
                    } while (F1 >= 0 && ++guard < 8);
                }
                if (!endCycle) {
                    uint32_t X = (uint32_t(uint16_t(rdsGuest16(vtxAddr + 0))) << 12) + uint32_t(int32_t(int16_t(params[4] >> 16)) * int32_t(corrector));
                    uint32_t Y = (uint32_t(uint16_t(rdsGuest16(vtxAddr + 2))) << 12) + uint32_t(int32_t(int16_t(params[4] & 0xFFFFu)) * int32_t(corrector));
                    uint32_t Z = (uint32_t(uint16_t(rdsGuest16(vtxAddr + 4))) << 12) + uint32_t(int32_t(int16_t(params[5] >> 16)) * int32_t(corrector));
                    if ((M & NABOO_PARTICLE_VEL1_MASK) != 0) {
                        uint32_t off = count * 8u;
                        if ((M & NABOO_PARTICLE_VEL1_DIRECT) == 0) {
                            off = ((M & NABOO_PARTICLE_VEL1_AGE) != 0) ? ((F >> 4) & 0xF8u) : (uint32_t(rdGuest8(lightAddr + 4)) << 3);
                        }
                        if (NABOO_DMEM_COLOR_LUT + off + 6u <= NABOO_DMEM_SIZE) {
                            X += uint32_t(int32_t(rdsGuest16(NABOO_DMEM_COLOR_LUT + off + 0)) * int32_t(corrector));
                            Y += uint32_t(int32_t(rdsGuest16(NABOO_DMEM_COLOR_LUT + off + 2)) * int32_t(corrector));
                            Z += uint32_t(int32_t(rdsGuest16(NABOO_DMEM_COLOR_LUT + off + 4)) * int32_t(corrector));
                        }
                    }
                    if ((M & NABOO_PARTICLE_VEL2_MASK) != 0) {
                        uint32_t off = count * 8u;
                        if ((M & NABOO_PARTICLE_VEL2_DIRECT) == 0) {
                            off = ((M & NABOO_PARTICLE_VEL2_AGE) != 0) ? ((F >> 4) & 0xF8u) : (uint32_t(rdGuest8(lightAddr + 5)) << 3);
                        }
                        if (NABOO_DMEM_SIZE_LUT + off + 6u <= NABOO_DMEM_SIZE) {
                            X += uint32_t(int32_t(rdsGuest16(NABOO_DMEM_SIZE_LUT + off + 0)) * int32_t(corrector));
                            Y += uint32_t(int32_t(rdsGuest16(NABOO_DMEM_SIZE_LUT + off + 2)) * int32_t(corrector));
                            Z += uint32_t(int32_t(rdsGuest16(NABOO_DMEM_SIZE_LUT + off + 4)) * int32_t(corrector));
                        }
                    }
                    int16_t nx = static_cast<int16_t>((X << 4) >> 16);
                    int16_t ny = static_cast<int16_t>((Y << 4) >> 16);
                    int16_t nz = static_cast<int16_t>((Z << 4) >> 16);
                    if ((M & NABOO_PARTICLE_WRAP_BOUNDS) != 0) {
                        // Retail ov_27:1d94 (vaddc max) & 1f18-1f2c (vlt/vaddc + vge/vsubc):
                        // 16-bit wrapping bounds into [b, int16_t(b + s)).
                        const int16_t bx = rdsGuest16(NABOO_DMEM_WRAP_BASE + 0), by = rdsGuest16(NABOO_DMEM_WRAP_BASE + 2), bz = rdsGuest16(NABOO_DMEM_WRAP_BASE + 4);
                        const int16_t sx = rdsGuest16(NABOO_DMEM_WRAP_SIZE + 0), sy = rdsGuest16(NABOO_DMEM_WRAP_SIZE + 2), sz = rdsGuest16(NABOO_DMEM_WRAP_SIZE + 4);
                        const int16_t mx = static_cast<int16_t>(uint16_t(bx) + uint16_t(sx));
                        const int16_t my = static_cast<int16_t>(uint16_t(by) + uint16_t(sy));
                        const int16_t mz = static_cast<int16_t>(uint16_t(bz) + uint16_t(sz));
                        if (nx < bx) nx = static_cast<int16_t>(uint16_t(nx) + uint16_t(sx));
                        if (nx >= mx) nx = static_cast<int16_t>(uint16_t(nx) - uint16_t(sx));
                        if (ny < by) ny = static_cast<int16_t>(uint16_t(ny) + uint16_t(sy));
                        if (ny >= my) ny = static_cast<int16_t>(uint16_t(ny) - uint16_t(sy));
                        if (nz < bz) nz = static_cast<int16_t>(uint16_t(nz) + uint16_t(sz));
                        if (nz >= mz) nz = static_cast<int16_t>(uint16_t(nz) - uint16_t(sz));
                    }
                    wrGuest16(vtxAddr + 0, uint16_t(nx));
                    wrGuest16(vtxAddr + 2, uint16_t(ny));
                    wrGuest16(vtxAddr + 4, uint16_t(nz));
                }
            }

            memcpy(state->fromRDRAM(vtxPhys), dmem + NABOO_DMEM_VTX_BUF, 256);
            if ((M & NABOO_PARTICLE_NO_WRITEBACK) == 0) {
                const uint32_t newL = L & (~Q);
                memcpy(state->fromRDRAM(statePhys), &newL, 4);
                // Retail ov_27:1f84-1f90 writes back the full 256-byte particle state block.
                if (lightPhys + 256u <= RDRAMSize) {
                    memcpy(state->fromRDRAM(lightPhys), dmem + NABOO_DMEM_LIGHT_BUF, 256);
                }
            }
        }

        static inline int32_t unpackTerrainFixed16_16(uint32_t w) {
            const uint32_t lo = (w >> 16) & 0xFFFFu;
            const int32_t hi = static_cast<int16_t>(w & 0xFFFFu);
            return (hi << 16) | static_cast<int32_t>(lo);
        }

        static inline void terrainEmitModeSlot(State *state, uint8_t slot) {
            if (slot == NABOO_TERRAIN_MODE_BASE) {
                state->rsp->setOtherMode(terrain.baseOtherModeH, terrain.baseOtherModeL);
                const uint64_t comb = (static_cast<uint64_t>(terrain.baseCombine1) << 32) |
                                      static_cast<uint64_t>(terrain.baseCombine0);
                state->rdp->setCombine(comb);
            } else if (slot == NABOO_TERRAIN_MODE_FADE_2CYC) {
                // ov_12:1c68-1c70: 2-cycle fade-to-shade mode from MOVEWORD 0xE64/0xE68/0xE6C.
                const uint32_t omH = (terrain.baseOtherModeH & NABOO_OMH_CYCLETYPE_MASK) | NABOO_OMH_CYCLETYPE_2CYC;
                const uint32_t omL = rd32(NABOO_DMEM_TERRAIN_FADE_OML);
                const uint32_t c0  = rd32(NABOO_DMEM_TERRAIN_FADE_C0);
                const uint32_t c1  = rd32(NABOO_DMEM_TERRAIN_FADE_C1);
                state->rsp->setOtherMode(omH, omL);
                state->rdp->setCombine((static_cast<uint64_t>(c1) << 32) | uint64_t(c0));
            } else {
                // ov_12:1c58-1c64: 1-cycle water mode from MOVEWORD 0xE74/0xE78/0xE7C.
                const uint32_t omH = (terrain.baseOtherModeH & NABOO_OMH_CYCLETYPE_MASK);
                const uint32_t omL = rd32(NABOO_DMEM_TERRAIN_WATER_OML);
                const uint32_t c0  = rd32(NABOO_DMEM_TERRAIN_WATER_C0);
                const uint32_t c1  = rd32(NABOO_DMEM_TERRAIN_WATER_C1);
                state->rsp->setOtherMode(omH, omL);
                state->rdp->setCombine((static_cast<uint64_t>(c1) << 32) | uint64_t(c0));
            }
        }

        static inline void terrainRestoreBaseMode(State *state) {
            if (terrain.activeModeSlot != NABOO_TERRAIN_MODE_BASE) {
                terrainEmitModeSlot(state, NABOO_TERRAIN_MODE_BASE);
                terrain.activeModeSlot = NABOO_TERRAIN_MODE_BASE;
                wr8(NABOO_DMEM_TERRAIN_MODE_SLOT, 0u);
            }
        }

        static inline void terrainApplyModeSlot(State *state, uint8_t slot) {
            if (terrain.activeModeSlot == slot) return;
            if (terrain.activeModeSlot == NABOO_TERRAIN_MODE_BASE && !terrain.baseModeSnapshotted) {
                terrain.baseOtherModeH = state->rdp->otherMode.H;
                terrain.baseOtherModeL = state->rdp->otherMode.L;
                terrain.baseCombine0 = terrain.lastCombine0;
                terrain.baseCombine1 = terrain.lastCombine1;
            }
            if (slot == NABOO_TERRAIN_MODE_BASE) {
                terrainRestoreBaseMode(state);
                return;
            }
            terrainEmitModeSlot(state, slot);
            terrain.activeModeSlot = slot;
            wr8(NABOO_DMEM_TERRAIN_MODE_SLOT, static_cast<uint8_t>(slot << 4));
        }

        static inline uint8_t clampU8(double v) {
            if (v <= 0.0) return 0;
            if (v >= 255.0) return 255;
            return static_cast<uint8_t>(v + 0.5);
        }

        static void terrainInitUniforms(State *state, const uint32_t *params) {
            // ov_0f:1d08-1ebc (8 pairs = 16 u32 words)
            terrain.active = true;
            terrain.stripInProgress = false;
            terrain.tileMode = NABOO_TERRAIN_TILE_UNLIT;
            terrain.activeModeSlot = NABOO_TERRAIN_MODE_BASE;
            terrain.baseModeSnapshotted = false;
            wr8(NABOO_DMEM_TERRAIN_MODE_SLOT, 0u);
            wr8(NABOO_DMEM_GEOM_STATE_37E, 0xFFu);

            terrain.waterScrollU = static_cast<uint8_t>((params[0] >> 16) & 0xFFu);
            terrain.waterBaseH = static_cast<uint16_t>(params[0] & 0xFFFFu);
            terrain.waterBaseHCeil = static_cast<uint16_t>((terrain.waterBaseH + 255u) & NABOO_WATER_BASE_CEIL_MASK);

            const uint32_t lutPhys = (params[1] >> 8) & NABOO_RDRAM_ADDR_MASK;
            if (lutPhys + NABOO_TERRAIN_LUT_BYTES <= RDRAMSize) {
                for (uint32_t i = 0; i < (NABOO_TERRAIN_LUT_BYTES >> 1); ++i) {
                    terrain.triLut[i] = rdGuest16RDRAM(state, lutPhys + i * 2u);
                }
            }

            // Camera fractional grid offset in [0, 1) (unsigned 0..65535 -> 0.0..1.0)
            terrain.camFracX = double(params[2] >> 16) / 65536.0;
            terrain.camFracY = double(params[2] & 0xFFFFu) / 65536.0;
            terrain.waterWaveLutPhys = params[3] & NABOO_RDRAM_ADDR_MASK;

            // Ramp 0 (detail/plane0-to-plane1 fade), Ramp 2 (fog0), Ramp 3 (fog1)
            terrain.rampStart[0] = double(unpackTerrainFixed16_16(params[4])) / 65536.0;
            terrain.rampSlope[0] = double(unpackTerrainFixed16_16(params[5])) / 65536.0;
            terrain.rampStart[2] = double(unpackTerrainFixed16_16(params[6])) / 65536.0;
            terrain.rampSlope[2] = double(unpackTerrainFixed16_16(params[7])) / 65536.0;
            terrain.rampStart[3] = double(unpackTerrainFixed16_16(params[8])) / 65536.0;
            terrain.rampSlope[3] = double(unpackTerrainFixed16_16(params[9])) / 65536.0;

            terrain.fogCol0[0] = static_cast<uint8_t>((params[10] >> 24) & 0xFFu);
            terrain.fogCol0[1] = static_cast<uint8_t>((params[10] >> 16) & 0xFFu);
            terrain.fogCol0[2] = static_cast<uint8_t>((params[10] >> 8)  & 0xFFu);
            terrain.waterScrollV = static_cast<uint8_t>(params[10] & 0xFFu);

            terrain.fogCol1[0] = static_cast<uint8_t>((params[11] >> 24) & 0xFFu);
            terrain.fogCol1[1] = static_cast<uint8_t>((params[11] >> 16) & 0xFFu);
            terrain.fogCol1[2] = static_cast<uint8_t>((params[11] >> 8)  & 0xFFu);
            const int32_t amp0Hi = static_cast<int8_t>(params[11] & 0xFFu);
            const uint32_t amp0Lo = (params[13] >> 16) & 0xFFFFu;
            terrain.waterAmp0 = double((amp0Hi << 16) | static_cast<int32_t>(amp0Lo)) / 65536.0;

            terrain.rampMax[0] = 32767.0;
            terrain.rampMax[1] = 32767.0;
            terrain.rampMax[2] = double(static_cast<int16_t>((params[12] >> 16) & 0xFFFFu));
            terrain.rampMax[3] = double(static_cast<int16_t>( params[12]        & 0xFFFFu));

            terrain.waterAmp1 = double(unpackTerrainFixed16_16(params[14])) / 65536.0;
            terrain.horizonSlope = double(unpackTerrainFixed16_16(params[15])) / 65536.0;
        }

        static void terrainSetLodParams(State *state, const uint32_t *params) {
            // ov_0f:1ec0-1f3c (2 pairs = 4 u32 words)
            terrainRestoreBaseMode(state);
            terrain.tileMode = NABOO_TERRAIN_TILE_UNLIT;
            terrain.stripInProgress = false;
            terrain.rowStride = static_cast<int16_t>(params[0] & 0xFFFFu);
            terrain.step = static_cast<int8_t>((params[0] >> 16) & 0xFFu);
            terrain.morphScale = static_cast<uint16_t>((params[1] >> 8) & 0xFFFFu);
            terrain.rampStart[1] = double(unpackTerrainFixed16_16(params[2])) / 65536.0;
            terrain.rampSlope[1] = double(unpackTerrainFixed16_16(params[3])) / 65536.0;
        }

        static void terrainEmitSingleTri(State *state, uint32_t triOffU16) {
            // ov_12:1b10-1c20
            const uint32_t lutBase = terrain.stripLutRowOff + (terrain.stripRowIdx != 0 ? 8u : 0u) + triOffU16;
            if (lutBase + 4u > 120u) return;

            const int32_t xOff = int32_t(terrain.stripCurXOff);
            const int32_t i0 = (int32_t(terrain.triLut[lutBase + 1]) + xOff) >> 1;
            const int32_t i1 = (int32_t(terrain.triLut[lutBase + 2]) + xOff) >> 1;
            const int32_t i2 = (int32_t(terrain.triLut[lutBase + 3]) + xOff) >> 1;
            if (i0 < 0 || i0 >= 32 || i1 < 0 || i1 >= 32 || i2 < 0 || i2 >= 32) return;
            if (!nabooVerts[i0].valid || !nabooVerts[i1].valid || !nabooVerts[i2].valid) return;

            const int32_t vIdx[3] = { i0, i1, i2 };
            const int16_t gp = terrain.tileMode;
            const uint32_t colBase = (gp == NABOO_TERRAIN_TILE_UNLIT) ? NABOO_DMEM_TERRAIN_COL_UNLIT : NABOO_DMEM_TERRAIN_COL_TEX;

            uint8_t rgba[3][4];
            for (int k = 0; k < 3; ++k) {
                const uint32_t cAddr = (colBase + uint32_t(vIdx[k]) * 4u) & NABOO_DMEM_ADDR_MASK;
                rgba[k][0] = rdGuest8(cAddr + 0);
                rgba[k][1] = rdGuest8(cAddr + 1);
                rgba[k][2] = rdGuest8(cAddr + 2);
                rgba[k][3] = rdGuest8(cAddr + 3);
            }

            uint8_t modeSlot = NABOO_TERRAIN_MODE_BASE;
            if (gp == NABOO_TERRAIN_TILE_UNLIT) {
                modeSlot = NABOO_TERRAIN_MODE_BASE;
            } else {
                const uint32_t aSum = uint32_t(rgba[0][3]) + uint32_t(rgba[1][3]) + uint32_t(rgba[2][3]);
                if (aSum == 0) {
                    modeSlot = NABOO_TERRAIN_MODE_BASE;
                } else if (gp < 0) {
                    // Water textured mode (NABOO_TERRAIN_TILE_WATER = 0x8078): ov_12:1bcc-1c20
                    if (aSum != NABOO_WATER_ALPHA_FULL) {
                        modeSlot = NABOO_TERRAIN_MODE_BASE;
                    } else {
                        const uint8_t a0 = rdGuest8((NABOO_DMEM_TERRAIN_COL_UNLIT + uint32_t(vIdx[0]) * 4u + 3u) & NABOO_DMEM_ADDR_MASK);
                        const uint8_t a1 = rdGuest8((NABOO_DMEM_TERRAIN_COL_UNLIT + uint32_t(vIdx[1]) * 4u + 3u) & NABOO_DMEM_ADDR_MASK);
                        const uint8_t a2 = rdGuest8((NABOO_DMEM_TERRAIN_COL_UNLIT + uint32_t(vIdx[2]) * 4u + 3u) & NABOO_DMEM_ADDR_MASK);
                        if (uint32_t(a0) + uint32_t(a1) + uint32_t(a2) == 0) {
                            modeSlot = NABOO_TERRAIN_MODE_WATER_1CYC; // 0xE70 water env-alpha combiner
                        } else {
                            rgba[0][3] = a0;
                            rgba[1][3] = a1;
                            rgba[2][3] = a2;
                            modeSlot = NABOO_TERRAIN_MODE_FADE_2CYC; // 0xE60 fade combiner
                        }
                    }
                } else {
                    // Terrain textured mode (NABOO_TERRAIN_TILE_TERRAIN = 0x0078) with fade alpha > 0: ov_12:1bd0
                    modeSlot = NABOO_TERRAIN_MODE_FADE_2CYC; // 0xE60 fade-to-shade combiner
                }
            }

            terrainApplyModeSlot(state, modeSlot);
            if (state->rdp->otherMode.cycleType() == G_CYC_COPY) return;

            const bool useTex = (gp != NABOO_TERRAIN_TILE_UNLIT);
            const bool persp = state->rdp->otherMode.textPersp() != 0;
            const float stScale = persp ? (1.0f / 32.0f) : (1.0f / 16.0f);

            const uint16_t fogIdx = ensureFogIndex(state);
            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &dd = workload.drawData;

            uint32_t gIdx[3] = {};
            for (int k = 0; k < 3; ++k) {
                float s = 0.0f, t = 0.0f;
                if (useTex) {
                    const uint32_t st = terrain.vertST[vIdx[k]];
                    s = float(static_cast<int16_t>((st >> 16) & 0xFFFFu)) * stScale;
                    t = float(static_cast<int16_t>( st        & 0xFFFFu)) * stScale;
                }
                gIdx[k] = emitDrawDataVertex(
                    dd, nabooVerts[vIdx[k]],
                    rgba[k][0], rgba[k][1], rgba[k][2], rgba[k][3],
                    s, t, fogIdx);
            }
            state->rsp->drawIndexedTri(gIdx[0], gIdx[1], gIdx[2], true);
        }

        static void terrainContinueStrip(State *state, bool resumeAtDraw) {
            // ov_12:1aa0-1b04 strip loop; yields to DL interpreter when matmask bit 7 is set.
            while (terrain.stripInProgress) {
                if (resumeAtDraw) {
                    terrainEmitSingleTri(state, 0);
                    terrainEmitSingleTri(state, 4);
                    resumeAtDraw = false;
                    if (terrain.stripRowIdx == 0) {
                        terrain.stripRowIdx = 1;
                    } else {
                        terrain.stripCurXOff = static_cast<int8_t>(terrain.stripCurXOff + terrain.stripXDir2);
                        if (((terrain.stripMask0 | terrain.stripMask1) & NABOO_TERRAIN_DRAW_MASK) == 0) {
                            terrain.stripInProgress = false;
                            terrainRestoreBaseMode(state);
                            return;
                        }
                        terrain.stripRowIdx = 0;
                    }
                    continue;
                }

                uint16_t &maskWord = (terrain.stripRowIdx == 0) ? terrain.stripMask0 : terrain.stripMask1;
                const uint16_t v1 = maskWord;
                maskWord = static_cast<uint16_t>(v1 << 1);
                if ((v1 & NABOO_TERRAIN_DRAW_BIT) != 0) {
                    if ((v1 & NABOO_TERRAIN_MAT_BIT) != 0) {
                        // Pause strip so inline DL material commands + 0xBE execute!
                        terrainRestoreBaseMode(state);
                        return;
                    }
                    terrainEmitSingleTri(state, 0);
                    terrainEmitSingleTri(state, 4);
                }

                if (terrain.stripRowIdx == 0) {
                    terrain.stripRowIdx = 1;
                } else {
                    terrain.stripCurXOff = static_cast<int8_t>(terrain.stripCurXOff + terrain.stripXDir2);
                    if (((terrain.stripMask0 | terrain.stripMask1) & NABOO_TERRAIN_DRAW_MASK) == 0) {
                        terrain.stripInProgress = false;
                        terrainRestoreBaseMode(state);
                        return;
                    }
                    terrain.stripRowIdx = 0;
                }
            }
        }

        static void terrainProcessStrip(State *state, const uint32_t *params, bool isWater) {
            // ov_09 (terrain strip) & ov_0c (water strip): 3 pairs = 6 u32 words.
            terrain.isWater = isWater;
            const uint32_t w0 = params[0];
            const uint32_t w1 = params[1];
            const uint32_t w2 = params[2];
            const uint32_t w3 = params[3];
            const uint32_t w4 = params[4];
            const uint32_t w5 = params[5];

            const uint32_t lutByteOff = ((w0 & 0xFFFFu) & NABOO_DMEM_ADDR_MASK) - NABOO_DMEM_TERRAIN_LUT_BASE;
            const uint32_t lutRowU16 = lutByteOff >> 1;
            if (lutRowU16 + 20u > 120u) return;

            const bool dmaBothPlanes = (w0 & NABOO_TERRAIN_BOTH_PLANES) != 0;
            const uint32_t t0 = terrain.triLut[lutRowU16 + 0] & NABOO_DMEM_ADDR_MASK;
            const uint32_t t1 = terrain.triLut[lutRowU16 + 4] & NABOO_DMEM_ADDR_MASK;
            const int32_t rowStride = int32_t(terrain.rowStride);

            // Water wave LUT DMA (0x200 bytes -> DMEM 0x380..0x57F)
            if (isWater && terrain.waterWaveLutPhys != 0 && terrain.waterWaveLutPhys + NABOO_WATER_WAVE_LUT_BYTES <= RDRAMSize) {
                memcpy(dmem + NABOO_DMEM_WATER_WAVE_LUT, state->fromRDRAM(terrain.waterWaveLutPhys), NABOO_WATER_WAVE_LUT_BYTES);
            }

            // DMA plane 0 (40 B per row -> t0, t1) and plane 1 (+0x78 -> t0+0x78, t1+0x78)
            const uint32_t ptr0 = w4 & NABOO_RDRAM_ADDR_MASK;
            const uint32_t ptr1 = w5 & NABOO_RDRAM_ADDR_MASK;
            dmaDirect(state, t0, 40u, ptr0);
            dmaDirect(state, t1, 40u, static_cast<uint32_t>(int32_t(ptr0) + rowStride) & NABOO_RDRAM_ADDR_MASK);
            if (dmaBothPlanes) {
                dmaDirect(state, t0 + NABOO_TERRAIN_PLANE_STRIDE, 40u, ptr1);
                dmaDirect(state, t1 + NABOO_TERRAIN_PLANE_STRIDE, 40u, static_cast<uint32_t>(int32_t(ptr1) + rowStride) & NABOO_RDRAM_ADDR_MASK);
            }

            const uint32_t t4 = terrain.triLut[lutRowU16 + 16] & NABOO_DMEM_ADDR_MASK;
            const uint32_t t5 = terrain.triLut[lutRowU16 + 17] & NABOO_DMEM_ADDR_MASK;
            const uint32_t t6 = terrain.triLut[lutRowU16 + 18] & NABOO_DMEM_ADDR_MASK;
            const uint32_t t7 = terrain.triLut[lutRowU16 + 19] & NABOO_DMEM_ADDR_MASK;

            const int32_t tileXRel = static_cast<int8_t>((w1 >> 24) & 0xFFu);
            const int32_t tileYRel = static_cast<int8_t>((w1 >> 8)  & 0xFFu);
            const int32_t step = terrain.step;
            const uint32_t colMin = (w4 >> 26) & NABOO_TERRAIN_COL_MASK;
            const uint32_t colMax = (w5 >> 26) & NABOO_TERRAIN_COL_MASK;

            int16_t rowAPos[10][3] = {};
            int16_t rowBPos[10][3] = {};

            for (uint32_t col = colMin; col <= colMax && col < 10u; ++col) {
                const int32_t gx = tileXRel + int32_t(col - colMin) * step;
                const int32_t gzA = tileYRel + step;
                const int32_t gzB = tileYRel;

                const double dx = double(gx) - terrain.camFracX;
                const double dzA = double(gzA) - terrain.camFracY;
                const double dzB = double(gzB) - terrain.camFracY;
                const double distSq[2] = { dx * dx + dzA * dzA, dx * dx + dzB * dzB };

                double rampT[2][4];
                double horizT2[2];
                for (int r = 0; r < 2; ++r) {
                    for (int k = 0; k < 4; ++k) {
                        double v = (terrain.rampStart[k] - distSq[r]) * terrain.rampSlope[k];
                        if (v < 0.0) v = 0.0;
                        if (v > terrain.rampMax[k]) v = terrain.rampMax[k];
                        rampT[r][k] = v / 32767.0;
                    }
                    double h = distSq[r] * terrain.horizonSlope / 32767.0;
                    if (h < 0.0) h = 0.0;
                    if (h > 1.0) h = 1.0;
                    horizT2[r] = h * h;
                }

                const uint32_t s6 = col * 4u;
                const uint32_t odd4 = s6 & 4u;
                const uint32_t colPlus = s6 + odd4;
                const uint32_t colMinus = s6 - odd4;

                if (!isWater) {
                    // ov_09: two passes (plane 0 = unlit/palette-baked, plane 1 = lighting-only)
                    double pRGB[2][2][3]; // [plane][row][rgb]
                    double pY[2][2];      // [plane][row]
                    for (int pl = 0; pl < 2; ++pl) {
                        const uint32_t pOff = pl ? NABOO_TERRAIN_PLANE_STRIDE : 0u;
                        const uint32_t rowAddr[2] = {
                            (t0 + pOff + s6) & NABOO_DMEM_ADDR_MASK,
                            (t1 + pOff + s6) & NABOO_DMEM_ADDR_MASK
                        };
                        const uint32_t nb0Addr[2] = {
                            (t4 + pOff + colPlus)  & NABOO_DMEM_ADDR_MASK,
                            (t6 + pOff + colPlus)  & NABOO_DMEM_ADDR_MASK
                        };
                        const uint32_t nb1Addr[2] = {
                            (t5 + pOff + colMinus) & NABOO_DMEM_ADDR_MASK,
                            (t7 + pOff + colMinus) & NABOO_DMEM_ADDR_MASK
                        };

                        for (int r = 0; r < 2; ++r) {
                            const double t1_m = rampT[r][1];
                            const double t2_f = rampT[r][2];
                            const double t3_f = rampT[r][3];
                            const double th2  = horizT2[r];
                            double ch[4];
                            for (int c = 0; c < 4; ++c) {
                                const double fine = double(rdGuest8((rowAddr[r] + c) & NABOO_DMEM_ADDR_MASK));
                                const double avg  = 0.5 * (double(rdGuest8((nb0Addr[r] + c) & NABOO_DMEM_ADDR_MASK)) +
                                                           double(rdGuest8((nb1Addr[r] + c) & NABOO_DMEM_ADDR_MASK)));
                                ch[c] = fine * (1.0 - t1_m) + avg * t1_m; // 0..255
                            }
                            // Dual-band fog blend (ov_09:1e8c-1e98):
                            // acc = ch*(0.5 - t2/2) + col0*(t2/2) + ch*(0.5 - t3/2) + col1*(t3/2)
                            const double wBase = 1.0 - 0.5 * t2_f - 0.5 * t3_f;
                            for (int c = 0; c < 3; ++c) {
                                pRGB[pl][r][c] = ch[c] * wBase
                                               + double(terrain.fogCol0[c]) * (0.5 * t2_f)
                                               + double(terrain.fogCol1[c]) * (0.5 * t3_f);
                            }
                            // Horizon curve height blend (ov_09:1e9c-1ea0, exact vmudl+vmadl u16 math)
                            const uint32_t h128 = static_cast<uint32_t>(std::clamp(ch[3] * 128.0, 0.0, 32767.0));
                            const uint32_t v25 = static_cast<uint32_t>(th2 * 32767.0);
                            const uint32_t v24 = 32767u - v25;
                            const uint32_t yU16 = ((h128 * v24) >> 16) + ((uint32_t(terrain.morphScale) * v25) >> 16);
                            pY[pl][r] = double(static_cast<int16_t>(yU16));
                        }
                    }

                    for (int r = 0; r < 2; ++r) {
                        const double t0_f = rampT[r][0];
                        const uint8_t alpha = clampU8(t0_f * t0_f * 255.0);
                        const double yFin = pY[1][r] * (1.0 - t0_f) + pY[0][r] * t0_f;
                        const int16_t xS16 = static_cast<int16_t>(gx << 8);
                        const int16_t yS16 = static_cast<int16_t>(yFin);
                        const int16_t zS16 = static_cast<int16_t>((r == 0 ? gzA : gzB) << 8);
                        if (r == 0) {
                            rowAPos[col][0] = xS16; rowAPos[col][1] = yS16; rowAPos[col][2] = zS16;
                        } else {
                            rowBPos[col][0] = xS16; rowBPos[col][1] = yS16; rowBPos[col][2] = zS16;
                        }

                        const uint32_t baseCell = ((r == 0 ? t0 : t1) + s6) & NABOO_DMEM_ADDR_MASK;
                        const uint32_t dstUnlit = (baseCell + NABOO_TERRAIN_COL_UNLIT_OFF) & NABOO_DMEM_ADDR_MASK; // DMEM 0xB78..
                        const uint32_t dstTex   = (baseCell + NABOO_TERRAIN_COL_TEX_OFF) & NABOO_DMEM_ADDR_MASK;   // DMEM 0xBF0..
                        for (int c = 0; c < 3; ++c) {
                            wrGuest8((dstUnlit + c) & NABOO_DMEM_ADDR_MASK, clampU8(pRGB[0][r][c]));
                            wrGuest8((dstTex   + c) & NABOO_DMEM_ADDR_MASK, clampU8(pRGB[1][r][c] * (1.0 - t0_f) + pRGB[0][r][c] * t0_f));
                        }
                        wrGuest8((dstUnlit + 3u) & NABOO_DMEM_ADDR_MASK, alpha);
                        wrGuest8((dstTex   + 3u) & NABOO_DMEM_ADDR_MASK, alpha);
                    }
                } else {
                    // ov_0c: animated two-layer sine-wave water
                    double pRGB[2][2][3];
                    double waveSum[2] = { 0.0, 0.0 };
                    double crestVal[2] = { 0.0, 0.0 };

                    for (int pl = 0; pl < 2; ++pl) {
                        const uint32_t pOff = pl ? NABOO_TERRAIN_PLANE_STRIDE : 0u;
                        const uint8_t scroll = pl ? terrain.waterScrollV : terrain.waterScrollU;
                        const double amp = pl ? terrain.waterAmp1 : terrain.waterAmp0;
                        const uint32_t rowAddr[2] = {
                            (t0 + pOff + s6) & NABOO_DMEM_ADDR_MASK,
                            (t1 + pOff + s6) & NABOO_DMEM_ADDR_MASK
                        };
                        for (int r = 0; r < 2; ++r) {
                            const uint8_t phase = rdGuest8((rowAddr[r] + 3u) & NABOO_DMEM_ADDR_MASK);
                            const int8_t sinS8 = static_cast<int8_t>(rdGuest8(NABOO_DMEM_WATER_WAVE_LUT + ((uint32_t(phase) + uint32_t(scroll)) & 0xFFu)));
                            waveSum[r] += double(sinS8) * amp;

                            double colRGB[3] = {
                                double(rdGuest8((rowAddr[r] + 0u) & NABOO_DMEM_ADDR_MASK)),
                                double(rdGuest8((rowAddr[r] + 1u) & NABOO_DMEM_ADDR_MASK)),
                                double(rdGuest8((rowAddr[r] + 2u) & NABOO_DMEM_ADDR_MASK))
                            };
                            if (pl == 1) {
                                // Wave crest highlight & alpha lookup: DMEM[0x4FF + sinS8]
                                const uint32_t crestAddr = static_cast<uint32_t>(int32_t(NABOO_DMEM_WATER_CREST_CTR) + int32_t(sinS8)) & NABOO_DMEM_ADDR_MASK;
                                const double crest = double(rdGuest8(crestAddr)) / 255.0;
                                crestVal[r] = crest;
                                for (int c = 0; c < 3; ++c) {
                                    colRGB[c] = colRGB[c] * (1.0 - crest) + 255.0 * crest;
                                }
                            }
                            const double t2_f = rampT[r][2];
                            const double t3_f = rampT[r][3];
                            const double wBase = 1.0 - 0.5 * t2_f - 0.5 * t3_f;
                            for (int c = 0; c < 3; ++c) {
                                pRGB[pl][r][c] = colRGB[c] * wBase
                                               + double(terrain.fogCol0[c]) * (0.5 * t2_f)
                                               + double(terrain.fogCol1[c]) * (0.5 * t3_f);
                            }
                        }
                    }

                    for (int r = 0; r < 2; ++r) {
                        const double t0_f = rampT[r][0];
                        const double t1_w = rampT[r][1];
                        const double th2  = horizT2[r];
                        const double rawH = std::clamp(double(terrain.waterBaseH) + waveSum[r], 0.0, 65535.0);
                        const double midH = rawH * (1.0 - t0_f) + double(terrain.waterBaseHCeil) * t0_f; // 0..65535
                        const uint32_t h128 = static_cast<uint32_t>(std::clamp(midH * 0.5, 0.0, 32767.0));
                        const uint32_t v25 = static_cast<uint32_t>(th2 * 32767.0);
                        const uint32_t v24 = 32767u - v25;
                        const uint32_t yU16 = ((h128 * v24) >> 16) + ((uint32_t(terrain.morphScale) * v25) >> 16);

                        const int16_t xS16 = static_cast<int16_t>(gx << 8);
                        const int16_t yS16 = static_cast<int16_t>(yU16);
                        const int16_t zS16 = static_cast<int16_t>((r == 0 ? gzA : gzB) << 8);
                        if (r == 0) {
                            rowAPos[col][0] = xS16; rowAPos[col][1] = yS16; rowAPos[col][2] = zS16;
                        } else {
                            rowBPos[col][0] = xS16; rowBPos[col][1] = yS16; rowBPos[col][2] = zS16;
                        }

                        const uint8_t alphaFade = clampU8(t0_f * t0_f * 255.0);
                        const uint8_t alphaCrest = clampU8((crestVal[r] * (1.0 - t1_w) + t1_w) * 255.0);
                        const uint32_t baseCell = ((r == 0 ? t0 : t1) + s6) & NABOO_DMEM_ADDR_MASK;
                        const uint32_t dstUnlit = (baseCell + NABOO_TERRAIN_COL_UNLIT_OFF) & NABOO_DMEM_ADDR_MASK;
                        const uint32_t dstTex   = (baseCell + NABOO_TERRAIN_COL_TEX_OFF) & NABOO_DMEM_ADDR_MASK;
                        for (int c = 0; c < 3; ++c) {
                            wrGuest8((dstUnlit + c) & NABOO_DMEM_ADDR_MASK, clampU8(pRGB[0][r][c]));
                            wrGuest8((dstTex   + c) & NABOO_DMEM_ADDR_MASK, clampU8(pRGB[1][r][c] * (1.0 - t0_f) + pRGB[0][r][c] * t0_f));
                        }
                        wrGuest8((dstUnlit + 3u) & NABOO_DMEM_ADDR_MASK, alphaFade);
                        wrGuest8((dstTex   + 3u) & NABOO_DMEM_ADDR_MASK, alphaCrest);
                    }
                }
            }

            // Transform requested vertex spans (b0,b1) for Row A and (b2,b3) for Row B into nabooVerts[0..29].
            // Retail ov_09/ov_0c transform terrain vertices without DMEM[0x128..0x12C], so
            // unfold any stale curFoldedOff in non-split fallback mode before transforming.
            if (!curSplitActive) {
                applyWorldVertexOffsetToMatrix(state, 0, 0, 0);
            }
            ensureTransformAndProjection(state);
            mergeActiveScissor(state, state->rsp->projectionIndex);

            const uint32_t b0 = (w2 >> 24) & 0xFFu;
            const uint32_t b1 = (w2 >> 16) & NABOO_TERRAIN_SPAN_MASK;
            const uint32_t b2 = (w2 >> 8)  & 0xFFu;
            const uint32_t b3 =  w2        & NABOO_TERRAIN_SPAN_MASK;
            const uint32_t slotBaseA = (terrain.triLut[lutRowU16 + 8]  >= NABOO_DMEM_VTX_CACHE_BASE)
                ? ((terrain.triLut[lutRowU16 + 8]  - NABOO_DMEM_VTX_CACHE_BASE) / NABOO_VTX_CACHE_STRIDE) : 0u;
            const uint32_t slotBaseB = (terrain.triLut[lutRowU16 + 12] >= NABOO_DMEM_VTX_CACHE_BASE)
                ? ((terrain.triLut[lutRowU16 + 12] - NABOO_DMEM_VTX_CACHE_BASE) / NABOO_VTX_CACHE_STRIDE) : 0u;

            for (uint32_t i = 0; i < b1; ++i) {
                const uint32_t col = b0 + i;
                const uint32_t dst = slotBaseA + col;
                if (col < 10u && dst < NABOO_VTX_CACHE_SLOTS) {
                    storeNabooVertex(state, dst, float(rowAPos[col][0]), float(rowAPos[col][1]), float(rowAPos[col][2]));
                }
            }
            for (uint32_t i = 0; i < b3; ++i) {
                const uint32_t col = b2 + i;
                const uint32_t dst = slotBaseB + col;
                if (col < 10u && dst < NABOO_VTX_CACHE_SLOTS) {
                    storeNabooVertex(state, dst, float(rowBPos[col][0]), float(rowBPos[col][1]), float(rowBPos[col][2]));
                }
            }

            // Start ov_12 strip draw loop (may pause midway for inline material + 0xBE commands).
            terrain.stripLutRowOff = static_cast<uint16_t>(lutRowU16);
            terrain.stripCurXOff = static_cast<int8_t>((w0 >> 16) & 0xFFu);
            terrain.stripXDir2 = static_cast<int8_t>((w1 >> 16) & 0xFFu);
            terrain.stripMask0 = static_cast<uint16_t>((w3 >> 16) & 0xFFFFu);
            terrain.stripMask1 = static_cast<uint16_t>( w3        & 0xFFFFu);
            terrain.stripRowIdx = 0;
            terrain.stripInProgress = (((terrain.stripMask0 | terrain.stripMask1) & NABOO_TERRAIN_DRAW_MASK) != 0);

            terrainContinueStrip(state, false);
        }

        void geometryGen(State *state, DisplayList **dl) {
            const uint32_t w0 = (*dl)->w0;
            const uint32_t w1 = (*dl)->w1;
            const uint32_t mode = w1 & 0xFFu;
            const uint32_t *params = reinterpret_cast<const uint32_t *>(*dl);
            uint32_t extra = 0;
            switch (static_cast<NabooGeomGenMode>(mode)) {
            case NABOO_GEN_TERRAIN_STRIP:
            case NABOO_GEN_WATER_STRIP:
                if (pendingCall != 0) {
                    const uint32_t addr = pendingCall;
                    pendingCall = 0;
                    wr32(NABOO_DMEM_PENDING_SUBDL, 0);
                    if (pushSubDl(state, dl, addr, *dl - 1)) {
                        return;
                    }
                }
                terrainProcessStrip(state, params, mode == NABOO_GEN_WATER_STRIP);
                extra = 2;
                break;
            case NABOO_GEN_TERRAIN_INIT_OR_LOD:
                if (rd8(NABOO_DMEM_GEOM_STATE_37E) == 0) {
                    terrainInitUniforms(state, params);
                    extra = 7;
                } else {
                    terrainSetLodParams(state, params);
                    extra = 1;
                }
                break;
            case NABOO_GEN_SPRITE_QUAD:
                if (pendingCall != 0) {
                    const uint32_t addr = pendingCall;
                    pendingCall = 0;
                    wr32(NABOO_DMEM_PENDING_SUBDL, 0);
                    if (pushSubDl(state, dl, addr, *dl - 1)) {
                        return;
                    }
                }
                spriteQuadTexrectGen(state, params);
                extra = 3;
                break;
            case NABOO_GEN_VERTICES:
                genVertices(state, w0, w1);
                extra = 0;
                break;
            case NABOO_GEN_INDI_TEXRECT:
                if (pendingCall != 0) {
                    const uint32_t addr = pendingCall;
                    pendingCall = 0;
                    wr32(NABOO_DMEM_PENDING_SUBDL, 0);
                    if (pushSubDl(state, dl, addr, *dl - 1)) {
                        return;
                    }
                }
                indiTexrectGen(state, params);
                extra = 4;
                break;
            case NABOO_GEN_PARTICLES:
                genParticlesVertices(state, params);
                extra = 2;
                break;
            case NABOO_GEN_TERRAIN_END:
                terrainRestoreBaseMode(state);
                terrain.active = false;
                terrain.stripInProgress = false;
                terrain.tileMode = NABOO_TERRAIN_TILE_UNLIT;
                wr8(NABOO_DMEM_GEOM_STATE_37E, 0);
                extra = 0;
                break;
            default:
                logDeferred("05??", w0, w1);
                break;
            }
            *dl = *dl + extra;
        }

        // ---- DL flow control ----

        void runDl(State *state, DisplayList **dl) {
            pushSubDl(state, dl, (*dl)->w1, *dl);
        }

        void branchDl(State *state, DisplayList **dl) {
            enterChunk(state, (*dl)->w1, dl, true);
        }

        void jumpDl(State *state, DisplayList **dl) {
            const uint32_t next = f5dlStack[f5dlDepth].nextChunk;
            enterChunk(state, next, dl, true);
        }

        void endDl(State *state, DisplayList **dl) {
            (void)state;
            if (f5dlDepth > 0) {
                DisplayList *ret = f5dlStack[f5dlDepth].retDl;
                f5dlDepth--;
                *dl = ret;
            } else {
                *dl = nullptr;
            }
        }

        // ---- GeometryMode / OtherMode / Texture / MoveWord / TexRect ----

        static void setGeometryMode(State *state, DisplayList **dl) {
            // Preserve NABOO_SMOOTH_BIT; never let guest clear or set sentinel bits.
            state->rsp->setGeometryMode((*dl)->w1 & NABOO_GEOM_USER_MASK);
        }

        static void clearGeometryMode(State *state, DisplayList **dl) {
            // Naboo 0xB6 w1 is an AND mask (F5INDI_ClearGeometryMode: ~w1).
            // Protect NABOO_SMOOTH_BIT so Naboo's Gouraud vertex colors stay smooth.
            state->rsp->clearGeometryMode((~(*dl)->w1) & NABOO_GEOM_USER_MASK);
        }

        static void fieldInsert(State *state, uint32_t w0, uint32_t w1) {
            const uint32_t field = (w0 >> 16) & 7u;
            if (field != 0 && field != 4) return;
            const uint32_t k = w0 & 31u;
            const uint32_t m = (w0 >> 8) & 31u;
            uint32_t width = k + 1;
            int32_t off = 31 - int32_t(m) - int32_t(k);
            if (off < 0) {
                width = 32 - m;
                off = 0;
            }
            if (field == 0) {
                state->rsp->setOtherModeH(width, uint32_t(off), w1);
            } else {
                state->rsp->setOtherModeL(width, uint32_t(off), w1);
            }
        }

        static void setOtherModeH(State *state, DisplayList **dl) {
            fieldInsert(state, (*dl)->w0, (*dl)->w1);
        }

        static void setOtherModeL(State *state, DisplayList **dl) {
            const uint32_t w0 = (*dl)->w0;
            if (((w0 >> 23) & 1u) != rd32(NABOO_DMEM_OTHERMODE_COND)) return;
            uint32_t w1 = (*dl)->w1;
            const uint32_t field = (w0 >> 16) & 7u;
            if (field == 4u) {
                const uint32_t k = w0 & 31u;
                const uint32_t m = (w0 >> 8) & 31u;
                uint32_t width = k + 1u;
                int32_t off = 31 - int32_t(m) - int32_t(k);
                if (off < 0) {
                    width = 32u - m;
                    off = 0;
                }
                const uint32_t mask = (width >= 32u) ? 0xFFFFFFFFu : (((1u << width) - 1u) << uint32_t(off));
                const uint32_t reqBits = NABOO_OML_Z_CMP | NABOO_OML_Z_UPD | NABOO_OML_FORCE_BL;
                // When per-sector portal scissor is bypassed (DMEM 0x120 != 0),
                // force Z_CMP=1 (bit 4) on opaque depth-writing sector draws (Z_UPD=1,
                // FORCE_BL=0, G_ZS_PRIM=0) only when this command writes the render-mode field.
                if ((mask & reqBits) == reqBits && rd32(NABOO_DMEM_SCISSOR_BYPASS) != 0u) {
                    const uint32_t effOml = (state->rdp->otherMode.L & ~mask) | (w1 & mask);
                    if ((effOml & NABOO_OML_Z_SRC_PRIM) == 0u &&
                        (effOml & NABOO_OML_Z_UPD) != 0u &&
                        (effOml & NABOO_OML_FORCE_BL) == 0u) {
                        w1 |= NABOO_OML_Z_CMP;
                    }
                }
            }
            fieldInsert(state, w0, w1);
        }

        void texture(State *state, DisplayList **dl) {
            const uint8_t tile = (*dl)->p0(8, 3);
            const uint8_t level = (*dl)->p0(11, 3);
            const uint8_t on = (*dl)->p0(0, 8);
            const uint16_t sc = (*dl)->p1(16, 16);
            const uint16_t tc = (*dl)->p1(0, 16);
            state->rsp->setTexture(tile, level, on, sc, tc);
            wr32(NABOO_DMEM_TEXTURE_CMD, (*dl)->w0);
            uint32_t &geom = state->rsp->geometryModeStack[state->rsp->geometryModeStackSize - 1];
            if (((geom ^ (*dl)->w0) & 2u) != 0) {
                geom ^= 2u;
            }
        }

        void moveWord(State *state, DisplayList **dl) {
            const uint32_t dest = (*dl)->w0 & NABOO_DMEM_ADDR_MASK;
            const uint32_t w1 = (*dl)->w1;
            wr32(dest, w1);
            switch (dest) {
            case NABOO_DMEM_CLIP_RATIO_0:
            case NABOO_DMEM_CLIP_RATIO_1:
            case NABOO_DMEM_CLIP_RATIO_2:
            case NABOO_DMEM_CLIP_RATIO_3:
                state->rsp->setClipRatioEdge(uint8_t((dest - 4) / 8), int16_t(w1 & 0xFFFFu));
                break;
            case NABOO_DMEM_FOG_MUL:
                // Retail IMEM 1978-19a4: fogAlpha = clamp((ndcZ * mul_s16_16 + off_s16_16) * 255, 0, 255).
                // RSPProcessCS.hlsl computes ((max(z,0)/w) * rspFog.mul + rspFog.offset) / 255.0.
                state->rsp->fog.mul = float(static_cast<int32_t>(w1)) * (255.0f / 65536.0f);
                state->rsp->fogChanged = true;
                break;
            case NABOO_DMEM_FOG_OFF:
                state->rsp->fog.offset = float(static_cast<int32_t>(w1)) * (255.0f / 65536.0f);
                state->rsp->fogChanged = true;
                break;
            case NABOO_DMEM_PERSPNORM:
                state->rsp->setPerspNorm(w1);
                break;
            case NABOO_DMEM_PENDING_SUBDL:
                pendingCall = w1;
                break;
            case NABOO_DMEM_TERRAIN_STRIDE:
                // Ring-buffer row stride wrap override (16-bit signed stored at DMEM 0xDBC).
                terrain.rowStride = static_cast<int16_t>(w1 & 0xFFFFu);
                break;
            case NABOO_DMEM_MOVEWORD_590:
            case NABOO_DMEM_TERRAIN_FADE_OML:
            case NABOO_DMEM_TERRAIN_FADE_C0:
            case NABOO_DMEM_TERRAIN_FADE_C1:
            case NABOO_DMEM_TERRAIN_WATER_OML:
            case NABOO_DMEM_TERRAIN_WATER_C0:
            case NABOO_DMEM_TERRAIN_WATER_C1:
                break;
            case NABOO_DMEM_CALCST_SCALE:
            case NABOO_DMEM_OTHERMODE_COND:
            case NABOO_DMEM_SCISSOR_BYPASS:
            case NABOO_DMEM_VTX_OFF_XY:
            case NABOO_DMEM_VTX_OFF_Z:
            case NABOO_DMEM_VTX_BASE_ADDR:
            case NABOO_DMEM_COLOR_MOD_EVEN:
            case NABOO_DMEM_COLOR_MOD_ODD:
            case NABOO_DMEM_POST_LIGHT_TINT:
            case NABOO_DMEM_BONE_LIGHT_LO:
            case NABOO_DMEM_BONE_LIGHT_HI:
                break;
            default: {
                unsigned c = ++moveWordSeen[dest];
                if (c == 1) {
                    fprintf(stderr,
                            "[naboo-gbi] MOVEWORD DMEM offset 0x%x w1=0x%08x\n",
                            dest, w1);
                }
                break;
            }
            }
        }

        // [widescreen] Per-8-byte-slot 2-bit mode table over 8 MiB RDRAM
        // tagging G_TEXRECT commands for widescreen placement:
        //   0 = normal (4:3 centered, e.g. world-projected reticles and menus)
        //   1 = stretch (full-viewport transition fade/wipe tiles)
        //   2 = left-anchored (top-left craft/weapon/ammo HUD tracks left edge)
        //   3 = right-anchored (top-right radar bezel/halo/ID track right edge)
        enum TexRectMode : uint8_t {
            TEXRECT_MODE_NORMAL       = 0,
            TEXRECT_MODE_STRETCH      = 1,
            TEXRECT_MODE_ANCHOR_LEFT  = 2,
            TEXRECT_MODE_ANCHOR_RIGHT = 3
        };
        static constexpr uint32_t TEXRECT_MODE_WORDS = (8u * 1024u * 1024u) / (8u * 16u);
        static std::atomic<uint32_t> texRectModeBits[TEXRECT_MODE_WORDS];

        void setTexRectMode(uint32_t dlPhys, uint8_t mode) {
            const uint32_t slot = (dlPhys & NABOO_RDRAM_ADDR_MASK) >> 3;
            const uint32_t wordIdx = slot >> 4;
            if (wordIdx >= TEXRECT_MODE_WORDS) return;
            const uint32_t shift = (slot & 15u) * 2u;
            const uint32_t clearMask = ~(3u << shift);
            const uint32_t valBits = uint32_t(mode & 3u) << shift;
            uint32_t cur = texRectModeBits[wordIdx].load(std::memory_order_relaxed);
            while (!texRectModeBits[wordIdx].compare_exchange_weak(
                cur, (cur & clearMask) | valBits,
                std::memory_order_release, std::memory_order_relaxed)) {
            }
        }

        void setTexRectStretch(uint32_t dlPhys, bool stretch) {
            setTexRectMode(dlPhys, stretch ? TEXRECT_MODE_STRETCH : TEXRECT_MODE_NORMAL);
        }

        static inline uint8_t getTexRectMode(uint32_t dlPhys) {
            const uint32_t slot = (dlPhys & NABOO_RDRAM_ADDR_MASK) >> 3;
            const uint32_t wordIdx = slot >> 4;
            if (wordIdx >= TEXRECT_MODE_WORDS) return TEXRECT_MODE_NORMAL;
            const uint32_t shift = (slot & 15u) * 2u;
            return uint8_t((texRectModeBits[wordIdx].load(std::memory_order_acquire) >> shift) & 3u);
        }

        void resetPersistentState() {
            {
                std::lock_guard<std::mutex> lk(nabooSidebandMutex);
                memset(nabooMtxTags, 0, sizeof(nabooMtxTags));
                memset(nabooCams, 0, sizeof(nabooCams));
                nabooCamNextSeq = 1u;
            }
            for (uint32_t i = 0; i < TEXRECT_MODE_WORDS; ++i) {
                texRectModeBits[i].store(0u, std::memory_order_relaxed);
            }
            std::atomic_thread_fence(std::memory_order_release);
            memset(dmem, 0, sizeof(dmem));
            memset(f5dlStack, 0, sizeof(f5dlStack));
            f5dlDepth = 0;
            pendingCall = 0;
            terrain = NabooTerrainState{};
            for (auto &v : nabooVerts) v = NabooVertex{};
            mtxVtxGen = hlslpp::float4x4::identity();
            mtxVtxGenAddr = 0;
            memset(mtxStAdjust, 0, sizeof(mtxStAdjust));
            curBaseMvp = hlslpp::float4x4::identity();
            curBaseMvpPhys = 0;
            curBaseMvpValid = false;
            curFoldedOff[0] = curFoldedOff[1] = curFoldedOff[2] = 0;
            curSplitActive = false;
            curSplitCamSlot = 0;
            curSplitIsWorldOffset = false;
            curPendingSplitPhys = 0;
            curPendingSplitId = 0;
            taskWorldIdxCache.clear();
            cacheWorkloadCursor = -1;
            cacheWorldCount = 0;
            particleClock = 0;
            moveWordSeen.clear();
            deferredSeen.clear();
        }

        static void texRectCommon(State *state, DisplayList **dl, bool flip) {
            if (pendingCall != 0) {
                const uint32_t addr = pendingCall;
                pendingCall = 0;
                wr32(NABOO_DMEM_PENDING_SUBDL, 0);
                if (pushSubDl(state, dl, addr, *dl - 1)) {
                    return;
                }
            }
            const uint32_t dlPhys = (state->RDRAM != nullptr)
                ? uint32_t(reinterpret_cast<const uint8_t *>(*dl) - state->RDRAM)
                : 0u;
            const uint8_t mode = getTexRectMode(dlPhys);
            const int32_t ulx = (*dl)->p1(12, 12);
            const int32_t uly = (*dl)->p1(0, 12);
            const int32_t lrx = (*dl)->p0(12, 12);
            const int32_t lry = (*dl)->p0(0, 12);
            const uint8_t tile = (*dl)->p1(24, 3);
            *dl = *dl + 1;
            const int16_t uls = (*dl)->p0(16, 16);
            const int16_t ult = (*dl)->p0(0, 16);
            const int16_t dsdx = (*dl)->p1(16, 16);
            const int16_t dtdy = (*dl)->p1(0, 16);
            if (mode == TEXRECT_MODE_STRETCH) {
                const uint8_t savedRectAspect = state->rdp->extended.global.rectAspect;
                const uint8_t savedScissorAspect = state->rdp->extended.global.scissorAspect;
                state->rdp->extended.global.rectAspect = G_EX_ASPECT_STRETCH;
                state->rdp->extended.global.scissorAspect = G_EX_ASPECT_STRETCH;
                state->rdp->drawTexRect(ulx, uly, lrx, lry, tile, uls, ult, dsdx, dtdy, flip);
                state->rdp->extended.global.rectAspect = savedRectAspect;
                state->rdp->extended.global.scissorAspect = savedScissorAspect;
            } else if (mode == TEXRECT_MODE_ANCHOR_LEFT || mode == TEXRECT_MODE_ANCHOR_RIGHT) {
                ExtendedAlignment align = state->rdp->extended.global.rect;
                if (mode == TEXRECT_MODE_ANCHOR_LEFT) {
                    align.leftOrigin = G_EX_ORIGIN_LEFT;
                    align.rightOrigin = G_EX_ORIGIN_LEFT;
                } else {
                    align.leftOrigin = G_EX_ORIGIN_RIGHT;
                    align.rightOrigin = G_EX_ORIGIN_RIGHT;
                    const int32_t fbWidthFixed = int32_t(state->rdp->colorImage.width) * 4;
                    align.leftOffset -= fbWidthFixed;
                    align.rightOffset -= fbWidthFixed;
                }
                const uint8_t savedScissorAspect = state->rdp->extended.global.scissorAspect;
                state->rdp->extended.global.scissorAspect = G_EX_ASPECT_STRETCH;
                state->rdp->drawTexRect(ulx, uly, lrx, lry, tile, uls, ult, dsdx, dtdy, flip, align);
                state->rdp->extended.global.scissorAspect = savedScissorAspect;
            } else {
                state->rdp->drawTexRect(ulx, uly, lrx, lry, tile, uls, ult, dsdx, dtdy, flip);
            }
        }

        void texRect(State *state, DisplayList **dl) {
            texRectCommon(state, dl, false);
        }

        void texRectFlip(State *state, DisplayList **dl) {
            texRectCommon(state, dl, true);
        }

        static void nabooSetCombine(State *state, DisplayList **dl) {
            // Record last G_SETCOMBINE without clobbering slot 0 (terrain.baseCombine0/1);
            // retail ov_12:1c24-1c98 only snapshots [OtherMode, lastCombine] into slot 0
            // when a material sub-DL terminates via 0xBD (NABOO_OP_ENDDL_ALT).
            terrain.lastCombine0 = (*dl)->w0;
            terrain.lastCombine1 = (*dl)->w1;
            GBI_RDP::setCombine(state, dl);
        }

        static void endDlAlt(State *state, DisplayList **dl) {
            // Retail ov_12:1c24-1c98 (0xBD): snapshot current [OtherMode, lastCombine]
            // into terrain slot 0, update 0xE60/0xE70 OtherModeH words, re-emit the
            // active override slot when DMEM[0x101] != 0, clear 0x58C, and pop DL.
            terrain.baseOtherModeH = state->rdp->otherMode.H;
            terrain.baseOtherModeL = state->rdp->otherMode.L;
            terrain.baseCombine0 = terrain.lastCombine0;
            terrain.baseCombine1 = terrain.lastCombine1;
            terrain.baseModeSnapshotted = true;
            wr32(0xE70u, terrain.baseOtherModeH & NABOO_OMH_CYCLETYPE_MASK);
            wr32(0xE60u, (terrain.baseOtherModeH & NABOO_OMH_CYCLETYPE_MASK) | NABOO_OMH_CYCLETYPE_2CYC);
            if (rd8(NABOO_DMEM_TERRAIN_MODE_SLOT) != 0u && terrain.activeModeSlot != NABOO_TERRAIN_MODE_BASE) {
                terrainEmitModeSlot(state, terrain.activeModeSlot);
            }
            pendingCall = 0;
            wr32(NABOO_DMEM_PENDING_SUBDL, 0);
            endDl(state, dl);
        }

        static void nabooBE(State *state, DisplayList **dl) {
            // ov_12:1b08-1b74 (0xBE): execute any pending material sub-DL, set tile
            // mode (0x0000 / 0x0078 / 0x8078) and quad corner S10.5 UVs, then resume
            // the paused terrain/water strip.
            if (pendingCall != 0) {
                const uint32_t addr = pendingCall;
                pendingCall = 0;
                wr32(NABOO_DMEM_PENDING_SUBDL, 0);
                if (pushSubDl(state, dl, addr, *dl - 1)) {
                    return;
                }
            }
            if (!terrain.active || !terrain.stripInProgress) {
                return;
            }
            const uint32_t w0 = (*dl)->w0;
            const uint32_t w1 = (*dl)->w1;
            terrain.tileMode = static_cast<int16_t>(w0 & 0xFFFFu);

            const uint32_t lutBase = terrain.stripLutRowOff + (terrain.stripRowIdx != 0 ? 8u : 0u);
            if (lutBase + 8u <= 120u) {
                const int32_t xOff = int32_t(terrain.stripCurXOff);
                const int32_t vT3 = (int32_t(terrain.triLut[lutBase + 1]) + xOff) >> 1; // (0, vMax)
                const int32_t vT4 = (int32_t(terrain.triLut[lutBase + 2]) + xOff) >> 1; // (uMax, 0)
                const int32_t vT5 = (int32_t(terrain.triLut[lutBase + 3]) + xOff) >> 1; // (0, 0)
                const int32_t vT7 = (int32_t(terrain.triLut[lutBase + 6]) + xOff) >> 1; // (uMax, vMax)
                const uint32_t stV = w1 & 0xFFFFu;
                const uint32_t stU = w1 ^ stV;
                if (vT5 >= 0 && vT5 < 32) terrain.vertST[vT5] = 0u;
                if (vT7 >= 0 && vT7 < 32) terrain.vertST[vT7] = w1;
                if (vT3 >= 0 && vT3 < 32) terrain.vertST[vT3] = stV;
                if (vT4 >= 0 && vT4 < 32) terrain.vertST[vT4] = stU;
            }

            terrainContinueStrip(state, true);
        }

        static GBIReset f3dReset = nullptr;

        static void nabooReset(State *state) {
            if (f3dReset != nullptr) {
                f3dReset(state);
            }
            pendingCall = 0;
            f5dlDepth = 0;
            terrain = NabooTerrainState{};
            curBaseMvpValid = false;
            curFoldedOff[0] = curFoldedOff[1] = curFoldedOff[2] = 0;
            curSplitActive = false;
            curSplitCamSlot = 0;
            curSplitIsWorldOffset = false;
            curPendingSplitPhys = 0;
            curPendingSplitId = 0;
            taskWorldIdxCache.clear();
            cacheWorkloadCursor = -1;
            cacheWorldCount = 0;
        }

        void setup(GBI *gbi) {
            GBI_F3D::setup(gbi);
            f3dReset = gbi->resetFromTask;
            gbi->resetFromTask = &nabooReset;

            // Override F3D geometryMode bit meanings for Indy Naboo ucode.
            gbi->constants[F3DENUM::G_SHADING_SMOOTH] = NABOO_SMOOTH_BIT;
            gbi->constants[F3DENUM::G_CULL_FRONT]     = NABOO_CULL_FRONT_BIT;
            gbi->constants[F3DENUM::G_CULL_BACK]      = NABOO_CULL_BACK_BIT;
            gbi->constants[F3DENUM::G_CULL_BOTH]      = NABOO_CULL_FRONT_BIT | NABOO_CULL_BACK_BIT;

            gbi->map[NABOO_OP_MOVEMEM]           = &moveMem;
            gbi->map[NABOO_OP_SETDLISTADDR]      = &setDListAddr;
            gbi->map[NABOO_OP_NOOP_03]           = &noOp;
            gbi->map[NABOO_OP_NOOP_04]           = &noOp;
            gbi->map[NABOO_OP_GEOMETRY_GEN]      = &geometryGen;
            gbi->map[NABOO_OP_RUNDL]             = &runDl;
            gbi->map[NABOO_OP_BRANCHDL]          = &branchDl;
            gbi->map[NABOO_OP_TRI2]              = &tri2;
            gbi->map[NABOO_OP_JUMPDL]            = &jumpDl;
            gbi->map[NABOO_OP_CLEARGEOMETRYMODE] = &clearGeometryMode;
            gbi->map[NABOO_OP_SETGEOMETRYMODE]   = &setGeometryMode;
            gbi->map[NABOO_OP_ENDDL]             = &endDl;
            gbi->map[NABOO_OP_SETOTHERMODE_L]    = &setOtherModeL;
            gbi->map[NABOO_OP_SETOTHERMODE_H]    = &setOtherModeH;
            gbi->map[NABOO_OP_TEXTURE]           = &texture;
            gbi->map[NABOO_OP_MOVEWORD]          = &moveWord;
            gbi->map[NABOO_OP_ENDDL_ALT]         = &endDlAlt;
            gbi->map[NABOO_OP_TERRAIN_RESUME]    = &nabooBE;
            gbi->map[NABOO_OP_TRI1]              = &tri1;
            gbi->map[NABOO_OP_TEXRECT]           = &texRect;
            gbi->map[NABOO_OP_TEXRECTFLIP]       = &texRectFlip;
            gbi->map[NABOO_OP_SETCOMBINE]        = &nabooSetCombine;
        }
    }
};
