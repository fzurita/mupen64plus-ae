//
// RT64
//
// Factor 5 "Rogue" GBI (Star Wars: Rogue Squadron, N64).
// Implements gspF5Rogue:
//   - Factor 5 0x108-byte chunk-chain walking (8B [next, prev] header + 32 Gfx pairs,
//     0x06 G_DL call, 0x07 G_BRANCH, 0xB5 F5_JumpDL, 0xB8 G_ENDDL).
//   - 0x01 G_MTX (0x01030040 Projection / 0x01020040 ModelView).
//   - 0x02 Color batch DMA into 256B DMEM color buffer (RGBA linear bytes).
//   - 0x03 Inline 3-pair MOVEMEM: 0x03800000 Viewport, 0x03820000 Texture UV scale.
//   - 0x04 Vertex batch DMA (Vtx8: s16 x, y, z, pad -> 32-slot transformed cache).
//   - 0x05 Inline 5-pair Heightmap terrain tile (flat LOD-2 & subdivided s8/RGBA grid).
//   - 0xB4 Quad (2 tris) & 0xBF Tri1 (1 tri), optional textured bit (w0 & 2) with
//     inline 0.12 fixed-point UVs scaled by 0x03820000.
//   - 0xB6/0xB7 Clear/SetGeometryMode (mapping G_SHADING_SMOOTH=0x0200, CULL_BACK=0x2000).
//   - 0xB9/0xBA Standard F3D SetOtherMode_L / SetOtherMode_H.
//   - 0xBB Standard F3D G_TEXTURE.
//   - 0xBC G_MOVEWORD (0x08 fog mul, 0x0A fog offset, 0x0E perspNorm).
//   - 0xB3 Inline 2-pair Masked SetOtherMode_L: L = (L & dl[1].w0) | dl[0].w1.
//   - 0xBE Inline 2-pair Masked SetOtherMode_H: H = (H & dl[1].w0) | dl[0].w1.

#include "rt64_gbi_rogue.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "common/rt64_common.h"
#include "rt64_f3d.h"
#include "rt64_gbi_f3d.h"
#include "rt64_gbi_rdp.h"

namespace RT64 {
    namespace GBI_F5ROGUE {
        static constexpr uint32_t RDRAM_ADDR_MASK     = 0x00FFFFFFu;
        static constexpr uint32_t ROGUE_SMOOTH_BIT    = 0x00000200u;
        static constexpr uint32_t ROGUE_CULL_FRONT    = 0x80000000u;
        static constexpr uint32_t ROGUE_CULL_BACK     = 0x00002000u;

        static constexpr int F5DL_MAX_DEPTH = 64;
        struct F5DlFrame {
            uint32_t nextChunk;
            DisplayList *chunkEnd;
            DisplayList *retDl;
            uint32_t targetPhys;
        };
        static F5DlFrame f5dlStack[F5DL_MAX_DEPTH] = {};
        static int f5dlDepth = 0;

        struct RogueVertex {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            uint16_t viewProjIdx = 0;
            uint16_t worldIdx = 0;
            hlslpp::float4 tfPos = { 0.0f, 0.0f, 0.0f, 1.0f };
            hlslpp::float3 screenPos = { 0.0f, 0.0f, 0.0f };
            bool valid = false;
        };
        static RogueVertex rogueVerts[32] = {};
        static uint8_t rogueColors[256] = {};
        static uint32_t rogueTexScaleU = 31u << 9;
        static uint32_t rogueTexScaleV = 31u << 9;

        // [highFPS] Split-transform sideband for 120+ FPS RT64 interpolation:
        // maps 64-byte aligned RDRAM matrix physical addresses -> stable per-node
        // TransformGroup matrixId + world-space Model matrix + camera View/Proj slot.
        struct RogueCamEntry {
            uint32_t camSeq = 0;
            uint32_t camId = G_EX_ID_AUTO;
            float view[16] = {};
            float proj[16] = {};
        };
        static constexpr uint32_t ROGUE_CAM_SLOTS = 256u;
        static RogueCamEntry rogueCams[ROGUE_CAM_SLOTS] = {};
        static uint32_t rogueCamNextSeq = 1u;

        struct RogueMtxEntry {
            uint32_t matrixId = 0;
            uint32_t camSlot = 0;
            uint8_t hasSplit = 0;
            uint8_t isWorldOffset = 0;
            float model[16] = {};
        };
        static constexpr uint32_t ROGUE_MTX_TAG_SLOTS = 0x20000u; // 8 MiB / 64 B
        static RogueMtxEntry rogueMtxTags[ROGUE_MTX_TAG_SLOTS] = {};

        static bool curSplitActive = false;
        static uint32_t curSplitCamSlot = 0u;
        static float curSplitWorldOffX = 0.0f;
        static float curSplitWorldOffY = 0.0f;
        static float curSplitWorldOffZ = 0.0f;
        static hlslpp::float4x4 curSplitCamView = hlslpp::float4x4::identity();
        static hlslpp::float4x4 lastRawProj = hlslpp::float4x4::identity();

        static inline hlslpp::float4x4 float16ToMatrix(const float m[16]) {
            return hlslpp::float4x4(
                m[0],  m[1],  m[2],  m[3],
                m[4],  m[5],  m[6],  m[7],
                m[8],  m[9],  m[10], m[11],
                m[12], m[13], m[14], m[15]
            );
        }

        uint32_t setCameraSegment(uint32_t camId, const float *view16, const float *proj16) {
            uint32_t seq = rogueCamNextSeq++;
            if (seq == 0u) {
                seq = rogueCamNextSeq++;
            }
            RogueCamEntry &c = rogueCams[seq & (ROGUE_CAM_SLOTS - 1u)];
            c.camSeq = seq;
            c.camId = camId;
            memcpy(c.view, view16, 16 * sizeof(float));
            memcpy(c.proj, proj16, 16 * sizeof(float));
            return seq;
        }

        void setMatrixTag(uint32_t phys, uint32_t matrixId) {
            const uint32_t slot = (phys & RDRAM_ADDR_MASK) >> 6;
            if (slot < ROGUE_MTX_TAG_SLOTS) {
                RogueMtxEntry &e = rogueMtxTags[slot];
                e.matrixId = matrixId;
                e.hasSplit = 0u;
                e.isWorldOffset = 0u;
            }
        }

        void setMatrixSplit(uint32_t phys, uint32_t matrixId, uint32_t camSlot,
                            const float *model16, bool isWorldOffset) {
            const uint32_t slot = (phys & RDRAM_ADDR_MASK) >> 6;
            if (slot < ROGUE_MTX_TAG_SLOTS) {
                RogueMtxEntry &e = rogueMtxTags[slot];
                e.matrixId = matrixId;
                e.camSlot = camSlot;
                e.hasSplit = 1u;
                e.isWorldOffset = isWorldOffset ? 1u : 0u;
                memcpy(e.model, model16, 16 * sizeof(float));
            }
        }

        static inline const RogueMtxEntry *lookupMatrixEntry(uint32_t phys) {
            const uint32_t slot = (phys & RDRAM_ADDR_MASK) >> 6;
            if (slot < ROGUE_MTX_TAG_SLOTS) {
                return &rogueMtxTags[slot];
            }
            return nullptr;
        }

        static inline void setRogueViewProjGroupId(RSP *rsp, uint32_t id) {
            TransformGroup &tg = rsp->extended.viewProjMatrixIdStack[rsp->extended.viewProjMatrixIdStackSize - 1];
            tg = TransformGroup();
            tg.aspectMode = G_EX_ASPECT_ADJUST;
            if (id != 0u && id != G_EX_ID_AUTO && id != G_EX_ID_IGNORE) {
                tg.matrixId = id;
                tg.decompose = true;
                tg.positionInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.rotationInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.scaleInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.skewInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.perspectiveInterpolation = G_EX_COMPONENT_INTERPOLATE;
            }
            rsp->extended.viewProjMatrixIdStackChanged = true;
        }

        static inline void setRogueModelGroupId(RSP *rsp, uint32_t id) {
            TransformGroup &tg = rsp->extended.modelMatrixIdStack[rsp->extended.modelMatrixIdStackSize - 1];
            tg = TransformGroup();
            if (id != 0u && id != G_EX_ID_AUTO && id != G_EX_ID_IGNORE) {
                tg.matrixId = id;
                tg.decompose = true;
                tg.positionInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.rotationInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.scaleInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.skewInterpolation = G_EX_COMPONENT_INTERPOLATE;
                tg.perspectiveInterpolation = G_EX_COMPONENT_INTERPOLATE;
            }
            rsp->extended.modelMatrixIdStackChanged = true;
        }

        static inline uint32_t rd32RDRAM(State *state, uint32_t phys) {
            phys &= RDRAM_ADDR_MASK;
            if (phys + 4u > RDRAMSize) return 0;
            uint32_t v = 0;
            memcpy(&v, state->fromRDRAM(phys), 4);
            return v;
        }

#ifdef RT64_NATIVE_LE_STRUCTS
        static inline int16_t rdsGuest16RDRAM(State *state, uint32_t phys) {
            phys &= 0xFFFFFEu;
            if (phys + 2u > RDRAMSize) return 0;
            int16_t v = 0;
            memcpy(&v, state->fromRDRAM(phys), 2);
            return v;
        }

        static inline uint8_t rdGuest8RDRAM(State *state, uint32_t phys) {
            phys &= RDRAM_ADDR_MASK;
            if (phys >= RDRAMSize) return 0;
            return state->fromRDRAM(phys)[0];
        }
#else
        static inline int16_t rdsGuest16RDRAM(State *state, uint32_t phys) {
            const uint32_t p = (phys & 0xFFFFFEu) ^ 2u;
            if (p + 2u > RDRAMSize) return 0;
            int16_t v = 0;
            memcpy(&v, state->fromRDRAM(p), 2);
            return v;
        }

        static inline uint8_t rdGuest8RDRAM(State *state, uint32_t phys) {
            const uint32_t p = (phys & RDRAM_ADDR_MASK) ^ 3u;
            if (p >= RDRAMSize) return 0;
            return state->fromRDRAM(p)[0];
        }
#endif

        static bool enterChunk(State *state, uint32_t targetPhys, DisplayList **dl, bool forHandler) {
            targetPhys &= RDRAM_ADDR_MASK;
            if (targetPhys == 0 || targetPhys + 0x108u > RDRAMSize) {
                *dl = nullptr;
                return false;
            }
            const uint32_t next = rd32RDRAM(state, targetPhys) & RDRAM_ADDR_MASK;
            DisplayList *base = reinterpret_cast<DisplayList *>(state->fromRDRAM(targetPhys));
            f5dlStack[f5dlDepth].nextChunk = next;
            f5dlStack[f5dlDepth].chunkEnd = base + 33; // 8B header + 32 Gfx pairs = 0x108B
            *dl = forHandler ? base : (base + 1);
            return true;
        }

        static bool pushSubDl(State *state, DisplayList **dl, uint32_t targetAddr, DisplayList *retDl) {
            if (f5dlDepth + 1 >= F5DL_MAX_DEPTH) {
                static int s_ovf = 0;
                if (s_ovf < 5) {
                    uint32_t from = static_cast<uint32_t>(reinterpret_cast<const uint8_t *>(retDl) - state->fromRDRAM(0));
                    fprintf(stderr, "[rogue-gbi] F5DL stack overflow at depth %d from=0x%06x target=0x%08x\n",
                            f5dlDepth, from, targetAddr);
                    s_ovf++;
                }
                *dl = nullptr;
                return false;
            }
            f5dlDepth++;
            f5dlStack[f5dlDepth].retDl = retDl;
            f5dlStack[f5dlDepth].targetPhys = targetAddr & RDRAM_ADDR_MASK;
            return enterChunk(state, targetAddr, dl, true);
        }

        static uint32_t s_cntMtx = 0, s_cntVtx = 0, s_cntCol = 0, s_cntHm = 0, s_cntQuad = 0, s_cntTri = 0, s_cntRect = 0;

        void beginTask(State *state, uint32_t startPhys, DisplayList **dl) {
            f5dlDepth = 0;
            curSplitActive = false;
            curSplitCamSlot = 0u;
            curSplitWorldOffX = 0.0f;
            curSplitWorldOffY = 0.0f;
            curSplitWorldOffZ = 0.0f;
            curSplitCamView = hlslpp::float4x4::identity();
            lastRawProj = hlslpp::float4x4::identity();
            for (auto &v : rogueVerts) v.valid = false;
            memset(rogueColors, 0xFF, sizeof(rogueColors));
            rogueTexScaleU = 31u << 9;
            rogueTexScaleV = 31u << 9;

            if (state != nullptr && state->rsp != nullptr) {
                RSP *rsp = state->rsp.get();
                rsp->modelMatrixStackSize = 1;
                rsp->projectionMatrixStackSize = 1;
                rsp->viewportStackSize = 1;
                rsp->geometryModeStackSize = 1;
                rsp->otherModeStackSize = 1;
                rsp->extended.viewProjMatrixIdStackSize = 1;
                rsp->extended.modelMatrixIdStackSize = 1;
                setRogueViewProjGroupId(rsp, G_EX_ID_AUTO);
                setRogueModelGroupId(rsp, G_EX_ID_AUTO);

                rsp->otherModeStack[0].H = 0;
                rsp->otherModeStack[0].L = 0;
                state->rdp->setOtherMode(0, 0);
                rsp->geometryModeStack[0] = 0u;
                rsp->modelMatrixStack[0] = hlslpp::float4x4::identity();
                rsp->viewMatrixStack[0] = hlslpp::float4x4::identity();
                rsp->projMatrixStack[0] = hlslpp::float4x4::identity();
                rsp->viewProjMatrixStack[0] = hlslpp::float4x4::identity();
                rsp->invViewProjMatrixStack[0] = hlslpp::float4x4::identity();
                rsp->projectionMatrixChanged = true;
                rsp->projectionMatrixInversed = true;
                rsp->modelViewProjChanged = true;
                rsp->setFog(0x0100, 0x0000);
                rsp->fogChanged = true;
                rsp->setClipRatioAll(2);
                rsp->textureState = RSP::TextureState();
            }

            f5dlStack[0].retDl = nullptr;
            enterChunk(state, startPhys, dl, false);
        }

        bool checkChunkBoundary(State *state, DisplayList **dl) {
            if (*dl != nullptr && *dl >= f5dlStack[f5dlDepth].chunkEnd) {
                const uint32_t next = f5dlStack[f5dlDepth].nextChunk;
                if (next != 0) {
                    enterChunk(state, next, dl, false);
                    return true;
                }
            }
            return false;
        }

        static void ensureTransformAndProjection(State *state) {
            RSP *rsp = state->rsp.get();
            state->rdp->checkFramebufferPair();

            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &drawData = workload.drawData;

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
            }

            if ((rsp->projectionIndex < 0) || rsp->projectionMatrixChanged ||
                rsp->viewportChanged || drawData.viewTransforms.empty()) {
                if (drawData.viewTransforms.empty()) {
                    rsp->projectionMatrixChanged = true;
                }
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

        static inline RogueVertex transformPoint(State *state, float x, float y, float z) {
            RSP *rsp = state->rsp.get();
            const hlslpp::float4 tfPos = hlslpp::mul(hlslpp::float4(x, y, z, 1.0f), rsp->modelViewProjMatrix);
            const float w = (tfPos.w == 0.0f) ? 1e-6f : tfPos.w;
            const interop::RSPViewport &vp = rsp->viewportStack[rsp->viewportStackSize - 1];
            RogueVertex v;
            v.x = x;
            v.y = y;
            v.z = z;
            v.viewProjIdx = rsp->curViewProjIndex;
            v.worldIdx = rsp->curTransformIndex;
            v.tfPos = tfPos;
            v.screenPos = (tfPos.xyz / hlslpp::float3(w, -w, w)) * vp.scale + vp.translate;
            v.valid = true;
            return v;
        }

        static uint32_t emitDrawDataVertex(DrawData &dd, const RogueVertex &v,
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

        // ---- 0x01: G_MTX (0x01030040 Projection, 0x01020040 ModelView) ----
        static inline hlslpp::float4x4 flipClipY(const hlslpp::float4x4 &m) {
            // Factor 5 Rogue Squadron uses +Y down on screen (matching gspF5Indi_Naboo);
            // negate clip-space Y on projection load so RT64's +Y-up rasterizer and
            // backface culling match retail N64.
            static const hlslpp::float4x4 kFlipY(
                1.0f,  0.0f, 0.0f, 0.0f,
                0.0f, -1.0f, 0.0f, 0.0f,
                0.0f,  0.0f, 1.0f, 0.0f,
                0.0f,  0.0f, 0.0f, 1.0f
            );
            return hlslpp::mul(m, kFlipY);
        }

        static void rogueMatrix(State *state, DisplayList **dl) {
            s_cntMtx++;
            const uint32_t phys = state->rsp->fromSegmentedMasked((*dl)->w1);
            const uint8_t params = static_cast<uint8_t>((*dl)->p0(16, 8));
            if (phys + 64u > RDRAMSize) return;
            RSP *rsp = state->rsp.get();
            if (params & rsp->projMask) {
                const FixedMatrix *fm = reinterpret_cast<const FixedMatrix *>(state->fromRDRAM(phys));
                hlslpp::float4x4 m = flipClipY(fm->toMatrix4x4());
                lastRawProj = m;
                curSplitActive = false;
                curSplitCamSlot = 0u;
                curSplitWorldOffX = 0.0f;
                curSplitWorldOffY = 0.0f;
                curSplitWorldOffZ = 0.0f;
                curSplitCamView = hlslpp::float4x4::identity();
                setRogueViewProjGroupId(rsp, G_EX_ID_AUTO);
                rsp->matrixCommon(m, phys, params);
                return;
            }
            const RogueMtxEntry *e = lookupMatrixEntry(phys);
            if (e != nullptr && e->hasSplit) {
                const RogueCamEntry &cam = rogueCams[e->camSlot & (ROGUE_CAM_SLOTS - 1u)];
                if (cam.camSeq == e->camSlot) {
                    if (!curSplitActive || curSplitCamSlot != e->camSlot) {
                        setRogueViewProjGroupId(rsp, cam.camId);
                        const hlslpp::float4x4 camProj = flipClipY(float16ToMatrix(cam.proj));
                        const hlslpp::float4x4 camView = float16ToMatrix(cam.view);
                        rsp->matrixCommon(camProj, phys, uint8_t(rsp->projMask | rsp->loadMask));
                        rsp->matrixCommon(camView, phys, uint8_t(rsp->projMask));
                        curSplitActive = true;
                        curSplitCamSlot = e->camSlot;
                        curSplitCamView = camView;
                    }
                    setRogueModelGroupId(rsp, e->matrixId);
                    if (e->isWorldOffset) {
                        // Heightmap terrain (2-unit snapping origin) and camera-relative
                        // sprite lists (camPos floating origin) translate by a moving origin
                        // on N64 to keep s16 vertices in range. Fold the origin offset into
                        // float32 vertex positions and keep worldTransform static so 120+ FPS
                        // RT64 interpolation never jitters terrain or explosion billboards.
                        float staticModel[16];
                        memcpy(staticModel, e->model, sizeof(staticModel));
                        curSplitWorldOffX = staticModel[12];
                        curSplitWorldOffZ = staticModel[14];
                        staticModel[12] = 0.0f;
                        staticModel[14] = 0.0f;
                        // Heightmaps scale Y by world_hmap.heightScale * 0.0625f (!= 1.0f) and
                        // hold static world_hmap.origin.y in staticModel[13]; keep staticModel[13]
                        // intact unless Y scale is unit (camera-relative sprite lists or 1:1 Y).
                        if (std::fabs(staticModel[5] - 1.0f) < 1e-3f) {
                            curSplitWorldOffY = staticModel[13];
                            staticModel[13] = 0.0f;
                        } else {
                            curSplitWorldOffY = 0.0f;
                        }
                        rsp->matrixCommon(float16ToMatrix(staticModel), phys, params);
                    } else {
                        curSplitWorldOffX = 0.0f;
                        curSplitWorldOffY = 0.0f;
                        curSplitWorldOffZ = 0.0f;
                        rsp->matrixCommon(float16ToMatrix(e->model), phys, params);
                    }
                    return;
                }
            }
            if (curSplitActive) {
                setRogueViewProjGroupId(rsp, G_EX_ID_AUTO);
                rsp->matrixCommon(lastRawProj, 0u, uint8_t(rsp->projMask | rsp->loadMask));
                curSplitActive = false;
                curSplitCamSlot = 0u;
                curSplitCamView = hlslpp::float4x4::identity();
            }
            curSplitWorldOffX = 0.0f;
            curSplitWorldOffY = 0.0f;
            curSplitWorldOffZ = 0.0f;
            setRogueModelGroupId(rsp, (e != nullptr && e->matrixId != 0u) ? e->matrixId : G_EX_ID_AUTO);
            const FixedMatrix *fm = reinterpret_cast<const FixedMatrix *>(state->fromRDRAM(phys));
            rsp->matrixCommon(fm->toMatrix4x4(), phys, params);
        }

        // ---- 0x02: Color batch DMA ----
        static void rogueColorBatch(State *state, DisplayList **dl) {
            s_cntCol++;
            uint32_t len = ((*dl)->w0 & 0xFFFFu) + 1u;
            const uint32_t phys = state->rsp->fromSegmentedMasked((*dl)->w1);
            if (len > sizeof(rogueColors)) len = sizeof(rogueColors);
            if (phys >= RDRAMSize) return;
            if (phys + len > RDRAMSize) len = RDRAMSize - phys;
            memcpy(rogueColors, state->fromRDRAM(phys), len);
        }

        // ---- 0x03: Inline 3-pair MOVEMEM (0x03800000 Viewport, 0x03820000 TexScale) ----
        static void rogueMoveMem(State *state, DisplayList **dl) {
            const DisplayList *gp = *dl;
            const uint32_t sub = (gp[0].w0 >> 16) & 0xFFu;
            *dl = *dl + 2; // 3-pair command (interpreter adds +1)
            if (sub == 0x80u) {
                const int16_t sx = static_cast<int16_t>(gp[1].w0 >> 16);
                const int16_t sy = static_cast<int16_t>(gp[1].w0 & 0xFFFFu);
                const int16_t sz = static_cast<int16_t>(gp[1].w1 >> 16);
                const int16_t tx = static_cast<int16_t>(gp[2].w0 >> 16);
                const int16_t ty = static_cast<int16_t>(gp[2].w0 & 0xFFFFu);
                const int16_t tz = static_cast<int16_t>(gp[2].w1 >> 16);
                RSP *rsp = state->rsp.get();
                interop::RSPViewport &vp = rsp->viewportStack[rsp->viewportStackSize - 1];
                vp.scale.x = float(sx) / 4.0f;
                vp.scale.y = float(sy) / 4.0f;
                vp.scale.z = float(sz) / 1024.0f;
                vp.translate.x = float(tx) / 4.0f;
                vp.translate.y = float(ty) / 4.0f;
                vp.translate.z = float(tz) / 1024.0f;
                rsp->viewportChanged = true;
            } else if (sub == 0x82u) {
                rogueTexScaleU = (gp[1].w0 & 0xFFFF0000u) | ((gp[2].w0 >> 16) & 0xFFFFu);
                rogueTexScaleV = ((gp[1].w0 & 0xFFFFu) << 16) | (gp[2].w0 & 0xFFFFu);
            }
        }

        // ---- 0x04: Vertex batch DMA (Vtx8: s16 x, y, z, pad) ----
        static void rogueVertexBatch(State *state, DisplayList **dl) {
            s_cntVtx++;
            uint32_t count = ((*dl)->w0 >> 10) & 0x3Fu;
            const uint32_t phys = state->rsp->fromSegmentedMasked((*dl)->w1);
            if (count == 0) return;
            if (count > 32u) count = 32u;
            if (phys + count * 8u > RDRAMSize) return;

            ensureTransformAndProjection(state);
            for (uint32_t i = 0; i < count; ++i) {
                const float x = float(rdsGuest16RDRAM(state, phys + i * 8u + 0u)) + curSplitWorldOffX;
                const float y = float(rdsGuest16RDRAM(state, phys + i * 8u + 2u)) + curSplitWorldOffY;
                const float z = float(rdsGuest16RDRAM(state, phys + i * 8u + 4u)) + curSplitWorldOffZ;
                rogueVerts[i] = transformPoint(state, x, y, z);
            }
        }

        // ---- 0x05: Inline 5-pair Heightmap terrain tile ----
        static void rogueHeightmap(State *state, DisplayList **dl) {
            s_cntHm++;
            const uint32_t *cmd = reinterpret_cast<const uint32_t *>(*dl);
            *dl = *dl + 4; // 5-pair command (interpreter adds +1)

            if (state->rdp->otherMode.cycleType() == G_CYC_COPY) {
                return;
            }

            ensureTransformAndProjection(state);
            const uint16_t fogIdx = ensureFogIndex(state);
            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &dd = workload.drawData;

            // Note: cmd[0] & 0x0100 (tile->flags & 1) only inverts painter's Z-sort
            // order in retail gspF5Rogue; every flat LOD-2 and subdivided quad
            // unconditionally splits along the (i00, i11) diagonal.
            const float uvDiv = (state->rdp->otherMode.textPersp() != 0) ? 32.0f : 16.0f;
            const float bx = float(static_cast<int16_t>(cmd[8] >> 16)) + curSplitWorldOffX;
            const float by = float(static_cast<int16_t>((cmd[8] & 0xFFFFu) << 4)) + curSplitWorldOffY;
            const float bz = float(static_cast<int16_t>(cmd[9] >> 16)) + curSplitWorldOffZ;

            if ((cmd[0] & 0x0200u) != 0) {
                // Flat LOD-2 single quad
                const float h00 = float(static_cast<int16_t>(cmd[1] >> 16));
                const float h10 = float(static_cast<int16_t>(cmd[1] & 0xFFFFu));
                const float h01 = float(static_cast<int16_t>(cmd[2] >> 16));
                const float h11 = float(static_cast<int16_t>(cmd[2] & 0xFFFFu));
                const uint32_t cols[4] = { cmd[3], cmd[4], cmd[5], cmd[6] };
                const float uvMax = float(cmd[7] & 0xFFFFu) / uvDiv;
                const float span = float(static_cast<int16_t>(cmd[9] & 0xFFFFu));

                const RogueVertex rv[4] = {
                    transformPoint(state, bx,        by + h00, bz),
                    transformPoint(state, bx + span, by + h10, bz),
                    transformPoint(state, bx,        by + h01, bz + span),
                    transformPoint(state, bx + span, by + h11, bz + span)
                };
                const float uv[4][2] = {
                    { 0.0f,  uvMax },
                    { uvMax, uvMax },
                    { 0.0f,  0.0f  },
                    { uvMax, 0.0f  }
                };
                uint32_t gIdx[4];
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = cols[i];
                    gIdx[i] = emitDrawDataVertex(dd, rv[i],
                        uint8_t(c >> 24), uint8_t(c >> 16), uint8_t(c >> 8), uint8_t(c),
                        uv[i][0], uv[i][1], fogIdx);
                }
                state->rsp->drawIndexedTri(gIdx[0], gIdx[1], gIdx[3], true);
                state->rsp->drawIndexedTri(gIdx[0], gIdx[3], gIdx[2], true);
            } else {
                // Subdivided grid with LOD edge stitching (cmd[1]) and geomorphing (cmd[5..7])
                const uint32_t gs = (cmd[0] >> 16) & 0xFFu;
                const uint32_t stepShift = (cmd[0] >> 12) & 0x0Fu;
                const uint32_t lod = cmd[0] & 0x0Fu;
                const uint32_t step = 1u << lod;
                if (gs < 2u || gs > 33u || step == 0 || step >= gs) return;

                const uint32_t colGridW = ((gs - 1u) >> stepShift) + 1u;
                const uint32_t hPhys = cmd[2] & RDRAM_ADDR_MASK;
                const uint32_t cPhys = cmd[3] & RDRAM_ADDR_MASK;
                if (hPhys + gs * gs > RDRAMSize || cPhys + colGridW * colGridW * 4u > RDRAMSize) return;

                const float uvStep = float(cmd[7] & 0xFFFFu) / uvDiv;
                const float quadSpan = float(static_cast<int16_t>(cmd[9] & 0xFFFFu));

                const uint32_t cells = (gs - 1u) / step;
                if (cells == 0 || cells > 16u) return;

                // Neighbor edge LODs & morph weights (0..65535 -> 0.0..1.0):
                //   [0]=interior, [1]=-X (ci==0), [2]=+X (ci==cells), [3]=-Z (ri==0), [4]=+Z (ri==cells)
                const uint32_t edgeLod[5] = {
                    lod,
                    (cmd[1] >> 24) & 0xFFu,
                    (cmd[1] >> 16) & 0xFFu,
                    (cmd[1] >> 8)  & 0xFFu,
                    (cmd[1])       & 0xFFu
                };
                const float edgeMorph[5] = {
                    float((cmd[5] >> 16) & 0xFFFFu) * (1.0f / 65535.0f),
                    float((cmd[5])       & 0xFFFFu) * (1.0f / 65535.0f),
                    float((cmd[6] >> 16) & 0xFFFFu) * (1.0f / 65535.0f),
                    float((cmd[6])       & 0xFFFFu) * (1.0f / 65535.0f),
                    float((cmd[7] >> 16) & 0xFFFFu) * (1.0f / 65535.0f)
                };

                // Populate base heights & RGBA per grid vertex (honoring stepShift color-grid
                // subsampling/upsampling from retail RSP off=0x10cc-0x1208) so edge stitching
                // and geomorphing blend odd vertices smoothly onto coarse-LOD neighbor midpoints.
                float gridH[17][17];
                float gridC[17][17][4];
                const bool colUpsample = (stepShift >= lod);
                const uint32_t colShift = colUpsample ? (stepShift - lod) : (lod - stepShift);
                const uint32_t colFracMask = (colUpsample && colShift < 31u) ? ((1u << colShift) - 1u) : 0u;
                for (uint32_t ri = 0; ri <= cells; ++ri) {
                    const uint32_t r = ri * step;
                    for (uint32_t ci = 0; ci <= cells; ++ci) {
                        const uint32_t c = ci * step;
                        const uint32_t hIdx = r * gs + c;
                        gridH[ri][ci] = float(int16_t(static_cast<int8_t>(rdGuest8RDRAM(state, hPhys + hIdx))) << 4);
                        uint32_t cr0, cc0;
                        bool fracR = false, fracC = false;
                        if (colUpsample) {
                            cr0 = (colShift < 31u) ? std::min(ri >> colShift, colGridW - 1u) : 0u;
                            cc0 = (colShift < 31u) ? std::min(ci >> colShift, colGridW - 1u) : 0u;
                            fracR = (ri & colFracMask) != 0u;
                            fracC = (ci & colFracMask) != 0u;
                        } else {
                            cr0 = std::min(ri << colShift, colGridW - 1u);
                            cc0 = std::min(ci << colShift, colGridW - 1u);
                        }
                        const uint32_t cOff0 = cPhys + (cr0 * colGridW + cc0) * 4u;
                        if (fracR || fracC) {
                            const uint32_t cr1 = std::min(cr0 + (fracR ? 1u : 0u), colGridW - 1u);
                            const uint32_t cc1 = std::min(cc0 + (fracC ? 1u : 0u), colGridW - 1u);
                            const uint32_t cOff1 = cPhys + (cr1 * colGridW + cc1) * 4u;
                            for (int k = 0; k < 4; ++k) {
                                gridC[ri][ci][k] = 0.5f * (float(rdGuest8RDRAM(state, cOff0 + k)) + float(rdGuest8RDRAM(state, cOff1 + k)));
                            }
                        } else {
                            for (int k = 0; k < 4; ++k) {
                                gridC[ri][ci][k] = float(rdGuest8RDRAM(state, cOff0 + k));
                            }
                        }
                    }
                }

                if ((cells & 1u) == 0u && cells >= 2u) {
                    // If a coarser neighbor on a shared edge is itself morphing (edgeLod == lod+1 && edgeMorph > 0),
                    // morph our level-(lod+1) edge midpoint first so our snapped odd vertices track it exactly.
                    if ((cells & 3u) == 0u && cells >= 4u) {
                        auto morphEdgeCoarse = [&](uint32_t rM, uint32_t cM, uint32_t rA, uint32_t cA, uint32_t rB, uint32_t cB, float t) {
                            gridH[rM][cM] += t * (0.5f * (gridH[rA][cA] + gridH[rB][cB]) - gridH[rM][cM]);
                            for (int k = 0; k < 4; ++k)
                                gridC[rM][cM][k] += t * (0.5f * (gridC[rA][cA][k] + gridC[rB][cB][k]) - gridC[rM][cM][k]);
                        };
                        if (edgeLod[1] > lod && edgeMorph[1] > 0.0f)
                            for (uint32_t ri = 2; ri < cells; ri += 4) morphEdgeCoarse(ri, 0, ri - 2, 0, ri + 2, 0, edgeMorph[1]);
                        if (edgeLod[2] > lod && edgeMorph[2] > 0.0f)
                            for (uint32_t ri = 2; ri < cells; ri += 4) morphEdgeCoarse(ri, cells, ri - 2, cells, ri + 2, cells, edgeMorph[2]);
                        if (edgeLod[3] > lod && edgeMorph[3] > 0.0f)
                            for (uint32_t ci = 2; ci < cells; ci += 4) morphEdgeCoarse(0, ci, 0, ci - 2, 0, ci + 2, edgeMorph[3]);
                        if (edgeLod[4] > lod && edgeMorph[4] > 0.0f)
                            for (uint32_t ci = 2; ci < cells; ci += 4) morphEdgeCoarse(cells, ci, cells, ci - 2, cells, ci + 2, edgeMorph[4]);
                    }

                    for (uint32_t ri = 0; ri <= cells; ++ri) {
                        for (uint32_t ci = 0; ci <= cells; ++ci) {
                            const bool oddR = (ri & 1u) != 0u;
                            const bool oddC = (ci & 1u) != 0u;
                            if (!oddR && !oddC) continue;

                            float t = edgeMorph[0];
                            if (ci == 0u)          t = (edgeLod[1] > lod) ? 1.0f : edgeMorph[1];
                            else if (ci == cells)  t = (edgeLod[2] > lod) ? 1.0f : edgeMorph[2];
                            else if (ri == 0u)     t = (edgeLod[3] > lod) ? 1.0f : edgeMorph[3];
                            else if (ri == cells)  t = (edgeLod[4] > lod) ? 1.0f : edgeMorph[4];
                            if (t <= 0.0f) continue;

                            uint32_t rA, cA, rB, cB;
                            if (oddR && !oddC) {
                                rA = ri - 1u; cA = ci; rB = ri + 1u; cB = ci;
                            } else if (!oddR && oddC) {
                                rA = ri; cA = ci - 1u; rB = ri; cB = ci + 1u;
                            } else {
                                rA = ri - 1u; cA = ci - 1u; rB = ri + 1u; cB = ci + 1u;
                            }
                            gridH[ri][ci] += t * (0.5f * (gridH[rA][cA] + gridH[rB][cB]) - gridH[ri][ci]);
                            for (int k = 0; k < 4; ++k) {
                                gridC[ri][ci][k] += t * (0.5f * (gridC[rA][cA][k] + gridC[rB][cB][k]) - gridC[ri][ci][k]);
                            }
                        }
                    }
                }

                uint32_t gridIdx[17][17];
                for (uint32_t ri = 0; ri <= cells; ++ri) {
                    const float z = bz + float(ri) * quadSpan;
                    const float tv = float(cells - ri) * uvStep;
                    for (uint32_t ci = 0; ci <= cells; ++ci) {
                        const float x = bx + float(ci) * quadSpan;
                        const float y = by + gridH[ri][ci];
                        const float su = float(ci) * uvStep;
                        const uint8_t cr = static_cast<uint8_t>(std::clamp(int(gridC[ri][ci][0] + 0.5f), 0, 255));
                        const uint8_t cg = static_cast<uint8_t>(std::clamp(int(gridC[ri][ci][1] + 0.5f), 0, 255));
                        const uint8_t cb = static_cast<uint8_t>(std::clamp(int(gridC[ri][ci][2] + 0.5f), 0, 255));
                        const uint8_t ca = static_cast<uint8_t>(std::clamp(int(gridC[ri][ci][3] + 0.5f), 0, 255));
                        const RogueVertex rv = transformPoint(state, x, y, z);
                        gridIdx[ri][ci] = emitDrawDataVertex(dd, rv, cr, cg, cb, ca, su, tv, fogIdx);
                    }
                }
                for (uint32_t ri = 0; ri < cells; ++ri) {
                    for (uint32_t ci = 0; ci < cells; ++ci) {
                        const uint32_t i00 = gridIdx[ri][ci];
                        const uint32_t i10 = gridIdx[ri][ci + 1];
                        const uint32_t i01 = gridIdx[ri + 1][ci];
                        const uint32_t i11 = gridIdx[ri + 1][ci + 1];
                        state->rsp->drawIndexedTri(i00, i10, i11, true);
                        state->rsp->drawIndexedTri(i00, i11, i01, true);
                    }
                }
            }
        }

        // ---- 0x06 / 0x07 / 0xB5 / 0xB8: Chunk-chain control flow ----
        static void rogueRunDl(State *state, DisplayList **dl) {
            pushSubDl(state, dl, state->rsp->fromSegmentedMasked((*dl)->w1), *dl);
        }

        static void rogueBranchDl(State *state, DisplayList **dl) {
            enterChunk(state, state->rsp->fromSegmentedMasked((*dl)->w1), dl, true);
        }

        static void rogueJumpDl(State *state, DisplayList **dl) {
            const uint32_t next = f5dlStack[f5dlDepth].nextChunk;
            enterChunk(state, next, dl, true);
        }

        static void rogueEndDl(State *state, DisplayList **dl) {
            (void)state;
            if (f5dlDepth > 0) {
                DisplayList *ret = f5dlStack[f5dlDepth].retDl;
                f5dlDepth--;
                *dl = ret;
            } else {
                *dl = nullptr;
            }
        }

        // ---- 0xB4 (Quad) & 0xBF (Tri1) ----
        static void roguePolyCommon(State *state, DisplayList **dl, bool isQuad) {
            const DisplayList *gp = *dl;
            const uint32_t w0 = gp[0].w0;
            const uint32_t w1 = gp[0].w1;
            const bool useTex = (w0 & 2u) != 0;
            *dl = *dl + (useTex ? 3 : 1);

            if (state->rdp->otherMode.cycleType() == G_CYC_COPY) {
                return;
            }

            const uint32_t vIdx[4] = {
                ((w1 >> 16) & 0xFFu) / 5u,
                ((w1 >> 8)  & 0xFFu) / 5u,
                ( w1        & 0xFFu) / 5u,
                ((w1 >> 24) & 0xFFu) / 5u
            };
            const uint32_t count = isQuad ? 4u : 3u;
            for (uint32_t i = 0; i < count; ++i) {
                if (vIdx[i] >= 32u || !rogueVerts[vIdx[i]].valid) return;
            }

#ifdef RT64_NATIVE_LE_STRUCTS
            // alloc_colors writes colIdx[0..3] via (u8 *)&colIdx:
            //   byte[1] = v0, byte[2] = v1, byte[3] = v2, byte[0] = v3.
            const uint8_t *cb = reinterpret_cast<const uint8_t *>(&gp[1].w0);
            const uint32_t colOff[4] = { cb[1], cb[2], cb[3], cb[0] };
#else
            const uint32_t colorParam = gp[1].w0;
            const uint32_t colOff[4] = {
                (colorParam >> 16) & 0xFFu,
                (colorParam >> 8)  & 0xFFu,
                 colorParam        & 0xFFu,
                (colorParam >> 24) & 0xFFu
            };
#endif

            const uint16_t fogIdx = ensureFogIndex(state);
            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &dd = workload.drawData;

            // RT64's TextureSampler.hlsli multiplies non-rect UVs by 0.5 when G_TP_PERSP
            // is clear (matching N64 non-perspective RDP sampling). gspF5Rogue skips the /2
            // prescale in non-perspective mode (sky dome, etc.), so double UVs here.
            const float perspMul = (state->rdp->otherMode.textPersp() != 0) ? 1.0f : 2.0f;
            const float scaleS = float(rogueTexScaleU) * (perspMul / 2097152.0f);
            const float scaleT = float(rogueTexScaleV) * (perspMul / 2097152.0f);
            uint32_t uvWords[4] = {};
            if (useTex) {
                uvWords[0] = gp[2].w0;
                uvWords[1] = gp[2].w1;
                uvWords[2] = gp[3].w0;
                uvWords[3] = gp[3].w1;
            }
            uint32_t gIdx[4] = {};
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t off = colOff[i] & 0xFCu;
#ifdef RT64_NATIVE_LE_STRUCTS
                const uint8_t r = rogueColors[off + 0];
                const uint8_t g = rogueColors[off + 1];
                const uint8_t b = rogueColors[off + 2];
                const uint8_t a = rogueColors[off + 3];
#else
                const uint8_t r = rogueColors[off + 3];
                const uint8_t g = rogueColors[off + 2];
                const uint8_t b = rogueColors[off + 1];
                const uint8_t a = rogueColors[off + 0];
#endif
                float s = 0.0f, t = 0.0f;
                if (useTex) {
#ifdef RT64_NATIVE_LE_STRUCTS
                    const int16_t ur = static_cast<int16_t>( uvWords[i]        & 0xFFFFu);
                    const int16_t vr = static_cast<int16_t>((uvWords[i] >> 16) & 0xFFFFu);
#else
                    const int16_t ur = static_cast<int16_t>((uvWords[i] >> 16) & 0xFFFFu);
                    const int16_t vr = static_cast<int16_t>( uvWords[i]        & 0xFFFFu);
#endif
                    s = float(ur) * scaleS;
                    t = float(vr) * scaleT;
                }
                gIdx[i] = emitDrawDataVertex(dd, rogueVerts[vIdx[i]], r, g, b, a, s, t, fogIdx);
            }

            state->rsp->drawIndexedTri(gIdx[0], gIdx[1], gIdx[2], true);
            if (isQuad) {
                state->rsp->drawIndexedTri(gIdx[0], gIdx[2], gIdx[3], true);
            }
        }

        static void rogueQuad(State *state, DisplayList **dl) {
            s_cntQuad++;
            roguePolyCommon(state, dl, true);
        }

        static void rogueTri1(State *state, DisplayList **dl) {
            s_cntTri++;
            roguePolyCommon(state, dl, false);
        }

        // ---- 0xB6 / 0xB7: Clear/SetGeometryMode ----
        static void rogueClearGeometryMode(State *state, DisplayList **dl) {
            state->rsp->clearGeometryMode((*dl)->w1);
        }

        static void rogueSetGeometryMode(State *state, DisplayList **dl) {
            state->rsp->setGeometryMode((*dl)->w1 & 0x3FFFFFFFu);
        }

        // ---- 0xBC: G_MOVEWORD (clip, segment, fog mul/off, perspNorm) ----
        static void rogueMoveWord(State *state, DisplayList **dl) {
            const uint32_t idx = (*dl)->w0 & 0xFFu;
            const uint32_t w1 = (*dl)->w1;
            if (idx == G_MW_CLIP) {
                const uint32_t offset = (*dl)->p0(8, 16);
                if (offset >= G_MWO_CLIP_RNX) {
                    const uint32_t edge = (offset - G_MWO_CLIP_RNX) / 8u;
                    if (edge < 4u) {
                        const int16_t val = static_cast<int16_t>(w1 & 0xFFFFu);
                        state->rsp->setClipRatioEdge(static_cast<uint8_t>(edge), val);
                    }
                }
            } else if (idx == 0x06u) {
                state->rsp->setSegment((*dl)->p0(10, 4), w1);
            } else if (idx == 0x08u) {
                state->rsp->fog.mul = float(static_cast<int32_t>(w1)) * (255.0f / 65536.0f);
                state->rsp->fogChanged = true;
            } else if (idx == 0x0Au) {
                state->rsp->fog.offset = float(static_cast<int32_t>(w1)) * (255.0f / 65536.0f);
                state->rsp->fogChanged = true;
            }
        }

        // ---- 0xBD: 3-pair Billboard / Particle Sprite Quad ----
        static void rogueBillboard(State *state, DisplayList **dl) {
            const DisplayList *gp = *dl;
            const uint32_t w0 = gp[0].w0;
            const uint32_t rgba = gp[0].w1;
            const uint32_t sizeW = gp[1].w1;
            const uint32_t texDim = gp[2].w0;
            *dl = *dl + 2; // 3-pair command (interpreter adds +1)

            if (state->rdp->otherMode.cycleType() == G_CYC_COPY) {
                return;
            }

            const uint32_t vIdx = ((w0 >> 8) & 0xFFu) / 5u;
            if (vIdx >= 32u || !rogueVerts[vIdx].valid) return;

            const RogueVertex &vc = rogueVerts[vIdx];
            if (vc.tfPos.w <= 1e-4f) return;

            const uint8_t r = uint8_t(rgba >> 24);
            const uint8_t g = uint8_t(rgba >> 16);
            const uint8_t b = uint8_t(rgba >> 8);
            const uint8_t a = uint8_t(rgba);
            state->rdp->setPrimColor(0, 0, rgba);

            // gspF5Rogue 0xBD billboards render with cycle-1 blender 0xC4xxxxxx
            // (CLR_FOG * A_FOG + CLR_IN * (1 - A_FOG)). When G_FOG is enabled,
            // gp[1].w0 carries the scene fog RGB (R<<24 | G<<16 | B<<8), and the
            // RSP computes one scalar fog alpha from the billboard center vertex
            // and issues G_SETFOGCOLOR(fogRGB | fogA) (retail off=0x1ebc-0x1ec0).
            const uint32_t geom = state->rsp->geometryModeStack[state->rsp->geometryModeStackSize - 1];
            if ((geom & G_FOG) != 0) {
                const uint32_t fogRGB = gp[1].w0 & 0xFFFFFF00u;
                const float zNdc = float(vc.tfPos.z) / float(vc.tfPos.w);
                const float f = zNdc * state->rsp->fog.mul + state->rsp->fog.offset;
                uint32_t fogA = 0u;
                if (f >= 255.0f) {
                    fogA = 255u;
                } else if (f > 0.0f) {
                    fogA = static_cast<uint32_t>(f);
                }
                state->rdp->setFogColor(fogRGB | fogA);
            }

            // Retail gspF5Rogue 0xBD unconditionally emits G_SETPRIMDEPTH from the
            // billboard center vertex Z (off=0x1e98-0x1eac).
            {
                const float z01 = std::clamp(float(vc.screenPos.z), 0.0f, 1.0f);
                const uint16_t primZ = static_cast<uint16_t>(z01 * 32767.0f + 0.5f);
                state->rdp->setPrimDepth(primZ, 0u);
            }

            const uint32_t triFlags = w0 & 0x7u;
            float halfW = float((sizeW >> 16) & 0xFFFFu) * 0.5f;
            float halfH = float(sizeW & 0xFFFFu) * 0.5f;
            if (triFlags & 1u) {
                // Retail overlay 0x2c (off=0x1db0-0x1dc0) swaps halfW and halfH on G_TEXRECTFLIP.
                std::swap(halfW, halfH);
            }
            const float uvDiv = (state->rdp->otherMode.textPersp() != 0) ? 32.0f : 16.0f;
            const float texW = float((texDim >> 16) & 0xFFFFu) / uvDiv;
            const float texH = float(texDim & 0xFFFFu) / uvDiv;

            ensureTransformAndProjection(state);
            RSP *rsp = state->rsp.get();
            // Extract eye-space right/up basis in object space; divide by squared
            // basis length so non-unit MV scale produces the exact eye-space halfW/halfH.
            const hlslpp::float4x4 &mTop = rsp->modelMatrixStack[rsp->modelMatrixStackSize - 1];
            const hlslpp::float4x4 mv = curSplitActive ? hlslpp::mul(mTop, curSplitCamView) : mTop;
            const float rx = float(mv[0][0]), ry = float(mv[1][0]), rz = float(mv[2][0]);
            const float ux = float(mv[0][1]), uy = float(mv[1][1]), uz = float(mv[2][1]);
            const float rLenSq = rx * rx + ry * ry + rz * rz;
            const float uLenSq = ux * ux + uy * uy + uz * uz;
            const float invR = (rLenSq > 1e-12f) ? (halfW / rLenSq) : 0.0f;
            const float invU = (uLenSq > 1e-12f) ? (halfH / uLenSq) : 0.0f;

            const float dx[4] = { -1.0f,  1.0f,  1.0f, -1.0f };
            const float dy[4] = { -1.0f, -1.0f,  1.0f,  1.0f };
            const float uL = (triFlags & 2u) ? texW : 0.0f;
            const float uR = (triFlags & 2u) ? 0.0f : texW;
            const float vT = (triFlags & 4u) ? texH : 0.0f;
            const float vB = (triFlags & 4u) ? 0.0f : texH;
            float su[4], tv[4];
            if (triFlags & 1u) {
                // G_TEXRECTFLIP transposes S and T axes: TL=(uL,vT), TR=(uL,vB), BR=(uR,vB), BL=(uR,vT).
                su[0] = uL; tv[0] = vT;
                su[1] = uL; tv[1] = vB;
                su[2] = uR; tv[2] = vB;
                su[3] = uR; tv[3] = vT;
            } else {
                su[0] = uL; tv[0] = vT;
                su[1] = uR; tv[1] = vT;
                su[2] = uR; tv[2] = vB;
                su[3] = uL; tv[3] = vB;
            }

            const int workloadCursor = state->ext.workloadQueue->writeCursor;
            Workload &workload = state->ext.workloadQueue->workloads[workloadCursor];
            DrawData &dd = workload.drawData;

            RogueVertex rv[4];
            uint32_t gIdx[4];
            for (int i = 0; i < 4; ++i) {
                const float px = vc.x + dx[i] * rx * invR + dy[i] * ux * invU;
                const float py = vc.y + dx[i] * ry * invR + dy[i] * uy * invU;
                const float pz = vc.z + dx[i] * rz * invR + dy[i] * uz * invU;
                rv[i] = transformPoint(state, px, py, pz);
                // Pass fogIdx=0: unshaded 0xBD billboards carry fog in fogColor.a,
                // and non-zero fogIdx would overwrite shade alpha in RSPProcessCS.hlsl.
                gIdx[i] = emitDrawDataVertex(dd, rv[i], r, g, b, a, su[i], tv[i], 0u);
            }
            // Match RT64's front-facing screen-space winding (cross(V, U).z >= 0) and
            // disable face culling while emitting the billboard quad (retail 0xBD emits
            // an unculled RDP G_TEXRECT/G_TEXRECTFLIP).
            const hlslpp::float3 uEdge = rv[1].screenPos - rv[0].screenPos;
            const hlslpp::float3 vEdge = rv[2].screenPos - rv[0].screenPos;
            const bool front012 = (hlslpp::cross(vEdge, uEdge).z >= 0.0f);
            const uint32_t cullMask = geom & (ROGUE_CULL_FRONT | ROGUE_CULL_BACK);
            if (cullMask != 0u) {
                rsp->clearGeometryMode(cullMask);
            }
            if (front012) {
                rsp->drawIndexedTri(gIdx[0], gIdx[1], gIdx[2], true);
                rsp->drawIndexedTri(gIdx[0], gIdx[2], gIdx[3], true);
            } else {
                rsp->drawIndexedTri(gIdx[0], gIdx[2], gIdx[1], true);
                rsp->drawIndexedTri(gIdx[0], gIdx[3], gIdx[2], true);
            }
            if (cullMask != 0u) {
                rsp->setGeometryMode(cullMask);
            }
        }

        // ---- 0xB3: 2-pair Masked SetOtherMode_L ----
        static void rogueMaskedOtherModeL(State *state, DisplayList **dl) {
            const DisplayList *gp = *dl;
            const uint32_t val = gp[0].w1;
            const uint32_t mask = gp[1].w0;
            *dl = *dl + 1;
            RSP *rsp = state->rsp.get();
            const uint32_t omH = rsp->otherModeStack[rsp->otherModeStackSize - 1].H;
            uint32_t &omL = rsp->otherModeStack[rsp->otherModeStackSize - 1].L;
            omL = (omL & mask) | val;
            state->rdp->setOtherMode(omH, omL);
        }

        // ---- 0xBE: 2-pair Masked SetOtherMode_H ----
        static void rogueMaskedOtherModeH(State *state, DisplayList **dl) {
            const DisplayList *gp = *dl;
            const uint32_t val = gp[0].w1;
            const uint32_t mask = gp[1].w0;
            *dl = *dl + 1;
            RSP *rsp = state->rsp.get();
            uint32_t &omH = rsp->otherModeStack[rsp->otherModeStackSize - 1].H;
            const uint32_t omL = rsp->otherModeStack[rsp->otherModeStackSize - 1].L;
            omH = (omH & mask) | val;
            state->rdp->setOtherMode(omH, omL);
        }

        // [widescreen] Per-8-byte-slot 2-bit mode table over 8 MiB RDRAM tagging
        // G_TEXRECT commands for widescreen placement:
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
        static uint32_t texRectModeBits[TEXRECT_MODE_WORDS] = {};

        void setTexRectMode(uint32_t dlPhys, uint8_t mode) {
            const uint32_t slot = (dlPhys & RDRAM_ADDR_MASK) >> 3;
            const uint32_t wordIdx = slot >> 4;
            if (wordIdx >= TEXRECT_MODE_WORDS) return;
            const uint32_t shift = (slot & 15u) * 2u;
            texRectModeBits[wordIdx] = (texRectModeBits[wordIdx] & ~(3u << shift)) | (uint32_t(mode & 3u) << shift);
        }

        static inline uint8_t getTexRectMode(uint32_t dlPhys) {
            const uint32_t slot = (dlPhys & RDRAM_ADDR_MASK) >> 3;
            const uint32_t wordIdx = slot >> 4;
            if (wordIdx >= TEXRECT_MODE_WORDS) return TEXRECT_MODE_NORMAL;
            const uint32_t shift = (slot & 15u) * 2u;
            return uint8_t((texRectModeBits[wordIdx] >> shift) & 3u);
        }

        // ---- 0xE4 / 0xE5: 2-pair Factor 5 TexRect / TexRectFlip ----
        static void rogueTexRectCommon(State *state, DisplayList **dl, bool flip) {
            s_cntRect++;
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
            const int16_t uls = static_cast<int16_t>((*dl)->p0(16, 16));
            const int16_t ult = static_cast<int16_t>((*dl)->p0(0, 16));
            const int16_t dsdx = static_cast<int16_t>((*dl)->p1(16, 16));
            const int16_t dtdy = static_cast<int16_t>((*dl)->p1(0, 16));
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

        static void rogueTexRect(State *state, DisplayList **dl) {
            rogueTexRectCommon(state, dl, false);
        }

        static void rogueTexRectFlip(State *state, DisplayList **dl) {
            rogueTexRectCommon(state, dl, true);
        }

        static void rogueSetScissor(State *state, DisplayList **dl) {
            const uint8_t mode = (*dl)->p1(24, 2);
            const int32_t ulx = (*dl)->p0(12, 12);
            const int32_t uly = (*dl)->p0(0, 12);
            const int32_t lrx = (*dl)->p1(12, 12);
            const int32_t lry = (*dl)->p1(0, 12);
            state->rdp->setScissor(mode, ulx, uly, lrx, lry);
        }

        static GBIReset f3dReset = nullptr;

        void resetSideband() {
            memset(texRectModeBits, 0, sizeof(texRectModeBits));
            memset(rogueMtxTags, 0, sizeof(rogueMtxTags));
            memset(rogueCams, 0, sizeof(rogueCams));
            rogueCamNextSeq = 1u;
        }

        static void rogueReset(State *state) {
            if (f3dReset != nullptr) {
                f3dReset(state);
            }
            resetSideband();
            f5dlDepth = 0;
            curSplitActive = false;
            curSplitCamSlot = 0u;
            curSplitWorldOffX = 0.0f;
            curSplitWorldOffY = 0.0f;
            curSplitWorldOffZ = 0.0f;
            curSplitCamView = hlslpp::float4x4::identity();
            lastRawProj = hlslpp::float4x4::identity();
            for (auto &v : rogueVerts) v.valid = false;
            memset(rogueColors, 0xFF, sizeof(rogueColors));
            rogueTexScaleU = 31u << 9;
            rogueTexScaleV = 31u << 9;
            if (state != nullptr && state->rsp != nullptr) {
                RSP *rsp = state->rsp.get();
                rsp->modelMatrixStackSize = 1;
                rsp->projectionMatrixStackSize = 1;
                rsp->viewportStackSize = 1;
                rsp->geometryModeStackSize = 1;
                rsp->otherModeStackSize = 1;
                rsp->extended.viewProjMatrixIdStackSize = 1;
                rsp->extended.modelMatrixIdStackSize = 1;
                setRogueViewProjGroupId(rsp, G_EX_ID_AUTO);
                setRogueModelGroupId(rsp, G_EX_ID_AUTO);
                rsp->setFog(0x0100, 0x0000);
                rsp->fogChanged = true;
                rsp->setClipRatioAll(2);
                rsp->textureState = RSP::TextureState();
            }
        }

        void setup(GBI *gbi) {
            GBI_F3D::setup(gbi);
            f3dReset = gbi->resetFromTask;
            gbi->resetFromTask = &rogueReset;

            gbi->constants[F3DENUM::G_SHADING_SMOOTH] = ROGUE_SMOOTH_BIT;
            gbi->constants[F3DENUM::G_CULL_FRONT]     = ROGUE_CULL_FRONT;
            gbi->constants[F3DENUM::G_CULL_BACK]      = ROGUE_CULL_BACK;
            gbi->constants[F3DENUM::G_CULL_BOTH]      = ROGUE_CULL_FRONT | ROGUE_CULL_BACK;

            gbi->map[0x01] = &rogueMatrix;
            gbi->map[0x02] = &rogueColorBatch;
            gbi->map[0x03] = &rogueMoveMem;
            gbi->map[0x04] = &rogueVertexBatch;
            gbi->map[0x05] = &rogueHeightmap;
            gbi->map[0x06] = &rogueRunDl;
            gbi->map[0x07] = &rogueBranchDl;
            gbi->map[0xB3] = &rogueMaskedOtherModeL;
            gbi->map[0xB4] = &rogueQuad;
            gbi->map[0xB5] = &rogueJumpDl;
            gbi->map[0xB6] = &rogueClearGeometryMode;
            gbi->map[0xB7] = &rogueSetGeometryMode;
            gbi->map[0xB8] = &rogueEndDl;
            gbi->map[0xBC] = &rogueMoveWord;
            gbi->map[0xBD] = &rogueBillboard;
            gbi->map[0xBE] = &rogueMaskedOtherModeH;
            gbi->map[0xBF] = &rogueTri1;
            gbi->map[0xE4] = &rogueTexRect;
            gbi->map[0xE5] = &rogueTexRectFlip;
            gbi->map[0xED] = &rogueSetScissor;
        }
    };
};
