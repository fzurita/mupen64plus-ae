//
// RT64
//

#include "rt64_interpreter.h"

#include "gbi/rt64_gbi_naboo.h"
#include "gbi/rt64_gbi_rogue.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

//#define DUMP_DISPLAY_LISTS

namespace RT64 {
    static FILE *displayListFp = nullptr;

    // Interpreter

    Interpreter::Interpreter() {
        state = nullptr;
        hleGBI = nullptr;
        extendedFunction = gbiManager.getExtendedFunction();
    }

    void Interpreter::setup(State *state) {
        this->state = state;
    }

    void Interpreter::loadUCodeGBI(uint32_t textAddress, uint32_t dataAddress, bool resetFromTask) {
        if (!resetFromTask) {
            state->flush();
        }

        const uint32_t AddressMask = 0xFFFFF8;
        const uint32_t maskedTextAddress = textAddress & AddressMask;
        const uint32_t maskedDataAddress = dataAddress & AddressMask;
        if ((UCode.textAddress != maskedTextAddress) || (UCode.dataAddress != maskedDataAddress)) {
            hleGBI = gbiManager.getGBIForUCode(state->RDRAM, maskedTextAddress, maskedDataAddress);
            if (hleGBI != nullptr) {
                state->rsp->setGBI(hleGBI);
            }

            UCode.textAddress = maskedTextAddress;
            UCode.dataAddress = maskedDataAddress;
        }

        if (hleGBI != nullptr) {
            GBIReset resetFunction = resetFromTask ? hleGBI->resetFromTask : hleGBI->resetFromLoad;
            if (resetFunction != nullptr) {
                resetFunction(state);
            }
        }
    }

    void Interpreter::processRDPLists(uint32_t dlStartAdddress, DisplayList *dlStart, DisplayList *dlEnd) {
        state->dlCpuProfiler.start();

        // Update the state with the current display list address.
        state->displayListAddress = dlStartAdddress;
        state->displayListCounter++;

        // Check RDRAM if required.
        state->checkRDRAM();

        GBI *rdpGBI = state->rdp->gbi;
        constexpr unsigned int opCodeMask = 0x3F;

        // Run the command interpreter.
        assert(rdpGBI != nullptr);
        DisplayList *dl = dlStart;
        uint8_t opCode;
        GBIFunction func;
        uint32_t cmdLength;
        size_t pendingCommandRemainingBytes = state->rdp->pendingCommandRemainingBytes;

        if (dlStart >= dlEnd) {
            state->dlCpuProfiler.end();
            return;
        }

        if (pendingCommandRemainingBytes != 0) {
            // Copy the remaining command bytes from the current displaylist
            uint32_t toCopy = (uint32_t)std::min(pendingCommandRemainingBytes, (uintptr_t)dlEnd - (uintptr_t)dl);
            memcpy(state->rdp->pendingCommandBuffer.data() + state->rdp->pendingCommandCurrentBytes, dl, toCopy);

            // Modify start to skip the copied bytes
            dl = (DisplayList *)(toCopy + (uintptr_t)dl);

            // Check if we've copied all of the bytes of the command into the buffer
            if (pendingCommandRemainingBytes == toCopy) {
                // All bytes have been copied, so run the completed command
                DisplayList *pendingCommand = (DisplayList *)state->rdp->pendingCommandBuffer.data();
                opCode = (pendingCommand->w0 >> 24) & opCodeMask;
                func = rdpGBI->map[opCode];

                if (func != nullptr) {
                    func(state, &pendingCommand);
                }
                else {
                    RT64_LOG_PRINTF("DL Parser ran into an unknown RDP opCode: %u / 0x%X", opCode, opCode);
                }

                state->rdp->pendingCommandCurrentBytes = 0;
                state->rdp->pendingCommandRemainingBytes = 0;
            }
            // Not all of the bytes were copied, so adjust RDP state accordingly and exit.
            else {
                state->rdp->pendingCommandCurrentBytes += toCopy;
                state->rdp->pendingCommandRemainingBytes -= toCopy;
                state->dlCpuProfiler.end();
                return;
            }
        }

        // Create a dummy pointer and pass that, since displaylist pointer incrementing is handled differently in LLE.
        DisplayList *dummy;
        // [IJIM walk438] same per-walk dispatch bound as
        // processDisplayLists (class census: 2 interpreter loops).
        static const uint64_t ijimRdpDispatchCap = []() {
            const char *e = std::getenv("IJIM_WALK_DISPATCH_CAP");
            return e ? uint64_t(strtoull(e, nullptr, 10)) : 5000000ull;
        }();
        uint64_t ijimRdpDispatches = 0;
        while ((dl != nullptr) && ((dlEnd == nullptr) || (dl < dlEnd))) {
            if (ijimRdpDispatchCap && ++ijimRdpDispatches > ijimRdpDispatchCap) {
                std::fprintf(stderr, "[walkbound] TRIP-RDP walk=%llu dispatches=%llu dl=%p\n",
                             (unsigned long long)state->displayListCounter,
                             (unsigned long long)ijimRdpDispatches, (void *)dl);
                fflush(stderr);
                break;
            }
            opCode = (dl->w0 >> 24) & opCodeMask;

            if ((extendedOpCode != 0) && (opCode == extendedOpCode)) {
                dummy = dl;
                extendedFunction(state, &dl);
                cmdLength = 1;
            }
            else {
                func = rdpGBI->map[opCode];
                cmdLength = state->rdp->commandWordLengths[opCode];

#       ifdef DUMP_DISPLAY_LISTS
                RT64_LOG_PRINTF("0x%08X 0x%08X", dl->w0, dl->w1);
#       endif

                // Check if this command is unfinished and store the partial contents if so.
                if (dl + cmdLength > dlEnd) {
                    uint32_t toCopy = (uint32_t)((uintptr_t)dlEnd - (uintptr_t)dl);
                    memcpy(state->rdp->pendingCommandBuffer.data(), dl, toCopy);
                    state->rdp->pendingCommandCurrentBytes = toCopy;
                    state->rdp->pendingCommandRemainingBytes = cmdLength * sizeof(DisplayList) - toCopy;
                    break;
                }

                if (func != nullptr) {
                    dummy = dl;
                    func(state, &dummy);
                }
                else {
                    RT64_LOG_PRINTF("DL Parser ran into an unknown RDP opCode: %u / 0x%X", opCode, opCode);
                }
            }

            if (dl != nullptr) {
                dl += cmdLength;
            }
        }

        state->dlCpuProfiler.end();
    }

    void Interpreter::processDisplayLists(uint32_t dlStartAdddress, DisplayList *dlStart, DisplayList *dlEnd) {
        assert(hleGBI != nullptr);

        // [IJIM fbResize] Serialize against State::updateScreen (see
        // State::ijimStateMutex): pc_port's capture thread drives
        // updateScreen concurrently with door-thread interpretation.
        std::scoped_lock ijimStateLock(state->ijimStateMutex);

        state->dlCpuProfiler.start();

        // Update the state with the current display list address.
        state->displayListAddress = dlStartAdddress;
        state->displayListCounter++;

        // Check RDRAM if required.
        state->checkRDRAM();

        // [IJIM walk438] Per-walk work bound. A sealed span whose live
        // guest-memory contents mutate under the interpreter (chunk
        // arena recycled by the guest while the door walks it) can
        // form a 06/07 jump cycle: the interpreter then creates
        // framebuffer pairs forever without reaching a FULLSYNC
        // (measured: one workload accumulating fbPairCount=131073,
        // door worker never returning from the walk, queue
        // backpressure, eventual device loss). The fallthrough
        // span-end bound below exempts jumps, so cycles are unbounded.
        // Bound total dispatches and accumulated fb pairs per walk;
        // on trip, flush the pending workload (mirrors the E9 handler
        // GBI_RDP::fullSync -> State::fullSync) and return. Host
        // render only: the guest never waits on a walk. Legitimate
        // walks measure <=663 pairs / <1M dispatches; caps sit >10x
        // above. Env IJIM_WALK_DISPATCH_CAP / IJIM_WALK_PAIR_CAP
        // (0 = off) for A/B.
        static const uint64_t ijimWalkDispatchCap = []() {
            const char *e = std::getenv("IJIM_WALK_DISPATCH_CAP");
            return e ? uint64_t(strtoull(e, nullptr, 10)) : 5000000ull;
        }();
        static const uint32_t ijimWalkPairCap = []() {
            const char *e = std::getenv("IJIM_WALK_PAIR_CAP");
            return e ? uint32_t(strtoul(e, nullptr, 10)) : 8192u;
        }();
        uint64_t ijimDispatches = 0;
        bool ijimWalkTripped = false;

        // Run the command interpreter.
        DisplayList *dl = dlStart;
        DisplayList *prevDl = nullptr;
        uint8_t opCode;
        GBIFunction func;
        const bool isNaboo = (hleGBI->ucode == GBIUCode::F5NABOO);
        const bool isRogue = (hleGBI->ucode == GBIUCode::F5ROGUE);
        if (isNaboo && dl != nullptr) {
            GBI_F5NABOO::beginTask(state, dlStartAdddress, &dl, dlEnd);
        } else if (isRogue && dl != nullptr && dlEnd == nullptr) {
            GBI_F5ROGUE::beginTask(state, dlStartAdddress, &dl);
        }
        while (dl != nullptr) {
            if (isNaboo) {
                if (GBI_F5NABOO::checkChunkBoundary(state, &dl, dlEnd != nullptr)) {
                    if (dl == nullptr) break;
                }
            } else if (isRogue && dlEnd == nullptr) {
                if (GBI_F5ROGUE::checkChunkBoundary(state, &dl)) {
                    if (dl == nullptr) break;
                }
            }
            if (ijimWalkDispatchCap && ++ijimDispatches > ijimWalkDispatchCap) {
                ijimWalkTripped = true;
                break;
            }
            if (ijimWalkPairCap && (ijimDispatches & 1023ull) == 0) {
                uint32_t ijimPairs = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].fbPairCount;
                if (ijimPairs > ijimWalkPairCap) {
                    ijimWalkTripped = true;
                    break;
                }
            }
            // [IJIM titleRaster] Fallthrough span-end bound: stop only
            // when execution arrived by falling through from the
            // previous pair (dl within a few pairs ahead of prevDl)
            // past dlEnd. Jumps (06/07/ENDDL-pop/yield) land far away
            // and are exempt -- their sub-DLs live outside the span.
            // Without this, Naboo continue-on-empty-ENDDL walks run
            // off the submitted span into the heap forever (measured:
            // 814M dispatches in one walk).
            if ((dlEnd != nullptr) && (prevDl != nullptr) &&
                (dl > prevDl) && (dl <= prevDl + 8) && (dl >= dlEnd)) {
                break;
            }
            prevDl = dl;
            opCode = (dl->w0 >> 24);
            // [IJIM patternStomp diagnostics, env-gated default off]
            // IJIM_NABOO_SKIP_OPS="01,bc,e4" -- do not dispatch these
            // opcodes (bisect which Naboo op family writes/corrupts);
            // IJIM_OPCENSUS=1 -- executed-opcode census every 100 walks.
            {
                static uint8_t skipOps[256] = {};
                static bool skipInit = false;
                static uint64_t opCensus[256] = {};
                static const bool censusOn = (std::getenv("IJIM_OPCENSUS") != nullptr && std::getenv("IJIM_OPCENSUS")[0] == '1');
                if (!skipInit) {
                    skipInit = true;
                    if (const char *se = std::getenv("IJIM_NABOO_SKIP_OPS")) {
                        char buf[256]; std::snprintf(buf, sizeof(buf), "%s", se);
                        for (char *tok = std::strtok(buf, ","); tok; tok = std::strtok(nullptr, ",")) {
                            unsigned v = (unsigned)std::strtoul(tok, nullptr, 16);
                            if (v < 256) skipOps[v] = 1;
                        }
                        std::fprintf(stderr, "[naboo-bisect] skip-ops armed (hex list parsed)\n");
                    }
                }
                if (censusOn) {
                    opCensus[opCode]++;
                    if (state->displayListCounter % 100 == 0 && (opCode == 0xB8)) {
                        std::fprintf(stderr, "[opcensus] walks=%u:", (unsigned)state->displayListCounter);
                        for (int o = 0; o < 256; o++) if (opCensus[o]) std::fprintf(stderr, " %02x:%llu", o, (unsigned long long)opCensus[o]);
                        std::fprintf(stderr, "\n");
                    }
                }
                if (skipOps[opCode]) {
                    dl++;
                    continue;
                }
            }

            if ((extendedOpCode != 0) && (opCode == extendedOpCode)) {
                extendedFunction(state, &dl);
            }
            else {
                func = hleGBI->map[opCode];

#       ifdef DUMP_DISPLAY_LISTS
                RT64_LOG_PRINTF("0x%08X 0x%08X", dl->w0, dl->w1);
#       endif

                if (func != nullptr) {
                    func(state, &dl);
                }
                else {
                    RT64_LOG_PRINTF("DL Parser ran into an unknown opCode (GBI %u): %u / 0x%X", uint32_t(hleGBI->ucode), opCode, opCode);
                }
            }

            if (dl != nullptr) {
                dl++;
            }
        }

        if (ijimWalkTripped) {
            uint32_t ijimPairs = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].fbPairCount;
            std::fprintf(stderr, "[walkbound] TRIP walk=%llu dispatches=%llu fbPairs=%u dl=%p caps(dispatch=%llu pair=%u)\n",
                         (unsigned long long)state->displayListCounter,
                         (unsigned long long)ijimDispatches, ijimPairs,
                         (void *)dl,
                         (unsigned long long)ijimWalkDispatchCap, ijimWalkPairCap);
            fflush(stderr);
            state->fullSync();
            // [walk438] Recovery: an aborted walk leaves stale entries
            // on the return-address stack (and Naboo pendingCall);
            // subsequent walks pop them at ENDDL and jump into the
            // arena cycle again (measured: every later walk trips).
            // Drain the stack and run the GBI reset so the next walk
            // starts from clean interpreter state.
            while (state->popReturnAddress() != nullptr) {
            }
            if (hleGBI && hleGBI->resetFromTask) {
                hleGBI->resetFromTask(state);
            }
        }

        state->dlCpuProfiler.end();
    }
};
