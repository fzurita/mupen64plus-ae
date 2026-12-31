//
// RT64
//

#include <cmath>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

#include "rt64_timer.h"

namespace RT64 {
    // Timer

    void Timer::initialize() {
    }

    Timestamp Timer::current() {
        return std::chrono::high_resolution_clock::now();
    }

    int64_t Timer::deltaMicroseconds(const Timestamp t1, const Timestamp t2) {
        return std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
    }

    void Timer::preciseSleepUntil(const Timestamp endTime) {
        auto startTime = std::chrono::high_resolution_clock::now();
        int64_t remainingNanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - startTime).count();
        if (remainingNanoseconds <= 0) {
            return;
        }
#ifdef _WIN32
        // On Windows, std::this_thread::sleep_for(100us) rounds up to the
        // default 15.625 ms system timer tick when timeBeginPeriod(1) is not
        // active, blowing past 120+ FPS present intervals and triggering
        // skipPresent / frameReduction stutters. Use a high-resolution
        // waitable timer with a sub-0.5 ms YieldProcessor() finish instead.
        struct HiResTimerHandle {
            HANDLE handle = nullptr;
            HiResTimerHandle() {
                handle = CreateWaitableTimerExW(
                    nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
                if (handle == nullptr) {
                    handle = CreateWaitableTimerW(nullptr, TRUE, nullptr);
                }
            }
            ~HiResTimerHandle() {
                if (handle != nullptr) {
                    CloseHandle(handle);
                }
            }
        };
        thread_local HiResTimerHandle tlTimer;
        if (tlTimer.handle != nullptr) {
            for (;;) {
                auto now = std::chrono::high_resolution_clock::now();
                int64_t remNs = std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - now).count();
                if (remNs <= 0) {
                    return;
                }
                if (remNs > 600'000) {
                    LARGE_INTEGER due;
                    due.QuadPart = -((remNs - 500'000) / 100);
                    if (due.QuadPart < 0 &&
                        SetWaitableTimer(tlTimer.handle, &due, 0, nullptr, nullptr, FALSE)) {
                        WaitForSingleObject(tlTimer.handle, INFINITE);
                        continue;
                    }
                }
                YieldProcessor();
            }
        }
#endif
        double remainingSeconds = remainingNanoseconds / 1'000'000'000.0;

        // Duration of the fixed sleep, in nanoseconds.
        constexpr int64_t fixedSleepDuration = 100'000;
        // Upper bounds of the fixed sleep. Any durations above this will be ignored when
        // updating the fixed sleep statistics.
        constexpr int64_t fixedSleepUpperBound = 2'000'000;
        // Number of standard deviations to use as the upper bounds for the duration estimate.
        constexpr double estimateStddevCount = 2.0;

        // Statistics to keep track of the actual fixed sleep performance.
        thread_local double fixedSleepEstimate = fixedSleepDuration / 1'000'000'000.0;
        thread_local double mean = fixedSleepDuration / 1'000'000'000.0;
        thread_local double m2 = 0;
        thread_local uint64_t fixedSleepTotalCount = 1;
        
        // If the duration left to sleep is at least twice that of the nanosleep interval, use nanosleeps until the duration is too short for them to fit.
        auto waitStart = std::chrono::high_resolution_clock::now();
        while (remainingSeconds > fixedSleepEstimate) {
            // Perform a fixed sleep and measure the time that actually passed.
            std::this_thread::sleep_for(std::chrono::nanoseconds(fixedSleepDuration));
            auto afterSleep = std::chrono::high_resolution_clock::now();
            double measuredDuration = std::chrono::duration_cast<std::chrono::nanoseconds>(afterSleep - waitStart).count() / 1'000'000'000.0;

            // Adjust the remaining time based on the real duration of the fixed sleep.
            remainingSeconds -= measuredDuration;

            // Update the fixed sleep statistics if the sleep was within the expected bounds.
            if (measuredDuration < fixedSleepUpperBound / 1'000'000'000.0) {
                fixedSleepTotalCount++;

                double delta = measuredDuration - mean;
                mean += delta / fixedSleepTotalCount;
                m2 += delta * (measuredDuration - mean);
                double stddev = sqrt(m2 / (fixedSleepTotalCount - 1));
                fixedSleepEstimate = mean + estimateStddevCount * stddev;
            }

            waitStart = afterSleep;
        }

        // Spin until the end time is reached.
        while (std::chrono::high_resolution_clock::now() < endTime);
    }
};
