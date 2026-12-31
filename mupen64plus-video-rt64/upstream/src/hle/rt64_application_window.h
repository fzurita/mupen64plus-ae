//
// RT64
//

#pragma once

#include "common/rt64_common.h"
#include "common/rt64_plume.h"
#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include "apple/rt64_apple.h"
#include "plume_apple.h"
#endif

#if !defined(__ANDROID__)
#include <SDL3/SDL.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_system.h>
#include <SDL3/SDL_video.h>
#endif

// Remove macros defined by x11 from a header included by SDL_syswm.h.
#undef None
#undef Status
#undef LockMask
#undef ControlMask
#undef Success
#undef Always

namespace RT64 {
    struct ApplicationWindow {
        static ApplicationWindow *HookedApplicationWindow;

        struct Listener {
            virtual bool usesWindowMessageFilter() = 0;

            // Return true if the listener should accept and handle the message.
            // Return false otherwise for the default message handler to take over.
#       if !defined(__ANDROID__)
            virtual bool sdlEventFilter(SDL_Event *event) = 0;
#       endif

#       ifdef _WIN32
            virtual bool windowMessageFilter(unsigned int message, WPARAM wParam, LPARAM lParam) = 0;
#       endif
        };

        RenderWindow windowHandle = {};
#if defined(__APPLE__)
        std::unique_ptr<CocoaWindow> windowWrapper;
#endif
        Listener *listener;
        uint32_t refreshRate = 0;
        bool fullScreen = false;
        bool lastMaximizedState = false;
        int32_t windowLeft = INT32_MAX;
        int32_t windowTop = INT32_MAX;
#   if !defined(__ANDROID__)
        SDL_Window *sdlWindow = nullptr;
        SDL_EventFilter sdlEventFilterStored = nullptr;
        void *sdlEventFilterUserdata = nullptr;
        bool sdlEventFilterInstalled = false;
#   endif

#   ifdef _WIN32
        HHOOK windowHook = nullptr;
        HMENU windowMenu = nullptr;
        RECT lastWindowRect = {};
#   endif

        ApplicationWindow();
        ~ApplicationWindow();
        void setup(RenderWindow window, Listener *listener, uint32_t threadId);
        void setup(const char *windowTitle, Listener *listener);
        void setFullScreen(bool newFullScreen);
        void makeResizable();
        void detectRefreshRate();
        uint32_t getRefreshRate() const;
        bool detectWindowMoved();
        void sdlCheckFilterInstallation();
#   if !defined(__ANDROID__)
        static bool sdlEventFilter(void *userdata, SDL_Event *event);
#   endif

#   ifdef _WIN32
        void windowMessage(UINT message, WPARAM wParam, LPARAM lParam);
        static LRESULT windowHookCallback(int nCode, WPARAM wParam, LPARAM lParam);
#   endif
    };
};
