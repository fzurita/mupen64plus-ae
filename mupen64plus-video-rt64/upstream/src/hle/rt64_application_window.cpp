//
// RT64
//

#include "rt64_application_window.h"

#include <cassert>
#include <stdio.h>
#if !defined(__ANDROID__)
/* [IJIM pcWinDeploy mingw-xbuild] SDL3 headers live under SDL3/. */
#include <SDL3/SDL.h>
#endif

#if defined(_WIN32)
#   include <windows.h>
#   include <shellscalingapi.h>
#elif defined(__linux__) && !defined(__ANDROID__)
#   define Status int
#   if !defined(RT64_SDL_WINDOW_VULKAN)
#      include <X11/extensions/Xrandr.h>
#   endif
#elif defined(__APPLE__)
#   include "rt64_application.h"
#   include "apple/rt64_apple.h"
#endif

#include "common/rt64_common.h"

namespace RT64 {
    // ApplicationWindow

    ApplicationWindow *ApplicationWindow::HookedApplicationWindow = nullptr;

    ApplicationWindow::ApplicationWindow() {
        // Empty.
    }

    ApplicationWindow::~ApplicationWindow() {
        if (HookedApplicationWindow == this) {
            HookedApplicationWindow = nullptr;
        }

#   ifdef _WIN32
        if (windowHook != nullptr) {
            UnhookWindowsHookEx(windowHook);
        }
#   endif
    }

    void ApplicationWindow::setup(RenderWindow window, Listener *listener, uint32_t threadId) {
        assert(listener != nullptr);

        this->listener = listener;

        windowHandle = window;

#   if defined(RT64_SDL_WINDOW_VULKAN)
        sdlWindow = window;
#   endif

#   if defined(__APPLE__)
        windowWrapper = std::make_unique<CocoaWindow>(window.window);
#   endif

#   if !defined(__ANDROID__)
        if (listener->usesWindowMessageFilter()) {
            if ((sdlWindow == nullptr) && SDL_WasInit(SDL_INIT_VIDEO)) {
                // We'd normally install the event filter here, but Mupen does not set its own event filter
                // until much later. Instead, we delegate this to the first time a screen update is sent.
                // FIXME: We attempt to get the first window created by SDL2. This can be improved later
                // by actually passing the SDL_Window handle through as a parameter.
                sdlWindow = SDL_GetWindowFromID(1);
            }

            if (sdlWindow == nullptr) {
#           ifdef _WIN32
                assert(HookedApplicationWindow == nullptr);
                assert(threadId != 0);
                windowHook = SetWindowsHookEx(WH_GETMESSAGE, &windowHookCallback, NULL, threadId);
                HookedApplicationWindow = this;
#           endif
            }
        }
#   else
        (void)threadId;
        fullScreen = true;
        refreshRate = (window.displayRefreshRate > 0) ? window.displayRefreshRate : 60;
#   endif
    }

    void ApplicationWindow::setup(const char *windowTitle, Listener *listener) {
#   if defined(__ANDROID__)
        (void)windowTitle;
        this->listener = listener;
        fullScreen = true;
        refreshRate = 60;
        return;
#   else
        assert(windowTitle != nullptr);

        // Find the right window dimension and placement.
        const int Width = 1280;
        const int Height = 720;
        struct {
            uint32_t left, top, width, height;
        } bounds{};

#   if defined(_WIN32)
        SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE);

        RECT rect;
        UINT dwStyle = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
        rect.left = (GetSystemMetrics(SM_CXSCREEN) - Width) / 2;
        rect.top = (GetSystemMetrics(SM_CYSCREEN) - Height) / 2;
        rect.right = rect.left + Width;
        rect.bottom = rect.top + Height;
        AdjustWindowRectEx(&rect, dwStyle, 0, 0);
        bounds.left = rect.left;
        bounds.top = rect.top;
        bounds.width = rect.right - rect.left;
        bounds.height = rect.bottom - rect.top;
#   elif defined(__ANDROID__)
        static_assert(false && "Android unimplemented");
#   elif defined(__linux__) || defined(__APPLE__)
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
            printf("Failed to init SDL3 video: %s\n", SDL_GetError());
            assert(false && "Failed to init SDL3 video");
            return;
        }
        const SDL_DisplayMode *dm = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
        if (dm == nullptr) {
            printf("Failed to get SDL3 desktop display mode: %s\n", SDL_GetError());
            assert(false && "Failed to get SDL3 desktop display mode");
            return;
        }
        bounds.left = (dm->w - Width) / 2;
        bounds.top = (dm->h - Height) / 2;
        bounds.width = Width;
        bounds.height = Height;
#   else
        static_assert(false && "Unimplemented");
#   endif
        uint32_t createFlags = SDL_WINDOW_RESIZABLE;
#   if defined(__APPLE__)
        createFlags |= SDL_WINDOW_METAL;
#   endif

        // Create window.
        uint32_t flags = SDL_WINDOW_RESIZABLE;
        # if defined(__APPLE__)
        flags |= SDL_WINDOW_METAL;
        # elif defined(RT64_SDL_WINDOW_VULKAN)
        flags |= SDL_WINDOW_VULKAN;
        #endif
        sdlWindow = SDL_CreateWindow(windowTitle, (int)bounds.width, (int)bounds.height, flags);
        assert((sdlWindow != nullptr) && "Failed to open window with SDL");
        SDL_SetWindowPosition(sdlWindow, (int)bounds.left, (int)bounds.top);

        // Get native window handles from the window. [IJIM SDL3 port:
        // SDL_GetWindowWMInfo removed in SDL3; Vulkan path needs only the
        // SDL_Window*, X11 path reads window properties.]
#   if defined(_WIN32)
        windowHandle = (HWND)SDL_GetPointerProperty(SDL_GetWindowProperties(sdlWindow), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
#   elif defined(RT64_SDL_WINDOW_VULKAN)
        windowHandle = sdlWindow;
#   elif defined(__ANDROID__)
        static_assert(false && "Android unimplemented");
#   elif defined(__linux__)
        windowHandle.display = (Display *)SDL_GetPointerProperty(SDL_GetWindowProperties(sdlWindow), SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
        windowHandle.window = (Window)SDL_GetNumberProperty(SDL_GetWindowProperties(sdlWindow), SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0);
#   elif defined(__APPLE__)
        windowHandle.window = sdlWindow;
        SDL_MetalView view = SDL_Metal_CreateView(sdlWindow);
        windowHandle.view = SDL_Metal_GetLayer(view);
#   else
        static_assert(false && "Unimplemented");
#   endif

#   ifdef _WIN32
        setup(windowHandle, listener, GetCurrentThreadId());
#   elif defined(__APPLE__)
        uint64_t tid;
        pthread_threadid_np(nullptr, &tid);
        setup(windowHandle, listener, tid);
#   else
        setup(windowHandle, listener, pthread_self());
#   endif
#   endif
    }

    void ApplicationWindow::setFullScreen(bool newFullScreen) {
        if (newFullScreen == fullScreen) {
            return;
        }

#   ifdef _WIN32
        if (newFullScreen) {
            // Save if window is maximized or not
            WINDOWPLACEMENT windowPlacement;
            windowPlacement.length = sizeof(WINDOWPLACEMENT);
            GetWindowPlacement(windowHandle, &windowPlacement);
            lastMaximizedState = windowPlacement.showCmd == SW_SHOWMAXIMIZED;

            // Save window position and size if the window is not maximized
            GetWindowRect(windowHandle, &lastWindowRect);

            // Get in which monitor the window is
            HMONITOR hmonitor = MonitorFromWindow(windowHandle, MONITOR_DEFAULTTONEAREST);

            // Get info from that monitor
            MONITORINFOEX monitorInfo;
            monitorInfo.cbSize = sizeof(MONITORINFOEX);
            GetMonitorInfo(hmonitor, &monitorInfo);
            RECT r = monitorInfo.rcMonitor;

            // Set borderless full screen to that monitor
            LONG_PTR lStyle = GetWindowLongPtr(windowHandle, GWL_STYLE);
            lStyle = (lStyle | WS_VISIBLE | WS_POPUP) & ~WS_OVERLAPPEDWINDOW;
            SetWindowLongPtr(windowHandle, GWL_STYLE, lStyle);
            SetWindowPos(windowHandle, HWND_TOP, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED);
            if (windowMenu != nullptr) {
                SetMenu(windowHandle, nullptr);
            }
        }
        else {
            // Set in window mode with the last saved position and size.
            LONG_PTR lStyle = GetWindowLongPtr(windowHandle, GWL_STYLE);
            lStyle = (lStyle | WS_VISIBLE | WS_OVERLAPPEDWINDOW) & ~WS_POPUP;
            SetWindowLongPtr(windowHandle, GWL_STYLE, lStyle);

            if (lastMaximizedState) {
                SetWindowPos(windowHandle, NULL, 0, 0, 0, 0, SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE);
                ShowWindow(windowHandle, SW_MAXIMIZE);
            }
            else {
                const RECT &r = lastWindowRect;
                SetWindowPos(windowHandle, NULL, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED);
                ShowWindow(windowHandle, SW_RESTORE);
            }

            if (windowMenu != nullptr) {
                SetMenu(windowHandle, windowMenu);
            }
        }

        fullScreen = newFullScreen;
#   elif defined(__APPLE__)
        windowWrapper->toggleFullscreen();
#   elif defined(RT64_SDL_WINDOW_VULKAN)
        SDL_SetWindowFullscreen(windowHandle, newFullScreen);
        fullScreen = newFullScreen;
#   endif
    }

    void ApplicationWindow::makeResizable() {
#   ifdef _WIN32
        LONG_PTR lStyle = GetWindowLongPtr(windowHandle, GWL_STYLE);
        windowMenu = GetMenu(windowHandle);
        lStyle |= WS_THICKFRAME | WS_MAXIMIZEBOX;
        SetWindowLongPtr(windowHandle, GWL_STYLE, lStyle);
#   endif
    }

    void ApplicationWindow::detectRefreshRate() {
#   if defined(_WIN32)
        HMONITOR monitor = MonitorFromWindow(windowHandle, MONITOR_DEFAULTTONEAREST);
        MONITORINFOEX info = {};
        info.cbSize = sizeof(info);
        if (!GetMonitorInfo(monitor, &info)) {
            fprintf(stderr, "GetMonitorInfo failed.\n");
            return;
        }

        DEVMODE displayMode = {};
        displayMode.dmSize = sizeof(DEVMODE);
        if (!EnumDisplaySettings(info.szDevice, ENUM_CURRENT_SETTINGS, &displayMode)) {
            fprintf(stderr, "EnumDisplaySettings failed.\n");
            return;
        }

        if (displayMode.dmDisplayFlags & DM_INTERLACED) {
            // Interlaced modes report the refresh rate as half of what the actual refresh rate is.
            refreshRate = displayMode.dmDisplayFrequency * 2;
        }
        else {
            refreshRate = displayMode.dmDisplayFrequency;
        }

        // FIXME: This function truncates refresh rates that'd otherwise round to the correct rate in most cases.
        // This hack will fix most common cases where refresh rates divisble by 10 are truncated to the wrong value.
        // This can be removed when a more accurate way to query the refresh rate of the monitor is found.
        if ((refreshRate % 10) == 9) {
            refreshRate++;
        }
#   elif defined(RT64_SDL_WINDOW_VULKAN)
        SDL_DisplayID displayID = SDL_GetDisplayForWindow(windowHandle);
        if (displayID == 0) {
            fprintf(stderr, "SDL_GetDisplayForWindow failed. Error: %s.\n", SDL_GetError());
            return;
        }

        const SDL_DisplayMode *displayMode = SDL_GetCurrentDisplayMode(displayID);
        if (displayMode == nullptr) {
            fprintf(stderr, "SDL_GetCurrentDisplayMode failed. Error: %s.\n", SDL_GetError());
            return;
        }

        refreshRate = (uint32_t)displayMode->refresh_rate;
#   elif defined(__ANDROID__)
        refreshRate = (windowHandle.displayRefreshRate > 0) ? windowHandle.displayRefreshRate : 60;
#   elif defined(__linux__)
        // Sourced from: https://stackoverflow.com/a/66865623
        XRRScreenResources *screenResources = XRRGetScreenResources(windowHandle.display, windowHandle.window);
        if (screenResources == nullptr) {
            fprintf(stderr, "XRRGetScreenResources failed.\n");
            return;
        }

        RRMode activeModeID = 0;
        for (int i = 0; i < screenResources->ncrtc; ++i) {
            XRRCrtcInfo *crtcInfo = XRRGetCrtcInfo(windowHandle.display, screenResources, screenResources->crtcs[i]);
            if (crtcInfo != nullptr) {
                if (crtcInfo->mode != 0L) {
                    activeModeID = crtcInfo->mode;
                }

                XRRFreeCrtcInfo(crtcInfo);
            }
        }

        if (activeModeID == 0L) {
            fprintf(stderr, "Unable to find active mode through XRRGetScreenResources and XRRGetCrtcInfo.\n");
            XRRFreeScreenResources(screenResources);
            return;
        }

        for (int i = 0; i < screenResources->nmode; ++i) {
            XRRModeInfo modeInfo = screenResources->modes[i];
            if (modeInfo.id == activeModeID) {
                refreshRate = std::lround(modeInfo.dotClock / double(modeInfo.hTotal * modeInfo.vTotal));
                break;
            }
        }

        XRRFreeScreenResources(screenResources);
#   elif defined(__APPLE__)
        refreshRate = windowWrapper->getRefreshRate();
#   endif
    }

    uint32_t ApplicationWindow::getRefreshRate() const {
        return refreshRate;
    }

    bool ApplicationWindow::detectWindowMoved() {
        int32_t newWindowLeft = INT32_MAX;
        int32_t newWindowTop = INT32_MAX;

#   if defined(_WIN64)
        RECT rect;
        GetWindowRect(windowHandle, &rect);
        newWindowLeft = rect.left;
        newWindowTop = rect.top;
#   elif defined(RT64_SDL_WINDOW_VULKAN)
        SDL_GetWindowPosition(windowHandle, &newWindowLeft, &newWindowTop);
#   elif defined(__ANDROID__)
        return false;
#   elif defined(__linux__)
        XWindowAttributes attributes;
        XGetWindowAttributes(windowHandle.display, windowHandle.window, &attributes);
        newWindowLeft = attributes.x;
        newWindowTop = attributes.y;
#   elif defined(__APPLE__)
        CocoaWindowAttributes attributes;
        windowWrapper->getWindowAttributes(&attributes);
        newWindowLeft = attributes.x;
        newWindowTop = attributes.y;
#   endif

        if ((windowLeft != newWindowLeft) || (windowTop != newWindowTop)) {
            windowLeft = newWindowLeft;
            windowTop = newWindowTop;
            return true;
        }
        else {
            return false;
        }
    }

#ifdef _WIN32
    void ApplicationWindow::windowMessage(UINT message, WPARAM wParam, LPARAM lParam) {
        if (listener->windowMessageFilter(message, wParam, lParam)) {
            return;
        }

        switch (message) {
        case WM_CLOSE:
            PostQuitMessage(0);
            break;
        };
    }

    LRESULT CALLBACK ApplicationWindow::windowHookCallback(int nCode, WPARAM wParam, LPARAM lParam) {
        if ((nCode >= 0) && (wParam == PM_REMOVE)) {
            const MSG &msg = *reinterpret_cast<MSG *>(lParam);
            HookedApplicationWindow->windowMessage(msg.message, msg.wParam, msg.lParam);
        }

        return CallNextHookEx(NULL, nCode, wParam, lParam);
    }
#endif

    void ApplicationWindow::sdlCheckFilterInstallation() {
#   if !defined(__ANDROID__)
        if (listener->usesWindowMessageFilter() && !sdlEventFilterInstalled && (sdlWindow != nullptr)) {
            if (!SDL_GetEventFilter(&sdlEventFilterStored, &sdlEventFilterUserdata)) {
                sdlEventFilterStored = nullptr;
                sdlEventFilterUserdata = nullptr;
            }

            SDL_SetEventFilter(&ApplicationWindow::sdlEventFilter, this);
            sdlEventFilterInstalled = true;
        }
#   endif
    }

#   if !defined(__ANDROID__)
    bool ApplicationWindow::sdlEventFilter(void *userdata, SDL_Event *event) {
        // Run it through the listener's event filter. If it's processed by the listener, the event should be filtered.
        // [IJIM SDL3 port] SDL3 filter: true = permit into queue, false = drop (same polarity as SDL2 1/0).
        ApplicationWindow *appWindow = reinterpret_cast<ApplicationWindow *>(userdata);
        if (appWindow->listener->sdlEventFilter(event)) {
            return false;
        }

        // Pass to the event filter that was stored if it exists. Let the original filter determine the result.
        if (appWindow->sdlEventFilterStored != nullptr) {
            return appWindow->sdlEventFilterStored(appWindow->sdlEventFilterUserdata, event);
        }
        // The event should not be filtered.
        else {
            return true;
        }
    }
#   endif
};
