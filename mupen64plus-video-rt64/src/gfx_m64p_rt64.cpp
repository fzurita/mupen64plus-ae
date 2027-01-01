//
// Mupen64Plus v2.2 Video Plugin Wrapper for RT64 (Vulkan-only, Mobile-friendly)
//

#define M64P_PLUGIN_PROTOTYPES 1

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>

#if defined(__ANDROID__)
#include <android/log.h>
#define RT64_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "M64P-RT64", __VA_ARGS__)
#define RT64_LOGW(...) __android_log_print(ANDROID_LOG_WARN,  "M64P-RT64", __VA_ARGS__)
#define RT64_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "M64P-RT64", __VA_ARGS__)
#else
#define RT64_LOGI(...) fprintf(stdout, __VA_ARGS__)
#define RT64_LOGW(...) fprintf(stderr, __VA_ARGS__)
#define RT64_LOGE(...) fprintf(stderr, __VA_ARGS__)
#endif

#include "m64p_common.h"
#include "m64p_config.h"
#include "m64p_plugin.h"
#include "m64p_types.h"
#include "m64p_vidext.h"

#include "hle/rt64_application.h"
#include "xxHash/xxh3.h"

namespace {
    constexpr int PLUGIN_VERSION = 0x010000;
    constexpr int VIDEO_PLUGIN_API_VERSION = 0x020200;
    constexpr uint32_t DP_STATUS_XBUS_DMA = 0x0001;
    constexpr uint32_t TASK_UCODE = 0xFD0;
    constexpr uint32_t TASK_UCODE_DATA = 0xFD8;
    constexpr uint32_t TASK_DATA_PTR = 0xFF0;

    // Config keys in [Video-RT64]
    constexpr const char *SECTION_VIDEO_RT64 = "Video-RT64";
    constexpr const char *KEY_SCREEN_WIDTH = "ScreenWidth";
    constexpr const char *KEY_SCREEN_HEIGHT = "ScreenHeight";
    constexpr const char *KEY_FULLSCREEN = "Fullscreen";
    constexpr const char *KEY_RESOLUTION_MODE = "ResolutionMode";
    constexpr const char *KEY_RESOLUTION_SCALE = "ResolutionScale";
    constexpr const char *KEY_ASPECT_RATIO = "AspectRatio";
    constexpr const char *KEY_ANTIALIASING = "Antialiasing";
    constexpr const char *KEY_FILTERING = "Filtering";
    constexpr const char *KEY_DISPLAY_BUFFERING = "DisplayBuffering";
    constexpr const char *KEY_INTERNAL_COLOR_FORMAT = "InternalColorFormat";
    constexpr const char *KEY_THREE_POINT_FILTERING = "ThreePointFiltering";
    constexpr const char *KEY_UPSCALE_2D = "Upscale2D";
    constexpr const char *KEY_REMOVE_BLACK_BORDERS = "RemoveBlackBorders";
    constexpr const char *KEY_REFRESH_RATE = "RefreshRate";
    constexpr const char *KEY_REFRESH_RATE_TARGET = "RefreshRateTarget";
    constexpr const char *KEY_DISPLAY_REFRESH_RATE = "DisplayRefreshRate";
    constexpr const char *KEY_PRESENT_FIT = "PresentFit";
    constexpr const char *KEY_DEINTERLACE = "Deinterlace";

    // Core function pointers resolved from CoreLibHandle
    m64p_dynlib_handle g_coreLibHandle = nullptr;
    void (*g_debugCallback)(void *, int, const char *) = nullptr;
    void *g_debugContext = nullptr;
    void (*g_renderCallback)(int) = nullptr;

    ptr_ConfigOpenSection g_configOpenSection = nullptr;
    ptr_ConfigSaveSection g_configSaveSection = nullptr;
    ptr_ConfigSetDefaultInt g_configSetDefaultInt = nullptr;
    ptr_ConfigSetDefaultBool g_configSetDefaultBool = nullptr;
    ptr_ConfigSetDefaultFloat g_configSetDefaultFloat = nullptr;
    ptr_ConfigSetDefaultString g_configSetDefaultString = nullptr;
    ptr_ConfigGetParamInt g_configGetParamInt = nullptr;
    ptr_ConfigGetParamBool g_configGetParamBool = nullptr;
    ptr_ConfigGetParamFloat g_configGetParamFloat = nullptr;
    ptr_ConfigGetParamString g_configGetParamString = nullptr;
    ptr_ConfigGetUserCachePath g_configGetUserCachePath = nullptr;
    ptr_ConfigGetUserDataPath g_configGetUserDataPath = nullptr;

    ptr_VidExt_InitWithRenderMode g_vidExtInitWithRenderMode = nullptr;
    ptr_VidExt_Quit g_vidExtQuit = nullptr;
    ptr_VidExt_SetVideoMode g_vidExtSetVideoMode = nullptr;
    ptr_VidExt_SetCaption g_vidExtSetCaption = nullptr;
    ptr_VidExt_ToggleFullScreen g_vidExtToggleFullScreen = nullptr;
    ptr_VidExt_ResizeWindow g_vidExtResizeWindow = nullptr;
    ptr_VidExt_GL_SwapBuffers g_vidExtGLSwapBuffers = nullptr;
    ptr_VidExt_VK_GetSurface g_vidExtVKGetSurface = nullptr;
    ptr_VidExt_VK_GetInstanceExtensions g_vidExtVKGetInstanceExtensions = nullptr;

    m64p_handle g_configVideoRT64 = nullptr;
    GFX_INFO g_gfx = {};
    bool g_pluginInitialized = false;
    bool g_romOpen = false;
    int g_windowWidth = 640;
    int g_windowHeight = 480;
    std::unique_ptr<RT64::Application> g_app;

    void logMessage(m64p_msg_level level, const char *fmt, ...) {
        char buf[1024];
        va_list args;
        va_start(args, fmt);
        vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);

        if (level == M64MSG_ERROR) {
            RT64_LOGE("%s", buf);
        }
        else if (level == M64MSG_WARNING) {
            RT64_LOGW("%s", buf);
        }
        else {
            RT64_LOGI("%s", buf);
        }

        if (g_debugCallback != nullptr) {
            g_debugCallback(g_debugContext, level, buf);
        }
    }

    int vidExtGetSurfaceAdapter(void **outSurface, void *vkInstance) {
        if (g_vidExtVKGetSurface == nullptr) {
            return static_cast<int>(M64ERR_UNSUPPORTED);
        }
        m64p_error err = g_vidExtVKGetSurface(outSurface, vkInstance);
        return (err == M64ERR_SUCCESS) ? 0 : static_cast<int>(err);
    }

    int vidExtGetInstanceExtensionsAdapter(const char ***outExtensions, uint32_t *outCount) {
        if (g_vidExtVKGetInstanceExtensions == nullptr) {
            return static_cast<int>(M64ERR_UNSUPPORTED);
        }
        m64p_error err = g_vidExtVKGetInstanceExtensions(outExtensions, outCount);
        return (err == M64ERR_SUCCESS) ? 0 : static_cast<int>(err);
    }

    void applyConfigToApplication(RT64::Application &app) {
        auto &u = app.userConfig;
        auto &e = app.enhancementConfig;

        // Always Vulkan-only on mobile plugin; no desktop developer inspector.
        u.graphicsAPI = RT64::UserConfiguration::GraphicsAPI::Vulkan;
        u.developerMode = false;
        u.idleWorkActive = false;
        u.presentWait = RT64::UserConfiguration::PresentWait::Disabled;

        if (g_configVideoRT64 == nullptr || g_configGetParamInt == nullptr || g_configGetParamBool == nullptr) {
            u.validate();
            return;
        }

        int resMode = g_configGetParamInt(g_configVideoRT64, KEY_RESOLUTION_MODE);
        int resScale = g_configGetParamInt(g_configVideoRT64, KEY_RESOLUTION_SCALE);
        int aspectRatio = g_configGetParamInt(g_configVideoRT64, KEY_ASPECT_RATIO);
        int aa = g_configGetParamInt(g_configVideoRT64, KEY_ANTIALIASING);
        int filtering = g_configGetParamInt(g_configVideoRT64, KEY_FILTERING);
        int buffering = g_configGetParamInt(g_configVideoRT64, KEY_DISPLAY_BUFFERING);
        int colorFmt = g_configGetParamInt(g_configVideoRT64, KEY_INTERNAL_COLOR_FORMAT);
        bool threePoint = g_configGetParamBool(g_configVideoRT64, KEY_THREE_POINT_FILTERING) != 0;
        int upscale2d = g_configGetParamInt(g_configVideoRT64, KEY_UPSCALE_2D);
        bool removeBlackBorders = g_configGetParamBool(g_configVideoRT64, KEY_REMOVE_BLACK_BORDERS) != 0;
        int refreshRate = g_configGetParamInt(g_configVideoRT64, KEY_REFRESH_RATE);
        int refreshRateTarget = g_configGetParamInt(g_configVideoRT64, KEY_REFRESH_RATE_TARGET);
        int presentFit = g_configGetParamInt(g_configVideoRT64, KEY_PRESENT_FIT);

        switch (resMode) {
        case 0:
            u.resolution = RT64::UserConfiguration::Resolution::Original;
            break;
        case 2:
            u.resolution = RT64::UserConfiguration::Resolution::Manual;
            break;
        case 1:
        default:
            u.resolution = RT64::UserConfiguration::Resolution::WindowIntegerScale;
            break;
        }

        u.resolutionMultiplier = static_cast<double>(std::clamp(resScale, 1, 4));
        u.downsampleMultiplier = 1;

        switch (aspectRatio) {
        case 1:
            u.aspectRatio = RT64::UserConfiguration::AspectRatio::Expand;
            break;
        case 0:
        default:
            u.aspectRatio = RT64::UserConfiguration::AspectRatio::Original;
            break;
        }

        switch (aa) {
        case 1:
            u.antialiasing = RT64::UserConfiguration::Antialiasing::MSAA2X;
            break;
        case 2:
            u.antialiasing = RT64::UserConfiguration::Antialiasing::MSAA4X;
            break;
        case 0:
        default:
            u.antialiasing = RT64::UserConfiguration::Antialiasing::None;
            break;
        }

        switch (filtering) {
        case 0:
            u.filtering = RT64::UserConfiguration::Filtering::Nearest;
            break;
        case 2:
            u.filtering = RT64::UserConfiguration::Filtering::AntiAliasedPixelScaling;
            break;
        case 1:
        default:
            u.filtering = RT64::UserConfiguration::Filtering::Linear;
            break;
        }

        u.displayBuffering = (buffering == 1)
            ? RT64::UserConfiguration::DisplayBuffering::Triple
            : RT64::UserConfiguration::DisplayBuffering::Double;

        u.internalColorFormat = (colorFmt == 1)
            ? RT64::UserConfiguration::InternalColorFormat::High
            : RT64::UserConfiguration::InternalColorFormat::Standard;

        u.threePointFiltering = threePoint;

        switch (upscale2d) {
        case 0:
            u.upscale2D = RT64::UserConfiguration::Upscale2D::Original;
            break;
        case 2:
            u.upscale2D = RT64::UserConfiguration::Upscale2D::All;
            break;
        case 1:
        default:
            u.upscale2D = RT64::UserConfiguration::Upscale2D::ScaledOnly;
            break;
        }

        switch (refreshRate) {
        case 1:
            u.refreshRate = RT64::UserConfiguration::RefreshRate::Display;
            break;
        case 2:
            u.refreshRate = RT64::UserConfiguration::RefreshRate::Manual;
            u.refreshRateTarget = std::clamp(refreshRateTarget, 30, 240);
            break;
        case 0:
        default:
            u.refreshRate = RT64::UserConfiguration::RefreshRate::Original;
            break;
        }

        e.presentation.removeBlackBorders = removeBlackBorders;
        e.presentation.presentFit = std::clamp(presentFit, 0, 2);

        u.validate();
    }
}

extern "C" {

EXPORT m64p_error CALL PluginStartup(m64p_dynlib_handle CoreLibHandle, void *Context,
                                     void (*DebugCallback)(void *, int, const char *)) {
    if (g_pluginInitialized) {
        return M64ERR_ALREADY_INIT;
    }

    g_debugCallback = DebugCallback;
    g_debugContext = Context;
    g_coreLibHandle = CoreLibHandle;

    g_configOpenSection = reinterpret_cast<ptr_ConfigOpenSection>(dlsym(CoreLibHandle, "ConfigOpenSection"));
    g_configSaveSection = reinterpret_cast<ptr_ConfigSaveSection>(dlsym(CoreLibHandle, "ConfigSaveSection"));
    g_configSetDefaultInt = reinterpret_cast<ptr_ConfigSetDefaultInt>(dlsym(CoreLibHandle, "ConfigSetDefaultInt"));
    g_configSetDefaultBool = reinterpret_cast<ptr_ConfigSetDefaultBool>(dlsym(CoreLibHandle, "ConfigSetDefaultBool"));
    g_configSetDefaultFloat = reinterpret_cast<ptr_ConfigSetDefaultFloat>(dlsym(CoreLibHandle, "ConfigSetDefaultFloat"));
    g_configSetDefaultString = reinterpret_cast<ptr_ConfigSetDefaultString>(dlsym(CoreLibHandle, "ConfigSetDefaultString"));
    g_configGetParamInt = reinterpret_cast<ptr_ConfigGetParamInt>(dlsym(CoreLibHandle, "ConfigGetParamInt"));
    g_configGetParamBool = reinterpret_cast<ptr_ConfigGetParamBool>(dlsym(CoreLibHandle, "ConfigGetParamBool"));
    g_configGetParamFloat = reinterpret_cast<ptr_ConfigGetParamFloat>(dlsym(CoreLibHandle, "ConfigGetParamFloat"));
    g_configGetParamString = reinterpret_cast<ptr_ConfigGetParamString>(dlsym(CoreLibHandle, "ConfigGetParamString"));
    g_configGetUserCachePath = reinterpret_cast<ptr_ConfigGetUserCachePath>(dlsym(CoreLibHandle, "ConfigGetUserCachePath"));
    g_configGetUserDataPath = reinterpret_cast<ptr_ConfigGetUserDataPath>(dlsym(CoreLibHandle, "ConfigGetUserDataPath"));

    g_vidExtInitWithRenderMode = reinterpret_cast<ptr_VidExt_InitWithRenderMode>(dlsym(CoreLibHandle, "VidExt_InitWithRenderMode"));
    g_vidExtQuit = reinterpret_cast<ptr_VidExt_Quit>(dlsym(CoreLibHandle, "VidExt_Quit"));
    g_vidExtSetVideoMode = reinterpret_cast<ptr_VidExt_SetVideoMode>(dlsym(CoreLibHandle, "VidExt_SetVideoMode"));
    g_vidExtSetCaption = reinterpret_cast<ptr_VidExt_SetCaption>(dlsym(CoreLibHandle, "VidExt_SetCaption"));
    g_vidExtToggleFullScreen = reinterpret_cast<ptr_VidExt_ToggleFullScreen>(dlsym(CoreLibHandle, "VidExt_ToggleFullScreen"));
    g_vidExtResizeWindow = reinterpret_cast<ptr_VidExt_ResizeWindow>(dlsym(CoreLibHandle, "VidExt_ResizeWindow"));
    g_vidExtGLSwapBuffers = reinterpret_cast<ptr_VidExt_GL_SwapBuffers>(dlsym(CoreLibHandle, "VidExt_GL_SwapBuffers"));
    g_vidExtVKGetSurface = reinterpret_cast<ptr_VidExt_VK_GetSurface>(dlsym(CoreLibHandle, "VidExt_VK_GetSurface"));
    g_vidExtVKGetInstanceExtensions = reinterpret_cast<ptr_VidExt_VK_GetInstanceExtensions>(dlsym(CoreLibHandle, "VidExt_VK_GetInstanceExtensions"));

    if (g_configOpenSection != nullptr && g_configOpenSection(SECTION_VIDEO_RT64, &g_configVideoRT64) == M64ERR_SUCCESS) {
        if (g_configSetDefaultInt != nullptr && g_configSetDefaultBool != nullptr) {
            g_configSetDefaultInt(g_configVideoRT64, KEY_SCREEN_WIDTH, 640, "Screen width");
            g_configSetDefaultInt(g_configVideoRT64, KEY_SCREEN_HEIGHT, 480, "Screen height");
            g_configSetDefaultBool(g_configVideoRT64, KEY_FULLSCREEN, 1, "Use fullscreen mode");
            g_configSetDefaultInt(g_configVideoRT64, KEY_RESOLUTION_MODE, 1, "0=Original, 1=Window Integer Scale, 2=Manual");
            g_configSetDefaultInt(g_configVideoRT64, KEY_RESOLUTION_SCALE, 2, "Manual resolution multiplier (1-4)");
            g_configSetDefaultInt(g_configVideoRT64, KEY_ASPECT_RATIO, 0, "0=Original (4:3), 1=Widescreen (Expand)");
            g_configSetDefaultInt(g_configVideoRT64, KEY_ANTIALIASING, 1, "0=None, 1=2x MSAA, 2=4x MSAA");
            g_configSetDefaultInt(g_configVideoRT64, KEY_FILTERING, 1, "0=Nearest, 1=Linear, 2=Anti-aliased Pixel Scaling");
            g_configSetDefaultInt(g_configVideoRT64, KEY_DISPLAY_BUFFERING, 1, "0=Double Buffering, 1=Triple Buffering");
            g_configSetDefaultInt(g_configVideoRT64, KEY_INTERNAL_COLOR_FORMAT, 0, "0=Standard (8-bit, mobile friendly), 1=High (16-bit)");
            g_configSetDefaultBool(g_configVideoRT64, KEY_THREE_POINT_FILTERING, 1, "Use N64 3-point texture filtering");
            g_configSetDefaultInt(g_configVideoRT64, KEY_UPSCALE_2D, 1, "0=Original, 1=Scaled Only, 2=All");
            g_configSetDefaultBool(g_configVideoRT64, KEY_REMOVE_BLACK_BORDERS, 0, "Crop VI black overscan borders");
            g_configSetDefaultInt(g_configVideoRT64, KEY_REFRESH_RATE, 1, "0=Original, 1=Display, 2=Manual");
            g_configSetDefaultInt(g_configVideoRT64, KEY_REFRESH_RATE_TARGET, 60, "Manual target refresh rate (Hz)");
            g_configSetDefaultInt(g_configVideoRT64, KEY_DISPLAY_REFRESH_RATE, 60, "Detected host display refresh rate (Hz)");
            g_configSetDefaultInt(g_configVideoRT64, KEY_PRESENT_FIT, 0, "0=Fit, 1=Zoom/Crop, 2=Stretch");
            g_configSetDefaultBool(g_configVideoRT64, KEY_DEINTERLACE, 1, "Enable deinterlacing");
        }
        if (g_configSaveSection != nullptr) {
            g_configSaveSection(SECTION_VIDEO_RT64);
        }
    }

    g_pluginInitialized = true;
    g_romOpen = false;
    return M64ERR_SUCCESS;
}

EXPORT m64p_error CALL PluginShutdown(void) {
    if (!g_pluginInitialized) {
        return M64ERR_NOT_INIT;
    }

    if (g_romOpen) {
        RomClosed();
    }

    g_debugCallback = nullptr;
    g_debugContext = nullptr;
    g_renderCallback = nullptr;
    g_configVideoRT64 = nullptr;
    g_coreLibHandle = nullptr;
    g_pluginInitialized = false;
    return M64ERR_SUCCESS;
}

EXPORT m64p_error CALL PluginGetVersion(m64p_plugin_type *PluginType, int *PluginVersion,
                                        int *APIVersion, const char **PluginNamePtr, int *Capabilities) {
    if (PluginType != nullptr) {
        *PluginType = M64PLUGIN_GFX;
    }
    if (PluginVersion != nullptr) {
        *PluginVersion = PLUGIN_VERSION;
    }
    if (APIVersion != nullptr) {
        *APIVersion = VIDEO_PLUGIN_API_VERSION;
    }
    if (PluginNamePtr != nullptr) {
        *PluginNamePtr = "RT64 Vulkan Video Plugin";
    }
    if (Capabilities != nullptr) {
        *Capabilities = 0;
    }
    return M64ERR_SUCCESS;
}

EXPORT int CALL InitiateGFX(GFX_INFO Gfx_Info) {
    g_gfx = Gfx_Info;
    return 1;
}

EXPORT int CALL RomOpen(void) {
    if (g_romOpen) {
        RomClosed();
    }

    if (g_vidExtInitWithRenderMode == nullptr || g_vidExtSetVideoMode == nullptr ||
        g_vidExtVKGetSurface == nullptr || g_vidExtVKGetInstanceExtensions == nullptr) {
        logMessage(M64MSG_ERROR, "RT64 requires Mupen64Plus core Vulkan VidExt support.");
        return 0;
    }

    if (g_configVideoRT64 != nullptr && g_configGetParamInt != nullptr) {
        g_windowWidth = g_configGetParamInt(g_configVideoRT64, KEY_SCREEN_WIDTH);
        g_windowHeight = g_configGetParamInt(g_configVideoRT64, KEY_SCREEN_HEIGHT);
    }
    if (g_windowWidth <= 0) g_windowWidth = 640;
    if (g_windowHeight <= 0) g_windowHeight = 480;

    m64p_error err = g_vidExtInitWithRenderMode(M64P_RENDER_VULKAN);
    if (err != M64ERR_SUCCESS) {
        logMessage(M64MSG_ERROR, "VidExt_InitWithRenderMode(VULKAN) failed: %d", static_cast<int>(err));
        return 0;
    }

    err = g_vidExtSetVideoMode(g_windowWidth, g_windowHeight, 0, M64VIDEO_FULLSCREEN, M64VIDEOFLAG_SUPPORT_RESIZING);
    if (err != M64ERR_SUCCESS) {
        logMessage(M64MSG_ERROR, "VidExt_SetVideoMode(%dx%d) failed: %d", g_windowWidth, g_windowHeight, static_cast<int>(err));
        if (g_vidExtQuit != nullptr) g_vidExtQuit();
        return 0;
    }

    if (g_vidExtSetCaption != nullptr) {
        g_vidExtSetCaption("RT64");
    }

    RT64::Application::Core core = {};
    core.HEADER = g_gfx.HEADER;
    core.RDRAM = g_gfx.RDRAM;
    core.DMEM = g_gfx.DMEM;
    core.IMEM = g_gfx.IMEM;
    core.MI_INTR_REG = g_gfx.MI_INTR_REG;
    core.DPC_START_REG = g_gfx.DPC_START_REG;
    core.DPC_END_REG = g_gfx.DPC_END_REG;
    core.DPC_CURRENT_REG = g_gfx.DPC_CURRENT_REG;
    core.DPC_STATUS_REG = g_gfx.DPC_STATUS_REG;
    core.DPC_CLOCK_REG = g_gfx.DPC_CLOCK_REG;
    core.DPC_BUFBUSY_REG = g_gfx.DPC_BUFBUSY_REG;
    core.DPC_PIPEBUSY_REG = g_gfx.DPC_PIPEBUSY_REG;
    core.DPC_TMEM_REG = g_gfx.DPC_TMEM_REG;
    core.VI_STATUS_REG = g_gfx.VI_STATUS_REG;
    core.VI_ORIGIN_REG = g_gfx.VI_ORIGIN_REG;
    core.VI_WIDTH_REG = g_gfx.VI_WIDTH_REG;
    core.VI_INTR_REG = g_gfx.VI_INTR_REG;
    core.VI_V_CURRENT_LINE_REG = g_gfx.VI_V_CURRENT_LINE_REG;
    core.VI_TIMING_REG = g_gfx.VI_TIMING_REG;
    core.VI_V_SYNC_REG = g_gfx.VI_V_SYNC_REG;
    core.VI_H_SYNC_REG = g_gfx.VI_H_SYNC_REG;
    core.VI_LEAP_REG = g_gfx.VI_LEAP_REG;
    core.VI_H_START_REG = g_gfx.VI_H_START_REG;
    core.VI_V_START_REG = g_gfx.VI_V_START_REG;
    core.VI_V_BURST_REG = g_gfx.VI_V_BURST_REG;
    core.VI_X_SCALE_REG = g_gfx.VI_X_SCALE_REG;
    core.VI_Y_SCALE_REG = g_gfx.VI_Y_SCALE_REG;
    core.checkInterrupts = g_gfx.CheckInterrupts;

    int displayRefreshHz = 60;
#if defined(__ANDROID__)
    if (g_configVideoRT64 != nullptr && g_configGetParamInt != nullptr) {
        displayRefreshHz = std::clamp(g_configGetParamInt(g_configVideoRT64, KEY_DISPLAY_REFRESH_RATE), 30, 240);
    }
    core.window.nativeWindow = nullptr;
    core.window.getSurface = vidExtGetSurfaceAdapter;
    core.window.getInstanceExtensions = vidExtGetInstanceExtensionsAdapter;
    core.window.fallbackWidth = static_cast<uint32_t>(g_windowWidth);
    core.window.fallbackHeight = static_cast<uint32_t>(g_windowHeight);
    core.window.displayRefreshRate = static_cast<uint32_t>(displayRefreshHz);
#endif

    RT64::ApplicationConfiguration appConfig;
    appConfig.appId = "rt64";
    appConfig.detectDataPath = false;
    appConfig.useConfigurationFile = false;
    appConfig.offlineMode = false;
    appConfig.developerMode = false;

    const char *cachePath = (g_configGetUserCachePath != nullptr) ? g_configGetUserCachePath() : nullptr;
    if (cachePath != nullptr && cachePath[0] != '\0') {
        appConfig.dataPath = std::filesystem::path(cachePath) / "rt64";
    }
    else if (g_configGetUserDataPath != nullptr) {
        const char *dataPath = g_configGetUserDataPath();
        if (dataPath != nullptr && dataPath[0] != '\0') {
            appConfig.dataPath = std::filesystem::path(dataPath) / "rt64";
        }
    }

    g_app = std::make_unique<RT64::Application>(core, appConfig);
    applyConfigToApplication(*g_app);

    RT64::Application::SetupResult setupResult = g_app->setup(0);
    if (setupResult != RT64::Application::SetupResult::Success) {
        logMessage(M64MSG_ERROR, "RT64 Application::setup failed (code %d). Device may lack Vulkan 1.1+ / descriptor indexing.", static_cast<int>(setupResult));
        g_app->end();
        g_app.reset();
        if (g_vidExtQuit != nullptr) {
            g_vidExtQuit();
        }
        return 0;
    }

    g_app->updateUserConfig(false);
    g_app->updateEnhancementConfig();

    g_romOpen = true;
    logMessage(M64MSG_INFO, "RT64 Vulkan plugin initialized (%dx%d, msaa=%ux, refreshMode=%d, targetHz=%u, displayHz=%d, buffering=%d)",
               g_windowWidth, g_windowHeight,
               g_app->userConfig.msaaSampleCount(),
               static_cast<int>(g_app->userConfig.refreshRate),
               g_app->userConfig.refreshRateTarget,
               displayRefreshHz,
               static_cast<int>(g_app->userConfig.displayBuffering));
    return 1;
}

EXPORT void CALL RomClosed(void) {
    if (!g_romOpen) {
        return;
    }

    g_romOpen = false;

    if (g_app != nullptr) {
        g_app->end();
        g_app.reset();
    }

    if (g_vidExtQuit != nullptr) {
        g_vidExtQuit();
    }
}

EXPORT void CALL ProcessDList(void) {
    if (!g_romOpen || g_app == nullptr || g_gfx.DMEM == nullptr || g_gfx.RDRAM == nullptr) {
        return;
    }

    const uint32_t ucodeText = *reinterpret_cast<const uint32_t *>(g_gfx.DMEM + TASK_UCODE);
    const uint32_t ucodeData = *reinterpret_cast<const uint32_t *>(g_gfx.DMEM + TASK_UCODE_DATA);
    const uint32_t dlStart = (*reinterpret_cast<const uint32_t *>(g_gfx.DMEM + TASK_DATA_PTR)) & 0x00FFFFFFU;

    const uint32_t prevText = g_app->interpreter->UCode.textAddress;
    const uint32_t prevData = g_app->interpreter->UCode.dataAddress;
    g_app->interpreter->loadUCodeGBI(ucodeText, ucodeData, true);
    const uint32_t curText = g_app->interpreter->UCode.textAddress;
    const uint32_t curData = g_app->interpreter->UCode.dataAddress;
    if (curText != prevText || curData != prevData) {
        if (g_app->interpreter->hleGBI != nullptr) {
            RT64_LOGI("Loaded HLE GBI ucode=%u (text=0x%06X data=0x%06X)",
                      static_cast<unsigned>(g_app->interpreter->hleGBI->ucode), curText, curData);
        } else {
            const uint64_t tHash = (curText + 0x1000u <= 0x800000u)
                ? XXH3_64bits(g_gfx.RDRAM + curText, 0x1000) : 0ULL;
            const uint64_t dHash = (curData + 0x100u <= 0x800000u)
                ? XXH3_64bits(g_gfx.RDRAM + curData, 0x100) : 0ULL;
            RT64_LOGW("Unrecognized HLE GBI (text=0x%06X h1000=0x%016llX, data=0x%06X h100=0x%016llX)",
                      curText, static_cast<unsigned long long>(tHash),
                      curData, static_cast<unsigned long long>(dHash));
        }
    }
    if (g_app->interpreter->hleGBI == nullptr) {
        // Fallback: signal interrupts so the game does not deadlock on an unrecognized HLE ucode.
        if (g_app->state != nullptr) {
            g_app->state->dpInterrupt();
            g_app->state->spInterrupt();
        }
        return;
    }

    g_app->processDisplayLists(g_gfx.RDRAM, dlStart, 0, true);
}

EXPORT void CALL ProcessRDPList(void) {
    if (!g_romOpen || g_app == nullptr || g_gfx.DPC_CURRENT_REG == nullptr || g_gfx.DPC_END_REG == nullptr) {
        return;
    }

    const bool isXbus = (g_gfx.DPC_STATUS_REG != nullptr) && ((*g_gfx.DPC_STATUS_REG & DP_STATUS_XBUS_DMA) != 0);
    uint32_t dpCurrent = *g_gfx.DPC_CURRENT_REG;
    uint32_t dpEnd = *g_gfx.DPC_END_REG;

    if (isXbus) {
        dpCurrent &= 0x00000FF8U;
        dpEnd &= 0x00000FF8U;
        if (dpEnd > dpCurrent && g_gfx.DMEM != nullptr) {
            g_app->processDisplayLists(g_gfx.DMEM, dpCurrent, dpEnd, false);
        }
    }
    else {
        dpCurrent &= 0x00FFFFF8U;
        dpEnd &= 0x00FFFFF8U;
        if (dpEnd > dpCurrent && g_gfx.RDRAM != nullptr) {
            g_app->processDisplayLists(g_gfx.RDRAM, dpCurrent, dpEnd, false);
        }
    }

    *g_gfx.DPC_START_REG = *g_gfx.DPC_CURRENT_REG = *g_gfx.DPC_END_REG;
}

EXPORT void CALL UpdateScreen(void) {
    if (!g_romOpen || g_app == nullptr) {
        return;
    }

    g_app->updateScreen();

    if (g_renderCallback != nullptr) {
        g_renderCallback(1);
    }

    // In Mupen64PlusAE's Vulkan VidExt mode, VidExt_GL_SwapBuffers skips EGL and
    // ticks RetroAchievements + the FPS counter cleanly.
    if (g_vidExtGLSwapBuffers != nullptr) {
        g_vidExtGLSwapBuffers();
    }
}

EXPORT void CALL ShowCFB(void) {
    UpdateScreen();
}

EXPORT void CALL ViStatusChanged(void) {
    if (g_romOpen && g_app != nullptr) {
        g_app->onViChanged();
    }
}

EXPORT void CALL ViWidthChanged(void) {
    if (g_romOpen && g_app != nullptr) {
        g_app->onViChanged();
    }
}

EXPORT void CALL MoveScreen(int xpos, int ypos) {
    (void)xpos;
    (void)ypos;
}

EXPORT void CALL ChangeWindow(void) {
    if (g_vidExtToggleFullScreen != nullptr) {
        g_vidExtToggleFullScreen();
    }
}

EXPORT void CALL ResizeVideoOutput(int width, int height) {
    if (width > 0 && height > 0) {
        g_windowWidth = width;
        g_windowHeight = height;
        if (g_app != nullptr && g_app->appWindow != nullptr) {
#if defined(__ANDROID__)
            g_app->appWindow->windowHandle.fallbackWidth = static_cast<uint32_t>(width);
            g_app->appWindow->windowHandle.fallbackHeight = static_cast<uint32_t>(height);
#endif
        }
    }
}

EXPORT void CALL SetRenderingCallback(void (*callback)(int)) {
    g_renderCallback = callback;
}

EXPORT void CALL ReadScreen2(void *dest, int *width, int *height, int front) {
    (void)front;
    if (width != nullptr) *width = g_windowWidth;
    if (height != nullptr) *height = g_windowHeight;
    if (dest != nullptr && g_windowWidth > 0 && g_windowHeight > 0) {
        memset(dest, 0, static_cast<size_t>(g_windowWidth) * static_cast<size_t>(g_windowHeight) * 3);
    }
}

EXPORT void CALL FBWrite(unsigned int addr, unsigned int size) {
    if (g_romOpen && g_app != nullptr) {
        g_app->onFBWrite(static_cast<uint32_t>(addr), static_cast<uint32_t>(size));
    }
}

EXPORT void CALL FBRead(unsigned int addr) {
    if (g_romOpen && g_app != nullptr) {
        g_app->onFBRead(static_cast<uint32_t>(addr));
    }
}

EXPORT void CALL FBGetFrameBufferInfo(void *pinfo) {
    static_assert(sizeof(RT64::Application::FBInfoEntry) == sizeof(FrameBufferInfo),
        "FBInfoEntry must match Mupen64Plus FrameBufferInfo layout");
    if (pinfo == nullptr) {
        return;
    }
    if (g_romOpen && g_app != nullptr) {
        g_app->getFrameBufferInfo(static_cast<RT64::Application::FBInfoEntry *>(pinfo), 6u);
    }
    else {
        memset(pinfo, 0, sizeof(FrameBufferInfo) * 6u);
    }
}

EXPORT void CALL FBSyncToRDRAM(void) {
    if (g_romOpen && g_app != nullptr) {
        g_app->syncAllDirtyFramebuffersToRDRAM();
    }
}

} // extern "C"
