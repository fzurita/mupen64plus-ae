//
// RT64
//

#include "rt64_application.h"
#include "xxHash/xxh3.h"
#include "rhi/rt64_render_hooks.h"

#include <cinttypes>
#include <filesystem>

#include "common/rt64_dynamic_libraries.h"
#include "common/rt64_elapsed_timer.h"
#include "common/rt64_math.h"

#if RT_ENABLED
#   include "res/bluenoise/LDR_64_64_64_RGB1.h"
#endif

//#define LOG_DISPLAY_LISTS

namespace plume {
    // External functions to create the backends.
    extern std::unique_ptr<RenderInterface> CreateD3D12Interface();
    extern std::unique_ptr<RenderInterface> CreateMetalInterface();
#if defined(RT64_SDL_WINDOW_VULKAN) || defined(__ANDROID__)
    extern std::unique_ptr<RenderInterface> CreateVulkanInterface(RenderWindow renderWindow);
#else
    extern std::unique_ptr<RenderInterface> CreateVulkanInterface();
#endif
}

namespace RT64 {
    // Constants

    static std::unique_ptr<RenderInterface> CreateVulkanInterfaceWrapper(RenderWindow renderWindow) {
#if defined(RT64_SDL_WINDOW_VULKAN) || defined(__ANDROID__)
        return plume::CreateVulkanInterface(renderWindow);
#else
        return plume::CreateVulkanInterface();
#endif
    }

    // Application::Core

    VI Application::Core::decodeVI() const {
        VI vi;
        vi.status.word = *VI_STATUS_REG;
        vi.origin = (*VI_ORIGIN_REG) & 0xFFFFFFU;
        vi.width = (*VI_WIDTH_REG) & 0xFFFU;
        vi.intr = (*VI_INTR_REG) & 0x3FF;
        vi.vCurrentLine = (*VI_V_CURRENT_LINE_REG) & 0x3FF;
        vi.burst.word = *VI_TIMING_REG;
        vi.vSync = (*VI_V_SYNC_REG) & 0x3FF;
        vi.hSync.word = *VI_H_SYNC_REG;
        vi.leap.word = *VI_LEAP_REG;
        vi.hRegion.word = *VI_H_START_REG;
        vi.vRegion.word = *VI_V_START_REG;
        vi.vBurst.word = *VI_V_BURST_REG;
        vi.xTransform.word = *VI_X_SCALE_REG;
        vi.yTransform.word = *VI_Y_SCALE_REG;
        return vi;
    }

    // Application

    Application::Application(const Core &core, const ApplicationConfiguration &appConfig) {
        Timer::initialize();
#   if RT64_ENABLE_INSPECTOR
        FileDialog::initialize();
#   endif

        this->core = core;
        this->appConfig = appConfig;

        frameCounter = 0;
        threadsAvailable = std::max(std::thread::hardware_concurrency(), 1U);
        freeCamClearQueued = false;

        if (appConfig.detectDataPath) {
            this->appConfig.dataPath = userPaths.detectDataPath(appConfig.appId);
        }

        userPaths.setupPaths(this->appConfig.dataPath);

        // Open the log if we're able to access the directory.
        if (!userPaths.isEmpty() && checkDirectoryCreated(userPaths.dataPath)) {
            RT64_LOG_OPEN(userPaths.logPath.c_str());
        }
    }

    Application::SetupResult Application::setup(uint32_t threadId) {
#   ifdef _WIN64
        if (!DynamicLibraries::load()) {
            fprintf(stderr, "Failed to load dynamic libraries. Make sure the dependencies are next to the Plugin's DLL.\n");
            return SetupResult::Success;
        }
#   endif

        // Attempt to load the configuration. If it couldn't be loaded, save a new file instead.
        if (!loadConfiguration()) {
            saveConfiguration();
        }
        if (appConfig.developerMode) {
            userConfig.developerMode = true; // [IJIM SDL3 port]
        }

        // Create the interpreter and its associated state.
        interpreter = std::make_unique<Interpreter>();
        state = std::make_unique<State>(core.RDRAM, core.MI_INTR_REG, core.checkInterrupts);
        interpreter->setup(state.get());

#   if SCRIPT_ENABLED
        // Create the script API and library and check if there's a compatible game script with the current ROM.
        scriptAPI = std::make_unique<ScriptAPI>(this);
        if (!userPaths.isEmpty() && checkDirectoryCreated(userPaths.gamesPath)) {
            currentScript = scriptLibrary.loadGameScript(scriptAPI.get());
            if ((currentScript != nullptr) && !currentScript->initialize()) {
                fprintf(stderr, "Failed to initialize game script.\n");
                currentScript.reset();
            }
        }
#   endif

        // Create the application window.
        const char *windowTitle = "RT64";
        appWindow = std::make_unique<ApplicationWindow>();
        if (core.window != RenderWindow{}) {
            appWindow->setup(core.window, this, threadId);
        }
        else {
            appWindow->setup(windowTitle, this);
        }

        // Detect refresh rate from the display the window is located at.
        appWindow->detectRefreshRate();

        // Resolve the graphics API option in case it's automatic.
        chosenGraphicsAPI = UserConfiguration::resolveGraphicsAPI(userConfig.graphicsAPI);

#   ifdef _WIN64
        // Windows can try falling back to the other API option in case of failure.
        const uint32_t CreationAttempts = (userConfig.graphicsAPI == UserConfiguration::GraphicsAPI::Automatic) ? 2 : 1;
#   else
        const uint32_t CreationAttempts = 1;
#   endif

        for (uint32_t creationAttempt = 0; (creationAttempt < CreationAttempts) && (device == nullptr); creationAttempt++) {
#       ifdef _WIN64
            if (creationAttempt == 1) {
                if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                    fprintf(stderr, "Unable to initialize a D3D12 device. Falling back to Vulkan.\n");
                    chosenGraphicsAPI = UserConfiguration::GraphicsAPI::Vulkan;
                }
                else if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan) {
                    fprintf(stderr, "Unable to initialize a Vulkan device. Falling back to D3D12.\n");
                    chosenGraphicsAPI = UserConfiguration::GraphicsAPI::D3D12;
                }

                renderInterface.reset();
            }
#       endif

            // Create a render interface with the preferred backend.
            switch (chosenGraphicsAPI) {
            case UserConfiguration::GraphicsAPI::D3D12:
#       ifdef _WIN64
                renderInterface = CreateD3D12Interface();
                break;
#       else
                fprintf(stderr, "D3D12 is not supported on this platform. Please select a different Graphics API.\n");
                return SetupResult::InvalidGraphicsAPI;
#       endif
            case UserConfiguration::GraphicsAPI::Metal:
#       ifdef __APPLE__
                renderInterface = CreateMetalInterface();
                break;
#       else
                fprintf(stderr, "Metal is not supported on this platform. Please select a different Graphics API.\n");
                return SetupResult::InvalidGraphicsAPI;
#       endif
            case UserConfiguration::GraphicsAPI::Vulkan:
                renderInterface = CreateVulkanInterfaceWrapper(appWindow->windowHandle);
                break;
            default:
                fprintf(stderr, "Unknown Graphics API specified in configuration.\n");
                return SetupResult::InvalidGraphicsAPI;
            }

            if (renderInterface != nullptr) {
                // Create the render device.
                device = renderInterface->createDevice();
            }
        }

        if (renderInterface == nullptr) {
            fprintf(stderr, "Unable to initialize graphics API.\n");
            return SetupResult::GraphicsAPINotFound;
        }

        if (device == nullptr) {
            fprintf(stderr, "Unable to find compatible graphics device.\n");
            return SetupResult::GraphicsDeviceNotFound;
        }

        // Print device information to console.
        RenderDeviceDescription deviceDescription = device->getDescription();
        fprintf(stdout, "Device Name: %s\n", deviceDescription.name.c_str());
        fprintf(stdout, "Device Vendor: 0x%X\n", deviceDescription.vendor);
        fprintf(stdout, "Driver Version: 0x%" PRIx64 "\n", deviceDescription.driverVersion);

        // Detect if the application should use hardware resolve or not.
        bool usesHardwareResolve = (userConfig.hardwareResolve != UserConfiguration::HardwareResolve::Disabled);

        // Driver workarounds.
        bool automaticGraphicsAPI = (userConfig.graphicsAPI == UserConfiguration::GraphicsAPI::Automatic);
        bool forceVulkanForCompatibility = false;
        if (deviceDescription.vendor == RenderDeviceVendor::NVIDIA) {
            if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                if (usesHardwareResolve) {
                    // MSAA Resolve in D3D12 is broken since 565.90. During Resolve operations, the contents from unrelated graphics commands in a queue can leak to other commands
                    // being run in a different queue even if the resources aren't shared at all. The workaround is to disable hardware resolve and use rasterization instead.
                    const uint64_t BrokenNVIDIADriverD3D12 = 0x00200000000f19be; // 565.90
                    const uint64_t FixedNVIDIADriverD3D12 = UINT64_MAX; // No driver is known to fix the issue at the moment.
                    if ((deviceDescription.driverVersion >= BrokenNVIDIADriverD3D12) && (deviceDescription.driverVersion < FixedNVIDIADriverD3D12) && (userConfig.hardwareResolve == UserConfiguration::HardwareResolve::Automatic)) {
                        usesHardwareResolve = false;
                    }
                }

                if (automaticGraphicsAPI) {
                    // Driver 475.14 or below seems to have much better performance in Vulkan, almost twice as fast on a GT 730. The workaround is we switch to Vulkan.
                    // The reason behind this performance difference is currently unknown and doesn't show up in newer drivers or hardware.
                    const uint64_t UnderperformingNVIDIADriverD3D12 = 0x001e0000000e1d5a; // 475.14
                    if (deviceDescription.driverVersion <= UnderperformingNVIDIADriverD3D12) {
                        forceVulkanForCompatibility = true;
                    }
                }
            }
        }
        else if (deviceDescription.vendor == RenderDeviceVendor::AMD) {
            if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                const uint64_t BrokenAMDDriverD3D12 = 0x1800142B080004; // Jan 2019
                const uint64_t BrokenRDNA4DriverD3D12 = 0x200000794103EC; // Aug 2026
                const bool isRX90 = deviceDescription.name.find("AMD Radeon RX 90") != std::string::npos;
                const bool isRDNA4 = isRX90;
                if ((deviceDescription.driverVersion <= BrokenAMDDriverD3D12) || (isRDNA4 && (deviceDescription.driverVersion <= BrokenRDNA4DriverD3D12))) {
                    forceVulkanForCompatibility = true;
                }
                else if (automaticGraphicsAPI) {
                    if (isRDNA4) {
                        // We don't know yet what driver will fix the issue for RDNA4, so if it's newer than BrokenRDNA4DriverD3D12, we only force Vulkan if it's in Automatic mode.
                        forceVulkanForCompatibility = true;
                    }
                    else {
                        // Wireframe artifacts have been reported when using a high-precision color format on RDNA3 GPUs in D3D12. The workaround is to switch to Vulkan if this is the case.
                        const bool isRX7 = deviceDescription.name.find("AMD Radeon RX 7") != std::string::npos;
                        const bool isTheCoolerRX7 = deviceDescription.name.find("AMD Radeon(TM) RX 7") != std::string::npos;
                        const bool isRDNA3 = isRX7 || isTheCoolerRX7;
                        const bool useHDRinD3D12 = (userConfig.internalColorFormat == UserConfiguration::InternalColorFormat::Automatic) && device->getCapabilities().preferHDR;
                        forceVulkanForCompatibility = isRDNA3 && useHDRinD3D12;
                    }
                }
            }
        }
        else if (deviceDescription.vendor == RenderDeviceVendor::INTEL) {
            if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                // End of life driver for Intel 6th Gen Processor Graphics. D3D12 fails with DXGI_ERROR_DEVICE_REMOVED after running a display list in RT64. Vulkan has been reported to work fine on this driver.
                const uint64_t BrokenIntelDriverD3D12 = 0x1F000000650843; // 31.0.101.2115
                if (deviceDescription.driverVersion <= BrokenIntelDriverD3D12) {
                    forceVulkanForCompatibility = true;
                }
            }
        }
        
        if (forceVulkanForCompatibility) {
            fprintf(stdout, "Falling back to Vulkan due to device workaround.\n");

            device.reset();
            renderInterface.reset();
            renderInterface = CreateVulkanInterfaceWrapper(appWindow->windowHandle);
            if (renderInterface == nullptr) {
                fprintf(stderr, "Unable to initialize graphics API.\n");
                return SetupResult::GraphicsAPINotFound;
            }

            chosenGraphicsAPI = UserConfiguration::GraphicsAPI::Vulkan;

            device = renderInterface->createDevice();
            if (device == nullptr) {
                fprintf(stderr, "Unable to find compatible graphics device.\n");
                return SetupResult::GraphicsDeviceNotFound;
            }

            deviceDescription = device->getDescription();
        }

        // Detect if the application should use HDR framebuffers or not.
        bool usesHDR;
        switch (userConfig.internalColorFormat) {
        case UserConfiguration::InternalColorFormat::High:
            usesHDR = device->getCapabilities().hdrColorTarget;
            break;
        case UserConfiguration::InternalColorFormat::Automatic:
            usesHDR = device->getCapabilities().preferHDR && device->getCapabilities().hdrColorTarget;
            break;
        case UserConfiguration::InternalColorFormat::Standard:
        default:
            usesHDR = false;
            break;
        }

        // Load persistent Vulkan pipeline cache on Android/mobile to minimize shader stutter.
        if (!userPaths.isEmpty() && checkDirectoryCreated(userPaths.dataPath)) {
            std::filesystem::path cachePath = userPaths.dataPath / "rt64_vk_pipeline_cache.bin";
            device->loadPipelineCache(cachePath.string().c_str());
        }

        // RT64's Vulkan rasterizer requires bindless descriptor indexing for gTextures/gTMEM.
        if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan && !device->getCapabilities().descriptorIndexing) {
            fprintf(stderr, "Vulkan device does not support required descriptor indexing features.\n");
            return SetupResult::GraphicsDeviceNotFound;
        }

        // Call the init hook if one was attached.
        RenderHookInit *initHook = GetRenderHookInit();
        if (initHook != nullptr) {
            initHook(renderInterface.get(), device.get());
        }

        // Create all the render workers.
        drawDataUploader = std::make_unique<BufferUploader>(device.get());
        transformsUploader = std::make_unique<BufferUploader>(device.get());
        tilesUploader = std::make_unique<BufferUploader>(device.get());
        workloadExtrasUploader = std::make_unique<BufferUploader>(device.get());
        workloadVelocityUploader = std::make_unique<BufferUploader>(device.get());
        workloadTilesUploader = std::make_unique<BufferUploader>(device.get());
        framebufferGraphicsWorker = std::make_unique<RenderWorker>(device.get(), "Framebuffer Graphics", RenderCommandListType::DIRECT);
        textureDirectWorker = std::make_unique<RenderWorker>(device.get(), "Texture Direct", RenderCommandListType::DIRECT);
        textureCopyWorker = std::make_unique<RenderWorker>(device.get(), "Texture Copy", RenderCommandListType::COPY);
        workloadGraphicsWorker = std::make_unique<RenderWorker>(device.get(), "Workload Graphics", RenderCommandListType::DIRECT);
        presentGraphicsWorker = std::make_unique<RenderWorker>(device.get(), "Present Graphics", RenderCommandListType::DIRECT);

        // Create the swap chain with the texture count specified from the configuration.
        RenderSwapChainDesc swapChainDesc;
        swapChainDesc.renderWindow = appWindow->windowHandle;
#   if defined(__ANDROID__)
        swapChainDesc.format = RenderFormat::R8G8B8A8_UNORM;
#   else
        swapChainDesc.format = RenderFormat::B8G8R8A8_UNORM;
#   endif
        swapChainDesc.textureCount = (userConfig.displayBuffering == UserConfiguration::DisplayBuffering::Triple) ? 3 : 2;
        // [IJIM offline] Headless surface: images are render targets for
        // readback only and are never presented (see PresentQueue).
        swapChainDesc.headless = appConfig.offlineMode;

#   if !defined(__ANDROID__)
        if (!appConfig.offlineMode && device->getCapabilities().presentWait) {
            // Enable present wait if supported by the device. We specify a max latency of 1 as we use it to wait right before the next
            // presentation call is issued.
            // 
            // FIXME: RT64 used to have an error where the swap chain's wait() function would wait for one extra frame under Vulkan. When
            // updating to using plume, this was corrected, but it exposed an issue with NVIDIA drivers (since 580.105.08 only on Linux)
            // where the wait() will take far more time than expected and cause stuttering. While this seems to work fine everywhere else,
            // we stick to the pre-plume approach to be safe.
            bool usesPresentWait;
            switch (userConfig.presentWait) {
            case UserConfiguration::PresentWait::Enabled:
                usesPresentWait = true;
                break;
            case UserConfiguration::PresentWait::Automatic: {
#if defined(__linux__)
                // Present wait on NVIDIA seems to be currently broken under some Linux distributions and is waiting one additional frame
                // by accident, causing the final refresh rate to be 2/3rds of what it should be. Cause is currently unknown.
                const bool isNVIDIA = deviceDescription.vendor == RenderDeviceVendor::NVIDIA;
                usesPresentWait = !isNVIDIA;
#else
                usesPresentWait = true;
#endif
                break;
            }
            case UserConfiguration::PresentWait::Disabled:
            default:
                usesPresentWait = false;
                break;
            }

            if (usesPresentWait) {
                swapChainDesc.maxFrameLatency = (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan) ? 2 : 1;
                swapChainDesc.enablePresentWait = true;
            }
        }
#   endif

        swapChain = presentGraphicsWorker->commandQueue->createSwapChain(swapChainDesc);
        if (swapChain == nullptr) {
            fprintf(stderr, "Unable to create swap chain.\n");
            return SetupResult::GraphicsDeviceNotFound;
        }

        auto resolveSupportedAntialiasing = [](UserConfiguration::Antialiasing requested, RenderSampleCounts supported) {
            if (requested == UserConfiguration::Antialiasing::None) {
                return UserConfiguration::Antialiasing::None;
            }
            if ((supported & UserConfiguration::msaaSampleCount(requested)) != 0) {
                return requested;
            }
            // ARM Mali GPUs typically expose 1x/4x (0b101+) without 2x MSAA; promote 2x requests to 4x
            // rather than silently disabling antialiasing.
            if (requested == UserConfiguration::Antialiasing::MSAA2X) {
                if ((supported & RenderSampleCount::COUNT_4) != 0) {
                    return UserConfiguration::Antialiasing::MSAA4X;
                }
                return UserConfiguration::Antialiasing::None;
            }
            if (requested == UserConfiguration::Antialiasing::MSAA8X && ((supported & RenderSampleCount::COUNT_4) != 0)) {
                return UserConfiguration::Antialiasing::MSAA4X;
            }
            if ((supported & RenderSampleCount::COUNT_2) != 0) {
                return UserConfiguration::Antialiasing::MSAA2X;
            }
            return UserConfiguration::Antialiasing::None;
        };

        // Before configuring multisampling, make sure the device actually supports it for the formats we'll use.
        const RenderSampleCounts colorSampleCounts = device->getSampleCountsSupported(RenderTarget::colorBufferFormat(usesHDR));
        const RenderSampleCounts depthSampleCounts = device->getSampleCountsSupported(RenderTarget::depthBufferFormat());
        const RenderSampleCounts commonSampleCounts = colorSampleCounts & depthSampleCounts;
        userConfig.antialiasing = resolveSupportedAntialiasing(userConfig.antialiasing, commonSampleCounts);

        // Create the shader library.
        const RenderMultisampling multisampling = RasterShader::generateMultisamplingPattern(userConfig.msaaSampleCount(), device->getCapabilities().sampleLocations);
        shaderLibrary = std::make_unique<ShaderLibrary>(usesHDR, usesHardwareResolve);
        shaderLibrary->setupCommonShaders(renderInterface.get(), device.get(), swapChain->getFormat());
        shaderLibrary->setupMultisamplingShaders(renderInterface.get(), device.get(), multisampling);

        // Create the shader caches.
        // Estimate the amount of shader compiler threads by trying to use about half of the system's available threads.
        // We need the ubershader pipelines done as soon as possible, so we use a different thread count that demands more of the system.
#   if defined(__ANDROID__)
        const bool isQualcommProprietary =
            (deviceDescription.vendor == RenderDeviceVendor::QUALCOMM) &&
            (deviceDescription.name.find("Turnip") == std::string::npos) &&
            ((deviceDescription.driverVersion >> 22) >= 512);
        const uint32_t rasterShaderThreads = isQualcommProprietary ? 1U : std::clamp(threadsAvailable / 4U, 1U, 2U);
        const uint32_t ubershaderThreads = isQualcommProprietary ? 1U : std::clamp(threadsAvailable / 4U, 1U, 2U);
#   else
        const uint32_t rasterShaderThreads = std::max(threadsAvailable / 2U, 1U);
        const uint32_t ubershaderThreads = uint32_t(std::max(int(threadsAvailable) - 2, 1));
#   endif
        rasterShaderCache = std::make_unique<RasterShaderCache>(rasterShaderThreads, ubershaderThreads);
        rasterShaderCache->setup(device.get(), renderInterface->getCapabilities().shaderFormat, shaderLibrary.get(), multisampling);

#   if RT_ENABLED
        if (device->getCapabilities().raytracing) {
            rtShaderCache = std::make_unique<RaytracingShaderCache>(device.get(), renderInterface->getCapabilities().shaderFormat, shaderLibrary.get());
        }
#   endif

        // Create the texture cache.
#   if defined(__ANDROID__)
        const uint32_t textureCacheThreads = 1U;
#   else
        const uint32_t textureCacheThreads = std::max(threadsAvailable / 4U, 1U);
#   endif
        textureCache = std::make_unique<TextureCache>(textureDirectWorker.get(), textureCopyWorker.get(), textureCacheThreads, shaderLibrary.get());

        // Keep live texture cache entries comfortably under the device's bindless descriptor limit
        // (leaving headroom for dynamic render target / tile copy views on Adreno/Mali/PowerVR).
        {
            const uint32_t maxBindless = device->getCapabilities().maxBindlessTextureCount;
            const size_t safeEntryCap = (maxBindless > 128U) ? size_t(maxBindless - 64U) : size_t(maxBindless / 2U);
#       if defined(__ANDROID__)
            textureCache->textureMap.maxTextureEntries = std::min<size_t>(safeEntryCap, 4096U);
#       else
            textureCache->textureMap.maxTextureEntries = safeEntryCap;
#       endif
        }

        // Compute the approximate pool for texture replacements from the dedicated video memory.
#   if defined(__ANDROID__)
#       if INTPTR_MAX == INT64_MAX
        const uint64_t MaxAndroidTexturePoolSize = 256ULL * 1024ULL * 1024ULL;
#       else
        const uint64_t MaxAndroidTexturePoolSize = 96ULL * 1024ULL * 1024ULL;
#       endif
        uint64_t texturePoolSize = std::min<uint64_t>(deviceDescription.dedicatedVideoMemory / 8U, MaxAndroidTexturePoolSize);
        if (texturePoolSize < 64ULL * 1024ULL * 1024ULL) {
            texturePoolSize = 64ULL * 1024ULL * 1024ULL;
        }
#   else
        const uint64_t MinimumTexturePoolSize = 512 * 1024 * 1024;
        uint64_t texturePoolSize = std::max((deviceDescription.dedicatedVideoMemory * 2) / 3, MinimumTexturePoolSize);
#   endif
        textureCache->setReplacementPoolMaxSize(texturePoolSize);

#   if RT_ENABLED
        // Create the blue noise texture, upload it and wait for it to finish.
        std::unique_ptr<RenderBuffer> blueNoiseUploadBuffer;
        {
            RenderWorkerExecution execution(workloadGraphicsWorker.get());
            TextureCache::setRGBA32(&blueNoiseTexture, workloadGraphicsWorker->device, workloadGraphicsWorker->commandList.get(), LDR_64_64_64_RGB1_BGRA8, int(sizeof(LDR_64_64_64_RGB1_BGRA8)), 512, 512, 512 * 4, blueNoiseUploadBuffer);
        }

        blueNoiseUploadBuffer.reset();
#   endif

        // Create the queues.
        workloadQueue = std::make_unique<WorkloadQueue>();
        presentQueue = std::make_unique<PresentQueue>();

        // Create the shared resources for the queues.
        sharedQueueResources = std::make_unique<SharedQueueResources>();
        sharedQueueResources->setUserConfig(userConfig, false);
        sharedQueueResources->setEmulatorConfig(emulatorConfig);
        sharedQueueResources->setEnhancementConfig(enhancementConfig);
        sharedQueueResources->setSwapChainSize(swapChain->getWidth(), swapChain->getHeight());
        sharedQueueResources->setSwapChainRate(appWindow->getRefreshRate());
        sharedQueueResources->renderTargetManager.setMultisampling(multisampling);
        sharedQueueResources->renderTargetManager.setUsesHDR(usesHDR);
        sharedQueueResources->offlineMode = appConfig.offlineMode; // [IJIM offline]

        WorkloadQueue::External workloadExt;
        workloadExt.device = device.get();
        workloadExt.workloadGraphicsWorker = workloadGraphicsWorker.get();
        workloadExt.workloadExtrasUploader = workloadExtrasUploader.get();
        workloadExt.workloadVelocityUploader = workloadVelocityUploader.get();
        workloadExt.workloadTilesUploader = workloadTilesUploader.get();
        workloadExt.presentQueue = presentQueue.get();
        workloadExt.sharedResources = sharedQueueResources.get();
        workloadExt.rasterShaderCache = rasterShaderCache.get();
        workloadExt.textureCache = textureCache.get();
        workloadExt.shaderLibrary = shaderLibrary.get();
        workloadExt.createdGraphicsAPI = chosenGraphicsAPI;
#   if RT_ENABLED
        workloadExt.rtShaderCache = rtShaderCache.get();
        workloadExt.blueNoiseTexture = blueNoiseTexture.texture.get();
#   endif
        workloadQueue->setup(workloadExt);

        PresentQueue::External presentExt;
        presentExt.appWindow = appWindow.get();
        presentExt.device = device.get();
        presentExt.swapChain = swapChain.get();
        presentExt.presentGraphicsWorker = presentGraphicsWorker.get();
        presentExt.workloadQueue = workloadQueue.get();
        presentExt.sharedResources = sharedQueueResources.get();
        presentExt.shaderLibrary = shaderLibrary.get();
        presentExt.createdGraphicsAPI = chosenGraphicsAPI;
        presentExt.swapChainPresentWaitEnabled = swapChainDesc.enablePresentWait;
        presentExt.offline = appConfig.offlineMode; // [IJIM offline]
        presentQueue->setup(presentExt);

        // Configure the state to use all the created components.
        State::External stateExt;
        stateExt.app = this;
        stateExt.appWindow = appWindow.get();
        stateExt.interpreter = interpreter.get();
        stateExt.device = device.get();
        stateExt.swapChain = swapChain.get();
        stateExt.framebufferGraphicsWorker = framebufferGraphicsWorker.get();
        stateExt.shaderLibrary = shaderLibrary.get();
        stateExt.drawDataUploader = drawDataUploader.get();
        stateExt.transformsUploader = transformsUploader.get();
        stateExt.tilesUploader = tilesUploader.get();
        stateExt.workloadQueue = workloadQueue.get();
        stateExt.presentQueue = presentQueue.get();
        stateExt.sharedQueueResources = sharedQueueResources.get();
        stateExt.rasterShaderCache = rasterShaderCache.get();
        stateExt.textureCache = textureCache.get();
        stateExt.emulatorConfig = &emulatorConfig;
        stateExt.enhancementConfig = &enhancementConfig;
        stateExt.userConfig = &userConfig;
        stateExt.dlApiProfiler = &dlApiProfiler;
        stateExt.screenApiProfiler = &screenApiProfiler;
        stateExt.createdGraphicsAPI = chosenGraphicsAPI;
#   if RT_ENABLED
        stateExt.rtConfig = &rtConfig;
#   endif
        state->setup(stateExt);

        // Set up the RDP
        state->rdp->setGBI();

        return SetupResult::Success;
    }

    Application::~Application() {}

    void Application::processDisplayLists(uint8_t *memory, uint32_t dlStartAddress, uint32_t dlEndAddress, bool isHLE) {
#if RT64_ENABLE_INSPECTOR
        if (state->debuggerInspector.paused) {
            // TODO: It'd be necessary to parse the display list to see if it actually does a fullSync before sending the interrupt.
            state->dpInterrupt();
        }
        else
#endif
        {
            if (isHLE) {
                dlApiProfiler.logAndRestart();
            }

#   ifdef LOG_DISPLAY_LISTS
            RT64_LOG_PRINTF("Application::processDisplayLists(0x%X, 0x%X)", dlStartAddress, dlEndAddress);
#   endif

            ElapsedTimer displayListTimer;
            DisplayList *dlStart = reinterpret_cast<DisplayList *>(&memory[dlStartAddress]);
            DisplayList *dlEnd = (dlEndAddress > 0) ? reinterpret_cast<RT64::DisplayList *>(&memory[dlEndAddress]) : nullptr;

#       if SCRIPT_ENABLED
            if (currentScript != nullptr) {
                currentScript->processDisplayLists(reinterpret_cast<uint64_t *>(dlStart), reinterpret_cast<uint64_t *>(dlEnd));
            }
#       endif

            if (isHLE) {
                interpreter->processDisplayLists(dlStartAddress, dlStart, dlEnd);
            }
            else {
                interpreter->processRDPLists(dlStartAddress, dlStart, dlEnd);
            }
        }

        if (isHLE) {
            state->spInterrupt();
        }

        // Save the configuration if the state has changed it and the renderer has validated it.
        bool saveValidConfig = false;
        if (state->configurationSaveQueued) {
            std::scoped_lock configurationLock(sharedQueueResources->configurationMutex);
            saveValidConfig = sharedQueueResources->newConfigValidated;
        }

        if (saveValidConfig) {
            saveConfiguration();
            state->configurationSaveQueued = false;
        }
    }

    void Application::updateScreen() {
        appWindow->sdlCheckFilterInstallation();
        screenApiProfiler.logAndRestart();
        state->updateScreen(core.decodeVI(), false);
    }

    // [IJIM offline] Offline readback accessors (see rt64_application.h).
    void Application::requestOfflineCapture() {
        if (sharedQueueResources != nullptr) {
            sharedQueueResources->offlineCapturePending = true;
        }
    }

    uint64_t Application::offlineCaptureSeq() const {
        if (sharedQueueResources == nullptr) {
            return 0;
        }
        const std::scoped_lock lock(sharedQueueResources->offlineMutex);
        return sharedQueueResources->offlineCaptureSeq;
    }

    bool Application::waitOfflineCapture(uint64_t afterSeq, std::vector<uint8_t> &bgra, uint32_t &width, uint32_t &height, int timeoutMs) {
        if ((sharedQueueResources == nullptr) || !sharedQueueResources->offlineMode) {
            return false;
        }

        SharedQueueResources &shared = *sharedQueueResources;
        std::unique_lock<std::mutex> lock(shared.offlineMutex);
        const bool ready = shared.offlineCondition.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&]() {
            return shared.offlineCaptureSeq > afterSeq;
        });
        if (!ready) {
            return false;
        }

        bgra = shared.offlinePixels;
        width = shared.offlineWidth;
        height = shared.offlineHeight;
        return true;
    }

    uint32_t Application::getFrameBufferInfo(FBInfoEntry *entries, uint32_t maxEntries) {
        if ((state == nullptr) || (entries == nullptr) || (maxEntries == 0)) {
            return 0;
        }

        memset(entries, 0, sizeof(FBInfoEntry) * maxEntries);
        state->fbInfoActive = true;

        struct Candidate {
            uint32_t addr;
            uint32_t end;
            uint32_t size;
            uint32_t width;
            uint32_t height;
            uint64_t timestamp;
        };

        thread_local std::vector<Candidate> allCandidates;
        thread_local std::vector<Candidate> mergedCandidates;
        allCandidates.clear();
        mergedCandidates.clear();

        for (const auto &kv : state->framebufferManager.framebuffers) {
            const Framebuffer &fb = kv.second;
            if ((fb.addressStart == 0) || (fb.width == 0) || (fb.height == 0) ||
                (fb.lastWriteType == Framebuffer::Type::None) ||
                (fb.siz < G_IM_SIZ_8b) || (fb.siz > G_IM_SIZ_32b)) {
                continue;
            }

            // Only protect framebuffers actively rendered by the GPU in recent
            // workloads (retires old scene buffers immediately when repurposed as
            // heap/stack/overlays). Depth and auxiliary buffers only need
            // protection while GPU-dirty (waiting for CPU readback).
            if ((fb.fbInfoLastWorkloadId == 0) || ((fb.fbInfoLastWorkloadId + 4ull) < state->workloadCounter)) {
                continue;
            }

            const uint32_t bytesPerPixel = 1u << (fb.siz - 1u);
            const uint64_t byteSize64 = uint64_t(fb.width) * uint64_t(fb.height) * uint64_t(bytesPerPixel);
            if ((byteSize64 == 0) || (uint64_t(fb.addressStart) + byteSize64 > 0x800000ull)) {
                continue;
            }

            const uint32_t byteSize = uint32_t(byteSize64);
            const bool isAux = (fb.width < 256) || (byteSize < 4096u);
            if (((fb.lastWriteType == Framebuffer::Type::Depth) || isAux) && !fb.fbInfoGpuDirty) {
                continue;
            }

            allCandidates.push_back(Candidate{
                fb.addressStart,
                fb.addressStart + byteSize,
                bytesPerPixel,
                fb.width,
                fb.height,
                fb.lastWriteTimestamp
            });
        }

        // Coalesce overlapping, same-4KB-page, or contiguous/adjacent framebuffers
        // (e.g. Pokemon Snap's 8x8 camera-detection buffers on one 4KB page, or
        // its 38 contiguous 64x48/64x24 photo-scoring Z-buffers spanning 0x27000
        // bytes) into merged FBInfo ranges so they never overflow the 6-entry
        // Mupen64Plus FBInfo table.
        if (!allCandidates.empty()) {
            std::sort(allCandidates.begin(), allCandidates.end(), [](const Candidate &a, const Candidate &b) {
                return a.addr < b.addr;
            });

            Candidate group = allCandidates[0];
            bool groupMerged = false;
            auto emitGroup = [&]() {
                if (groupMerged) {
                    group.size = 1u;
                    group.width = group.end - group.addr;
                    group.height = 1u;
                }
                mergedCandidates.push_back(group);
            };

            for (size_t i = 1; i < allCandidates.size(); i++) {
                const Candidate &next = allCandidates[i];
                const bool overlaps = (next.addr <= group.end);
                const bool samePage = ((group.end - 1u) >> 12) == (next.addr >> 12);
                const bool adjacent = (next.addr <= (group.end + 256u));
                if (overlaps || samePage || adjacent) {
                    group.end = std::max(group.end, next.end);
                    group.timestamp = std::max(group.timestamp, next.timestamp);
                    groupMerged = true;
                }
                else {
                    emitGroup();
                    group = next;
                    groupMerged = false;
                }
            }
            emitGroup();
        }

        std::sort(mergedCandidates.begin(), mergedCandidates.end(), [](const Candidate &a, const Candidate &b) {
            return a.timestamp > b.timestamp;
        });

        const uint32_t count = std::min<uint32_t>(uint32_t(mergedCandidates.size()), maxEntries);
        for (uint32_t i = 0; i < count; i++) {
            entries[i].addr = mergedCandidates[i].addr;
            entries[i].size = mergedCandidates[i].size;
            entries[i].width = mergedCandidates[i].width;
            entries[i].height = mergedCandidates[i].height;
        }

        return count;
    }

    void Application::onFBRead(uint32_t addr) {
        if ((state == nullptr) || (state->RDRAM == nullptr) || (sharedQueueResources == nullptr) ||
            (workloadQueue == nullptr) || (framebufferGraphicsWorker == nullptr) || (shaderLibrary == nullptr)) {
            return;
        }

        const uint32_t phys = addr & 0x1FFFFFFFu;
        const uint32_t pageStart = phys & ~0xFFFu;
        const uint32_t pageEnd = pageStart + 0x1000u;

        // mupen64plus-core clears dirty_page[phys >> 12] for the entire 4KB page
        // right after FBRead returns. Sync every active GPU-dirty framebuffer that
        // overlaps this 4KB page in a single batched GPU execution so multiple
        // sub-page auxiliary buffers on the same page (e.g. Pokemon Snap's 8x8
        // detection targets) are never left stale.
        struct PendingRead {
            Framebuffer *fb;
            uint8_t writeFmt;
            uint32_t readRows;
            RenderTarget *target;
        };

        thread_local std::vector<PendingRead> pendingReads;
        pendingReads.clear();

        for (auto &kv : state->framebufferManager.framebuffers) {
            Framebuffer &fb = kv.second;
            if ((fb.addressStart == 0) || (fb.width == 0) || (fb.height == 0) ||
                (fb.lastWriteType == Framebuffer::Type::None)) {
                continue;
            }

            if ((fb.fbInfoLastWorkloadId == 0) || ((fb.fbInfoLastWorkloadId + 4ull) < state->workloadCounter)) {
                continue;
            }

            // Never overwrite RDRAM from the GPU if the GPU hasn't rendered to this buffer
            // since the last CPU readback or write (e.g. a game repurposed a retired depth/color
            // buffer as heap/stack/overlay memory on a scene transition, as Pokemon Snap does on
            // "New Game"). Note: State::flush() sets fbInfoGpuDirty = true and clears
            // fbInfoWriteCount after each GPU draw, so pre-draw bzero() + GPU render + CPU read
            // (e.g. Pokemon Snap photo scoring passes) still syncs cleanly.
            if (!fb.fbInfoGpuDirty || (fb.fbInfoWriteCount > 0)) {
                continue;
            }

            const uint32_t rowBytes = fb.imageRowBytes(fb.width);
            if (rowBytes == 0) {
                continue;
            }

            // If another recent active framebuffer starts strictly inside this
            // framebuffer's address range (e.g. Pokemon Snap clears 13 contiguous
            // 64x48 Z-buffers in one 64x624 FillRect on score_CurrentZBuffer and
            // then binds child score_PokemonZBuffer[i] at +0x1800), clamp the
            // parent readback height so it never clobbers its child buffers.
            uint32_t readRows = fb.height;
            for (const auto &otherKv : state->framebufferManager.framebuffers) {
                const Framebuffer &other = otherKv.second;
                if ((&other == &fb) || (other.lastWriteType == Framebuffer::Type::None) ||
                    (other.fbInfoLastWorkloadId == 0) ||
                    ((other.fbInfoLastWorkloadId + 4ull) < state->workloadCounter)) {
                    continue;
                }
                if ((other.addressStart > fb.addressStart) && (other.addressStart < fb.addressEnd)) {
                    const uint32_t maxRows = (other.addressStart - fb.addressStart) / rowBytes;
                    if (maxRows < readRows) {
                        readRows = maxRows;
                    }
                }
            }
            if (readRows == 0) {
                continue;
            }

            const uint64_t fbBytes = uint64_t(rowBytes) * uint64_t(readRows);
            const uint32_t clampedEnd = uint32_t(std::min<uint64_t>(uint64_t(fb.addressStart) + fbBytes, 0x800000ull));
            if ((fbBytes == 0) || (uint64_t(fb.addressStart) + fbBytes > 0x800000ull) ||
                (fb.addressStart >= pageEnd) || (clampedEnd <= pageStart)) {
                continue;
            }

            const uint8_t siz = fb.siz;
            const bool isDepth = (fb.lastWriteType == Framebuffer::Type::Depth);
            const uint8_t writeFmt = isDepth ? uint8_t(G_IM_FMT_DEPTH) : fb.lastWriteFmt;

            // Only dispatch NativeTarget::copyToNative for formats implemented by fbWriteColor/fbWriteDepth.
            bool supportedFormat = false;
            if (isDepth) {
                supportedFormat = (siz == G_IM_SIZ_16b);
            }
            else if (siz == G_IM_SIZ_16b) {
                supportedFormat = (writeFmt == G_IM_FMT_RGBA);
            }
            else if (siz == G_IM_SIZ_32b) {
                supportedFormat = (writeFmt == G_IM_FMT_RGBA);
            }
            else if (siz == G_IM_SIZ_8b) {
                supportedFormat = (writeFmt == G_IM_FMT_CI) || (writeFmt == G_IM_FMT_I);
            }

            if (!supportedFormat) {
                continue;
            }

            pendingReads.push_back(PendingRead{ &fb, writeFmt, readRows, nullptr });
        }

        if (pendingReads.empty()) {
            return;
        }

        // Write older buffers first so if two active buffers overlap, the newest wins.
        std::sort(pendingReads.begin(), pendingReads.end(), [](const PendingRead &a, const PendingRead &b) {
            return a.fb->lastWriteTimestamp < b.fb->lastWriteTimestamp;
        });

        workloadQueue->waitForWorkloadId(state->workloadId);
        workloadQueue->waitForIdle();

        const std::scoped_lock workloadLock(sharedQueueResources->workloadMutex);
        RenderTargetManager &targetManager = sharedQueueResources->renderTargetManager;
        uint32_t validCount = 0;
        for (PendingRead &pr : pendingReads) {
            Framebuffer *fb = pr.fb;
            RenderTarget *target = nullptr;
            const RenderTargetKey key(fb->addressStart, fb->width, fb->siz, fb->lastWriteType);
            const uint64_t keyHash = key.hash();
            auto ovIt = targetManager.overrideMap.find(keyHash);
            if ((ovIt != targetManager.overrideMap.end()) && (ovIt->second != nullptr) && !ovIt->second->isEmpty()) {
                target = ovIt->second;
            }
            else {
                auto it = targetManager.targetMap.find(keyHash);
                if ((it != targetManager.targetMap.end()) && (it->second != nullptr) && !it->second->isEmpty()) {
                    target = it->second.get();
                }
                else {
                    for (const auto &kv : targetManager.targetMap) {
                        RenderTarget *rt = kv.second.get();
                        if ((rt != nullptr) && (rt->type == fb->lastWriteType) &&
                            (rt->addressForName == fb->addressStart) && !rt->isEmpty()) {
                            target = rt;
                            break;
                        }
                    }
                }
            }

            if ((target != nullptr) && !target->isEmpty()) {
                pr.target = target;
                validCount++;
            }
        }

        if (validCount == 0) {
            return;
        }

        {
            RenderWorkerExecution workerExecution(framebufferGraphicsWorker.get());
            for (const PendingRead &pr : pendingReads) {
                if (pr.target == nullptr) {
                    continue;
                }
                pr.fb->nativeTarget.resetBufferHistory();
                pr.fb->copyRenderTargetToNative(framebufferGraphicsWorker.get(), pr.target, pr.fb->width, 0, pr.readRows, pr.writeFmt, 0, shaderLibrary.get());
            }
        }

        for (const PendingRead &pr : pendingReads) {
            if (pr.target == nullptr) {
                continue;
            }
            Framebuffer *fb = pr.fb;
            fb->copyNativeToRAM(&state->RDRAM[fb->addressStart], fb->width, 0, pr.readRows);
            fb->fbInfoGpuDirty = false;
            fb->ijimIgnoreNextRamDiff = true;
            fb->ijimNativeSynced = true;
        }
    }

    void Application::onFBWrite(uint32_t addr, uint32_t size) {
        if ((state == nullptr) || (size == 0)) {
            return;
        }

        const uint32_t phys = addr & 0x1FFFFFFFu;
        Framebuffer *matchedFb = nullptr;
        for (auto &kv : state->framebufferManager.framebuffers) {
            Framebuffer &fb = kv.second;
            if ((fb.addressStart != 0) && (phys >= fb.addressStart) && (phys < fb.addressEnd)) {
                if ((matchedFb == nullptr) || (fb.lastWriteTimestamp > matchedFb->lastWriteTimestamp)) {
                    matchedFb = &fb;
                }
            }
        }
        if (matchedFb != nullptr) {
            matchedFb->fbInfoGpuDirty = false;
            matchedFb->markFBInfoWrite(phys, size);
            matchedFb->ijimIgnoreNextRamDiff = false;
            state->rdramCheckPending = true;
        }
    }

    void Application::onViChanged() {
        if (state != nullptr) {
            state->rdramCheckPending = true;
        }
    }

    void Application::syncAllDirtyFramebuffersToRDRAM() {
        if ((state == nullptr) || (state->RDRAM == nullptr) || (sharedQueueResources == nullptr) ||
            (workloadQueue == nullptr) || (framebufferGraphicsWorker == nullptr) || (shaderLibrary == nullptr)) {
            return;
        }

        struct PendingSync {
            Framebuffer *fb;
            uint8_t writeFmt;
            uint32_t readRows;
            RenderTarget *target;
        };

        std::vector<PendingSync> pendingSyncs;
        for (auto &kv : state->framebufferManager.framebuffers) {
            Framebuffer &fb = kv.second;
            if ((fb.addressStart == 0) || (fb.width == 0) || (fb.height == 0) ||
                (fb.lastWriteType == Framebuffer::Type::None) ||
                !fb.fbInfoGpuDirty || (fb.fbInfoWriteCount > 0)) {
                continue;
            }

            const bool isDepth = (fb.lastWriteType == Framebuffer::Type::Depth);
            // Depth buffers from older scenes may have been repurposed as heap/stack;
            // only flush recent depth buffers, while allowing older one-shot cached color
            // buffers (e.g. Dr. Mario 64's stage background) as long as RDRAM wasn't repurposed.
            if (isDepth && ((fb.fbInfoLastWorkloadId + 4ull) < state->workloadCounter)) {
                continue;
            }

            const uint32_t rowBytes = fb.imageRowBytes(fb.width);
            if (rowBytes == 0) {
                continue;
            }

            // If RDRAM was already hashed and subsequently modified by CPU/DMA
            // (repurposed memory), do not overwrite RDRAM with stale GPU pixels.
            if ((fb.RAMHash != 0) && (fb.RAMBytes > 0) &&
                (uint64_t(fb.addressStart) + uint64_t(fb.RAMBytes) <= 0x800000ull)) {
                const uint64_t currentHash = XXH3_64bits(&state->RDRAM[fb.addressStart], fb.RAMBytes);
                if (currentHash != fb.RAMHash) {
                    continue;
                }
            }

            uint32_t readRows = fb.height;
            for (const auto &otherKv : state->framebufferManager.framebuffers) {
                const Framebuffer &other = otherKv.second;
                if ((&other == &fb) || (other.lastWriteType == Framebuffer::Type::None) ||
                    (other.fbInfoLastWorkloadId == 0) ||
                    (other.lastWriteTimestamp < fb.lastWriteTimestamp)) {
                    continue;
                }
                if ((other.addressStart > fb.addressStart) && (other.addressStart < fb.addressEnd)) {
                    const uint32_t maxRows = (other.addressStart - fb.addressStart) / rowBytes;
                    if (maxRows < readRows) {
                        readRows = maxRows;
                    }
                }
            }
            if (readRows == 0) {
                continue;
            }

            const uint64_t fbBytes = uint64_t(rowBytes) * uint64_t(readRows);
            if ((fbBytes == 0) || (uint64_t(fb.addressStart) + fbBytes > 0x800000ull)) {
                continue;
            }

            const uint8_t siz = fb.siz;
            const uint8_t writeFmt = isDepth ? uint8_t(G_IM_FMT_DEPTH) : fb.lastWriteFmt;
            bool supportedFormat = false;
            if (isDepth) {
                supportedFormat = (siz == G_IM_SIZ_16b);
            }
            else if ((siz == G_IM_SIZ_16b) || (siz == G_IM_SIZ_32b)) {
                supportedFormat = (writeFmt == G_IM_FMT_RGBA);
            }
            else if (siz == G_IM_SIZ_8b) {
                supportedFormat = (writeFmt == G_IM_FMT_CI) || (writeFmt == G_IM_FMT_I);
            }

            if (!supportedFormat) {
                continue;
            }

            pendingSyncs.push_back(PendingSync{ &fb, writeFmt, readRows, nullptr });
        }

        if (pendingSyncs.empty()) {
            return;
        }

        // Write older buffers first so newer overlapping buffers win in RDRAM.
        std::sort(pendingSyncs.begin(), pendingSyncs.end(), [](const PendingSync &a, const PendingSync &b) {
            return a.fb->lastWriteTimestamp < b.fb->lastWriteTimestamp;
        });

        workloadQueue->waitForWorkloadId(state->workloadId);
        workloadQueue->waitForIdle();

        const std::scoped_lock workloadLock(sharedQueueResources->workloadMutex);
        RenderTargetManager &targetManager = sharedQueueResources->renderTargetManager;
        uint32_t validCount = 0;
        for (PendingSync &ps : pendingSyncs) {
            Framebuffer *fb = ps.fb;
            RenderTarget *target = nullptr;
            const RenderTargetKey key(fb->addressStart, fb->width, fb->siz, fb->lastWriteType);
            const uint64_t keyHash = key.hash();
            auto ovIt = targetManager.overrideMap.find(keyHash);
            if ((ovIt != targetManager.overrideMap.end()) && (ovIt->second != nullptr) && !ovIt->second->isEmpty()) {
                target = ovIt->second;
            }
            else {
                auto it = targetManager.targetMap.find(keyHash);
                if ((it != targetManager.targetMap.end()) && (it->second != nullptr) && !it->second->isEmpty()) {
                    target = it->second.get();
                }
                else {
                    for (const auto &kv : targetManager.targetMap) {
                        RenderTarget *rt = kv.second.get();
                        if ((rt != nullptr) && (rt->type == fb->lastWriteType) &&
                            (rt->addressForName == fb->addressStart) && !rt->isEmpty()) {
                            target = rt;
                            break;
                        }
                    }
                }
            }

            if ((target != nullptr) && !target->isEmpty()) {
                ps.target = target;
                validCount++;
            }
        }

        if (validCount == 0) {
            return;
        }

        {
            RenderWorkerExecution workerExecution(framebufferGraphicsWorker.get());
            for (const PendingSync &ps : pendingSyncs) {
                if (ps.target == nullptr) {
                    continue;
                }
                ps.fb->nativeTarget.resetBufferHistory();
                ps.fb->copyRenderTargetToNative(framebufferGraphicsWorker.get(), ps.target, ps.fb->width, 0, ps.readRows, ps.writeFmt, 0, shaderLibrary.get());
            }
        }

        for (const PendingSync &ps : pendingSyncs) {
            if (ps.target == nullptr) {
                continue;
            }
            Framebuffer *fb = ps.fb;
            fb->copyNativeToRAM(&state->RDRAM[fb->addressStart], fb->width, 0, ps.readRows);
            fb->fbInfoGpuDirty = false;
            fb->ijimIgnoreNextRamDiff = true;
            fb->ijimNativeSynced = true;
            if ((fb->RAMBytes > 0) && (uint64_t(fb->addressStart) + uint64_t(fb->RAMBytes) <= 0x800000ull)) {
                fb->RAMHash = XXH3_64bits(&state->RDRAM[fb->addressStart], fb->RAMBytes);
            }
        }
    }

    bool Application::readbackFramebufferToRDRAM(uint32_t fbFrontPhys, uint32_t fbBackPhys, uint32_t width, uint32_t height, uint16_t *dstRgb5551) {
        if ((state == nullptr) || (sharedQueueResources == nullptr) || (workloadQueue == nullptr) ||
            (presentQueue == nullptr) || (framebufferGraphicsWorker == nullptr) || (device == nullptr) ||
            (dstRgb5551 == nullptr) || (width == 0) || (height == 0)) {
            return false;
        }

        workloadQueue->waitForWorkloadId(state->workloadId);
        presentQueue->waitForPresentId(state->presentId);
        workloadQueue->waitForIdle();
        presentQueue->waitForIdle();

        const std::scoped_lock workloadLock(sharedQueueResources->workloadMutex);
        RenderTargetManager &targetManager = sharedQueueResources->renderTargetManager;
        auto findColorTarget = [&](uint32_t phys) -> RenderTarget * {
            if (phys == 0) return nullptr;
            const RenderTargetKey key(phys, width, G_IM_SIZ_16b, Framebuffer::Type::Color);
            const uint64_t keyHash = key.hash();
            auto ovIt = targetManager.overrideMap.find(keyHash);
            if ((ovIt != targetManager.overrideMap.end()) && (ovIt->second != nullptr) && !ovIt->second->isEmpty()) {
                return ovIt->second;
            }
            auto it = targetManager.targetMap.find(keyHash);
            if ((it != targetManager.targetMap.end()) && (it->second != nullptr) && !it->second->isEmpty()) {
                return it->second.get();
            }
            for (const auto &kv : targetManager.targetMap) {
                RenderTarget *rt = kv.second.get();
                if ((rt != nullptr) && (rt->type == Framebuffer::Type::Color) &&
                    (rt->addressForName == phys) && !rt->isEmpty()) {
                    return rt;
                }
            }
            return nullptr;
        };

        RenderTarget *colorTarget = findColorTarget(fbFrontPhys);
        if ((colorTarget == nullptr) || (colorTarget->width == 0) || (colorTarget->height == 0)) {
            return false;
        }

        RenderTarget *backTarget = (fbBackPhys != 0 && fbBackPhys != fbFrontPhys) ? findColorTarget(fbBackPhys) : nullptr;

        const uint32_t texW = colorTarget->width;
        const uint32_t texH = colorTarget->height;
        const RenderFormat fmt = colorTarget->format;
        const uint32_t bpp = RenderFormatSize(fmt);
        if ((fmt != RenderFormat::R8G8B8A8_UNORM) && (fmt != RenderFormat::R16G16B16A16_UNORM)) {
            return false;
        }

        const uint32_t alignedRowPitch = (texW * bpp + 255u) & ~255u;
        const uint32_t alignedRowWidth = alignedRowPitch / bpp;
        std::unique_ptr<RenderBuffer> rb = device->createBuffer(RenderBufferDesc::ReadbackBuffer(uint64_t(alignedRowPitch) * texH));
        if (rb == nullptr) {
            return false;
        }

        {
            RenderWorkerExecution workerExecution(framebufferGraphicsWorker.get());
            colorTarget->resolveTarget(framebufferGraphicsWorker.get(), shaderLibrary.get());
            RenderTexture *srcTex = colorTarget->getResolvedTexture();
            if (srcTex == nullptr) {
                return false;
            }
            RenderCommandList *commandList = framebufferGraphicsWorker->commandList.get();

            // Mirror N64's c_memcpy(FB_back, FB_front) on the GPU so both
            // double-buffer RenderTargets hold the exact same frozen frame
            // during the pause/inventory menu fade-in transition.
            if ((backTarget != nullptr) &&
                (backTarget->width == texW) && (backTarget->height == texH) &&
                (backTarget->format == fmt) &&
                (backTarget->multisampling.sampleCount == colorTarget->multisampling.sampleCount)) {
                RenderTexture *dstRaw = backTarget->texture.get();
                RenderTexture *srcRaw = colorTarget->texture.get();
                if ((dstRaw != nullptr) && (srcRaw != nullptr)) {
                    RenderTextureBarrier copyIn[2] = {
                        RenderTextureBarrier(srcRaw, RenderTextureLayout::COPY_SOURCE),
                        RenderTextureBarrier(dstRaw, RenderTextureLayout::COPY_DEST)
                    };
                    commandList->barriers(RenderBarrierStage::COPY, copyIn, 2);
                    commandList->copyTexture(dstRaw, srcRaw);
                    if (colorTarget->usesResolve() && backTarget->usesResolve() &&
                        (backTarget->resolvedTexture != nullptr) && (colorTarget->resolvedTexture != nullptr)) {
                        RenderTextureBarrier resIn[2] = {
                            RenderTextureBarrier(colorTarget->resolvedTexture.get(), RenderTextureLayout::COPY_SOURCE),
                            RenderTextureBarrier(backTarget->resolvedTexture.get(), RenderTextureLayout::COPY_DEST)
                        };
                        commandList->barriers(RenderBarrierStage::COPY, resIn, 2);
                        commandList->copyTexture(backTarget->resolvedTexture.get(), colorTarget->resolvedTexture.get());
                        backTarget->resolvedTextureDirty = false;
                        RenderTextureBarrier resOut[2] = {
                            RenderTextureBarrier(colorTarget->resolvedTexture.get(), RenderTextureLayout::SHADER_READ),
                            RenderTextureBarrier(backTarget->resolvedTexture.get(), RenderTextureLayout::SHADER_READ)
                        };
                        commandList->barriers(RenderBarrierStage::GRAPHICS, resOut, 2);
                    }
                    else {
                        RenderTextureBarrier copyOut[2] = {
                            RenderTextureBarrier(srcRaw, RenderTextureLayout::SHADER_READ),
                            RenderTextureBarrier(dstRaw, RenderTextureLayout::SHADER_READ)
                        };
                        commandList->barriers(RenderBarrierStage::GRAPHICS, copyOut, 2);
                    }
                    backTarget->resolutionScale = colorTarget->resolutionScale;
                    backTarget->downsampleMultiplier = colorTarget->downsampleMultiplier;
                    backTarget->misalignX = colorTarget->misalignX;
                    backTarget->invMisalignX = colorTarget->invMisalignX;
                }
            }

            commandList->barriers(RenderBarrierStage::COPY, RenderTextureBarrier(srcTex, RenderTextureLayout::COPY_SOURCE));
            commandList->copyTextureRegion(
                RenderTextureCopyLocation::PlacedFootprint(rb.get(), fmt, texW, texH, 1, alignedRowWidth),
                RenderTextureCopyLocation::Subresource(srcTex));
            commandList->barriers(RenderBarrierStage::GRAPHICS, RenderTextureBarrier(srcTex, RenderTextureLayout::SHADER_READ));
        }

        const uint8_t *mapped = static_cast<const uint8_t *>(rb->map());
        if (mapped == nullptr) {
            return false;
        }

        hlslpp::float2 resScale = colorTarget->resolutionScale;
        if (!(resScale.x > 0.0f)) resScale.x = 1.0f;
        if (!(resScale.y > 0.0f)) resScale.y = 1.0f;
        uint32_t scaledW = 0, scaledH = 0, misalignX = 0;
        RenderTarget::computeScaledSize(width, height, resScale, scaledW, scaledH, misalignX);
        // [IJIM widescreen] Sample the full rendered viewport width (including
        // anamorphic 4:3 and expanded 16:9/ultrawide) so pause/inventory sepia
        // readback captures the entire frame 1:1 instead of cropping the center.
        const uint32_t srcW = std::max(1u, std::min(texW, scaledW));
        const uint32_t srcH = std::max(1u, std::min(texH, scaledH));
        const uint32_t srcX0 = 0u;

        for (uint32_t y = 0; y < height; y++) {
            const uint32_t sy = std::min(srcH - 1u, uint32_t((uint64_t(y) * 2u + 1u) * srcH / (uint64_t(height) * 2u)));
            const uint8_t *row = mapped + size_t(sy) * alignedRowPitch;
            uint16_t *outRow = dstRgb5551 + size_t(y) * width;
            if (fmt == RenderFormat::R8G8B8A8_UNORM) {
                for (uint32_t x = 0; x < width; x++) {
                    const uint32_t sx = srcX0 + std::min(srcW - 1u, uint32_t((uint64_t(x) * 2u + 1u) * srcW / (uint64_t(width) * 2u)));
                    const uint8_t *px = row + size_t(sx) * 4u;
                    const uint16_t r5 = uint16_t(px[0] >> 3);
                    const uint16_t g5 = uint16_t(px[1] >> 3);
                    const uint16_t b5 = uint16_t(px[2] >> 3);
                    outRow[x] = uint16_t((r5 << 11) | (g5 << 6) | (b5 << 1) | 1u);
                }
            }
            else {
                for (uint32_t x = 0; x < width; x++) {
                    const uint32_t sx = srcX0 + std::min(srcW - 1u, uint32_t((uint64_t(x) * 2u + 1u) * srcW / (uint64_t(width) * 2u)));
                    const uint16_t *px = reinterpret_cast<const uint16_t *>(row + size_t(sx) * 8u);
                    const uint16_t r5 = uint16_t(px[0] >> 11);
                    const uint16_t g5 = uint16_t(px[1] >> 11);
                    const uint16_t b5 = uint16_t(px[2] >> 11);
                    outRow[x] = uint16_t((r5 << 11) | (g5 << 6) | (b5 << 1) | 1u);
                }
            }
        }

        rb->unmap();

        auto markIgnore = [&](uint32_t phys) {
            if (phys == 0) return;
            auto it = state->framebufferManager.framebuffers.find(phys);
            if (it != state->framebufferManager.framebuffers.end()) {
                it->second.ijimIgnoreNextRamDiff = true;
            }
        };
        markIgnore(fbFrontPhys);
        markIgnore(fbBackPhys);
        return true;
    }

    void Application::destroyShaderCache() {
        workloadQueue->waitForWorkloadId(state->workloadId);
        presentQueue->waitForPresentId(state->presentId);
        workloadQueue->waitForIdle();
        presentQueue->waitForIdle();
        rasterShaderCache->waitForAll();
        rasterShaderCache->destroyAll();
    }

    void Application::updateMultisampling() {
#   if SAMPLE_LOCATIONS_REQUIRED
        // This operation does nothing if sample locations isn't supported.
        if (!device->getCapabilities().sampleLocations) {
            return;
        }
#   endif

        const RenderSampleCounts colorSampleCounts = device->getSampleCountsSupported(RenderTarget::colorBufferFormat(shaderLibrary->usesHDR));
        const RenderSampleCounts depthSampleCounts = device->getSampleCountsSupported(RenderTarget::depthBufferFormat());
        const RenderSampleCounts commonSampleCounts = colorSampleCounts & depthSampleCounts;
        if ((userConfig.antialiasing != UserConfiguration::Antialiasing::None) && ((commonSampleCounts & userConfig.msaaSampleCount()) == 0)) {
            if (userConfig.antialiasing == UserConfiguration::Antialiasing::MSAA2X && ((commonSampleCounts & RenderSampleCount::COUNT_4) != 0)) {
                userConfig.antialiasing = UserConfiguration::Antialiasing::MSAA4X;
            }
            else if (userConfig.antialiasing == UserConfiguration::Antialiasing::MSAA8X && ((commonSampleCounts & RenderSampleCount::COUNT_4) != 0)) {
                userConfig.antialiasing = UserConfiguration::Antialiasing::MSAA4X;
            }
            else if ((commonSampleCounts & RenderSampleCount::COUNT_2) != 0) {
                userConfig.antialiasing = UserConfiguration::Antialiasing::MSAA2X;
            }
            else {
                userConfig.antialiasing = UserConfiguration::Antialiasing::None;
            }
        }

        // Destroy shader cache by waiting for the queues to be idle.
        destroyShaderCache();

        // Recreate the multisampling shaders on the shader library.
        const RenderMultisampling multisampling = RasterShader::generateMultisamplingPattern(userConfig.msaaSampleCount(), device->getCapabilities().sampleLocations);
        shaderLibrary->setupMultisamplingShaders(renderInterface.get(), device.get(), multisampling);

        // Set up shader cache again with new ubershaders.
        rasterShaderCache->setup(device.get(), renderInterface->getCapabilities().shaderFormat, shaderLibrary.get(), multisampling);

        // Destroy the render target managers for both the state and the queues and configure them with the new multisampling.
        // This also implies the destruction of the contents of the framebuffer managers too.
        sharedQueueResources->updateMultisampling(multisampling);
        workloadQueue->updateMultisampling();
        state->updateMultisampling();

        // Wait for all pipelines of the ubershader to be ready again.
        rasterShaderCache->shaderUber->waitForPipelineCreation();
    }

#ifdef _WIN32
    bool Application::windowMessageFilter(unsigned int message, WPARAM wParam, LPARAM lParam) {
        if (userConfig.developerMode && (presentQueue != nullptr) && (state != nullptr) && !FileDialog::isOpen) {
            const std::lock_guard lock(presentQueue->inspectorMutex);
            if ((presentQueue->inspector != nullptr) && presentQueue->inspector->handleMessage(message, wParam, lParam)) {
                return true;
            }
        }

        switch (message) {
        case WM_KEYDOWN: {
            switch (wParam) {
            case VK_F1:
                processDeveloperShortcut(DeveloperShortcut::Inspector);
                return true;
            case VK_F2:
                processDeveloperShortcut(DeveloperShortcut::RayTracing);
                return true;
            case VK_F3:
                processDeveloperShortcut(DeveloperShortcut::ViewRDRAM);
                return true;
            case VK_F4:
                processDeveloperShortcut(DeveloperShortcut::Replacements);
                return true;
            default:
                // Unknown shortcut.
                break;
            }
        }
        };

        return false;
    }
#endif

#if !defined(__ANDROID__)
    bool Application::sdlEventFilter(SDL_Event *event) {
#   if RT64_ENABLE_INSPECTOR
        if (userConfig.developerMode && (presentQueue != nullptr) && (state != nullptr) && !FileDialog::isOpen) {
            const std::lock_guard lock(presentQueue->inspectorMutex);
            if ((presentQueue->inspector != nullptr) && presentQueue->inspector->handleSdlEvent(event)) {
                return true;
            }
        }
#   endif

        if (event->type == SDL_EVENT_KEY_DOWN) {
            switch (event->key.scancode) {
            case SDL_SCANCODE_F1:
                processDeveloperShortcut(DeveloperShortcut::Inspector);
                return true;
            case SDL_SCANCODE_F2:
                processDeveloperShortcut(DeveloperShortcut::RayTracing);
                return true;
            case SDL_SCANCODE_F3:
                processDeveloperShortcut(DeveloperShortcut::ViewRDRAM);
                return true;
            case SDL_SCANCODE_F4:
                processDeveloperShortcut(DeveloperShortcut::Replacements);
                return true;
            default:
                // Don't filter the key event.
                break;
            }
        }

        return false;
    }
#endif

    bool Application::usesWindowMessageFilter() {
        return userConfig.developerMode;
    }

    void Application::processDeveloperShortcut(DeveloperShortcut developerShortcut) {
        switch (developerShortcut) {
        case DeveloperShortcut::Inspector: {
#   if RT64_ENABLE_INSPECTOR
            if (userConfig.developerMode) {
                const std::lock_guard lock(presentQueue->inspectorMutex);
                if (presentQueue->inspector == nullptr) {
                    presentQueue->inspector = std::make_unique<Inspector>(device.get(), swapChain.get(), chosenGraphicsAPI, appWindow->sdlWindow);
                    if (!userPaths.isEmpty()) {
                        presentQueue->inspector->setIniPath(userPaths.imguiPath);
                    }

                    freeCamClearQueued = true;
                }
                else if (presentQueue->inspector != nullptr) {
                    presentQueue->inspector.reset(nullptr);
                }
            }
            else {
                fprintf(stdout, "Inspector is not available: developer mode is not enabled in the configuration.\n");
            }
#   endif
            break;
        }
        case DeveloperShortcut::RayTracing: {
            workloadQueue->rtEnabled = !workloadQueue->rtEnabled;
            break;
        }
        case DeveloperShortcut::ViewRDRAM: {
            presentQueue->viewRDRAM = !presentQueue->viewRDRAM;
            break;
        }
        case DeveloperShortcut::Replacements: {
            textureCache->textureMap.replacementMapEnabled = !textureCache->textureMap.replacementMapEnabled;
            break;
        }
        default:
            break;
        };
    }

    void Application::end() {
#   if SCRIPT_ENABLED
        if (currentScript != nullptr) {
            currentScript->finalize();
        }
#   endif

        state.reset();
        workloadQueue.reset();
        presentQueue.reset();

        // Drain all in-flight GPU submissions and presents before destroying
        // buffers, textures, swapchain images, or the Vulkan device.
        if (device != nullptr) {
            device->waitIdle();
        }

        // Call the deinit hook if one was attached.
        RenderHookDeinit *deinitHook = GetRenderHookDeinit();
        if (deinitHook != nullptr) {
            deinitHook();
        }

        drawDataUploader.reset();
        transformsUploader.reset();
        tilesUploader.reset();
        workloadExtrasUploader.reset();
        workloadVelocityUploader.reset();
        workloadTilesUploader.reset();
        sharedQueueResources.reset();
        rasterShaderCache.reset();
#   if RT_ENABLED
        rtShaderCache.reset();
        blueNoiseTexture.texture.reset();
#   endif
        textureCache.reset();
        framebufferGraphicsWorker.reset();
        textureDirectWorker.reset();
        textureCopyWorker.reset();
        swapChain.reset();
        workloadGraphicsWorker.reset();
        presentGraphicsWorker.reset();
        // Save Vulkan pipeline cache before destroying the device.
        if (device != nullptr && !userPaths.isEmpty() && checkDirectoryCreated(userPaths.dataPath)) {
            std::filesystem::path cachePath = userPaths.dataPath / "rt64_vk_pipeline_cache.bin";
            device->savePipelineCache(cachePath.string().c_str());
        }

        shaderLibrary.reset();
        device.reset();
        renderInterface.reset();

#   if RT64_ENABLE_INSPECTOR
        FileDialog::finish();
#   endif
    }

    bool Application::loadConfiguration() {
        if (!appConfig.useConfigurationFile || userPaths.isEmpty()) {
            return false;
        }

        std::ifstream cfgStream(userPaths.configurationPath, std::ios_base::in);
        if (!cfgStream.is_open()) {
            return false;
        }

        bool readConfig = ConfigurationJSON::read(userConfig, cfgStream);
        userConfig.validate();
        return readConfig;
    }

    bool Application::saveConfiguration() {
        if (!appConfig.useConfigurationFile || userPaths.isEmpty() || !checkDirectoryCreated(userPaths.dataPath)) {
            return false;
        }

        std::ofstream cfgStream(userPaths.configurationPath, std::ios_base::out);
        if (!cfgStream.is_open()) {
            return false;
        }

        return ConfigurationJSON::write(userConfig, cfgStream);
    }

    bool Application::checkDirectoryCreated(const std::filesystem::path &path) {
        std::filesystem::path dirPath(path);
        return std::filesystem::is_directory(dirPath) || std::filesystem::create_directories(dirPath);
    }

    void Application::updateUserConfig(bool discardFBs) {
        sharedQueueResources->setUserConfig(userConfig, discardFBs);
    }

    void Application::updateEmulatorConfig() {
        sharedQueueResources->setEmulatorConfig(emulatorConfig);
    }

    void Application::updateEnhancementConfig() {
        sharedQueueResources->setEnhancementConfig(enhancementConfig);
    }

    void Application::setFullScreen(bool fullscreen) {
        appWindow->setFullScreen(fullscreen);
    }

    uint64_t Application::presentedFrameCount() const {
        return presentQueue ? presentQueue->presentCount.load(std::memory_order_relaxed) : 0ull;
    }

    uint32_t Application::detectedRefreshRate() const {
        if (!sharedQueueResources) return 0u;
        const std::scoped_lock lock(sharedQueueResources->configurationMutex);
        return sharedQueueResources->swapChainRate;
    }
};
