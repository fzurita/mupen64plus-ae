//
// RT64
//

#include "rt64_inspector.h"

#include <algorithm>
#include <iomanip>

#include "im3d/im3d.h"
#include "im3d/im3d_math.h"
#include "imgui/imgui.h"
#include "implot/implot.h"

// Volk must be included before the ImGui Vulkan backend.
#include "plume_vulkan.h"

#include "imgui/backends/imgui_impl_sdl3.h"
#include "imgui/backends/imgui_impl_vulkan.h"

#if defined(_WIN32)
#   include "imgui/backends/imgui_impl_dx12.h"
#   include "imgui/backends/imgui_impl_win32.h"
#   include "utf8conv/utf8conv.h"
#endif

#if defined(__APPLE__)
#   include "imgui/backends/imgui_impl_metal.h"
#endif

#if defined(_WIN32)
#   include "plume_d3d12.h"
#endif

#if defined(__APPLE__)
#   include "plume_metal.h"
#endif

// [ws2Window] pc_port chrome overlay callback (single-window merge).
// Defined in pc_port/src/interactive/pc_interactive.cpp (interactive
// builds); a strong no-op stub lives in pc_port/src/gfx/
// pc_gfx_rt64.cpp for every non-interactive RT64 build. Called from
// Inspector::newFrame below between ImGui::NewFrame() and
// endFrame()/Render() — the sole ImGui-widget thread for our chrome.
extern "C" void pc_interactive_draw_overlay(void);

static std::string IniFilenameUTF8;

#ifdef _WIN32
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);
#endif

static void checkVulkanResult(VkResult res) {
    if (res == 0) {
        return;
    }

    fprintf(stderr, "ImGui Vulkan Backend failed with error code 0x%X.\n", res);
}

namespace RT64 {
    struct VulkanContext {
        VkDevice device = VK_NULL_HANDLE;
        VkRenderPass renderPass = VK_NULL_HANDLE;

        ~VulkanContext() {
            if (renderPass != VK_NULL_HANDLE) {
                vkDestroyRenderPass(device, renderPass, nullptr);
            }
        }
    };

    // Inspector

    Inspector::Inspector(RenderDevice *device, const RenderSwapChain *swapChain, UserConfiguration::GraphicsAPI graphicsAPI, SDL_Window *sdlWindow) {
        assert(device != nullptr);
        assert(swapChain != nullptr);

        this->device = device;
        this->swapChain = swapChain;
        this->graphicsAPI = graphicsAPI;
        this->sdlWindow = sdlWindow;

        IMGUI_CHECKVERSION();

        ImGui::CreateContext();
        ImPlot::CreateContext();
        ImGui::StyleColorsDark();

        // [dpiFont] Load a scalable system TrueType font (fallback: vector
        // default) before the first NewFrame() so ImGui 1.93's dynamic font
        // atlas rasterizes crisp glyphs at any Windows/Linux DPI scale.
        {
            ImGuiIO &io = ImGui::GetIO();
            static const char *kFonts[] = {
#           ifdef _WIN32
                "C:\\Windows\\Fonts\\segoeui.ttf",
                "C:\\Windows\\Fonts\\arial.ttf",
#           else
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
#           endif
            };
            bool loaded = false;
            for (const char *fp : kFonts) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(fp, ec)) {
                    if (io.Fonts->AddFontFromFileTTF(fp, 15.0f) != nullptr) {
                        loaded = true;
                        break;
                    }
                }
            }
            if (!loaded) {
                io.Fonts->AddFontDefaultVector();
            }
        }

        if (sdlWindow != nullptr) {
            ImGui_ImplSDL3_InitForOther(sdlWindow);
            // [padLock] Never let ImGui poll gamepads. Inspector::newFrame runs
            // under presentQueue->inspectorMutex; ImGui_ImplSDL3_UpdateGamepads
            // would call SDL_GetGamepadButton (takes SDL's joystick lock) while
            // SDL's joystick thread holds that lock and blocks in our event
            // filter on inspectorMutex -> lock-order deadlock on first stick
            // motion (Windows). Manual mode with an empty list before the
            // first frame means no SDL joystick call ever happens here.
            ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_Manual, nullptr, 0);
        }
        else {
#       ifdef _WIN32
            RenderWindow renderWindow = swapChain->getWindow();
            ImGui_ImplWin32_Init(renderWindow);
#       endif
        }

        switch (graphicsAPI) {
        case UserConfiguration::GraphicsAPI::D3D12: {
#       ifdef _WIN32
            D3D12Device *interfaceDevice = static_cast<D3D12Device *>(device);
            RenderDescriptorRange descriptorRange(RenderDescriptorRangeType::TEXTURE, 0, 1);
            descriptorSet = interfaceDevice->createDescriptorSet(RenderDescriptorSetDesc(&descriptorRange, 1));

            D3D12DescriptorSet *interfaceDescriptorSet = static_cast<D3D12DescriptorSet *>(descriptorSet.get());
            const D3D12SwapChain *interfaceSwapChain = static_cast<const D3D12SwapChain *>(swapChain);
            const D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = interfaceDevice->viewHeapAllocator->getCPUHandleAt(interfaceDescriptorSet->viewAllocation.offset);
            const D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle = interfaceDevice->viewHeapAllocator->getGPUHandleAt(interfaceDescriptorSet->viewAllocation.offset);
            ImGui_ImplDX12_InitInfo initInfo;
            initInfo.Device = interfaceDevice->d3d;
            initInfo.CommandQueue = interfaceSwapChain->commandQueue->d3d;
            initInfo.NumFramesInFlight = 2;
            initInfo.RTVFormat = interfaceSwapChain->nativeFormat;
            initInfo.SrvDescriptorHeap = interfaceDevice->viewHeapAllocator->heap;
            initInfo.LegacySingleSrvCpuDescriptor = cpuHandle;
            initInfo.LegacySingleSrvGpuDescriptor = gpuHandle;

            ImGui_ImplDX12_Init(&initInfo);
#       else
            assert(false && "Unsupported Graphics API.");
            return;
#       endif
            break;
        }
        case UserConfiguration::GraphicsAPI::Vulkan: {
            VulkanDevice *interfaceDevice = static_cast<VulkanDevice *>(device);
            const VulkanSwapChain *interfaceSwapChain = static_cast<const VulkanSwapChain *>(swapChain);
            ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_2, [](const char *functionName, void *vulkanInstance) {
                return vkGetInstanceProcAddr(*(reinterpret_cast<VkInstance *>(vulkanInstance)), functionName);
            }, &interfaceDevice->renderInterface->instance);

            std::unordered_map<VkDescriptorType, uint32_t> typeCounts;
            typeCounts[VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER] = 1;
            
            vulkanContext = std::make_unique<VulkanContext>();
            vulkanContext->device = interfaceDevice->vk;
            vulkanContext->renderPass = VulkanGraphicsPipeline::createRenderPass(interfaceDevice, &interfaceSwapChain->pickedSurfaceFormat.format, 1, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

            ImGui_ImplVulkan_InitInfo initInfo = {};
            initInfo.Instance = interfaceDevice->renderInterface->instance;
            initInfo.PhysicalDevice = interfaceDevice->physicalDevice;
            initInfo.Device = vulkanContext->device;
            initInfo.QueueFamily = interfaceSwapChain->commandQueue->familyIndex;
            initInfo.Queue = interfaceSwapChain->commandQueue->queue->vk;
            initInfo.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE;
            initInfo.MinImageCount = 2;
            initInfo.ImageCount = 2;
            initInfo.CheckVkResultFn = &checkVulkanResult;
            initInfo.PipelineInfoMain.RenderPass = vulkanContext->renderPass;

            ImGui_ImplVulkan_Init(&initInfo);
            break;
        }
        case UserConfiguration::GraphicsAPI::Metal: {
#       ifdef __APPLE__
            MetalDevice *interfaceDevice = static_cast<MetalDevice *>(device);
            ImGui_ImplMetal_Init(interfaceDevice->mtl);
            ImGui_ImplMetal_CreateDeviceObjects(interfaceDevice->mtl);
#       else
            assert(false && "Unsupported Graphics API.");
#       endif
            break;
        }
        default:
            assert(false && "Unknown Graphics API.");
            return;
        }
    }

    Inspector::~Inspector() {
        switch (graphicsAPI) {
        case UserConfiguration::GraphicsAPI::D3D12: {
#       ifdef _WIN32
            ImGui_ImplDX12_Shutdown();
#       else
            assert(false && "Unsupported Graphics API.");
#       endif
            break;
        }
        case UserConfiguration::GraphicsAPI::Vulkan: {
            ImGui_ImplVulkan_Shutdown();
            vulkanContext.reset(nullptr);
            break;
        }
        case UserConfiguration::GraphicsAPI::Metal: {
#       if defined(__APPLE__)
            ImGui_ImplMetal_Shutdown();
#       else
            assert(false && "Unsupported Graphics API.");
#       endif
            break;
        }
        default:
            assert(false && "Unknown Graphics API.");
            break;
        }

        if (sdlWindow != nullptr) {
            ImGui_ImplSDL3_Shutdown();
        }
        else {
#       ifdef _WIN32
            ImGui_ImplWin32_Shutdown();
#       endif
        }

        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }

    void Inspector::setIniPath(const std::filesystem::path &path) {
        ImGuiIO &io = ImGui::GetIO();
        IniFilenameUTF8 = path.u8string();
        io.IniFilename = IniFilenameUTF8.c_str();
    }
    
    void Inspector::newFrame(RenderWorker *worker) {
        assert(worker != nullptr);

        frameMutex.lock();
        
        if (sdlWindow != nullptr) {
            // Drain SDL input events queued from the main thread's sdlEventFilter
            // safely on the ImGui frame thread so high-FPS / Turbo frames never
            // race ImGui::GetIO().InputEventsQueue and drop menu clicks.
            std::vector<SDL_Event> localEvents;
            {
                std::lock_guard<std::mutex> evLock(sdlEventMutex);
                localEvents.swap(pendingSdlEvents);
            }
            for (const SDL_Event &ev : localEvents) {
                ImGui_ImplSDL3_ProcessEvent(&ev);
            }
            ImGui_ImplSDL3_NewFrame();
        }
        else {
#       ifdef _WIN32
            ImGui_ImplWin32_NewFrame();
#       endif
        }

        switch (graphicsAPI) {
        case UserConfiguration::GraphicsAPI::D3D12: {
#       ifdef _WIN32
            ImGui_ImplDX12_NewFrame();
#       else
            assert(false && "Unsupported Graphics API.");
#       endif
            break;
        }
        case UserConfiguration::GraphicsAPI::Vulkan: {
            ImGui_ImplVulkan_NewFrame();
            break;
        }
        case UserConfiguration::GraphicsAPI::Metal: {
#       if defined(__APPLE__)
            // New frame is delayed until the draw because it requires a render pass descriptor.
#       else
            assert(false && "Unsupported Graphics API.");
#       endif
            break;
        }
        default:
            assert(false && "Unknown Graphics API.");
            break;
        }

        ImGui::NewFrame();
        Im3d::NewFrame();

        // [ws2Window] pc_port chrome (File/Settings/Help menus, status
        // bar) drawn through RT64's own ImGui/Vulkan inspector pipeline
        // on this same swapchain — ONE window, ONE context. Replaces
        // the Phase-2a placeholder overlay from rt64_sdl3.patch. The
        // callback must only issue widgets (no NewFrame/Render); all
        // cross-thread state is atomics in pc_interactive.cpp.
        pc_interactive_draw_overlay();
        ImGuiIO &io = ImGui::GetIO();
        wantCaptureKeyboard.store(io.WantCaptureKeyboard, std::memory_order_relaxed);
        wantCaptureMouse.store(io.WantCaptureMouse, std::memory_order_relaxed);
    }

    void Inspector::endFrame() {
        ImGui::Render();
        Im3d::EndFrame();
        frameMutex.unlock();
    }

    void Inspector::draw(RenderCommandList *commandList) {
        const std::lock_guard<std::mutex> frameLock(frameMutex);
        ImDrawData *drawData = ImGui::GetDrawData();
        if (drawData != nullptr) {
            switch (graphicsAPI) {
            case UserConfiguration::GraphicsAPI::D3D12: {
#       ifdef _WIN32
                D3D12CommandList *interfaceCommandList = static_cast<D3D12CommandList *>(commandList);
                interfaceCommandList->checkDescriptorHeaps();
                ImGui_ImplDX12_RenderDrawData(drawData, interfaceCommandList->d3d);
#       else
                assert(false && "Unsupported Graphics API.");
#       endif
                break;
            }
            case UserConfiguration::GraphicsAPI::Vulkan: {
                VulkanCommandList *interfaceCommandList = static_cast<VulkanCommandList *>(commandList);
                ImGui_ImplVulkan_RenderDrawData(drawData, interfaceCommandList->vk);
                break;
            }
            case UserConfiguration::GraphicsAPI::Metal: {
#       if defined(__APPLE__)
                NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
                MetalCommandList *interfaceCommandList = static_cast<MetalCommandList *>(commandList);
                interfaceCommandList->checkActiveRenderEncoder();

                // Create a render pass descriptor for the only color target in the swap chain.
                MTL::RenderPassDescriptor *renderDescriptor = MTL::RenderPassDescriptor::renderPassDescriptor();
                MTL::RenderPassColorAttachmentDescriptor *colorAttachment = renderDescriptor->colorAttachments()->object(0);
                colorAttachment->setTexture(interfaceCommandList->targetFramebuffer->colorAttachments[0].getTexture());
                colorAttachment->setLoadAction(MTL::LoadActionLoad);
                colorAttachment->setStoreAction(MTL::StoreActionStore);

                ImGui_ImplMetal_NewFrame(renderDescriptor);
                ImGui_ImplMetal_RenderDrawData(drawData, interfaceCommandList->mtl, interfaceCommandList->activeRenderEncoder);
                pool->release();
#       else
                assert(false && "Unsupported Graphics API.");
#       endif
                break;
            }
            default:
                assert(false && "Unknown Graphics API.");
                break;
            }
        }
    }

#ifdef _WIN32
    bool Inspector::handleMessage(UINT msg, WPARAM wParam, LPARAM lParam) {
        return ImGui_ImplWin32_WndProcHandler(swapChain->getWindow(), msg, wParam, lParam);
    }
#endif

    bool Inspector::handleSdlEvent(SDL_Event *event) {
        assert((sdlWindow != nullptr) && "SDL Events shouldn't be handled if SDL was not used.");

        if (event == nullptr) {
            return false;
        }
        {
            std::lock_guard<std::mutex> evLock(sdlEventMutex);
            if (pendingSdlEvents.size() < 4096) {
                pendingSdlEvents.push_back(*event);
            }
        }
        if ((event->type == SDL_EVENT_KEY_DOWN) || (event->type == SDL_EVENT_KEY_UP)) {
            return wantCaptureKeyboard.load(std::memory_order_relaxed);
        }
        else if ((event->type == SDL_EVENT_MOUSE_MOTION) || (event->type == SDL_EVENT_MOUSE_BUTTON_DOWN) || (event->type == SDL_EVENT_MOUSE_BUTTON_UP) || (event->type == SDL_EVENT_MOUSE_WHEEL)) {
            return wantCaptureMouse.load(std::memory_order_relaxed);
        }
        return false;
    }
};
