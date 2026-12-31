//
// RT64
//

#include "rt64_vi_renderer.h"

#include <algorithm>

#include "shared/rt64_hlsl.h"
#include "shared/rt64_video_interface.h"

#if RT64_ENABLE_INSPECTOR
extern "C" void pc_interactive_viewport_insets(float *top_px, float *bottom_px);
#endif

namespace RT64 {
    // VIRenderer

    VIRenderer::VIRenderer() { }

    VIRenderer::~VIRenderer() { }

    inline hlslpp::float2 computeHDSize(hlslpp::float2 sdSize, hlslpp::float2 resolutionScale, uint32_t downsamplingScale) {
        return (sdSize * resolutionScale) / float(downsamplingScale);
    }

    inline hlslpp::float2 fromSDtoHD(hlslpp::float2 coordinate, hlslpp::float2 sdSize, hlslpp::float2 hdSize) {
        const hlslpp::float2 relativeScale = hdSize / sdSize;
        return coordinate * relativeScale;
    }

    inline hlslpp::float2 fromHDtoWindow(hlslpp::float2 coordinate, hlslpp::float2 hdSize, hlslpp::float2 windowSize, int presentFit) {
        const hlslpp::float2 hdCenter = hdSize / 2;
        const hlslpp::float2 windowCenter = windowSize / 2;
        const hlslpp::float2 relativeCoordinate = { coordinate.x - hdCenter.x, coordinate.y - hdCenter.y };

        if (presentFit == 2) {
            return {
                windowCenter.x + relativeCoordinate.x * (windowSize.x / hdSize.x),
                windowCenter.y + relativeCoordinate.y * (windowSize.y / hdSize.y)
            };
        }

        float relativeScale;
        if (presentFit == 1) {
            // Zoom/Crop: fill the entire window keeping aspect ratio (crops overflow cleanly via scissor).
            if ((windowSize.x / windowSize.y) > (hdSize.x / hdSize.y)) {
                relativeScale = windowSize.x / hdSize.x;
            } else {
                relativeScale = windowSize.y / hdSize.y;
            }
        } else {
            // Fit (default): pillarbox or letterbox so the full frame is visible.
            if ((windowSize.x / windowSize.y) > (hdSize.x / hdSize.y)) {
                relativeScale = windowSize.y / hdSize.y;
            } else {
                relativeScale = windowSize.x / hdSize.x;
            }
        }

        return windowCenter + relativeCoordinate * relativeScale;
    }

    void VIRenderer::render(const RenderParams &p) {
        const ShaderRecord *shader = nullptr;
        const RenderSampler *sampler = nullptr;
        switch (p.filtering) {
        case UserConfiguration::Filtering::Nearest:
            shader = &p.shaderLibrary->videoInterfaceNearest;
            sampler = p.shaderLibrary->samplerLibrary.nearest.borderBorder.get();
            break;
        case UserConfiguration::Filtering::AntiAliasedPixelScaling:
            shader = &p.shaderLibrary->videoInterfacePixel;
            sampler = p.shaderLibrary->samplerLibrary.linear.borderBorder.get();
            break;
        case UserConfiguration::Filtering::Linear:
        default:
            shader = &p.shaderLibrary->videoInterfaceLinear;
            sampler = p.shaderLibrary->samplerLibrary.linear.borderBorder.get();
            break;
        }

        if ((descriptorSet == nullptr) || (descriptorSetSampler != sampler)) {
            descriptorSet = std::make_unique<VideoInterfaceDescriptorSet>(sampler, p.device);
            descriptorSetSampler = sampler;
        }

        descriptorSet->setTexture(descriptorSet->gInput, p.texture, RenderTextureLayout::SHADER_READ);

        RenderViewport viewport;
        RenderRect scissor;
        getViewportAndScissor(p.swapChain, *p.vi, p.resolutionScale, p.downsamplingScale, p.removeBlackBorders, viewport, scissor, p.presentFit);
        p.commandList->setViewports(viewport);
        p.commandList->setScissors(scissor);

        interop::VideoInterfaceCB pushConstants;
        pushConstants.videoResolution = computeHDSize(hlslpp::float2(p.vi->fbSize()), p.resolutionScale, p.downsamplingScale);
        pushConstants.textureResolution = { float(p.textureWidth), float(p.textureHeight) };
        pushConstants.gamma = p.vi->gamma();

        p.commandList->setPipeline(shader->pipeline.get());
        p.commandList->setGraphicsPipelineLayout(shader->pipelineLayout.get());
        p.commandList->setGraphicsDescriptorSet(descriptorSet->get(), 0);
        p.commandList->setGraphicsPushConstants(0, &pushConstants);
        p.commandList->setVertexBuffers(0, nullptr, 0, nullptr);
        p.commandList->drawInstanced(3, 1, 0, 0);
    }

    void VIRenderer::getViewportAndScissor(const RenderSwapChain *swapChain, const VI &vi, hlslpp::float2 resolutionScale, uint32_t downsamplingScale, bool removeBlackBorders, RenderViewport &viewport, RenderRect &scissor, int presentFit) {
        // We define three different coordinate spaces to work with to translate the VI parameters into the Window.
        //
        // VideoSD: This corresponds to the SD TV Scanline space, which is what the VI natively works on.
        // 
        // VideoHD: This corresponds to what the imaginary "HD" TV would be if it supported the amount of scanlines
        // desired by the resolution scale (divided by the downsampling scale) and a wider aspect ratio.
        // 
        // Window: The native coordinate space of the device's render target.
        //
        // The provided buffer doesn't necessarily have the same dimensions that the VI will sample to display it 
        // on the screen. To work around that, the viewport the buffer will be drawn in will be expanded so only
        // the region of interest is rendered. A scissor will cut it off correctly according to the coordinates
        // specified by the VI.
        // [IJIM anamorphic VI] N64 VI framebuffers can have non-square pixels
        // (e.g. IJIM's 400x448 and 512x448 interlaced modes stretched across
        // 640x442 active NTSC scanlines via VI xScale/yScale). Use the VI's
        // active scan region (hEnd - hStart, vEnd - vStart) as VideoSD so
        // anamorphic resolutions present at their true 4:3 TV aspect ratio.
        const uint32_t hSpan = (vi.hRegion.hEnd > vi.hRegion.hStart) ? (vi.hRegion.hEnd - vi.hRegion.hStart) : 0;
        const uint32_t vSpan = (vi.vRegion.vEnd > vi.vRegion.vStart) ? (vi.vRegion.vEnd - vi.vRegion.vStart) : 0;
        const hlslpp::float2 activeScanSize = ((hSpan > 0) && (vSpan > 0))
            ? hlslpp::float2(float(hSpan), float(vSpan))
            : hlslpp::float2(vi.fbSize());
        const hlslpp::float2 sdSize = removeBlackBorders ? activeScanSize : hlslpp::float2(320.0f, 240.0f);
        const hlslpp::float2 hdSize = computeHDSize(sdSize, resolutionScale, downsamplingScale);
        float topInset = 0.0f;
        float bottomInset = 0.0f;
#if RT64_ENABLE_INSPECTOR
        pc_interactive_viewport_insets(&topInset, &bottomInset);
#endif
        if (topInset < 0.0f) topInset = 0.0f;
        if (bottomInset < 0.0f) bottomInset = 0.0f;
        const float rawW = float(swapChain->getWidth());
        const float rawH = float(swapChain->getHeight());
        if (topInset + bottomInset >= rawH - 16.0f) {
            topInset = 0.0f;
            bottomInset = 0.0f;
        }
        const hlslpp::float2 windowSize = { rawW, rawH - topInset - bottomInset };
        const hlslpp::float2 windowOffset = { 0.0f, topInset };

        // Query the VI for the current rendering area.
        hlslpp::float4 viViewRect = vi.viewRectangle() * sdSize.xyxy;
        hlslpp::float4 viCropRect = vi.cropRectangle() * sdSize.xyxy;

        // Scale all the rectangles to the space of the Window.
        hlslpp::float2 topLeftViewport = fromSDtoHD({ float(viViewRect.x), float(viViewRect.y) }, sdSize, hdSize);
        hlslpp::float2 bottomRightViewport = fromSDtoHD({ float(viViewRect.x + viViewRect.z), float(viViewRect.y + viViewRect.w) }, sdSize, hdSize);
        topLeftViewport = windowOffset + fromHDtoWindow(topLeftViewport, hdSize, windowSize, presentFit);
        bottomRightViewport = windowOffset + fromHDtoWindow(bottomRightViewport, hdSize, windowSize, presentFit);

        hlslpp::float2 topLeftScissor = fromSDtoHD({ float(viCropRect.x), float(viCropRect.y) }, sdSize, hdSize);
        hlslpp::float2 bottomRightScissor = fromSDtoHD({ float(viCropRect.x + viCropRect.z), float(viCropRect.y + viCropRect.w) }, sdSize, hdSize);
        topLeftScissor = windowOffset + fromHDtoWindow(topLeftScissor, hdSize, windowSize, presentFit);
        bottomRightScissor = windowOffset + fromHDtoWindow(bottomRightScissor, hdSize, windowSize, presentFit);

        const float scMinX = 0.0f;
        const float scMaxX = rawW;
        const float scMinY = topInset;
        const float scMaxY = rawH - bottomInset;
        const float scL = std::max(scMinX, std::min(scMaxX, float(topLeftScissor.x)));
        const float scT = std::max(scMinY, std::min(scMaxY, float(topLeftScissor.y)));
        const float scR = std::max(scL,    std::min(scMaxX, float(bottomRightScissor.x)));
        const float scB = std::max(scT,    std::min(scMaxY, float(bottomRightScissor.y)));

        viewport = RenderViewport(topLeftViewport.x, topLeftViewport.y, bottomRightViewport.x - topLeftViewport.x, bottomRightViewport.y - topLeftViewport.y);
        scissor = RenderRect(lround(scL), lround(scT), lround(scR), lround(scB));
    }
};