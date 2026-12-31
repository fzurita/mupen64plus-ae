
//;
// RT64
//

#if defined(_WIN32)

#include "rt64_shader_compiler.h"

#include "common/rt64_common.h"

/* [IJIM pcWinDeploy mingw-xbuild] MinGW GCC emits references to
 * __mingw_uuidof<IDxc*>() specializations that are never instantiated
 * for these vendored interfaces (link: undefined reference). Pass the
 * IIDs explicitly under MinGW — values transcribed from the
 * CROSS_PLATFORM_UUIDOF specs in contrib/dxc/inc/dxcapi.h. MSVC and
 * other compilers keep __uuidof exactly as upstream. */
#if defined(__MINGW32__)
static const GUID IJIM_IID_IDxcCompiler = {0x8c210bf3, 0x011f, 0x4422, {0x8d, 0x70, 0x6f, 0x9a, 0xcb, 0x8d, 0xb6, 0x17}};
static const GUID IJIM_IID_IDxcUtils = {0x4605c4cb, 0x2019, 0x492a, {0xad, 0xa4, 0x65, 0xf2, 0x0b, 0xb7, 0xd6, 0x7f}};
static const GUID IJIM_IID_IDxcLinker = {0xf1b5be2a, 0x62dd, 0x4327, {0xa1, 0xc2, 0x42, 0xac, 0x1e, 0x1e, 0x78, 0xe6}};
#define IJIM_UUIDOF_IDxcCompiler (IJIM_IID_IDxcCompiler)
#define IJIM_UUIDOF_IDxcUtils (IJIM_IID_IDxcUtils)
#define IJIM_UUIDOF_IDxcLinker (IJIM_IID_IDxcLinker)
#else
#define IJIM_UUIDOF_IDxcCompiler __uuidof(IDxcCompiler)
#define IJIM_UUIDOF_IDxcUtils __uuidof(IDxcUtils)
#define IJIM_UUIDOF_IDxcLinker __uuidof(IDxcLinker)
#endif

namespace RT64 {
    // ShaderCompiler

    ShaderCompiler::ShaderCompiler() {
        HRESULT res = DxcCreateInstance(CLSID_DxcCompiler, IJIM_UUIDOF_IDxcCompiler, (void **)(&dxcCompiler));
        if (FAILED(res)) {
            fprintf(stderr, "DxcCreateInstance(DxcCompiler) failed with error code 0x%lX.\n", res);
            return;
        }

        res = DxcCreateInstance(CLSID_DxcUtils, IJIM_UUIDOF_IDxcUtils, (void **)(&dxcUtils));
        if (FAILED(res)) {
            fprintf(stderr, "DxcCreateInstance(DxcUtils) failed with error code 0x%lX.\n", res);
            return;
        }
    }

    ShaderCompiler::~ShaderCompiler() {
        if (dxcCompiler != nullptr) {
            dxcCompiler->Release();
        }

        if (dxcUtils != nullptr) {
            dxcUtils->Release();
        }
    }

    static void checkResultForError(IDxcOperationResult *result) {
        HRESULT resultCode;
        result->GetStatus(&resultCode);
        if (FAILED(resultCode)) {
            IDxcBlobEncoding *error;
            HRESULT hr = result->GetErrorBuffer(&error);
            if (FAILED(hr)) {
                throw std::runtime_error("Failed to get shader compiler error");
            }

            // Convert error blob to a string.
            std::vector<char> infoLog(error->GetBufferSize() + 1);
            memcpy(infoLog.data(), error->GetBufferPointer(), error->GetBufferSize());
            infoLog[error->GetBufferSize()] = 0;

            RT64_LOG_PRINTF("Shader compilation error: %s\n", infoLog.data());
            throw std::runtime_error("Shader compilation error: " + std::string(infoLog.data()));
        }
    }

    void ShaderCompiler::compile(const std::string &shaderCode, const std::wstring &entryName, const std::wstring &profile,
        RenderShaderFormat shaderFormat, IDxcBlob **shaderBlob) const
    {
        IDxcBlobEncoding *textBlob = nullptr;
        HRESULT res = dxcUtils->CreateBlobFromPinned((LPBYTE)shaderCode.c_str(), (uint32_t)shaderCode.size(), DXC_CP_ACP, &textBlob);
        if (FAILED(res)) {
            fprintf(stderr, "CreateBlobFromPinned failed with error code 0x%lX.\n", res);
            return;
        }

        std::vector<LPCWSTR> arguments;
        arguments.push_back(L"-Qstrip_debug");

        switch (shaderFormat) {
        case RenderShaderFormat::DXIL:
            arguments.push_back(L"-Qstrip_reflect");
            break;
        case RenderShaderFormat::SPIRV:
            arguments.push_back(L"-spirv");
            arguments.push_back(L"-fvk-use-dx-layout");

            if (profile.find(L"vs") != std::wstring::npos) {
                arguments.push_back(L"-fvk-invert-y");
            }
            else if (profile.find(L"lib") != std::wstring::npos) {
                arguments.push_back(L"-fspv-target-env=vulkan1.1spirv1.4");
                arguments.push_back(L"-fspv-extension=SPV_KHR_ray_tracing");
            }

            break;
        default:
            assert(false && "Unknown shader format.");
            return;
        }

        IDxcOperationResult *result = nullptr;
        dxcCompiler->Compile(textBlob, L"", entryName.c_str(), profile.c_str(), arguments.data(), (UINT32)(arguments.size()), nullptr, 0, nullptr, &result);
        checkResultForError(result);
        result->GetResult(shaderBlob);
        textBlob->Release();
    }

    void ShaderCompiler::link(const std::wstring &entryName, const std::wstring &profile, IDxcBlob **libraryBlobs,
        const wchar_t **libraryBlobNames, uint32_t libraryBlobCount, IDxcBlob **shaderBlob) const 
    {
        IDxcLinker *dxcLinker = nullptr;
        HRESULT res = DxcCreateInstance(CLSID_DxcLinker, IJIM_UUIDOF_IDxcLinker, (void **)(&dxcLinker));
        if (FAILED(res)) {
            fprintf(stderr, "DxcCreateInstance(DxcLinker) failed with error code 0x%lX.\n", res);
            return;
        }

        for (uint32_t i = 0; i < libraryBlobCount; i++) {
            res = dxcLinker->RegisterLibrary(libraryBlobNames[i], libraryBlobs[i]);
            if (FAILED(res)) {
                fprintf(stderr, "RegisterLibrary failed with error code 0x%lX.\n", res);
                return;
            }
        }

        IDxcOperationResult *result = nullptr;
        dxcLinker->Link(entryName.c_str(), profile.c_str(), libraryBlobNames, libraryBlobCount, nullptr, 0, &result);
        checkResultForError(result);
        result->GetResult(shaderBlob);
        dxcLinker->Release();
    }
};

#endif