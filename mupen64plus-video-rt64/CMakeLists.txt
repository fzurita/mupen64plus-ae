cmake_minimum_required(VERSION 3.20)
project(mupen64plus-video-rt64 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(RT64_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/upstream")
set(M64P_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../mupen64plus-core/upstream/src/api")
set(FILE_TO_C_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/tools/file_to_c.py")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(ndk-libs REQUIRED CONFIG)

# Select host DXC binary based on host OS/architecture (not target Android ABI).
if (CMAKE_HOST_WIN32)
    set(DXC "${RT64_ROOT}/src/contrib/dxc/bin/x64/dxc.exe")
elseif (CMAKE_HOST_APPLE)
    if (CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(DXC_ARCH "arm64")
    else()
        set(DXC_ARCH "x64")
    endif()
    set(DXC ${CMAKE_COMMAND} -E env
        "DYLD_LIBRARY_PATH=${RT64_ROOT}/src/contrib/dxc/lib/${DXC_ARCH}"
        "${RT64_ROOT}/src/contrib/dxc/bin/${DXC_ARCH}/dxc-macos")
else()
    if (CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(DXC_ARCH "arm64")
    else()
        set(DXC_ARCH "x64")
    endif()
    set(DXC ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=${RT64_ROOT}/src/contrib/dxc/lib/${DXC_ARCH}"
        "${RT64_ROOT}/src/contrib/dxc/bin/${DXC_ARCH}/dxc-linux")
endif()

# re-spirv (static library only, skip CLI tool)
add_library(re-spirv STATIC
    "${RT64_ROOT}/src/contrib/re-spirv/re-spirv.cpp"
)
target_include_directories(re-spirv PUBLIC
    "${RT64_ROOT}/src/contrib/re-spirv/external/SPIRV-Headers/include"
)

# plume (Vulkan-only backend for Android)
add_library(plume STATIC
    "${RT64_ROOT}/src/contrib/plume/plume_vulkan.cpp"
)
target_include_directories(plume PUBLIC
    "${RT64_ROOT}/src/contrib/plume"
    "${RT64_ROOT}/src/contrib/plume/contrib/volk"
    "${RT64_ROOT}/src/contrib/plume/contrib/Vulkan-Headers/include"
    "${RT64_ROOT}/src/contrib/plume/contrib/VulkanMemoryAllocator/include"
)
if (ANDROID)
    target_link_libraries(plume PUBLIC android log)
endif()

# Common RT64 compile definitions (Vulkan-only, mobile headless/no-inspector)
add_compile_definitions(
    HLSL_CPU
    FFX_GCC
    RT64_ENABLE_INSPECTOR=0
    RT_ENABLED=0
    SCRIPT_ENABLED=0
    M64P_PLUGIN_API
)

if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_options(
        -Wno-nullability-completeness
        -Wno-unused-parameter
        -Wno-unused-variable
        -Wno-unused-function
        -Wno-unused-but-set-variable
        -Wno-missing-field-initializers
        -Wno-switch
        -Wno-tautological-undefined-compare
        -Wno-deprecated-declarations
    )
    if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 19.0)
        add_compile_options(-Wno-cast-function-type-mismatch)
    endif()
    if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20.0)
        add_compile_options(-Wno-deprecated-literal-operator -Wno-nontrivial-memcall)
    endif()
endif()

# Shader compilation helpers (SPIR-V only)
set(DXC_COMMON_OPTS "-I${RT64_ROOT}/src")
set(DXC_SPV_OPTS "-spirv" "-fspv-target-env=vulkan1.0" "-fvk-use-dx-layout")
set(DXC_PS_OPTS "${DXC_COMMON_OPTS}" "-E" "PSMain" "-T" "ps_6_3")
set(DXC_VS_OPTS "${DXC_COMMON_OPTS}" "-E" "VSMain" "-T" "vs_6_3" "-fvk-invert-y")
set(DXC_CS_OPTS "${DXC_COMMON_OPTS}" "-E" "CSMain" "-T" "cs_6_3")

# Collect shader header dependencies so edits to .hlsli recompile shaders cleanly.
file(GLOB SHADER_HEADERS "${RT64_ROOT}/src/shaders/*.hlsli" "${RT64_ROOT}/src/shared/*.h")

function(build_shader_spirv_impl TARGETOBJ FILENAME TARGET_NAME OUTNAME)
    add_custom_command(
        OUTPUT "${OUTNAME}.spv"
        COMMAND ${DXC} ${DXC_SPV_OPTS} ${ARGN} "${FILENAME}" -Fo "${OUTNAME}.spv"
        DEPENDS "${FILENAME}" ${SHADER_HEADERS}
        COMMENT "DXC SPIR-V: ${TARGET_NAME}"
    )
    add_custom_command(
        OUTPUT "${OUTNAME}.spirv.c" "${OUTNAME}.spirv.h"
        COMMAND "${Python3_EXECUTABLE}" "${FILE_TO_C_SCRIPT}"
            "${OUTNAME}.spv" "${TARGET_NAME}BlobSPIRV" "${OUTNAME}.spirv.c" "${OUTNAME}.spirv.h"
        DEPENDS "${OUTNAME}.spv" "${FILE_TO_C_SCRIPT}"
    )
    target_sources(${TARGETOBJ} PRIVATE "${OUTNAME}.spirv.c" "${OUTNAME}.spirv.h")
endfunction()

function(build_shader_spirv TARGETOBJ SHADERNAME OPTIONS)
    set(FILENAME "${RT64_ROOT}/${SHADERNAME}")
    if (${ARGC} GREATER 3)
        set(OUTNAME "${CMAKE_CURRENT_BINARY_DIR}/${ARGV3}")
    else()
        set(OUTNAME "${CMAKE_CURRENT_BINARY_DIR}/${SHADERNAME}")
    endif()
    set(EXTRA_ARGS "")
    if (${ARGC} GREATER 4)
        set(EXTRA_ARGS ${ARGN})
        list(REMOVE_AT EXTRA_ARGS 0)
    endif()
    get_filename_component(TARGET_NAME "${OUTNAME}" NAME_WE)
    get_filename_component(OUTPUT_DIR "${OUTNAME}" DIRECTORY)
    file(MAKE_DIRECTORY "${OUTPUT_DIR}")
    build_shader_spirv_impl(${TARGETOBJ} "${FILENAME}" "${TARGET_NAME}" "${OUTNAME}" ${OPTIONS} ${EXTRA_ARGS})
endfunction()

function(preprocess_shader TARGETOBJ SHADERNAME)
    set(FILENAME "${RT64_ROOT}/${SHADERNAME}")
    set(OUTNAME "${CMAKE_CURRENT_BINARY_DIR}/${SHADERNAME}")
    get_filename_component(TARGET_NAME "${SHADERNAME}" NAME_WE)
    get_filename_component(OUTPUT_DIR "${OUTNAME}" DIRECTORY)
    file(MAKE_DIRECTORY "${OUTPUT_DIR}")
    add_custom_command(
        OUTPUT "${OUTNAME}.rw"
        COMMAND ${CMAKE_C_COMPILER} -x c -E -P "${FILENAME}" -o "${OUTNAME}.rw" ${DXC_COMMON_OPTS}
        DEPENDS "${FILENAME}" ${SHADER_HEADERS}
    )
    add_custom_command(
        OUTPUT "${OUTNAME}.rw.c" "${OUTNAME}.rw.h"
        COMMAND "${Python3_EXECUTABLE}" "${FILE_TO_C_SCRIPT}"
            "${OUTNAME}.rw" "${TARGET_NAME}Text" "${OUTNAME}.rw.c" "${OUTNAME}.rw.h"
        DEPENDS "${OUTNAME}.rw" "${FILE_TO_C_SCRIPT}"
    )
    target_sources(${TARGETOBJ} PRIVATE "${OUTNAME}.rw.c" "${OUTNAME}.rw.h")
endfunction()

function(build_pixel_shader TARGETOBJ SHADERNAME)
    build_shader_spirv(${TARGETOBJ} "${SHADERNAME}" "${DXC_PS_OPTS}" ${ARGN})
endfunction()

function(build_vertex_shader TARGETOBJ SHADERNAME)
    build_shader_spirv(${TARGETOBJ} "${SHADERNAME}" "${DXC_VS_OPTS}" ${ARGN})
endfunction()

function(build_compute_shader TARGETOBJ SHADERNAME)
    build_shader_spirv(${TARGETOBJ} "${SHADERNAME}" "${DXC_CS_OPTS}" ${ARGN})
endfunction()

set(RT64_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx_m64p_rt64.cpp"

    "${RT64_ROOT}/src/common/rt64_common.cpp"
    "${RT64_ROOT}/src/common/rt64_dynamic_libraries.cpp"
    "${RT64_ROOT}/src/common/rt64_elapsed_timer.cpp"
    "${RT64_ROOT}/src/common/rt64_emulator_configuration.cpp"
    "${RT64_ROOT}/src/common/rt64_enhancement_configuration.cpp"
    "${RT64_ROOT}/src/common/rt64_filesystem_zip.cpp"
    "${RT64_ROOT}/src/common/rt64_load_types.cpp"
    "${RT64_ROOT}/src/common/rt64_mapped_file.cpp"
    "${RT64_ROOT}/src/common/rt64_math.cpp"
    "${RT64_ROOT}/src/common/rt64_profiling_timer.cpp"
    "${RT64_ROOT}/src/common/rt64_replacement_database.cpp"
    "${RT64_ROOT}/src/common/rt64_thread.cpp"
    "${RT64_ROOT}/src/common/rt64_timer.cpp"
    "${RT64_ROOT}/src/common/rt64_user_configuration.cpp"
    "${RT64_ROOT}/src/common/rt64_user_paths.cpp"

    "${RT64_ROOT}/src/gbi/rt64_gbi.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3d.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3dex.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3dex2.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3dgolden.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3dpd.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3dwave.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_f3dzex2.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_l3dex2.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_naboo.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_rogue.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_rdp.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_s2dex.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_s2dex2.cpp"
    "${RT64_ROOT}/src/gbi/rt64_gbi_extended.cpp"

    "${RT64_ROOT}/src/hle/rt64_application.cpp"
    "${RT64_ROOT}/src/hle/rt64_application_window.cpp"
    "${RT64_ROOT}/src/hle/rt64_color_converter.cpp"
    "${RT64_ROOT}/src/hle/rt64_command_warning.cpp"
    "${RT64_ROOT}/src/hle/rt64_draw_call.cpp"
    "${RT64_ROOT}/src/hle/rt64_framebuffer.cpp"
    "${RT64_ROOT}/src/hle/rt64_framebuffer_changes.cpp"
    "${RT64_ROOT}/src/hle/rt64_framebuffer_manager.cpp"
    "${RT64_ROOT}/src/hle/rt64_framebuffer_pair.cpp"
    "${RT64_ROOT}/src/hle/rt64_framebuffer_storage.cpp"
    "${RT64_ROOT}/src/hle/rt64_game_frame.cpp"
    "${RT64_ROOT}/src/hle/rt64_interpreter.cpp"
    "${RT64_ROOT}/src/hle/rt64_light_manager.cpp"
    "${RT64_ROOT}/src/hle/rt64_present_queue.cpp"
    "${RT64_ROOT}/src/hle/rt64_projection.cpp"
    "${RT64_ROOT}/src/hle/rt64_rdp.cpp"
    "${RT64_ROOT}/src/hle/rt64_rdp_tmem.cpp"
    "${RT64_ROOT}/src/hle/rt64_rigid_body.cpp"
    "${RT64_ROOT}/src/hle/rt64_rsp.cpp"
    "${RT64_ROOT}/src/hle/rt64_state.cpp"
    "${RT64_ROOT}/src/hle/rt64_vi.cpp"
    "${RT64_ROOT}/src/hle/rt64_workload.cpp"
    "${RT64_ROOT}/src/hle/rt64_workload_queue.cpp"

    "${RT64_ROOT}/src/render/rt64_buffer_uploader.cpp"
    "${RT64_ROOT}/src/render/rt64_framebuffer_renderer.cpp"
    "${RT64_ROOT}/src/render/rt64_geometry_mode.cpp"
    "${RT64_ROOT}/src/render/rt64_look_at_processor.cpp"
    "${RT64_ROOT}/src/render/rt64_native_target.cpp"
    "${RT64_ROOT}/src/render/rt64_optimus.cpp"
    "${RT64_ROOT}/src/render/rt64_projection_processor.cpp"
    "${RT64_ROOT}/src/render/rt64_raster_shader.cpp"
    "${RT64_ROOT}/src/render/rt64_raster_shader_cache.cpp"
    "${RT64_ROOT}/src/render/rt64_render_target.cpp"
    "${RT64_ROOT}/src/render/rt64_render_target_manager.cpp"
    "${RT64_ROOT}/src/render/rt64_render_worker.cpp"
    "${RT64_ROOT}/src/render/rt64_rsp_processor.cpp"
    "${RT64_ROOT}/src/render/rt64_shader_common.cpp"
    "${RT64_ROOT}/src/render/rt64_shader_compiler.cpp"
    "${RT64_ROOT}/src/render/rt64_shader_library.cpp"
    "${RT64_ROOT}/src/render/rt64_texture_cache.cpp"
    "${RT64_ROOT}/src/render/rt64_tile_processor.cpp"
    "${RT64_ROOT}/src/render/rt64_transform_processor.cpp"
    "${RT64_ROOT}/src/render/rt64_upscaler.cpp"
    "${RT64_ROOT}/src/render/rt64_vertex_processor.cpp"
    "${RT64_ROOT}/src/render/rt64_vi_renderer.cpp"

    "${RT64_ROOT}/src/preset/rt64_preset.cpp"
    "${RT64_ROOT}/src/preset/rt64_preset_draw_call.cpp"
    "${RT64_ROOT}/src/preset/rt64_preset_light.cpp"
    "${RT64_ROOT}/src/preset/rt64_preset_material.cpp"
    "${RT64_ROOT}/src/preset/rt64_preset_scene.cpp"

    "${RT64_ROOT}/src/shared/rt64_hlsl_json.cpp"
    "${RT64_ROOT}/src/rhi/rt64_render_hooks.cpp"
    "${RT64_ROOT}/src/contrib/miniz/miniz.c"
)

set(TARGET_NAME "libmupen64plus-video-rt64")
add_library(${TARGET_NAME} SHARED ${RT64_SOURCES})
set_target_properties(${TARGET_NAME} PROPERTIES PREFIX "")

target_include_directories(${TARGET_NAME} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/src"
    "${RT64_ROOT}/src"
    "${RT64_ROOT}/src/contrib"
    "${RT64_ROOT}/src/contrib/plume"
    "${RT64_ROOT}/src/contrib/hlslpp/include"
    "${M64P_API_DIR}"
)

target_link_libraries(${TARGET_NAME} PRIVATE
    plume
    re-spirv
    ndk-libs::zstd
)

if (ANDROID)
    target_link_libraries(${TARGET_NAME} PRIVATE android log dl)
endif()

# Preprocess shared shader params header
preprocess_shader(${TARGET_NAME} "src/shaders/RenderParams.hlsli")

# Dual-source blend raster pixel shaders (Adreno / Xclipse / desktop Vulkan)
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSDynamic.hlsl" "-D" "DYNAMIC_RENDER_PARAMS")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSDynamicMS.hlsl" "-D" "DYNAMIC_RENDER_PARAMS" "-D" "MULTISAMPLING")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstant.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantMS.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "MULTISAMPLING")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantFlat.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "VERTEX_FLAT_COLOR")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantFlatMS.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "VERTEX_FLAT_COLOR" "-D" "MULTISAMPLING")

# Single-source blend raster pixel shaders (ARM Mali / PowerVR fallback when !dualSrcBlend)
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSDynamicNoDualSrc.hlsl" "-D" "DYNAMIC_RENDER_PARAMS" "-D" "NO_DUAL_SRC_BLEND")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSDynamicMSNoDualSrc.hlsl" "-D" "DYNAMIC_RENDER_PARAMS" "-D" "MULTISAMPLING" "-D" "NO_DUAL_SRC_BLEND")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantNoDualSrc.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "NO_DUAL_SRC_BLEND")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantMSNoDualSrc.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "MULTISAMPLING" "-D" "NO_DUAL_SRC_BLEND")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantFlatNoDualSrc.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "VERTEX_FLAT_COLOR" "-D" "NO_DUAL_SRC_BLEND")
build_pixel_shader(${TARGET_NAME} "src/shaders/RasterPS.hlsl" "src/shaders/RasterPSSpecConstantFlatMSNoDualSrc.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "VERTEX_FLAT_COLOR" "-D" "MULTISAMPLING" "-D" "NO_DUAL_SRC_BLEND")

# Raster vertex shaders
build_vertex_shader(${TARGET_NAME} "src/shaders/RasterVS.hlsl" "src/shaders/RasterVSDynamic.hlsl" "-D" "DYNAMIC_RENDER_PARAMS")
build_vertex_shader(${TARGET_NAME} "src/shaders/RasterVS.hlsl" "src/shaders/RasterVSSpecConstant.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS")
build_vertex_shader(${TARGET_NAME} "src/shaders/RasterVS.hlsl" "src/shaders/RasterVSSpecConstantFlat.hlsl" "-D" "SPEC_CONSTANT_RENDER_PARAMS" "-D" "VERTEX_FLAT_COLOR")

# Core compute and utility shaders
build_compute_shader(${TARGET_NAME} "src/shaders/FbChangesClearCS.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/FbChangesDrawColorPS.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/FbChangesDrawDepthPS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/FbReadAnyChangesCS.hlsl" "src/shaders/FbReadAnyChangesCS.hlsl" "-O0")
build_compute_shader(${TARGET_NAME} "src/shaders/FbReinterpretCS.hlsl" "src/shaders/FbReinterpretCS.hlsl" "-O0")
build_compute_shader(${TARGET_NAME} "src/shaders/FbReadAnyFullCS.hlsl" "src/shaders/FbReadAnyFullCS.hlsl" "-O0")
build_compute_shader(${TARGET_NAME} "src/shaders/FbWriteColorCS.hlsl" "src/shaders/FbWriteColorCS.hlsl" "-O0")
build_compute_shader(${TARGET_NAME} "src/shaders/FbWriteDepthCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/FbWriteDepthCS.hlsl" "src/shaders/FbWriteDepthCSMS.hlsl" "-D" "MULTISAMPLING")
build_compute_shader(${TARGET_NAME} "src/shaders/GaussianFilterRGB3x3CS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/BoxFilterCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/BicubicScalingCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/HistogramAverageCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/HistogramClearCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/HistogramSetCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/IdleCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/LuminanceHistogramCS.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/PostBlendDitherNoisePS.hlsl" "src/shaders/PostBlendDitherNoiseAddPS.hlsl" "-D" "ADD_MODE")
build_pixel_shader(${TARGET_NAME}   "src/shaders/PostBlendDitherNoisePS.hlsl" "src/shaders/PostBlendDitherNoiseSubPS.hlsl" "-D" "SUB_MODE")
build_pixel_shader(${TARGET_NAME}   "src/shaders/PostBlendDitherNoisePS.hlsl" "src/shaders/PostBlendDitherNoiseSubNegativePS.hlsl" "-D" "SUB_MODE" "-D" "NEGATIVE_MODE")
build_compute_shader(${TARGET_NAME} "src/shaders/RSPModifyCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/RSPProcessCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/RSPWorldCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/RSPSmoothNormalCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/RSPVertexTestZCS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/RSPVertexTestZCS.hlsl" "src/shaders/RSPVertexTestZCSMS.hlsl" "-D" "MULTISAMPLING")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyColorToDepthPS.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyColorToDepthPS.hlsl" "src/shaders/RtCopyColorToDepth2XPS.hlsl" "-D" "SAMPLES_2X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyColorToDepthPS.hlsl" "src/shaders/RtCopyColorToDepth4XPS.hlsl" "-D" "SAMPLES_4X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyColorToDepthPS.hlsl" "src/shaders/RtCopyColorToDepth8XPS.hlsl" "-D" "SAMPLES_8X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyDepthToColorPS.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyDepthToColorPS.hlsl" "src/shaders/RtCopyDepthToColor2XPS.hlsl" "-D" "SAMPLES_2X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyDepthToColorPS.hlsl" "src/shaders/RtCopyDepthToColor4XPS.hlsl" "-D" "SAMPLES_4X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/RtCopyDepthToColorPS.hlsl" "src/shaders/RtCopyDepthToColor8XPS.hlsl" "-D" "SAMPLES_8X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/TextureCopyPS.hlsl")
build_compute_shader(${TARGET_NAME} "src/shaders/TextureDecodeCS.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/TextureResolvePS.hlsl" "src/shaders/TextureResolveSamples2XPS.hlsl" "-D" "SAMPLES_2X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/TextureResolvePS.hlsl" "src/shaders/TextureResolveSamples4XPS.hlsl" "-D" "SAMPLES_4X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/TextureResolvePS.hlsl" "src/shaders/TextureResolveSamples8XPS.hlsl" "-D" "SAMPLES_8X")
build_pixel_shader(${TARGET_NAME}   "src/shaders/VideoInterfacePS.hlsl" "src/shaders/VideoInterfacePSRegular.hlsl")
build_pixel_shader(${TARGET_NAME}   "src/shaders/VideoInterfacePS.hlsl" "src/shaders/VideoInterfacePSPixel.hlsl" "-D" "PIXEL_ANTIALIASING")
build_vertex_shader(${TARGET_NAME}  "src/shaders/FullScreenVS.hlsl")
