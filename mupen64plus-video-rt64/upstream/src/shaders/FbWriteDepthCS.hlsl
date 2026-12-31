//
// RT64
//

#include "Depth.hlsli"
#include "FbCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<FbCommonCB> gConstants : register(b0, space0);
RWBuffer<uint> gOutput : register(u1, space0);
#ifdef MULTISAMPLING
Texture2DMS<float> gInput : register(t0, space1);
#else
Texture2D<float> gInput : register(t0, space1);
#endif

[numthreads(FB_COMMON_WORKGROUP_SIZE, FB_COMMON_WORKGROUP_SIZE, 1)]
void CSMain(uint2 coord : SV_DispatchThreadID) {
    if ((coord.x < gConstants.resolution.x) && (coord.y < gConstants.resolution.y)) {
        uint2 offsetCoord = gConstants.offset + coord;
        uint dstIndex = offsetCoord.y * gConstants.resolution.x + offsetCoord.x;
        int2 srcCoord = int2(floor((float2(offsetCoord) + 0.5f) * gConstants.srcScale + gConstants.srcOffset));
        srcCoord = clamp(srcCoord, int2(0, 0), int2(gConstants.srcResolution) - 1);
#   ifdef MULTISAMPLING
        float inputDepth = gInput.Load(srcCoord, 0);
#else
        float inputDepth = gInput.Load(int3(srcCoord, 0));
#   endif
        float z = clamp(inputDepth, 0.0f, 1.0f);
        float dz = 0.0f; // TODO
        gOutput[dstIndex] = EndianSwapUINT16(FloatToDepth16(z, dz));
    }
}