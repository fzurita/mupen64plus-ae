// Disable SIMD on GCC due to UB when compiling with optimizations.

#if defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_COMPILER)
#define HLSLPP_SCALAR
#endif

// Disable SIMD on Apple Silicon and Android due to Clang ARM UB / cross-ABI safety.

#if (defined(__APPLE__) && defined(__aarch64__)) || defined(__ANDROID__)
#define HLSLPP_SCALAR
#endif

#include "hlsl++.h"