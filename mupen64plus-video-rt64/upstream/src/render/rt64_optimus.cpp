//
// RT64
//

#ifdef _WIN32

#include <windows.h>

/* [IJIM pcWinDeploy mingw-xbuild] MinGW does not define the MSVC
 * _declspec alias; map it to __declspec. */
#ifndef _declspec
#define _declspec(x) __declspec(x)
#endif

extern "C" {
    // Exporting this flag indicates to the NVIDIA driver that it should prefer using the high performance device.
    _declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
}

#endif