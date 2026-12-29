#pragma once

#include <windows.h>

#include <bit>
#include <cstddef>

// Private Win32 IoRing v1 ABI. No dependency on the SDK's NTDDI gates,
// C++ reference constructors, or import library for ioringapi.h.
namespace expert_io::detail::ring {

using Handle = void*;
inline constexpr UINT32 version = 1;
inline constexpr UINT32 registered = 1;

struct Capabilities {
    UINT32 max_version;
    UINT32 max_submission;
    UINT32 max_completion;
    UINT32 features;
};

struct CreateFlags {
    UINT32 required;
    UINT32 advisory;
};

struct FileRef {
    UINT32 kind;
    union {
        UINT32 index;
        HANDLE handle;
    };
};

struct BufferRef {
    UINT32 kind;
    struct Location {
        UINT32 index;
        UINT32 offset;
    };
    union {
        Location location;
        void* address;
    };
};

struct Buffer {
    void* address;
    UINT32 length;
};

struct Completion {
    UINT_PTR tag;
    HRESULT result;
    ULONG_PTR bytes;
};

static_assert(sizeof(Capabilities) == 16 && sizeof(CreateFlags) == 8);
static_assert(offsetof(FileRef, index) == sizeof(void*) && sizeof(FileRef) == 2 * sizeof(void*));
static_assert(offsetof(BufferRef, location) == sizeof(void*) && sizeof(BufferRef) == sizeof(void*) + 8);
static_assert(sizeof(Buffer) == 2 * sizeof(void*));
static_assert(offsetof(Completion, bytes) == 2 * sizeof(void*) && sizeof(Completion) == 3 * sizeof(void*));

struct Api {
    HRESULT (WINAPI *query)(Capabilities*){};
    HRESULT (WINAPI *create)(UINT32, CreateFlags, UINT32, UINT32, Handle*){};
    HRESULT (WINAPI *register_files)(Handle, UINT32, const HANDLE*, UINT_PTR){};
    HRESULT (WINAPI *register_buffers)(Handle, UINT32, const Buffer*, UINT_PTR){};
    HRESULT (WINAPI *read)(Handle, FileRef, BufferRef, UINT32, UINT64, UINT_PTR, UINT32){};
    HRESULT (WINAPI *cancel)(Handle, FileRef, UINT_PTR, UINT_PTR){};
    HRESULT (WINAPI *submit)(Handle, UINT32, UINT32, UINT32*){};
    HRESULT (WINAPI *pop)(Handle, Completion*){};
    HRESULT (WINAPI *close)(Handle){};

    template<class Function>
    static bool resolve(HMODULE module, const char* name, Function& function) noexcept {
        function = std::bit_cast<Function>(GetProcAddress(module, name));
        return function != nullptr;
    }

    bool load() noexcept {
#ifdef EXPERT_IO_TEST_NO_RING
        const HMODULE module = nullptr;
#else
        const auto module = GetModuleHandleW(L"kernelbase.dll");
#endif
        return module
            && resolve(module, "QueryIoRingCapabilities", query)
            && resolve(module, "CreateIoRing", create)
            && resolve(module, "BuildIoRingRegisterFileHandles", register_files)
            && resolve(module, "BuildIoRingRegisterBuffers", register_buffers)
            && resolve(module, "BuildIoRingReadFile", read)
            && resolve(module, "BuildIoRingCancelRequest", cancel)
            && resolve(module, "SubmitIoRing", submit)
            && resolve(module, "PopIoRingCompletion", pop)
            && resolve(module, "CloseIoRing", close);
    }
};

} // namespace expert_io::detail::ring
