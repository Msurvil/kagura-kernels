// SPDX-License-Identifier: MIT
#include <mmap_pager/mapped_file.hpp>
#include "temp_file.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <string_view>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
using namespace mmap_pager;
using test_support::TempFile;

struct Failure {};
#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Line " << __LINE__ << " failed: " #condition "\n"; throw Failure{}; \
} } while (false)

static_assert(!std::is_copy_constructible_v<MappedFile> && !std::is_copy_assignable_v<MappedFile>);
static_assert(!std::is_copy_constructible_v<MappedWindow> && !std::is_copy_assignable_v<MappedWindow>);
static_assert(std::is_nothrow_move_constructible_v<MappedFile>);
static_assert(std::is_nothrow_move_assignable_v<MappedWindow>);
static_assert(!TensorElement<std::string>);
static_assert(std::is_same_v<decltype(std::declval<MappedFile>().slice_as<float>(0, 0)),
                             Result<std::span<const float>>>);

template<class T>
T require(Result<T> result) {
    CHECK(result);
    CHECK(result.error() == ErrorCode::ok);
    return std::move(result).value();
}

void verify(std::span<const std::byte> bytes, std::size_t offset, std::size_t length) {
    CHECK(bytes.size() == length);
    for (std::size_t i = 0; i < length; ++i) {
        CHECK(bytes[i] == test_support::byte_at(offset + i));
    }
}

void whole_file() {
    const auto size = 2 * allocation_granularity() + 31;
    TempFile fixture(size);
    auto file = require(MappedFile::open(fixture.path()));
    CHECK(file.is_open());
    CHECK(file.size() == size);
    const auto all = require(file.slice(0, size));
    verify(all, 0, size);
    const auto part = require(file.slice(7, 155));
    CHECK(part.data() == all.data() + 7);
    verify(part, 7, 155);
    const auto words = require(file.slice_as<std::uint32_t>(12, 32));
    CHECK(words.size() == 32);
    CHECK(std::as_bytes(words).data() == all.data() + 12);
    for (std::size_t i = 0; i < words.size(); ++i) {
        std::uint32_t expected;
        std::memcpy(&expected, all.data() + 12 + i * sizeof(expected), sizeof(expected));
        CHECK(words[i] == expected);
    }
    CHECK(require(file.slice(size, 0)).empty());
    CHECK(require(file.slice_as<float>(4, 0)).empty());
}

void windows() {
    const auto gran = allocation_granularity();
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    CHECK(gran == info.dwAllocationGranularity);
#else
    CHECK(gran == static_cast<std::size_t>(::sysconf(_SC_PAGESIZE)));
#endif
    CHECK(gran > 0);
    const auto size = 4 * gran + 17;
    TempFile fixture(size);
    auto file = require(MappedFile::open(fixture.path(), MapMode::windowed));
    auto whole = require(MappedFile::open(fixture.path()));
    CHECK(file.is_open() && file.size() == size);
    CHECK(file.slice(0, 1).error() == ErrorCode::invalid_handle);
    CHECK(file.advise_random() == ErrorCode::invalid_handle);

    const auto offset = gran + 3;
    const auto length = gran + 11;
    auto view = require(file.map_window(offset, length));
    CHECK(view.valid() && view.offset() == offset && view.size() == length);
    CHECK(view.mapped_offset() == gran && view.mapped_size() == length + 3);
    const auto bytes = require(view.slice(0, length));
    CHECK(reinterpret_cast<std::uintptr_t>(bytes.data()) % gran == 3);
    const auto expected = require(whole.slice(offset, length));
    CHECK(std::ranges::equal(bytes, expected));
    verify(require(view.slice(gran - 5, 9)), offset + gran - 5, 9);
    CHECK(view.slice(length, 1).error() == ErrorCode::out_of_bounds);
    CHECK(view.slice_as<std::uint32_t>(0, 1).error() == ErrorCode::misaligned);
    CHECK(view.slice_as<std::uint32_t>(1, 1).error() == ErrorCode::misaligned);
    CHECK(require(view.slice(length, 0)).empty());

    CHECK(file.remap(view, size - 3, 4) == ErrorCode::out_of_bounds);
    CHECK(require(view.slice(0, length)).data() == bytes.data());
    verify(bytes, offset, length);
    CHECK(file.remap(view, 2 * gran, gran) == ErrorCode::ok);
    CHECK(view.mapped_offset() == view.offset() && view.mapped_size() == gran);
    verify(std::as_bytes(require(view.slice_as<std::uint64_t>(8, 3))), 2 * gran + 8, 24);
    CHECK(file.remap(view, size - 2, 2) == ErrorCode::ok);
    verify(require(view.slice(0, 2)), size - 2, 2);
    CHECK(file.remap(view, size, 0) == ErrorCode::ok);
    CHECK(view.valid() && view.size() == 0 && view.mapped_size() == 0);
    CHECK(require(view.slice(0, 0)).empty());
}

template<class View>
void check_advice(const View& view, ErrorCode expected) {
    CHECK(view.advise_sequential() == expected);
    CHECK(view.advise_random() == expected);
    CHECK(view.advise_willneed() == expected);
    CHECK(view.advise_dontneed() == expected);
}

void empty() {
    TempFile fixture(0);
    auto file = require(MappedFile::open(fixture.path()));
    CHECK(file.is_open() && file.size() == 0);
    CHECK(require(file.slice(0, 0)).empty());
    CHECK(require(file.slice_as<float>(0, 0)).empty());
    CHECK(file.slice(0, 1).error() == ErrorCode::out_of_bounds);
    CHECK(file.slice(1, 0).error() == ErrorCode::out_of_bounds);
    CHECK(file.map_window(0, 1).error() == ErrorCode::out_of_bounds);
    check_advice(file, ErrorCode::ok);
    CHECK(require(file.resident_pages()) == 0);
    auto windowed = require(MappedFile::open(fixture.path(), MapMode::windowed));
    auto view = require(windowed.map_window(0, 0));
    CHECK(view.valid() && require(view.slice(0, 0)).empty());
    check_advice(view, ErrorCode::ok);
}

void errors() {
    TempFile fixture(64);
    CHECK(MappedFile::open(fixture.path().parent_path() / "missing").error() == ErrorCode::file_not_found);
    CHECK(MappedFile::open({}).error() == ErrorCode::invalid_argument);
    CHECK(MappedFile::open(fixture.path().parent_path()).error() == ErrorCode::open_failed);
    MappedFile file;
    MappedWindow window;
    CHECK(!file.is_open() && !window.valid());
    CHECK(file.map_window(0, 0).error() == ErrorCode::invalid_handle);
    CHECK(file.slice(0, 0).error() == ErrorCode::invalid_handle);
    CHECK(window.slice_as<float>(0, 0).error() == ErrorCode::invalid_handle);
    CHECK(window.resident_pages().error() == ErrorCode::invalid_handle);
    check_advice(window, ErrorCode::invalid_handle);
    check_advice(file, ErrorCode::invalid_handle);

    file = require(MappedFile::open(fixture.path()));
    constexpr auto max_offset = (std::numeric_limits<std::uint64_t>::max)();
    constexpr auto max_count = (std::numeric_limits<std::size_t>::max)();
    CHECK(file.slice(63, 2).error() == ErrorCode::out_of_bounds);
    CHECK(file.slice(65, 0).error() == ErrorCode::out_of_bounds);
    CHECK(file.slice(max_offset, 1).error() == ErrorCode::overflow);
    CHECK(file.map_window(max_offset - 1, 2).error() == ErrorCode::overflow);
    CHECK(file.map_window(65, 0).error() == ErrorCode::out_of_bounds);
    CHECK(file.slice_as<float>(60, 2).error() == ErrorCode::out_of_bounds);
    CHECK(file.slice_as<float>(1, 1).error() == ErrorCode::misaligned);
    CHECK(file.slice_as<float>(0, max_count / sizeof(float) + 1).error() == ErrorCode::overflow);
    CHECK(file.slice_as<float>(max_offset - 3, 1).error() == ErrorCode::overflow);
}

// Query the address space immediately after destruction without dereferencing a stale span.
void check_unmapped(std::uintptr_t address) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION region{};
    CHECK(VirtualQuery(reinterpret_cast<const void*>(address), &region, sizeof(region)) != 0);
    CHECK(region.State == MEM_FREE);
#elif defined(__linux__)
    unsigned char state{};
    CHECK(::mincore(reinterpret_cast<void*>(address), 1, &state) == -1 && errno == ENOMEM);
#else
    (void)address;
#endif
}

void lifetime() {
    TempFile fixture(200);
    std::uintptr_t whole_base = 0;
    std::uintptr_t window_base = 0;
    {
        MappedWindow survivor;
        {
            auto original = require(MappedFile::open(fixture.path()));
            const auto bytes = require(original.slice(0, 200));
            MappedFile moved(std::move(original));
            CHECK(!original.is_open() && original.size() == 0);
            CHECK(original.slice(0, 1).error() == ErrorCode::invalid_handle);
            auto assigned = require(MappedFile::open(fixture.path()));
            assigned = std::move(moved);
            CHECK(!moved.is_open() && assigned.is_open());
            CHECK(require(assigned.slice(0, 200)).data() == bytes.data());
            survivor = require(assigned.map_window(0, 10));
            auto view = require(assigned.map_window(7, 121));
            const auto part = require(view.slice(0, 121));
            MappedWindow second(std::move(view));
            CHECK(!view.valid() && view.slice(0, 1).error() == ErrorCode::invalid_handle);
            survivor = std::move(second);
            CHECK(!second.valid());
            CHECK(require(survivor.slice(0, 121)).data() == part.data());
            assigned.close();
            assigned.close();
            CHECK(assigned.map_window(0, 0).error() == ErrorCode::invalid_handle);
        }
        verify(require(survivor.slice(0, 121)), 7, 121);
        survivor.close();
        survivor.close();
        CHECK(!survivor.valid());
        CHECK(survivor.slice(0, 1).error() == ErrorCode::invalid_handle);
        auto reopened = require(MappedFile::open(fixture.path()));
        auto final_view = require(reopened.map_window(17, 19));
        const auto part = require(final_view.slice(0, 19));
        verify(part, 17, 19);
        whole_base = reinterpret_cast<std::uintptr_t>(require(reopened.slice(0, 1)).data());
        window_base = reinterpret_cast<std::uintptr_t>(part.data()) - 17;
    }
    check_unmapped(whole_base);
    check_unmapped(window_base);
    CHECK(std::filesystem::remove(fixture.path()));
}

void advice() {
    const auto gran = allocation_granularity();
    const auto size = 1024 * gran + 3;
    TempFile fixture(size);
    auto file = require(MappedFile::open(fixture.path()));
    auto view = require(file.map_window(gran - 1, 4));
    check_advice(file, ErrorCode::ok);
    check_advice(view, ErrorCode::ok);
    verify(require(view.slice(0, 4)), gran - 1, 4);
    verify(require(file.slice(0, size)), 0, size);
#ifdef __linux__
    const auto pages = require(file.resident_pages());
    CHECK(pages <= 1025);
    CHECK(require(view.resident_pages()) <= 2);
#else
    CHECK(file.resident_pages().error() == ErrorCode::unsupported);
    CHECK(view.resident_pages().error() == ErrorCode::unsupported);
#endif
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    try {
        if (name == "whole_file") whole_file();
        else if (name == "windows") windows();
        else if (name == "empty") empty();
        else if (name == "errors") errors();
        else if (name == "lifetime") lifetime();
        else if (name == "advice") advice();
        else return 2;
    } catch (Failure) {
        return 1;
    } catch (const std::exception&) {
        std::cerr << "Unexpected exception in " << name << '\n';
        return 1;
    }
}
