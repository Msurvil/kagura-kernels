#pragma once

#include "gsv/verifier.hpp"

#include <utility>

namespace fixture {

using Path = std::filesystem::path;
using U64 = std::uint64_t;

struct TempDir {
    Path path;
    TempDir();
    ~TempDir();
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

struct Header {
    bool big{};
    U64 entries{};
    std::string bytes;
    void put(U64 n, unsigned width = 4);
    void str(std::string_view value);
    void key(std::string_view name, unsigned tag);
    void integer(std::string_view name, U64 value, unsigned tag = 4, unsigned width = 4);
    void text(std::string_view name, std::string_view value);
    void split(U64 index, U64 count, U64 total);
};

struct Spec {
    std::string name;
    std::vector<U64> dimensions;
    std::uint32_t type;
};

struct File {
    Path path;
    U64 data_start{};
    std::vector<U64> offset_fields;
    std::vector<U64> starts;
};

File generate(const Path& path, const std::vector<Spec>& tensors, Header metadata = {},
              unsigned alignment = 32);
std::vector<File> make_set(const Path& dir, unsigned shards = 3, bool alternate = false,
                           unsigned layers = 3, U64 columns = 256, U64 rows = 3);

void patch(const Path& path, U64 pos, U64 value, unsigned width = 4);
void flip(const Path& path, U64 pos);

enum class Fault { overlap, misalignment, truncation, payload_flip, missing_shard };
void inject(const std::vector<File>& files, Fault fault);

} // namespace fixture
