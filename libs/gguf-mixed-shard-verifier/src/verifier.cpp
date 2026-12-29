#include "gsv/verifier.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <utility>

namespace gsv {
namespace {

using U64 = std::uint64_t;

Report hash_archive(Archive archive) {
    Report report{std::move(archive), {}};
    std::vector<std::byte> buffer(256 * 1024);
    for (const auto& shard : report.archive.shards) {
        std::ifstream file(shard.path, std::ios::binary);
        if (!file) {
            throw Error(Code::io, "cannot reopen " + shard.path.string());
        }
        auto& result = report.digests.emplace_back();
        result.tensors.resize(shard.tensors.size());
        result.file = hash_shard(file, shard, buffer, result.tensors);
    }
    return report;
}

std::string fields(U64 bytes, const Digest& digest) {
    return std::to_string(bytes) + " " + hex_crc32c(digest) + " " + hex_sha256(digest);
}

template<class Emit>
void manifest(const Report& primary, const Report* companion, Emit emit) {
    emit("GSV1");
    const auto archive = [&](const Report& report) {
        emit("archive " + std::to_string(report.archive.shards.size()));
        if (report.digests.size() != report.archive.shards.size()) {
            throw Error(Code::schema, "shard digest count mismatch");
        }
        for (std::size_t i = 0; i < report.archive.shards.size(); ++i) {
            const auto& shard = report.archive.shards[i];
            const auto& hashes = report.digests[i];
            if (hashes.tensors.size() != shard.tensors.size()) {
                throw Error(Code::schema, "tensor digest count mismatch");
            }
            const auto index = std::to_string(shard.index);
            for (std::size_t j = 0; j < shard.tensors.size(); ++j) {
                const auto& t = shard.tensors[j];
                emit("tensor " + index + " " + t.name + " " +
                     std::to_string(shard.data_offset + t.offset) + " " + fields(t.bytes, hashes.tensors[j]));
            }
            emit("shard " + index + " " + fields(shard.file_bytes, hashes.file));
        }
    };
    archive(primary);
    if (companion) {
        archive(*companion);
    }
}

} // namespace

Digest hash_shard(std::istream& input, const Shard& shard,
                  std::span<std::byte> scratch, std::span<Digest> outputs) {
    if (outputs.size() != shard.tensors.size() || scratch.empty() ||
        scratch.size() > static_cast<U64>(std::numeric_limits<std::streamsize>::max())) {
        throw Error(Code::schema, "invalid digest or scratch space");
    }
    if (shard.data_offset > shard.file_bytes) {
        throw Error(Code::truncated, "data starts after EOF");
    }
    const auto available = shard.file_bytes - shard.data_offset;
    U64 previous_end = 0;
    for (const auto& t : shard.tensors) {
        if (!t.bytes || t.offset > available || t.bytes > available - t.offset) {
            throw Error(Code::truncated, "invalid extent for " + t.name);
        }
        if (t.offset < previous_end) {
            throw Error(Code::overlap, "unsorted or overlapping extents");
        }
        previous_end = t.offset + t.bytes;
    }

    Hasher whole, tensor;
    std::size_t index = 0;
    U64 pos = 0;
    while (pos < shard.file_bytes) {
        const auto n = static_cast<std::size_t>(std::min<U64>(scratch.size(), shard.file_bytes - pos));
        if (!input.read(reinterpret_cast<char*>(scratch.data()), static_cast<std::streamsize>(n))) {
            throw Error(input.bad() ? Code::io : Code::truncated, "short read while hashing shard");
        }
        const auto next = pos + n;
        whole.update(scratch.first(n));
        // One input block can intersect zero, one, or many tensor extents.
        while (index < shard.tensors.size()) {
            const auto& t = shard.tensors[index];
            const auto start = shard.data_offset + t.offset;
            if (start >= next) {
                break;
            }
            const auto end = start + t.bytes;
            const auto a = std::max(pos, start);
            const auto b = std::min(next, end);
            tensor.update(scratch.subspan(static_cast<std::size_t>(a - pos), static_cast<std::size_t>(b - a)));
            if (end > next) {
                break;
            }
            outputs[index++] = tensor.finish();
            tensor = Hasher{};
        }
        pos = next;
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) {
        throw Error(Code::io, "file size changed or read failed");
    }
    return whole.finish();
}

Report verify(const std::filesystem::path& path, Options options) {
    return hash_archive(inspect(path, options));
}

Report verify(std::span<const std::filesystem::path> files, Options options) {
    return hash_archive(inspect(files, options));
}

void check_topology(const Archive& first, const Archive& second) {
    if (!first.architecture.empty() && !second.architecture.empty() &&
        first.architecture != second.architecture) {
        throw Error(Code::topology, "architecture mismatch");
    }
    for (const auto& [key, value] : first.topology) {
        const auto it = second.topology.find(key);
        if (it != second.topology.end() && it->second != value) {
            throw Error(Code::topology, "metadata mismatch for " + key);
        }
    }
    std::map<std::string_view, const Tensor*> names;
    for (const auto& shard : first.shards) {
        for (const auto& t : shard.tensors) {
            names.emplace(t.name, &t);
        }
    }
    for (const auto& shard : second.shards) {
        for (const auto& t : shard.tensors) {
            const auto it = names.find(t.name);
            if (it == names.end()) {
                throw Error(Code::topology, "unexpected companion tensor " + t.name);
            }
            if (t.dimensions != it->second->dimensions) {
                throw Error(Code::topology, "shape mismatch for " + t.name);
            }
            names.erase(it);
        }
    }
    if (!names.empty()) {
        throw Error(Code::topology, "missing companion tensor " + std::string(names.begin()->first));
    }
}

void write_manifest(std::ostream& output, const Report& primary, const Report* companion) {
    manifest(primary, companion, [&](const std::string& line) {
        if (!(output << line << '\n')) {
            throw Error(Code::io, "cannot write manifest");
        }
    });
}

void check_manifest(std::istream& input, const Report& primary, const Report* companion) {
    U64 row = 0;
    manifest(primary, companion, [&](const std::string& line) {
        ++row;
        const auto mismatch = [&]() {
            throw Error(Code::integrity, "manifest mismatch at line " + std::to_string(row) +
                                         ", computed " + line);
        };
        for (char c : line) {
            if (input.get() != c) {
                mismatch();
            }
        }
        auto eol = input.get();
        if (eol == '\r') {
            eol = input.get();
        }
        if (eol != '\n') {
            mismatch();
        }
    });
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) {
        throw Error(Code::integrity, "trailing manifest content or read error");
    }
}

} // namespace gsv
