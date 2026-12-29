#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace base_extractor {
namespace {
using namespace detail;
using Size = std::uint64_t;

void add(Size& total, Size n) {
    if (n > std::numeric_limits<Size>::max() - total) throw std::runtime_error("model byte count overflow");
    total += n;
}

bool output_exists(const fs::path& path) {
    const auto status = fs::symlink_status(path);
    if (!fs::exists(status)) return false;
    if (!fs::is_regular_file(status)) throw std::runtime_error("unsafe output path: " + path.string());
    return true;
}

std::string plan_id(const fs::path& source, const Index& index) {
    Sha256 hash;
    hash.update(index.document.dump());
    for (const auto& name : index.excluded) {
        hash.update("\n-");
        hash.update(Json(name).dump());
    }
    for (const auto& entry : index.counts) {
        const auto path = source / entry.first;
        if (!fs::is_regular_file(path)) throw std::runtime_error("missing shard: " + entry.first);
        hash.update("\n");
        hash.update(std::to_string(fs::file_size(path)));
        hash.update(":");
        hash.update(std::to_string(fs::last_write_time(path).time_since_epoch().count()));
    }
    return hash.hex();
}

Json load_manifest(const fs::path& file) {
    auto manifest = read_json(file);
    if (manifest.at("version").u64() != 1) throw std::runtime_error("unsupported manifest version");
    manifest.at("plan_sha256").str();
    manifest.at("shards").object();
    if (manifest.at("complete").boolean()) manifest.at("index_sha256").str();
    return manifest;
}

Json checkpoint(const fs::path& out, bool resume, const std::string& id) {
    const auto file = out / manifest_name;
    fs::create_directories(out);
    if (resume && output_exists(file)) {
        auto manifest = load_manifest(file);
        if (manifest.at("plan_sha256").str() != id) {
            throw std::runtime_error("resume source or tensor selection changed");
        }
        return manifest;
    }
    for (const auto& entry : fs::directory_iterator(out)) {
        if (resume && entry.path().filename() == "manifest.sha256.json.tmp") continue;
        throw std::runtime_error("expected an empty destination or --resume with a matching manifest");
    }
    Json manifest;
    manifest["version"] = Size{1};
    manifest["complete"] = false;
    manifest["plan_sha256"] = id;
    manifest["shards"] = Json{};
    publish(file, manifest.dump() + "\n");
    return manifest;
}

// For verification, input is the compact output and its payload is already
// in retained order. For a pure copy, the entire original header is data too.
Json transfer(std::istream& input, const Shard& shard, AtomicFile* output, Statistics& stats) {
    Transfer pipe(output);
    stats.peak_buffer_bytes = std::max(stats.peak_buffer_bytes, Transfer::capacity);
    const bool repacking = output && !shard.prefix.empty();
    if (repacking) {
        pipe.append(shard.prefix);
    } else {
        seek(input, 0);
        pipe.read(input, shard.size() - shard.payload);
    }
    Size cursor = 0;
    Json digests;
    for (const auto& tensor : shard.tensors) {
        if (repacking && tensor.start != cursor) seek(input, shard.data_offset + tensor.start);
        Sha256 hash;
        pipe.read(input, tensor.end - tensor.start, &hash);
        digests[tensor.name] = hash.hex();
        cursor = tensor.end;
    }
    Json record;
    record["size"] = shard.size();
    record["sha256"] = pipe.finish();
    record["tensors"] = std::move(digests);
    return record;
}

void compare(const Json& expected, const Json& actual) {
    if (expected.at("size").u64() != actual.at("size").u64()) throw std::runtime_error("size mismatch");
    const auto& tensors = expected.at("tensors");
    if (tensors.object().size() != actual.at("tensors").object().size()) {
        throw std::runtime_error("manifest tensor count mismatch");
    }
    for (const auto& [name, digest] : actual.at("tensors").object()) {
        if (digest.str() != tensors.at(name).str()) throw std::runtime_error("tensor SHA-256 mismatch: " + name);
    }
    if (expected.at("sha256").str() != actual.at("sha256").str()) {
        throw std::runtime_error("shard SHA-256 mismatch");
    }
}

void process(const fs::path& source, const fs::path& out, const std::string& name,
             const Index& index, Json& manifest, Statistics& stats) {
    auto input = open_input(source / name);
    const auto shard = read_shard(input, fs::file_size(source / name), name, index);
    auto& records = manifest["shards"].object();
    const auto prior = records.find(name);
    const auto target = out / name;
    const bool exists = output_exists(target);
    if (shard.tensors.empty()) {
        if (prior != records.end() || exists) throw std::runtime_error("unexpected dropped shard");
        ++stats.dropped;
        return;
    }

    add(stats.payload_bytes, shard.payload);
    add(stats.tensors, shard.tensors.size());
    if (prior != records.end()) {
        if (prior->second.at("size").u64() != shard.size()) throw std::runtime_error("manifest size mismatch");
        if (exists) {
            const auto bytes = fs::file_size(target);
            if (bytes > shard.size()) throw std::runtime_error("oversized output shard");
            if (bytes == shard.size()) {
                auto saved = open_input(target);
                compare(prior->second, transfer(saved, shard, nullptr, stats));
                ++stats.verified;
                return;
            }
        }
    } else if (manifest.at("complete").boolean()) {
        throw std::runtime_error("shard missing from complete manifest");
    }

    // An unrecorded shard may have been renamed just before a crash. It is
    // never trusted. For repairs, verify the replacement before publishing it.
    AtomicFile temp(target);
    auto actual = transfer(input, shard, &temp, stats);
    if (prior != records.end()) compare(prior->second, actual);
    temp.commit();
    if (prior == records.end()) {
        records.emplace(name, std::move(actual));
        publish(out / manifest_name, manifest.dump() + "\n");
    }
    if (shard.prefix.empty()) ++stats.copied;
    else ++stats.repacked;
    add(stats.written_bytes, shard.size());
}

std::string index_hash(const fs::path& path) {
    auto input = open_input(path);
    auto remaining = fs::file_size(path);
    std::array<char, 8192> buffer;
    Sha256 hash;
    while (remaining) {
        const auto n = static_cast<std::size_t>(std::min<std::uintmax_t>(remaining, buffer.size()));
        read_exact(input, buffer.data(), n);
        hash.update({buffer.data(), n});
        remaining -= n;
    }
    return hash.hex();
}
} // namespace

Statistics extract(const std::filesystem::path& source, const std::filesystem::path& destination,
                   const Options& options) {
    using namespace detail;
    auto index = read_index(source, options);
    if (fs::exists(destination) && fs::equivalent(source, destination)) {
        throw std::runtime_error("source and destination must differ");
    }
    const auto id = plan_id(source, index);
    auto manifest = checkpoint(destination, options.resume, id);
    const auto target = destination / index_name;
    const bool has_index = output_exists(target);
    for (const auto& entry : manifest.at("shards").object()) {
        if (!index.counts.contains(entry.first)) throw std::runtime_error("unknown shard in manifest");
    }
    Statistics stats;
    for (const auto& entry : index.counts) {
        try {
            process(source, destination, entry.first, index, manifest, stats);
        } catch (const std::exception& error) {
            throw std::runtime_error(entry.first + ": " + error.what());
        }
    }
    auto& weights = index.document["weight_map"].object();
    for (const auto& name : index.excluded) weights.erase(name);
    index.document["metadata"]["total_size"] = stats.payload_bytes;
    const auto bytes = index.document.dump() + "\n";
    const auto digest = sha256(bytes);
    const bool complete = manifest.at("complete").boolean();
    if (complete && manifest.at("index_sha256").str() != digest) {
        throw std::runtime_error("manifest index SHA-256 mismatch");
    }
    if (!has_index || index_hash(target) != digest) publish(target, bytes);
    if (!complete) {
        manifest["complete"] = true;
        manifest["index_sha256"] = digest;
        publish(destination / manifest_name, manifest.dump() + "\n");
    }
    return stats;
}

Statistics verify(const std::filesystem::path& destination) {
    using namespace detail;
    if (!output_exists(destination / manifest_name) || !output_exists(destination / index_name)) {
        throw std::runtime_error("missing manifest or index");
    }
    const auto manifest = load_manifest(destination / manifest_name);
    if (!manifest.at("complete").boolean()) throw std::runtime_error("incomplete extraction");
    if (manifest.at("index_sha256").str() != index_hash(destination / index_name)) {
        throw std::runtime_error("index SHA-256 mismatch");
    }
    const auto index = read_index(destination, {});
    const auto& records = manifest.at("shards");
    if (records.object().size() != index.counts.size()) throw std::runtime_error("manifest shard count mismatch");
    Statistics stats;
    for (const auto& entry : index.counts) {
        const auto& name = entry.first;
        const auto path = destination / name;
        try {
            if (!output_exists(path)) throw std::runtime_error("missing output");
            const auto size = fs::file_size(path);
            const auto& expected = records.at(name);
            if (expected.at("size").u64() != size) throw std::runtime_error("size mismatch");
            auto input = open_input(path);
            const auto shard = read_shard(input, size, name, index);
            compare(expected, transfer(input, shard, nullptr, stats));
            ++stats.verified;
            add(stats.payload_bytes, shard.payload);
            add(stats.tensors, shard.tensors.size());
        } catch (const std::exception& error) {
            throw std::runtime_error(name + ": " + error.what());
        }
    }
    if (index.document.at("metadata").at("total_size").u64() != stats.payload_bytes) {
        throw std::runtime_error("index total_size mismatch");
    }
    return stats;
}

} // namespace base_extractor
