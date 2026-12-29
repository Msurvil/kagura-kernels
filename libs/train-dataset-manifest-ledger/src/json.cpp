#include "tdml/json.hpp"

#include <charconv>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace tdml {
namespace {

void write_text(std::string& out, std::string_view text) {
    out += '"';
    for (char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    out += '"';
}

void write_number(std::string& out, std::uint64_t value) {
    char digits[20];
    const auto end = std::to_chars(digits, digits + sizeof digits, value).ptr;
    out.append(digits, end);
}

void write_digest(std::string& out, const Digest& digest) {
    out += '"';
    out += to_hex(digest);
    out += '"';
}

void write_shard(std::string& out, const Shard& shard) {
    out += "{\"shard_id\":";
    write_text(out, shard.shard_id);
    out += ",\"path_rel\":";
    write_text(out, shard.path_rel);
    out += ",\"byte_size\":";
    write_number(out, shard.byte_size);
    out += ",\"record_count\":";
    write_number(out, shard.record_count);
    out += ",\"sha256\":";
    write_digest(out, shard.sha256);
    out += ",\"quality_tier\":";
    write_text(out, shard.quality_tier);
    out += ",\"source_tag\":";
    write_text(out, shard.source_tag);
    out += ",\"created_utc\":";
    write_text(out, shard.created_utc);
    out += '}';
}

void write_snapshot(std::string& out, const Snapshot& snapshot) {
    out += "{\"format\":1,\"version\":";
    write_number(out, snapshot.version());
    out += ",\"prev_manifest_sha256\":";
    write_digest(out, snapshot.prev_manifest_sha256());
    out += ",\"dataset_merkle_root\":";
    write_digest(out, snapshot.dataset_merkle_root());
    out += ",\"manifest_sha256\":";
    write_digest(out, snapshot.manifest_sha256());
    out += ",\"shards\":[";
    bool first = true;
    for (const auto& shard : snapshot.shards()) {
        if (!first) out += ',';
        first = false;
        write_shard(out, shard);
    }
    out += "]}";
}

class Reader {
public:
    explicit Reader(std::string_view input) : rest_(input) {}

    [[nodiscard]] bool empty() const noexcept { return rest_.empty(); }

    bool take(char c) {
        if (!rest_.starts_with(c)) return false;
        rest_.remove_prefix(1);
        return true;
    }

    void expect(std::string_view token) {
        if (!rest_.starts_with(token)) throw std::invalid_argument("Unexpected JSON token");
        rest_.remove_prefix(token.size());
    }

    void finish() const {
        if (!empty()) throw std::invalid_argument("Trailing JSON input");
    }

    Shard read_shard() {
        Shard shard;
        expect("{\"shard_id\":");
        shard.shard_id = text();
        expect(",\"path_rel\":");
        shard.path_rel = text();
        expect(",\"byte_size\":");
        shard.byte_size = number();
        expect(",\"record_count\":");
        shard.record_count = number();
        expect(",\"sha256\":");
        shard.sha256 = digest();
        expect(",\"quality_tier\":");
        shard.quality_tier = text();
        expect(",\"source_tag\":");
        shard.source_tag = text();
        expect(",\"created_utc\":");
        shard.created_utc = text();
        expect("}");
        if (!valid_shard(shard)) throw std::invalid_argument("Invalid shard record");
        return shard;
    }

    void read_snapshot(ManifestLedger& ledger) {
        expect("{\"format\":1,\"version\":");
        const auto version = number();
        expect(",\"prev_manifest_sha256\":");
        const auto previous = digest();
        if (version != ledger.size() + 1 || previous != ledger.head_sha256()) {
            throw std::invalid_argument("Discontinuous manifest history");
        }
        expect(",\"dataset_merkle_root\":");
        const auto root = digest();
        expect(",\"manifest_sha256\":");
        const auto manifest = digest();
        expect(",\"shards\":[");
        std::vector<Shard> shards;
        if (!take(']')) {
            do {
                auto shard = read_shard();
                if (!shards.empty() && shards.back().shard_id >= shard.shard_id) {
                    throw std::invalid_argument("Shard IDs must be strictly increasing");
                }
                shards.push_back(std::move(shard));
            } while (take(','));
            expect("]");
        }
        expect("}");
        const auto& snapshot = ledger.append(shards);
        if (root != snapshot.dataset_merkle_root() || manifest != snapshot.manifest_sha256()) {
            throw std::invalid_argument("Manifest integrity check failed");
        }
    }

private:
    std::string_view rest_;

    std::string text() {
        expect("\"");
        std::string value;
        while (!rest_.empty()) {
            if (take('"')) return value;
            if (take('\\') && !rest_.starts_with('"') && !rest_.starts_with('\\')) {
                throw std::invalid_argument("Noncanonical JSON escape");
            }
            value += rest_.front();
            rest_.remove_prefix(1);
        }
        throw std::invalid_argument("Unterminated JSON string");
    }

    std::uint64_t number() {
        if (empty()) throw std::invalid_argument("Missing unsigned integer");
        std::uint64_t value{};
        const auto* begin = rest_.data();
        const auto [end, error] = std::from_chars(begin, begin + rest_.size(), value);
        if (error != std::errc{} || (rest_.front() == '0' && end != begin + 1)) {
            throw std::invalid_argument("Invalid unsigned integer");
        }
        rest_.remove_prefix(static_cast<std::size_t>(end - begin));
        return value;
    }

    Digest digest() {
        expect("\"");
        const auto value = digest_from_hex(rest_.substr(0, 64));
        rest_.remove_prefix(64);
        expect("\"");
        return value;
    }
};

} // namespace

std::string to_json(const ManifestLedger& ledger) {
    std::string out = "[";
    for (std::size_t i = 0; i < ledger.size(); ++i) {
        if (i != 0) out += ',';
        write_snapshot(out, ledger.at(i + 1));
    }
    out += ']';
    return out;
}

ManifestLedger from_json(std::string_view json) {
    Reader reader(json);
    ManifestLedger ledger;
    reader.expect("[");
    if (!reader.take(']')) {
        do {
            reader.read_snapshot(ledger);
        } while (reader.take(','));
        reader.expect("]");
    }
    reader.finish();
    return ledger;
}

std::string to_ndjson(const ManifestLedger& ledger) {
    std::string out;
    for (std::size_t i = 0; i < ledger.size(); ++i) {
        write_snapshot(out, ledger.at(i + 1));
        out += '\n';
    }
    return out;
}

ManifestLedger from_ndjson(std::string_view ndjson) {
    Reader reader(ndjson);
    ManifestLedger ledger;
    while (!reader.empty()) {
        reader.read_snapshot(ledger);
        reader.expect("\n");
    }
    return ledger;
}

std::string shard_to_json(const Shard& shard) {
    if (!valid_shard(shard)) throw std::invalid_argument("Invalid shard record");
    std::string out;
    write_shard(out, shard);
    return out;
}

Shard shard_from_json(std::string_view json) {
    Reader reader(json);
    auto shard = reader.read_shard();
    reader.finish();
    return shard;
}

} // namespace tdml
