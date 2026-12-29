// SPDX-License-Identifier: MIT
#include "telemetry/snapshot.hpp"
#include "files.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace telemetry {

std::string stage_name(StageId id) {
    switch (id) {
    case stage::d2h: return "d2h";
    case stage::nvme: return "nvme";
    case stage::cpu_moe: return "cpu_moe";
    case stage::engram: return "engram";
    case stage::h2d: return "h2d";
    default: return "stage_" + std::to_string(id);
    }
}

void Snapshot::merge(const Snapshot& other) {
    if (other.dropped > std::numeric_limits<std::uint64_t>::max() - dropped) {
        throw std::overflow_error("drop count overflow");
    }
    for (const auto& [id, histogram] : other.stages) {
        stages[id].merge(histogram);
    }
    dropped += other.dropped;
}

std::string to_json(const Snapshot& snapshot) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"schema\":\"telemetry/v1\",\"dropped\":" << snapshot.dropped << ",\"stages\":[";
    bool first = true;
    for (const auto& [id, histogram] : snapshot.stages) {
        if (!first) {
            out << ',';
        }
        first = false;
        out << "\n  {\"id\":" << id << ",\"name\":\"" << stage_name(id)
            << "\",\"count\":" << histogram.count() << ",\"quantiles_ns\":{";
        const auto values = histogram.quantiles();
        for (std::size_t i = 0; i < values.size(); ++i) {
            out << (i ? ",\"" : "\"") << quantile_keys[i] << "\":" << values[i];
        }
        out << "},\"buckets\":[";
        bool comma = false;
        for (std::size_t i = 1; i < Histogram::bucket_count; ++i) {
            if (const auto count = histogram.counts()[i]) {
                out << (comma ? ",[" : "[") << Histogram::lower_ns(i) << ',' << count << ']';
                comma = true;
            }
        }
        out << "]}";
    }
    out << "\n]}\n";
    return out.str();
}

namespace {

// Reader for the versioned snapshot schema only. The grammar has fixed depth,
// unsigned decimal integers and a closed set of unescaped ASCII identifiers.
class Reader {
    std::string_view input_;
    std::size_t pos_ = 0;

    [[noreturn]] void fail(std::string_view reason) const {
        throw std::invalid_argument("snapshot byte " + std::to_string(pos_) + ": " +
                                    std::string(reason));
    }

    void space() {
        while (pos_ < input_.size() &&
               std::string_view(" \r\n\t").find(input_[pos_]) != std::string_view::npos) {
            ++pos_;
        }
    }

    bool take(char c) {
        space();
        if (pos_ < input_.size() && input_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!take(c)) {
            fail(std::string("expected '") + c + "'");
        }
    }

    std::string_view identifier() {
        expect('"');
        const auto start = pos_;
        pos_ = input_.find('"', start);
        if (pos_ == std::string_view::npos) {
            fail("unterminated identifier");
        }
        return input_.substr(start, pos_++ - start);
    }

    std::uint64_t number() {
        space();
        const char* start = input_.data() + pos_;
        std::uint64_t value{};
        const auto [end, error] = std::from_chars(start, input_.data() + input_.size(), value);
        if (error != std::errc{} || (*start == '0' && end != start + 1)) {
            fail("expected unsigned decimal integer");
        }
        pos_ += static_cast<std::size_t>(end - start);
        return value;
    }

    template<class F>
    void array(F read_item) {
        expect('[');
        if (!take(']')) {
            do {
                read_item();
            } while (take(','));
            expect(']');
        }
    }

    template<std::size_t N, class F>
    void object(const std::array<std::string_view, N>& fields, F read_field) {
        expect('{');
        std::array<bool, N> seen{};
        for (std::size_t n = 0; n < N; ++n) {
            if (n) {
                expect(',');
            }
            const auto key = identifier();
            const auto it = std::find(fields.begin(), fields.end(), key);
            const auto index = static_cast<std::size_t>(it - fields.begin());
            if (it == fields.end() || seen[index]) {
                fail("unknown or duplicate field");
            }
            seen[index] = true;
            expect(':');
            read_field(index);
        }
        expect('}');
    }

    void bucket(Histogram& histogram) {
        expect('[');
        const auto low = number();
        expect(',');
        const auto count = number();
        expect(']');
        if (low == 0 || low > Histogram::max_ns || !count) {
            fail("invalid bucket");
        }
        const auto index = detail::bucket_index(low);
        if (Histogram::lower_ns(index) != low || histogram.counts()[index]) {
            fail("noncanonical or duplicate bucket");
        }
        histogram.record(low, count);
    }

    void read_stage(Snapshot& snapshot) {
        static constexpr std::array<std::string_view, 5> fields{
            "id", "name", "count", "quantiles_ns", "buckets"
        };
        std::uint64_t id{}, count{};
        std::string_view name;
        Quantiles reported{};
        Histogram histogram;
        object(fields, [&](std::size_t field) {
            switch (field) {
            case 0: id = number(); break;
            case 1: name = identifier(); break;
            case 2: count = number(); break;
            case 3:
                object(quantile_keys, [&](std::size_t q) { reported[q] = number(); });
                break;
            case 4: array([&] { bucket(histogram); }); break;
            }
        });
        if (id > std::numeric_limits<StageId>::max() || name != stage_name(static_cast<StageId>(id))) {
            fail("invalid stage ID or name");
        }
        if (count != histogram.count() || reported != histogram.quantiles()) {
            fail("summary does not match buckets");
        }
        if (!snapshot.stages.emplace(static_cast<StageId>(id), histogram).second) {
            fail("duplicate stage ID");
        }
    }

public:
    explicit Reader(std::string_view input) : input_(input) {}

    Snapshot read() {
        static constexpr std::array<std::string_view, 3> fields{"schema", "dropped", "stages"};
        Snapshot snapshot;
        object(fields, [&](std::size_t field) {
            switch (field) {
            case 0:
                if (identifier() != "telemetry/v1") {
                    fail("unsupported schema");
                }
                break;
            case 1: snapshot.dropped = number(); break;
            case 2: array([&] { read_stage(snapshot); }); break;
            }
        });
        space();
        if (pos_ != input_.size()) {
            fail("unexpected trailing input");
        }
        return snapshot;
    }
};

} // namespace

Snapshot snapshot_from_json(std::string_view json) {
    return Reader(json).read();
}

Snapshot load_snapshot(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open snapshot: " + path.string());
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    if (!buffer) {
        throw std::runtime_error("empty or unreadable snapshot: " + path.string());
    }
    return snapshot_from_json(buffer.str());
}

void save_snapshot(const std::filesystem::path& path, const Snapshot& snapshot) {
    detail::publish(path, to_json(snapshot));
}

} // namespace telemetry
