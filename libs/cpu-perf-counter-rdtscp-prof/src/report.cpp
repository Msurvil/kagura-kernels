#include "rdtscp_prof/profiler.hpp"

#include <algorithm>
#include <charconv>
#include <ostream>

namespace rdtscp_prof::detail {
namespace {

using Buckets = std::span<const Bucket>;
constexpr std::array<std::string_view, 9> headings{
    "bucket_name", "count", "total_ms", "pct_of_parent", "mean_us",
    "p50_us", "p95_us", "p99_us", "max_us"
};

struct Number {
    char text[64];
    std::size_t size;

    explicit Number(std::uint64_t count) {
        auto end = std::to_chars(text, text + sizeof(text), count).ptr;
        size = static_cast<std::size_t>(end - text);
    }

    Number(double value, int precision) {
        auto end = std::to_chars(text, text + sizeof(text), value,
                                 std::chars_format::fixed, precision).ptr;
        while (end[-1] == '0') {
            --end;
        }
        if (end[-1] == '.') {
            --end;
        }
        size = static_cast<std::size_t>(end - text);
    }
};

auto numbers(const ReportRow& row) {
    return std::array{
        Number(row.count), Number(row.total_ms, 9), Number(row.pct_of_parent, 3),
        Number(row.mean_us, 6), Number(row.p50_us, 6), Number(row.p95_us, 6),
        Number(row.p99_us, 6), Number(row.max_us, 6)
    };
}

void write(std::ostream& out, std::string_view text) {
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void pad(std::ostream& out, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        out.put(' ');
    }
}

std::size_t path_size(Buckets buckets, BucketId id) {
    std::size_t size = buckets[id].name().size();
    while ((id = buckets[id].parent) != invalid_bucket) {
        size += 1 + buckets[id].name().size();
    }
    return size;
}

void write_path(std::ostream& out, Buckets buckets, BucketId id, Format format) {
    const auto& bucket = buckets[id];
    if (bucket.parent != invalid_bucket) {
        write_path(out, buckets, bucket.parent, format);
        out.put('/');
    }
    for (char c : bucket.name()) {
        if (format == Format::csv && c == '"') {
            out.put('"');
        } else if (format == Format::json && (c == '"' || c == '\\')) {
            out.put('\\');
        }
        out.put(c);
    }
}

void key(std::ostream& out, std::size_t column) {
    out.put('"');
    write(out, headings[column]);
    write(out, "\":");
}

} // namespace

void write_report(std::ostream& out, Buckets buckets, Format format) {
    const bool ascii = format == Format::ascii;
    const bool json = format == Format::json;
    std::array<std::size_t, headings.size()> widths{};
    if (ascii) {
        for (std::size_t i = 0; i < headings.size(); ++i) {
            widths[i] = headings[i].size();
        }
        for (BucketId id = 0; id < buckets.size(); ++id) {
            widths[0] = std::max(widths[0], path_size(buckets, id));
            const auto cells = numbers(make_row(buckets, id));
            for (std::size_t i = 0; i < cells.size(); ++i) {
                widths[i + 1] = std::max(widths[i + 1], cells[i].size);
            }
        }
    }

    if (json) {
        out.put('[');
    } else {
        write(out, headings[0]);
        if (ascii) {
            pad(out, widths[0] - headings[0].size());
        }
        for (std::size_t i = 1; i < headings.size(); ++i) {
            if (ascii) {
                pad(out, 2 + widths[i] - headings[i].size());
            } else {
                out.put(',');
            }
            write(out, headings[i]);
        }
        out.put('\n');
    }

    for (BucketId id = 0; id < buckets.size(); ++id) {
        if (json) {
            if (id != 0) {
                out.put(',');
            }
            write(out, "\n  {");
            key(out, 0);
        }
        if (!ascii) {
            out.put('"');
        }
        write_path(out, buckets, id, format);
        if (ascii) {
            pad(out, widths[0] - path_size(buckets, id));
        } else {
            out.put('"');
        }
        const auto cells = numbers(make_row(buckets, id));
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const auto& cell = cells[i];
            if (ascii) {
                pad(out, 2 + widths[i + 1] - cell.size);
            } else {
                out.put(',');
                if (json) {
                    key(out, i + 1);
                }
            }
            write(out, {cell.text, cell.size});
        }
        out.put(json ? '}' : '\n');
    }
    if (json) {
        write(out, buckets.empty() ? "]\n" : "\n]\n");
    }
}

} // namespace rdtscp_prof::detail
