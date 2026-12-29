#include "gguf/repack.hpp"
#include "checked.hpp"

#include <cstring>

namespace gguf {
namespace {

bool glob(std::string_view pattern, std::string_view name) noexcept {
    std::size_t p = 0, i = 0, retry = 0, star = std::string_view::npos;
    while (i < name.size()) {
        if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            retry = i;
        } else if (p < pattern.size() && pattern[p] == name[i]) {
            ++i;
            ++p;
        } else if (star != std::string_view::npos) {
            p = star + 1;
            i = ++retry;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

constexpr std::string_view alignment_key = "general.alignment";

struct Partition {
    std::uint64_t count = 0;
    std::uint64_t info = 0;
    std::uint64_t data = 0;
    std::uint64_t size = 0;
};

struct Plan {
    Header source;
    std::uint32_t alignment;
    bool insert_alignment;
    Partition kept, stripped;

    Report report() const {
        const auto before = source.file_size;
        const double saved = kept.size <= before ? static_cast<double>(before - kept.size)
                                                 : -static_cast<double>(kept.size - before);
        return {kept.count, stripped.count, before, kept.size, saved / static_cast<double>(before),
                stripped.size};
    }
};

Decoder table(const Input& input, const Header& header) {
    return Decoder(input, header.order, Region{header.tensor_table, header.table_end - header.tensor_table});
}

Plan make_plan(const Input& input, const StripFilter& filter, Options options) {
    const auto h = inspect(input);
    const auto alignment = options.alignment ? options.alignment : h.alignment;
    const bool insert = !h.alignment_value && alignment != default_alignment;
    Plan plan{h, alignment, insert, {}, {}};
    auto cursor = table(input, h);
    for (std::uint64_t i = 0; i < h.tensor_count; ++i) {
        const auto info = cursor.tensor();
        auto& part = filter.matches(info.name()) ? plan.stripped : plan.kept;
        ++part.count;
        part.info = detail::add(part.info, info.info_bytes());
        part.data = aligned(detail::add(part.data, info.payload_bytes()), alignment);
    }
    const auto prefix = detail::add(h.tensor_table, insert ? 16 + alignment_key.size() : 0);
    for (auto* part : {&plan.kept, &plan.stripped}) {
        const auto data_start = aligned(detail::add(prefix, part->info), alignment);
        part->size = detail::add(data_start, part->data);
    }
    return plan;
}

void copy_region(const Input& input, Region region, Encoder& out, std::span<std::byte> buffer) {
    while (region.size) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), region.size));
        const auto chunk = buffer.first(n);
        input.read_at(region.offset, chunk);
        out.bytes(chunk);
        region.offset += n;
        region.size -= n;
    }
}

void write_prefix(const Input& input, Encoder& out, const Plan& plan, const Partition& part,
                  std::span<std::byte> buffer) {
    const auto& h = plan.source;
    out.header(part.count, h.metadata_count + plan.insert_alignment);
    std::uint64_t pos = 24;
    if (h.alignment_value && h.alignment != plan.alignment) {
        copy_region(input, {pos, h.alignment_value - pos}, out, buffer);
        out.scalar(plan.alignment);
        pos = h.alignment_value + 4;
    }
    copy_region(input, {pos, h.tensor_table - pos}, out, buffer);
    if (plan.insert_alignment) {
        out.key(alignment_key, Type::u32);
        out.scalar(plan.alignment);
    }
}

void emit(const Input& input, Output& output, const Plan& plan, const StripFilter& filter,
          bool stripped, std::span<std::byte> buffer) {
    const auto& h = plan.source;
    const auto& part = stripped ? plan.stripped : plan.kept;
    Encoder out(output, h.order);
    write_prefix(input, out, plan, part, buffer);
    auto infos = table(input, h);
    std::uint64_t offset = 0;
    for (std::uint64_t i = 0; i < h.tensor_count; ++i) {
        auto info = infos.tensor();
        if (filter.matches(info.name()) != stripped) continue;
        info.offset = offset;
        out.tensor(info);
        offset = aligned(detail::add(offset, info.payload_bytes()), plan.alignment);
    }
    out.pad_to(plan.alignment);
    auto payloads = table(input, h);
    for (std::uint64_t i = 0; i < h.tensor_count; ++i) {
        const auto info = payloads.tensor();
        if (filter.matches(info.name()) != stripped) continue;
        copy_region(input, {detail::add(h.data_offset, info.offset), info.payload_bytes()}, out, buffer);
        out.pad_to(plan.alignment);
    }
    if (out.position() != part.size) throw Error("repacked size disagrees with plan");
}

class Comparison final : public Output {
public:
    explicit Comparison(const Input& actual) : actual_(actual) { inspect(actual); }

    void write(std::span<const std::byte> src) override {
        while (!src.empty()) {
            const auto n = std::min(src.size(), scratch_.size());
            actual_.read_at(pos_, std::span(scratch_).first(n));
            if (std::memcmp(src.data(), scratch_.data(), n)) throw Error("repacked bytes differ");
            src = src.subspan(n);
            pos_ += n;
        }
    }

    void finish() const {
        if (pos_ != actual_.size()) throw Error("unexpected trailing bytes");
    }

private:
    const Input& actual_;
    std::array<std::byte, 65536> scratch_;
    std::uint64_t pos_ = 0;
};

} // namespace

void StripFilter::add_exact(std::string_view name) {
    rules_.push_back({Kind::exact, std::string(name)});
}

void StripFilter::add_prefix(std::string_view prefix) {
    rules_.push_back({Kind::prefix, std::string(prefix)});
}

void StripFilter::add_glob(std::string_view pattern) {
    rules_.push_back({Kind::glob, std::string(pattern)});
}

bool StripFilter::matches(std::string_view name) const noexcept {
    for (const auto& rule : rules_) {
        switch (rule.kind) {
        case Kind::exact:  if (name == rule.pattern) return true; break;
        case Kind::prefix: if (name.starts_with(rule.pattern)) return true; break;
        case Kind::glob:   if (glob(rule.pattern, name)) return true; break;
        }
    }
    return false;
}

Report dry_run(const Input& input, const StripFilter& filter, Options options) {
    return make_plan(input, filter, options).report();
}

Repacker::Repacker() : buffer_(std::make_unique_for_overwrite<std::byte[]>(buffer_size)) {}

Report Repacker::repack(const Input& input, Output& kept, const StripFilter& filter,
                        Options options, Output* sidecar) {
    if (!buffer_) throw Error("cannot use a moved-from repacker");
    const auto* source = dynamic_cast<const void*>(&input);
    if (source == dynamic_cast<const void*>(&kept) || source == dynamic_cast<const void*>(sidecar))
        throw Error("an output cannot also be the input");
    if (sidecar == &kept) throw Error("outputs must be distinct");
    const auto plan = make_plan(input, filter, options);
    const std::span<std::byte> buffer(buffer_.get(), buffer_size);
    emit(input, kept, plan, filter, false, buffer);
    if (sidecar) emit(input, *sidecar, plan, filter, true, buffer);
    return plan.report();
}

void Repacker::verify(const Input& input, const Input& kept, const StripFilter& filter,
                      Options options, const Input* sidecar) {
    if (!buffer_) throw Error("cannot use a moved-from repacker");
    const auto plan = make_plan(input, filter, options);
    const std::span<std::byte> buffer(buffer_.get(), buffer_size);
    Comparison main_file(kept);
    emit(input, main_file, plan, filter, false, buffer);
    main_file.finish();
    if (sidecar) {
        Comparison index(*sidecar);
        emit(input, index, plan, filter, true, buffer);
        index.finish();
    }
}

} // namespace gguf
