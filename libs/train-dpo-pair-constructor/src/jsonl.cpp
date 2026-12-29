#include <dpo/jsonl.hpp>

#include "detail.hpp"

#include <charconv>
#include <ostream>
#include <stdexcept>

namespace dpo {

bool detail::valid_utf8(std::string_view text) noexcept {
    std::size_t i = 0;
    while (i < text.size()) {
        const auto lead = static_cast<unsigned char>(text[i++]);
        if (lead < 0x80) {
            continue;
        }
        if (lead < 0xc2 || lead > 0xf4) {
            return false;
        }
        const unsigned extra = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        if (text.size() - i < extra) {
            return false;
        }
        // Exclude overlong forms, surrogate code points and values past U+10FFFF.
        const auto second = static_cast<unsigned char>(text[i]);
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second > 0x8f)) {
            return false;
        }
        for (unsigned n = 0; n < extra; ++n) {
            if ((text[i++] & 0xc0) != 0x80) {
                return false;
            }
        }
    }
    return true;
}

namespace {

void emit(std::ostream& out, std::string_view bytes) {
    if (!bytes.empty()) {
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
}

void quoted_text(std::ostream& out, std::string_view text) {
    constexpr char digits[] = "0123456789abcdef";
    out.put('"');
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c >= 0x20 && c != '"' && c != '\\') {
            continue;
        }
        emit(out, text.substr(start, i - start));
        if (c == '"' || c == '\\') {
            out.put('\\').put(static_cast<char>(c));
        } else {
            const char escape[] = {'\\', 'u', '0', '0', digits[c >> 4], digits[c & 15]};
            out.write(escape, sizeof(escape));
        }
        start = i + 1;
    }
    emit(out, text.substr(start));
    out.put('"');
}

void number(std::ostream& out, auto value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value == 0 ? 0 : value);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("Cannot format a JSONL number");
    }
    out.write(buffer, result.ptr - buffer);
}

std::string_view status(Verification value) {
    switch (value) {
    case Verification::Passed: return "passed";
    case Verification::Failed: return "failed";
    default: return "unknown";
    }
}

void write_pair(std::ostream& out, const Pair& pair) {
    const auto& a = *pair.chosen;
    const auto& b = *pair.rejected;
    emit(out, "{\"chosen\":");
    quoted_text(out, a.completion);
    emit(out, ",\"chosen_id\":");
    quoted_text(out, a.id);
    emit(out, ",\"chosen_length\":");
    number(out, a.length);
    emit(out, ",\"chosen_score\":");
    number(out, a.score);
    emit(out, ",\"chosen_verification\":");
    quoted_text(out, status(a.verification));
    emit(out, ",\"margin\":");
    number(out, pair.margin());
    emit(out, ",\"prompt\":");
    quoted_text(out, a.prompt);
    emit(out, ",\"prompt_hash\":");
    quoted_text(out, a.prompt_hash);
    emit(out, ",\"rejected\":");
    quoted_text(out, b.completion);
    emit(out, ",\"rejected_id\":");
    quoted_text(out, b.id);
    emit(out, ",\"rejected_length\":");
    number(out, b.length);
    emit(out, ",\"rejected_score\":");
    number(out, b.score);
    emit(out, ",\"rejected_verification\":");
    quoted_text(out, status(b.verification));
    emit(out, ",\"stratum\":");
    quoted_text(out, a.stratum);
    emit(out, ",\"weight\":");
    number(out, pair.weight);
    emit(out, "}\n");
}

} // namespace

void write_jsonl(std::span<const Pair> pairs, std::ostream& train, std::ostream& validation) {
    if (train.rdbuf() == validation.rdbuf()) {
        throw std::invalid_argument("Train and validation require distinct streams");
    }
    for (const auto& pair : pairs) {
        write_pair(pair.split == Split::Train ? train : validation, pair);
    }
    if (!train || !validation) {
        throw std::ios_base::failure("Failed to write JSONL");
    }
}

} // namespace dpo
