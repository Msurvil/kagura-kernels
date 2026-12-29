// SPDX-License-Identifier: MIT
#include "utf8_unicode_normalizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace std::string_view_literals;
using utf8::Backend;
using utf8::TokenKind;
using utf8::ValidationResult;
using utf8::validate_utf8;
using View = std::string_view;
constexpr auto npos = View::npos;
constexpr auto replacement = "\xef\xbf\xbd"sv;

[[noreturn]] void fail(const char* expression, int line) {
    std::cerr << "Line " << line << " failed: " << expression << '\n';
    std::exit(1);
}

#define CHECK(condition) do { if (!(condition)) fail(#condition, __LINE__); } while (false)

void compare(View s, ValidationResult expected) {
    for (auto mode : {Backend::Scalar, Backend::AVX2, Backend::Auto}) {
        const auto r = validate_utf8(s, mode);
        if (r != expected) {
            std::cerr << "length=" << s.size() << " backend=" << static_cast<int>(mode)
                      << " expected=" << expected.first_error_offset
                      << " actual=" << r.first_error_offset << '\n';
            fail("validator parity", __LINE__);
        }
    }
}

// Independent oracle: test the interval of scalars still reachable from each
// accumulated payload. No second-byte range tables or production decoder.
utf8::DecodeResult reference(View s) {
    const auto b = static_cast<unsigned char>(s[0]);
    if (b < 128) return {b, 1, true};
    if (b < 0xc2 || b > 0xf4) return {0xfffd, 1, false};
    const unsigned n = b < 0xe0 ? 2 : (b < 0xf0 ? 3 : 4);
    const unsigned minimum = n == 2 ? 128 : (n == 3 ? 2048 : 65536);
    unsigned cp = b & (127u >> n);
    for (std::uint8_t i = 1; i < n; ++i) {
        if (i == s.size()) return {0xfffd, i, false};
        const auto next = static_cast<unsigned char>(s[i]);
        if ((next & 192u) != 128) return {0xfffd, i, false};
        cp = cp * 64 + (next & 63u);
        const unsigned remaining = 6 * (n - i - 1);
        const unsigned lo = cp << remaining;
        const unsigned hi = lo + (1u << remaining) - 1;
        if (hi < minimum || lo > 0x10ffff || (lo >= 0xd800 && hi <= 0xdfff))
            return {0xfffd, i, false};
    }
    return {static_cast<char32_t>(cp), static_cast<std::uint8_t>(n), true};
}

ValidationResult expected_result(View s) {
    for (std::size_t i = 0; i < s.size();) {
        const auto r = reference(s.substr(i));
        if (!r.valid) return {false, i};
        i += r.width;
    }
    return {true, npos};
}

std::string forced_width(char32_t cp, unsigned n) {
    constexpr unsigned leads[]{0, 0, 0xc0, 0xe0, 0xf0, 0xf8, 0xfc};
    std::string result(1, static_cast<char>(leads[n] | (cp >> (6 * (n - 1)))));
    for (unsigned i = n - 1; i != 0; --i)
        result += static_cast<char>(0x80 | ((cp >> (6 * (i - 1))) & 63u));
    return result;
}

void invalid(View s, std::size_t consumed) {
    compare(s, {false, 0});
    const auto [cp, width, valid] = utf8::decode_utf8(s);
    CHECK(!valid && cp == 0xfffd && width == consumed);
}

void conformance() {
    compare({}, {true, npos});
    const auto empty = utf8::decode_utf8({});
    CHECK(empty.width == 0 && !empty.valid);
    CHECK(utf8::utf8_sanitize_lossy({}).empty());
    std::array<char, 4> out{};
    std::string all;
    for (char32_t cp = 0; cp <= 0x10ffff; ++cp) {
        const auto length = utf8::encode_utf8(cp, out);
        if (cp >= 0xd800 && cp <= 0xdfff) {
            CHECK(length == 0);
            invalid(forced_width(cp, 3), 1);
            continue;
        }
        const auto n = cp < 128 ? 1u : cp < 2048 ? 2u : cp < 65536 ? 3u : 4u;
        CHECK(length == n);
        const View bytes(out.data(), length);
        CHECK(bytes == forced_width(cp, n));
        const auto decoded = utf8::decode_utf8(bytes);
        CHECK(decoded.valid && decoded.codepoint == cp && decoded.width == n);
        all.append(bytes);
    }
    compare(all, {true, npos});
    char32_t next = 0;
    utf8::for_each_codepoint(all, [&](char32_t cp) {
        if (next == 0xd800) next = 0xe000;
        CHECK(cp == next);
        ++next;
    });
    CHECK(next == 0x110000);
    CHECK(utf8::utf8_sanitize_lossy(all) == all);
    out.fill('x');
    for (const auto cp : {0xd800u, 0xdfffu, 0x110000u, 0xffffffffu}) {
        CHECK(utf8::encode_utf8(cp, out) == 0);
        CHECK(View(out.data(), out.size()) == "xxxx");
    }

    // All modern overlong encodings and all out-of-range four-byte payloads.
    for (unsigned n = 2; n <= 4; ++n) {
        const unsigned limit = n == 2 ? 128 : (n == 3 ? 2048 : 65536);
        for (unsigned cp = 0; cp < limit; ++cp) invalid(forced_width(cp, n), 1);
    }
    for (unsigned cp = 0x110000; cp < 0x200000; ++cp) invalid(forced_width(cp, 4), 1);
    for (unsigned b = 0x80; b <= 0xff; ++b) {
        const std::string s(1, static_cast<char>(b));
        invalid(s, 1);
        if (b >= 0xf5 || b <= 0xc1) invalid(s + "\x80\x80\x80\x80\x80", 1);
    }
    for (unsigned n : {5u, 6u}) {
        for (auto cp : {0u, 0x7fu, 0x800u, 0x10000u, 0x10ffffu})
            invalid(forced_width(cp, n), 1);
    }

    for (auto cp : {0u, 0x7fu, 0x80u, 0x7ffu, 0x800u, 0xd7ffu, 0xe000u, 0xfeffu,
                    0xfffdu, 0xfffeu, 0xffffu, 0x10000u, 0x10ffffu}) {
        const auto n = utf8::encode_utf8(cp, out);
        const View good(out.data(), n);
        compare(good, {true, npos});
        for (unsigned i = 1; i < n; ++i) {
            const std::string prefix(good.substr(0, i));
            invalid(prefix, i);
            invalid(prefix + "Z", i);
            invalid(prefix + "\xc2\xa1", i);
            CHECK(utf8::utf8_sanitize_lossy(prefix) == replacement);
            CHECK(utf8::utf8_sanitize_lossy(prefix + "Z") == "\ufffdZ");
            CHECK(utf8::utf8_sanitize_lossy(prefix + "\xc2\xa1") == "\ufffd¡");
        }
    }
    compare("ab€\xf4\x90\x80\x80", {false, 5});
    CHECK(utf8::utf8_sanitize_lossy("a\xe1\x80z\xe2\x82") == "a\ufffdz\ufffd");
    CHECK(utf8::utf8_sanitize_lossy("\xed\xa0\x80\xc0\x80") == "\ufffd\ufffd\ufffd\ufffd\ufffd");
    CHECK(utf8::utf8_sanitize_lossy("\xf0\x80\x80\x80") == "\ufffd\ufffd\ufffd\ufffd");
    CHECK(utf8::utf8_sanitize_lossy("\xf4\x90\x80\x80") == "\ufffd\ufffd\ufffd\ufffd");
    CHECK(utf8::utf8_sanitize_lossy("\xe2(\xa1") == "\ufffd(\ufffd");
    CHECK(utf8::utf8_sanitize_lossy("\0\xf0\x9f\x92\0"sv) == "\0\ufffd\0"sv);
}

void parity() {
    std::cout << "Dispatched backend "
              << (utf8::active_backend() == Backend::AVX2 ? "AVX2" : "Scalar") << '\n';
    // Every address modulo 32 and every short length, including partial tails.
    alignas(32) std::array<char, 32 + 256> data{};
    for (auto pattern : {"a"sv, "é"sv, "汉"sv, "🌐"sv, "aλ文🙂xyz"sv}) {
        for (unsigned offset = 0; offset < 32; ++offset) {
            char* p = data.data() + offset;
            for (unsigned i = 0; i < 256; ++i) p[i] = pattern[i % pattern.size()];
            for (unsigned n = 0; n <= 256; ++n) {
                const View s(p, n);
                compare(s, expected_result(s));
                if (n != 0) {
                    const auto at = (n * 29 + offset * 7) % n;
                    const char saved = p[at];
                    p[at] = static_cast<char>(0xff);
                    compare(s, expected_result(s));
                    p[at] = saved;
                }
            }
        }
    }

    // Every pair of bytes, straddling lanes and blocks as well as within them.
    for (const auto pos : {0u, 15u, 29u, 30u, 31u, 32u, 63u}) {
        data.fill('a');
        for (unsigned a = 0; a <= 255; ++a) {
            data[pos] = static_cast<char>(a);
            data[pos + 2] = a >= 0xe0 ? static_cast<char>(0x80) : 'z';
            data[pos + 3] = a >= 0xf0 ? static_cast<char>(0x80) : 'z';
            for (unsigned b = 0; b <= 255; ++b) {
                data[pos + 1] = static_cast<char>(b);
                const View s(data.data(), 96);
                compare(s, expected_result(s));
            }
        }
    }
    // Right edge immediately touches the allocator red zone in ASan builds.
    for (unsigned n = 1; n <= 160; ++n) {
        const auto bytes = std::make_unique<char[]>(n);
        std::fill_n(bytes.get(), n, 'a');
        const View s(bytes.get(), n);
        compare(s, {true, npos});
        std::size_t count = 0;
        utf8::for_each_codepoint(s, [&](char32_t) { ++count; });
        CHECK(count == n);
        for (unsigned cut = 1; cut <= std::min(n, 3u); ++cut) {
            std::copy_n("\xf0\x90\x80", cut, bytes.get() + n - cut);
            compare(s, {false, n - cut});
        }
    }
}

constexpr bool inverse_is_exact() {
    for (int i = 0; i < 256; ++i) {
        const auto b = static_cast<unsigned>(i);
        const auto cp = utf8::byte_to_unicode[b];
        const auto expected = b < 33 ? 256 + b
                            : b >= 127 && b <= 160 ? 289 + b - 127
                            : b == 173 ? 323 : b;
        if (cp != expected || utf8::unicode_to_byte[cp] != i) return false;
    }
    return true;
}
static_assert(utf8::byte_to_unicode.size() == 256 && utf8::unicode_to_byte.size() == 256);
static_assert(inverse_is_exact());

void mapping() {
    std::array<bool, 324> seen{};
    std::string encoded;
    for (const auto cp : utf8::byte_to_unicode) {
        CHECK(cp < seen.size() && !seen[cp]);
        seen[cp] = true;
        char buffer[4];
        const auto n = utf8::encode_utf8(cp, buffer);
        CHECK(n == 1 || n == 2);
        encoded.append(buffer, n);
    }
    for (unsigned cp = 0; cp < seen.size(); ++cp)
        CHECK((utf8::unicode_to_byte[cp] != -1) == seen[cp]);
    CHECK(utf8::unicode_to_byte[324] == -1);
    CHECK(utf8::unicode_to_byte[0x10ffff] == -1);
    CHECK(utf8::unicode_to_byte[0xffffffffu] == -1);
    compare(encoded, {true, npos});
    int next = 0;
    utf8::for_each_codepoint(encoded, [&](char32_t cp) {
        CHECK(utf8::unicode_to_byte[cp] == next);
        ++next;
    });
    CHECK(next == 256);
}

void reconstruct(View text) {
    std::size_t pos = 0;
    utf8::pretokenize_scan(text, [&](View part) {
        CHECK(!part.empty() && part.data() == text.data() + pos);
        CHECK(part == text.substr(pos, part.size()));
        pos += part.size();
    });
    CHECK(pos == text.size());
}

void expect_tokens(View text, std::initializer_list<std::pair<TokenKind, View>> expected) {
    auto it = expected.begin();
    std::string joined;
    utf8::pretokenize_scan(text, [&](TokenKind kind, View part) {
        CHECK(it != expected.end());
        CHECK(kind == it->first && part == it->second);
        joined += part;
        ++it;
    });
    CHECK(it == expected.end() && joined == text);
    reconstruct(text);
}

void tokens() {
    using enum TokenKind;
    expect_tokens({}, {});
    expect_tokens("We're 123_45...\t\n你好、カナ한글！🙂🙂",
                  {{Word, "We"}, {Contraction, "'re"}, {Whitespace, " "}, {Digits, "123"},
                   {Punctuation, "_"}, {Digits, "45"}, {Punctuation, "..."},
                   {Whitespace, "\t\n"}, {CJK, "你好"}, {Punctuation, "、"},
                   {CJK, "カナ한글"}, {Punctuation, "！"}, {Other, "🙂🙂"}});
    expect_tokens("CAN'T I’m he'd've she'll Bob's",
                  {{Word, "CAN"}, {Contraction, "'T"}, {Whitespace, " "}, {Word, "I"},
                   {Contraction, "’m"}, {Whitespace, " "}, {Word, "he"}, {Contraction, "'d"},
                   {Contraction, "'ve"}, {Whitespace, " "}, {Word, "she"}, {Contraction, "'ll"},
                   {Whitespace, " "}, {Word, "Bob"}, {Contraction, "'s"}});
    expect_tokens("'test'!?'r", {{Punctuation, "'"}, {Word, "test"},
                                {Punctuation, "'!?'"}, {Word, "r"}});
    expect_tokens("a\0\x80\xf0\x90"sv, {{Word, "a"}, {Other, "\0\x80\xf0\x90"sv}});
    expect_tokens("𠀀語。！😀é—", {{CJK, "𠀀語"}, {Punctuation, "。！"}, {Other, "😀é"},
                                 {Punctuation, "—"}});
    constexpr auto spaces = "\t\n\v\f\r \u0085\u00a0\u1680\u2000\u2001\u2002\u2003"
                            "\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029"
                            "\u202f\u205f\u3000"sv;
    expect_tokens(spaces, {{Whitespace, spaces}});
    std::string bytes;
    for (int b = 0; b < 256; ++b) bytes += static_cast<char>(b);
    reconstruct(bytes);
}

void check_fuzz_case(View s) {
    std::string clean;
    clean.reserve(3 * s.size());
    std::size_t error = npos;
    for (std::size_t i = 0; i < s.size();) {
        const auto expected = reference(s.substr(i));
        const auto actual = utf8::decode_utf8(s.substr(i));
        CHECK(expected.valid == actual.valid && expected.width == actual.width
              && expected.codepoint == actual.codepoint);
        if (!expected.valid && error == npos) error = i;
        clean.append(expected.valid ? s.substr(i, expected.width) : replacement);
        i += expected.width;
    }
    compare(s, {error == npos, error});
    CHECK(utf8::utf8_sanitize_lossy(s) == clean);
    compare(clean, {true, npos});
    std::size_t pos = 0;
    utf8::for_each_codepoint(clean, [&](char32_t cp) {
        char bytes[4];
        const auto n = utf8::encode_utf8(cp, bytes);
        CHECK(n && View(bytes, n) == View(clean).substr(pos, n));
        pos += n;
    });
    CHECK(pos == clean.size());
    reconstruct(s);
}

void fuzz() {
    std::mt19937 rng(0x55465438u);
    constexpr auto seed = "I'm testing 42! '世界' αβ東京 🙂\t\r\n\0"sv;
    std::string storage;
    for (unsigned trial = 0; trial < 20'000; ++trial) {
        const auto offset = rng() % 32;
        const auto length = rng() % 513;
        storage.assign(offset, ' ');
        const auto end = offset + length;
        if (trial % 4 == 0) {
            while (storage.size() < end) storage += static_cast<char>(rng() & 255);
        } else {
            while (storage.size() < end) {
                if (trial % 4 == 1) {
                    storage.append(seed);
                } else {
                    char bytes[4];
                    constexpr unsigned limits[]{128, 2048, 65536, 0x110000};
                    const auto limit = limits[rng() % 4];
                    const auto cp = static_cast<char32_t>(rng() % limit);
                    const auto n = utf8::encode_utf8(cp, bytes);
                    if (n) storage.append(bytes, n);
                }
            }
            storage.resize(end);
            if (length != 0 && trial % 4 != 3) {
                const auto flips = 1 + rng() % 5;
                for (unsigned i = 0; i < flips; ++i) {
                    auto& b = storage[offset + rng() % length];
                    b = static_cast<char>(static_cast<unsigned char>(b) ^ (1u << (rng() % 8)));
                }
            }
        }
        check_fuzz_case(View(storage).substr(offset));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const View suite(argv[1]);
    const auto start = std::chrono::steady_clock::now();
    if (suite == "conformance") conformance();
    else if (suite == "parity") parity();
    else if (suite == "mapping") mapping();
    else if (suite == "tokens") tokens();
    else if (suite == "fuzz") fuzz();
    else return 2;
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << suite << " passed in " << elapsed.count() << " s\n";
}
