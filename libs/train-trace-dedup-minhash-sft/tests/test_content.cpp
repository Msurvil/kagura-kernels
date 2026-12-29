#include "check.hpp"
#include "trace_dedup/content.hpp"

#include <array>
#include <string>

using namespace trace_dedup;
using namespace std::string_view_literals;

std::string hex(const Digest& digest) {
    constexpr auto digits = "0123456789abcdef";
    std::string result;
    for (auto byte : digest) {
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
}

int main() {
    CHECK(normalize(" \t\r\n // hi\n # hello\r /* x */") == "");
    CHECK(normalize("foo/**/bar \v=\f 123; // comment") == "foo bar = 123 ;");
    CHECK(normalize("i++ /* open") == "i ++");
    CHECK(normalize("i++") != normalize("i + +"));
    CHECK(normalize("a >= b && x!=y") == "a >= b && x != y");
    CHECK(normalize("#include <x> // note", Comments::slash) == "# include < x >");
    CHECK(normalize("n//2 # note", Comments::hash) == "n // 2");
    CHECK(normalize("x # tag // y", Comments::none) == "x # tag // y");
    CHECK(normalize("x\0y"sv) == "x \0 y"sv);
    CHECK(normalize("\xc3\xa9_t=42") == "\xc3\xa9_t = 42");
    const auto literals = R"code(s = "a\"  //  b" + '/*#*/' + `# keep` + """a "  b""")code"sv;
    CHECK(normalize(literals) == literals);
    CHECK(normalize("x='open // rest") == "x = 'open // rest");
    CHECK(normalize("foo bar") != normalize("foobar"));
    std::array<char, 128> buf{};
    const auto input = "/*a*/ a += 3;# abc\n return a;";
    const auto canonical = normalize_into(input, buf);
    CHECK(canonical == normalize(input));
    CHECK(normalize(canonical) == canonical);

    CHECK(hash64("") == 0xb55a8fa067537a73ULL);
    CHECK(hash64("abc") == 0x8edd1991b86e50c0ULL);
    CHECK(hash64("01234567\0\x80\xff"sv) == 0x3b38dc79a2a9699aULL);
    CHECK(hash64("abc", 1) != hash64("abc"));
    CHECK(hex(sha256("")) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(hex(sha256("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(hex(sha256(std::string(55, 'a'))) == "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    CHECK(hex(sha256(std::string(56, 'a'))) == "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    CHECK(hex(sha256(std::string(64, 'a'))) == "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
    CHECK(hex(sha256(std::string(1000000, 'a'))) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}
