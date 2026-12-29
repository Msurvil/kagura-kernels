#pragma once

#include <cstdint>
#include <iosfwd>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <utility>
#include <vector>

namespace base_extractor::detail {

// Preserve arbitrary JSON numbers verbatim in index metadata. Only unsigned
// integers are accepted for sizes, dimensions, and offsets.
class Json {
public:
    using Object = std::map<std::string, Json, std::less<>>;
    using Array = std::vector<Json>;
    struct Number { std::string text; };

    Json() = default;
    Json(std::nullptr_t) : value_(nullptr) {}
    Json(bool b) : value_(b) {}
    Json(std::uint64_t n) : value_(Number{std::to_string(n)}) {}
    Json(Number n) : value_(std::move(n)) {}
    Json(const char* s) : value_(std::string(s)) {}
    Json(std::string s) : value_(std::move(s)) {}
    Json(Array a) : value_(std::move(a)) {}
    Json(Object o) : value_(std::move(o)) {}

    const Object& object() const;
    Object& object();
    const Array& array() const;
    const std::string& str() const;
    std::uint64_t u64() const;
    bool boolean() const;
    const Json& at(std::string_view key) const;
    Json& operator[](const std::string& key) { return object()[key]; }

    std::string dump() const;
    static Json parse(std::istream& input, std::uint64_t length);

private:
    std::variant<Object, Array, std::string, Number, bool, std::nullptr_t> value_;
    void append(std::string& out) const;
};
} // namespace base_extractor::detail
