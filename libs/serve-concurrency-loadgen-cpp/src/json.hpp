#pragma once

#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace loadgen::json {

struct Value {
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value, std::less<>>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data;

    const Value* find(std::string_view key) const;
    const Value& at(std::string_view key) const;
    template<class T> const T& as() const { return std::get<T>(data); }
    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
};

Value parse(std::string_view input);
std::string quote(std::string_view text);

} // namespace loadgen::json
