// SPDX-License-Identifier: MIT
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace chat_template {

namespace detail {
struct Program;
struct Access;
}

enum class ErrorCode {
    syntax_error, unsupported, type_error, value_error,
    source_limit, depth_limit, iteration_limit, output_limit, work_limit
};

class Error final : public std::runtime_error {
public:
    Error(ErrorCode code, std::size_t line, std::size_t column, std::string_view message);
    [[nodiscard]] ErrorCode code() const noexcept { return code_; }
    [[nodiscard]] std::size_t line() const noexcept { return line_; }
    [[nodiscard]] std::size_t column() const noexcept { return column_; }

private:
    ErrorCode code_;
    std::size_t line_, column_;
};

// Strings and containers are immutable and shared on copy.
class Value {
public:
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value, std::less<>>;

    Value() = default;
    Value(std::nullptr_t) noexcept {}
    Value(bool value) noexcept : data_(value) {}
    template<std::integral T> requires (!std::same_as<T, bool>)
    Value(T value) {
        if constexpr (std::numeric_limits<T>::digits > 63) {
            if (value > static_cast<T>((std::numeric_limits<std::int64_t>::max)()))
                throw std::out_of_range("integer exceeds int64 range");
        }
        data_ = static_cast<std::int64_t>(value);
    }
    Value(double value) noexcept : data_(value) {}
    Value(const char* value);
    Value(std::string_view value) : Value(std::string(value)) {}
    Value(std::string value);
    Value(Array value);
    Value(Object value);

    template<class T>
    [[nodiscard]] const T* get_if() const noexcept {
        if constexpr (std::same_as<T, std::string> || std::same_as<T, Array> ||
                      std::same_as<T, Object>) {
            auto p = std::get_if<std::shared_ptr<const T>>(&data_);
            return p ? p->get() : nullptr;
        } else {
            return std::get_if<T>(&data_);
        }
    }

private:
    friend struct detail::Access;
    struct Undefined {};
    struct Namespace { std::size_t index; };
    std::variant<std::monostate, bool, std::int64_t, double, std::shared_ptr<const std::string>,
                 std::shared_ptr<const Array>, std::shared_ptr<const Object>, Undefined,
                 Namespace> data_;
    std::size_t height_ = 1;
};

using Context = Value::Object;

struct Limits {
    std::size_t max_depth = 64;
    std::size_t max_iterations = 100'000;
    std::size_t max_output_bytes = 1'048'576;
    std::size_t max_work = 8'388'608;
};

class Template {
public:
    [[nodiscard]] static Template compile(std::string_view source);
    [[nodiscard]] std::string render(const Context& context = {}, Limits limits = {}) const;

private:
    explicit Template(std::shared_ptr<const detail::Program> program)
        : program_(std::move(program)) {}
    std::shared_ptr<const detail::Program> program_;
};

} // namespace chat_template
