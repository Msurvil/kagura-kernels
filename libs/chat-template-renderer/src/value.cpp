// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>

namespace chat_template {

Error::Error(ErrorCode code, std::size_t line, std::size_t column, std::string_view message)
    : std::runtime_error(std::to_string(line) + ":" + std::to_string(column) + ": " +
                         std::string(message)),
      code_(code), line_(line), column_(column) {}

Value::Value(const char* value) {
    if (value) data_ = std::make_shared<const std::string>(value);
}

Value::Value(std::string value) : data_(std::make_shared<const std::string>(std::move(value))) {}

Value::Value(Array value) {
    for (const auto& item : value) height_ = std::max(height_, 1 + item.height_);
    data_ = std::make_shared<const Array>(std::move(value));
}

Value::Value(Object value) {
    for (const auto& item : value) height_ = std::max(height_, 1 + item.second.height_);
    data_ = std::make_shared<const Object>(std::move(value));
}

} // namespace chat_template
