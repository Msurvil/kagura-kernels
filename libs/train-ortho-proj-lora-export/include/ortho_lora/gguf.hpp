#pragma once

#include "ortho_lora/lora.hpp"

#include <filesystem>
#include <optional>

namespace ortho_lora {

struct ExportOptions {
    // Empty preserves the individual tensor precisions on imported adapters.
    std::optional<Precision> precision;
    std::uint32_t alignment = 32;
};

struct TensorError {
    std::string name;
    Precision precision;
    std::size_t elements;
    std::size_t changed;
    double max_abs;
    double rmse;
};

struct ExportReport {
    std::size_t bytes;
    std::vector<TensorError> tensors;
};

struct EncodedAdapter {
    std::vector<std::byte> bytes;
    ExportReport report;
};

EncodedAdapter encode_gguf(const Adapter& adapter, ExportOptions options = {});
Adapter decode_gguf(std::span<const std::byte> bytes);

ExportReport write_gguf(const std::filesystem::path& path, const Adapter& adapter,
                        ExportOptions options = {});
Adapter read_gguf(const std::filesystem::path& path);

} // namespace ortho_lora
