#pragma once

#include "mxr/repacker.hpp"

namespace mxr::detail {

void check_gap(const Source& input, const Header& h);
void check_padding(Bytes rows, const Header& h);
void check_crc(std::uint32_t crc, const Header& h);

using Copy = void (*)(std::byte*, const std::byte*, std::size_t) noexcept;
Copy select_copy(bool allow_avx2) noexcept;

void check_paths(const std::filesystem::path& other, const std::filesystem::path& output);

class StagedFile final : public Source, public Sink {
public:
    explicit StagedFile(const std::filesystem::path& destination, bool resume = false);
    ~StagedFile() override;
    std::uint64_t size() const override;
    void read_at(std::uint64_t offset, Buffer bytes) const override;
    void write_at(std::uint64_t offset, Bytes bytes) override;
    void resize(std::uint64_t bytes) override;
    void prepare();
    void publish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mxr::detail
