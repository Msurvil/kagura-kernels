#pragma once

#include "streamcopy/copier.hpp"

#include <memory>
#include <stdexcept>

namespace streamcopy::detail {

inline constexpr std::size_t alignment = 4096;
inline constexpr std::size_t max_slots = 64;

struct Transfer {
    virtual ~Transfer() = default;
    virtual std::size_t read(std::span<std::byte> out) = 0;
    virtual std::size_t write(std::span<const std::byte> in) = 0;
    virtual bool checkpoint(std::uint64_t offset, const Digest& prefix) = 0;
};

template<class Input>
void read_fully(Input& file, std::span<std::byte> out) {
    while (!out.empty()) {
        const auto n = file.read(out);
        if (!n || n > out.size()) throw std::runtime_error("short or invalid read");
        out = out.subspan(n);
    }
}

template<class Output>
void write_fully(Output& file, std::span<const std::byte> in) {
    while (!in.empty()) {
        const auto n = file.write(in);
        if (!n || n > in.size()) throw std::runtime_error("short or invalid write");
        in = in.subspan(n);
    }
}

void validate(const Options& options);

class Pool {
public:
    explicit Pool(const Options& options);
    std::span<std::byte> buffer(std::size_t i) const noexcept;
    std::size_t count() const noexcept { return count_; }

private:
    struct Free {
        void operator()(std::byte* p) const noexcept;
    };
    std::size_t size_, count_, stride_;
    std::unique_ptr<std::byte, Free> memory_;
};

struct Outcome {
    Digest digest;
    std::uint64_t offset;
    bool paused;
};

Outcome pump(Transfer& io, Pool& pool, std::uint64_t total,
             std::uint64_t interval, Sha256 prefix);

} // namespace streamcopy::detail
