#include "kvextend/prefix.hpp"
#include "little_endian.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace kvextend {
namespace {

void feed_tokens(Sha256& stream, std::span<const Token> tokens) {
    if constexpr (std::endian::native == std::endian::little &&
                  std::same_as<Byte, unsigned char>) {
        stream.update({reinterpret_cast<const Byte*>(tokens.data()), tokens.size_bytes()});
    } else {
        for (Token token : tokens) {
            stream.update(detail::little_endian(token));
        }
    }
}

// Reserve all three arrays before modifying the history. Leave room for
// subsequent short turns without growing the arrays on every append.
template<class T>
void ensure_capacity(std::vector<T>& values, std::size_t required) {
    if (values.capacity() < required) {
        const auto growth = std::min(values.capacity() / 2, values.max_size() - values.capacity());
        values.reserve(std::max(required, values.capacity() + growth));
    }
}

} // namespace

Prefix::Prefix(std::span<const Token> tokens, Layout layout) : layout_(layout) {
    if (layout.block_tokens == 0 || layout.checkpoint_blocks == 0) {
        throw std::invalid_argument("anchor dimensions must be positive");
    }
    append(tokens);
}

// Keep the streaming hash and the three arrays together, even when a
// moved-from object is reused or a copy fails during allocation.
Prefix::Prefix(Prefix&& other) noexcept : layout_(other.layout_) {
    swap(other);
}

Prefix& Prefix::operator=(Prefix other) noexcept {
    swap(other);
    return *this;
}

void Prefix::swap(Prefix& other) noexcept {
    std::swap(layout_, other.layout_);
    tokens_.swap(other.tokens_);
    hashes_.swap(other.hashes_);
    checkpoints_.swap(other.checkpoints_);
    std::swap(stream_, other.stream_);
}

void Prefix::append(std::span<const Token> suffix) {
    if (suffix.empty()) {
        return;
    }
    const auto old = tokens_.size();
    constexpr auto max_tokens = std::numeric_limits<std::uint64_t>::max() / 32;
    if (suffix.size() > tokens_.max_size() - old || suffix.size() > max_tokens - old) {
        throw std::length_error("token history too long");
    }
    const auto total = old + suffix.size();
    const std::size_t width = layout_.block_tokens;
    const std::size_t stride = layout_.checkpoint_blocks;
    const auto blocks = 1 + (total - 1) / width;

    ensure_capacity(tokens_, total);
    ensure_capacity(hashes_, blocks);
    ensure_capacity(checkpoints_, total / width / stride);
    tokens_.insert(tokens_.end(), suffix.begin(), suffix.end());

    // Recompute a previously partial fast hash. The SHA stream already
    // includes those tokens, so feed only the newly appended portion.
    hashes_.resize(old / width);
    for (auto block = old / width; block < blocks; ++block) {
        const auto start = block * width;
        const auto count = std::min(width, total - start);
        const auto part = tokens().subspan(start, count);
        hashes_.push_back(block_hash(part));
        feed_tokens(stream_, part.subspan(start < old ? old - start : 0));
        if (count == width && (block + 1) % stride == 0) {
            checkpoints_.push_back(stream_.digest());
        }
    }
}

Match Prefix::match(std::span<const Token> request) const noexcept {
    return compare(request, nullptr);
}

Match Prefix::match(const Prefix& request) const noexcept {
    return compare(request.tokens(), request.layout() == layout_ ? &request : nullptr);
}

Match Prefix::compare(std::span<const Token> request, const Prefix* index) const noexcept {
    const auto limit = std::min(tokens_.size(), request.size());
    const std::size_t width = layout_.block_tokens;
    const auto full = limit / width;
    std::size_t block = 0;

    if (index) {
        const auto groups = full / layout_.checkpoint_blocks;
        for (std::size_t i = 0; i < groups; ++i) {
            if (checkpoints_[i] != index->checkpoints_[i]) {
                break;
            }
            block += layout_.checkpoint_blocks;
        }
    }
    for (; block < full; ++block) {
        const auto hash = index ? index->hashes_[block]
                                : block_hash(request.subspan(block * width, width));
        if (hash != hashes_[block]) {
            break;
        }
    }

    // Equal hashes only propose a prefix. Confirm it byte-for-byte, then
    // locate the first unequal token (including inside a colliding block).
    auto k = block * width;
    if (k != 0 && std::memcmp(tokens_.data(), request.data(), k * sizeof(Token)) != 0) {
        k = 0;
    }
    while (k < limit && tokens_[k] == request[k]) {
        ++k;
    }

    ReuseKind kind;
    if (k == tokens_.size() && k == request.size()) {
        kind = ReuseKind::ExactHit;
    } else if (k == 0) {
        kind = ReuseKind::ColdMiss;
    } else if (k == tokens_.size()) {
        kind = ReuseKind::PureExtend;
    } else {
        kind = ReuseKind::MidEditFork;
    }
    const auto end = hashes_.size();
    return {kind, k, {k == tokens_.size() ? end : k / width, end}, request.subspan(k)};
}

Match Prefix::extend(std::span<const Token> request) {
    auto result = match(request);
    if (result.reused_tokens == tokens_.size()) {
        append(result.delta_tokens);
    } else {
        // Build before replacing the old history. The request may be a
        // slice of our own token storage, for instance during truncation.
        *this = Prefix(request, layout_);
    }
    result.delta_tokens = tokens().subspan(result.reused_tokens);
    return result;
}

} // namespace kvextend
