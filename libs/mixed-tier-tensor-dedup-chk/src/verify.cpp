#include "dedup_chk/verify.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace dedup_chk {
namespace {

std::optional<Mismatch> metadata(const Tensor& a, const Tensor& b) {
    if (a.shape != b.shape) {
        return Mismatch::shape;
    }
    if (a.dtype != b.dtype) {
        return Mismatch::dtype;
    }
    if (a.byte_length != b.byte_length) {
        return Mismatch::length;
    }
    return std::nullopt;
}

std::size_t chunk(std::uint64_t remaining) {
    return static_cast<std::size_t>(std::min<std::uint64_t>(remaining, Verifier::chunk_size));
}

} // namespace

Verifier::Verifier(std::size_t archive_capacity) : capacity_(archive_capacity) {
    heap_.reserve(capacity_);
    retained_.reserve(capacity_);
}

std::uint64_t Verifier::fast_hash(Archive& input, const Tensor& tensor) {
    Fast64 hash;
    for (std::uint64_t pos = 0; pos < tensor.byte_length;) {
        auto part = std::span(left_).first(chunk(tensor.byte_length - pos));
        input.read_at(tensor.offset + pos, part);
        hash.update(part);
        pos += part.size();
    }
    return hash.digest();
}

bool Verifier::equal_bytes(Archive& left, const Tensor& a, Archive& right,
                           const Tensor& b, Sha256::Digest* digest) {
    if (a.byte_length != b.byte_length) {
        return false;
    }
    Sha256 sha;
    for (std::uint64_t pos = 0; pos < a.byte_length;) {
        const auto n = chunk(a.byte_length - pos);
        left.read_at(a.offset + pos, std::span(left_).first(n));
        right.read_at(b.offset + pos, std::span(right_).first(n));
        if (std::memcmp(left_.data(), right_.data(), n) != 0) {
            return false;
        }
        if (digest) {
            sha.update(std::span(left_).first(n));
        }
        pos += n;
    }
    if (digest) {
        *digest = sha.digest();
    }
    return true;
}

const Verifier::Candidate* Verifier::find_match(std::span<Archive> archives, Candidate& current) {
    auto& input = archives[current.archive];
    for (auto& primary : retained_) {
        if (metadata(*primary.tensor, *current.tensor)) {
            continue;
        }
        // No filter pass for a singleton or a metadata-only mismatch.
        if (!current.hash) {
            current.hash = fast_hash(input, *current.tensor);
        }
        auto& source = archives[primary.archive];
        if (!primary.hash) {
            primary.hash = fast_hash(source, *primary.tensor);
        }
        if (*primary.hash != *current.hash) {
            continue;
        }
        // Compute the map digest during the first successful comparison.
        Sha256::Digest digest;
        if (!equal_bytes(source, *primary.tensor, input, *current.tensor,
                         primary.digest ? nullptr : &digest)) {
            continue;
        }
        if (!primary.digest) {
            primary.digest = digest;
        }
        return &primary;
    }
    return nullptr;
}

Stats Verifier::verify(std::span<Archive> archives, Sink& sink) {
    if (archives.size() < 2 || archives.size() > capacity_) {
        throw std::invalid_argument("expected two or more archives within verifier capacity");
    }
    // Merge indexes by (name, archive). Only the current name needs a set
    // of retained payloads, and they always arrive in primary-choice order.
    const auto later = [](const Cursor& a, const Cursor& b) {
        const int order = a.remaining.front().name.compare(b.remaining.front().name);
        return order == 0 ? a.archive > b.archive : order > 0;
    };
    Stats stats;
    heap_.clear();
    for (std::size_t i = 0; i < archives.size(); ++i) {
        const auto tensors = archives[i].tensors();
        if (!tensors.empty()) {
            heap_.push_back({i, tensors});
        }
        for (const auto& tensor : tensors) {
            if (tensor.byte_length > std::numeric_limits<std::uint64_t>::max() - stats.total_bytes) {
                throw std::overflow_error("total payload exceeds 64 bits");
            }
            stats.total_bytes += tensor.byte_length;
        }
    }
    std::make_heap(heap_.begin(), heap_.end(), later);

    while (!heap_.empty()) {
        const std::string_view name = heap_.front().remaining.front().name;
        const Tensor* baseline = heap_.front().archive == 0
                               ? &heap_.front().remaining.front() : nullptr;
        std::size_t next_archive = 0;
        retained_.clear();
        const auto missing_until = [&](std::size_t limit) {
            if (baseline) {
                while (next_archive < limit) {
                    sink.different({name, next_archive++, Mismatch::missing});
                    ++stats.differences;
                }
            }
        };
        do {
            std::pop_heap(heap_.begin(), heap_.end(), later);
            auto& cursor = heap_.back();
            const auto id = cursor.archive;
            const auto& tensor = cursor.remaining.front();
            cursor.remaining = cursor.remaining.subspan(1);
            if (cursor.remaining.empty()) {
                heap_.pop_back();
            } else {
                std::push_heap(heap_.begin(), heap_.end(), later);
            }
            missing_until(id);
            next_archive = id + 1;
            Candidate current{id, &tensor, {}, {}};
            const Candidate* match = find_match(archives, current);
            if (match) {
                sink.shared({name, {id, tensor.offset}, {match->archive, match->tensor->offset},
                             tensor.byte_length, *match->hash, *match->digest});
                ++stats.shared_tensors;
                stats.duplicate_bytes += tensor.byte_length;
            } else {
                retained_.push_back(current);
                ++stats.unique_tensors;
            }
            if (id != 0 && (!match || match->archive != 0)) {
                const auto reason = baseline ? metadata(*baseline, tensor).value_or(Mismatch::bytes)
                                             : Mismatch::extra;
                sink.different({name, id, reason});
                ++stats.differences;
            }
        } while (!heap_.empty() && heap_.front().remaining.front().name == name);
        missing_until(archives.size());
    }
    return stats;
}

} // namespace dedup_chk
