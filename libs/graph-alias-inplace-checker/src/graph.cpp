#include <graph_alias/graph.hpp>

#include <bit>
#include <stdexcept>

namespace graph_alias {

View Graph::add_buffer(std::uint64_t bytes, std::uint64_t alignment, Storage kind) {
    if (!std::has_single_bit(alignment)) {
        throw std::invalid_argument("alignment must be a power of two");
    }
    if (kind != Storage::temporary && kind != Storage::pinned && kind != Storage::read_only) {
        throw std::invalid_argument("unknown storage kind");
    }
    const View result{views_.size()};
    buffers_.push_back({bytes, alignment, kind});
    try {
        views_.push_back({buffers_.size() - 1, 0, bytes});
    } catch (...) {
        buffers_.pop_back();
        throw;
    }
    return result;
}

View Graph::slice(View parent, std::uint64_t offset, std::uint64_t bytes) {
    const Region base = region(parent);
    if (offset > base.bytes || bytes > base.bytes - offset) {
        throw std::out_of_range("slice exceeds parent");
    }
    const View result{views_.size()};
    views_.push_back({base.storage, base.offset + offset, bytes});
    return result;
}

Region Graph::region(View view) const {
    return views_.at(view.index);
}

bool Graph::overlaps(View a, View b) const {
    const Region x = region(a);
    const Region y = region(b);
    return x.storage == y.storage && x.bytes != 0 && y.bytes != 0 &&
           x.offset < y.offset + y.bytes && y.offset < x.offset + x.bytes;
}

std::span<const Access> Graph::accesses(Op op) const {
    return ops_.at(op.index).accesses;
}

Op Graph::add_op(std::span<const Access> accesses, std::span<const Reuse> allowed) {
    for (const auto& [view, mode] : accesses) {
        const Region r = region(view);
        if (mode != Mode::read && mode != Mode::write && mode != Mode::read_write) {
            throw std::invalid_argument("unknown access mode");
        }
        if (mode != Mode::read && buffers_[r.storage].kind == Storage::read_only) {
            throw std::invalid_argument("write to read-only storage");
        }
    }
    for (const auto& [input, output] : allowed) {
        if (input >= accesses.size() || output >= accesses.size()) {
            throw std::out_of_range("reuse slot out of range");
        }
        if (accesses[input].mode != Mode::read || accesses[output].mode != Mode::write) {
            throw std::invalid_argument("reuse requires a read and a write");
        }
    }
    const Op result{ops_.size()};
    ops_.push_back({{accesses.begin(), accesses.end()}, {allowed.begin(), allowed.end()}});
    return result;
}

void Graph::observe(View view) {
    (void)region(view);
    observed_.push_back(view);
}

} // namespace graph_alias
