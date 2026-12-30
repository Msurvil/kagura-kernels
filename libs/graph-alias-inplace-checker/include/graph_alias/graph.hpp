#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <vector>

namespace graph_alias {

// Handles are local to a graph. Slices and root buffers share the same namespace.
struct View {
    std::size_t index = (std::numeric_limits<std::size_t>::max)();
    bool operator==(const View&) const = default;
};

struct Op {
    std::size_t index = (std::numeric_limits<std::size_t>::max)();
    bool operator==(const Op&) const = default;
};

struct Region {
    std::size_t storage;
    std::uint64_t offset;
    std::uint64_t bytes;
    bool operator==(const Region&) const = default;
};

enum class Storage { temporary, pinned, read_only };
enum class Mode { read, write, read_write };

struct Access {
    View view;
    Mode mode;
};

// Indices into one operation's access list. The kernel guarantees exact reuse
// of this read slot by this write slot, including any internal dependencies.
struct Reuse {
    std::size_t input;
    std::size_t output;
    bool operator==(const Reuse&) const = default;
};

class Graph {
public:
    View add_buffer(std::uint64_t bytes, std::uint64_t alignment = 1,
                    Storage kind = Storage::temporary);
    View slice(View parent, std::uint64_t offset, std::uint64_t bytes);

    // Append in execution order. All reads of an op precede its writes.
    Op add_op(std::span<const Access> accesses, std::span<const Reuse> allowed = {});
    Op add_op(std::initializer_list<Access> accesses, std::initializer_list<Reuse> allowed = {}) {
        return add_op(std::span<const Access>(accesses), std::span<const Reuse>(allowed));
    }
    void observe(View view);  // Read the final contents after the last op.

    [[nodiscard]] Region region(View view) const;
    [[nodiscard]] bool overlaps(View a, View b) const;
    [[nodiscard]] std::span<const Access> accesses(Op op) const;
    [[nodiscard]] std::size_t op_count() const noexcept { return ops_.size(); }

private:
    friend class Verifier;
    struct Buffer {
        std::uint64_t bytes;
        std::uint64_t alignment;
        Storage kind;
    };
    struct Operation {
        std::vector<Access> accesses;
        std::vector<Reuse> allowed;
    };
    std::vector<Buffer> buffers_;
    std::vector<Region> views_;
    std::vector<Operation> ops_;
    std::vector<View> observed_;
};

} // namespace graph_alias
