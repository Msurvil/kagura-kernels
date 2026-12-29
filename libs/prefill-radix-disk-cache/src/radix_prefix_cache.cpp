#include <prefill/radix_prefix_cache.hpp>

#include "slab.hpp"

#include <algorithm>
#include <cassert>
#include <list>
#include <unordered_map>
#include <utility>

namespace prefill {

struct RadixPrefixCache::Node {
    Node() = default;
    Node(Node* up, Tokens label, Residency tier)
        : parent(up), edge(label.begin(), label.end()), state(tier) {}

    Node* parent = nullptr;
    std::vector<Token> edge;
    Residency state = Residency::Evicted;
    std::vector<std::byte> ram;
    std::vector<detail::Slot> disk;
    std::unordered_map<Token, Node*> children;
    std::size_t ram_children = 0;
    std::size_t refs = 0;
    std::list<Node>::iterator position;
};

struct RadixPrefixCache::Impl {
    explicit Impl(const CacheConfig& config)
        : ram_limit(config.ram_budget), disk_limit(config.disk_budget),
          width(config.page_bytes), slab(config) {}

    const std::size_t ram_limit, disk_limit, width;
    detail::Slab slab;
    Node root;
    // Lists own nodes, so both pruning and destruction are iterative.
    std::list<Node> ram, disk;
    CacheStats usage;

    std::list<Node>& tier(Residency state) noexcept {
        return state == Residency::InRam ? ram : disk;
    }

    struct Cursor {
        Match counts;
        Node* last;
        std::size_t used;
    };

    template<class Visit>
    Cursor walk(Tokens tokens, bool touch, Visit visit) {
        Cursor result{{}, &root, 0};
        while (!tokens.empty()) {
            const auto found = result.last->children.find(tokens.front());
            if (found == result.last->children.end()) break;
            Node* node = found->second;
            const auto length = std::min(tokens.size(), node->edge.size());
            std::size_t used = 1;
            while (used < length && tokens[used] == node->edge[used]) ++used;
            if (touch) {
                auto& lru = tier(node->state);
                lru.splice(lru.end(), lru, node->position);
            }
            visit(*node, used);
            auto& hits = node->state == Residency::InRam ? result.counts.ram_hit_tokens
                                                        : result.counts.disk_hit_tokens;
            hits += used;
            result.last = node;
            result.used = used;
            tokens = tokens.subspan(used);
            if (used != node->edge.size()) break;
        }
        result.counts.miss_tokens = tokens.size();
        return result;
    }

    Cursor find(Tokens tokens, bool touch = true) noexcept {
        return walk(tokens, touch, [](const Node&, std::size_t) {});
    }

    // Keep the original object as the suffix. Every outstanding pin ending
    // there will then walk through the new prefix when it is released.
    Node* split(Node& node, std::size_t at) {
        assert(at && at < node.edge.size());
        auto& lru = tier(node.state);
        auto pos = lru.emplace(node.position, node.parent, Tokens(node.edge).first(at), node.state);
        Node& prefix = *pos;
        prefix.position = pos;
        prefix.refs = node.refs;
        try {
            // Rebuild both sides. Repeated one-page splits must not leave
            // every suffix holding a vector with the original edge capacity.
            const auto tail = Tokens(node.edge).subspan(at);
            std::vector<Token> suffix(tail.begin(), tail.end());
            prefix.children.emplace(node.edge[at], &node);
            prefix.ram_children = node.state == Residency::InRam;
            auto cut = []<class T>(std::vector<T>& whole, std::vector<T>& first, std::size_t n) {
                const auto middle = whole.begin() + static_cast<std::ptrdiff_t>(n);
                first.assign(whole.begin(), middle);
                std::vector<T>(middle, whole.end()).swap(whole);
            };
            if (node.state == Residency::InRam) cut(node.ram, prefix.ram, at * width);
            else cut(node.disk, prefix.disk, at);
            node.edge.swap(suffix);
        } catch (...) {
            lru.erase(pos);
            throw;
        }
        node.parent->children.at(prefix.edge.front()) = &prefix;
        node.parent = &prefix;
        return &prefix;
    }

    Node* boundary(const Cursor& cursor) {
        if (cursor.used < cursor.last->edge.size()) return split(*cursor.last, cursor.used);
        return cursor.last;
    }

    Node* append(Node* parent, Tokens label, std::span<const std::byte> bytes, Residency state) {
        auto& lru = tier(state);
        auto pos = lru.emplace(lru.end(), parent, label, state);
        Node& node = *pos;
        node.position = pos;
        try {
            if (state == Residency::InRam) node.ram.assign(bytes.begin(), bytes.end());
            else node.disk = slab.store(bytes);
            if (!parent->children.emplace(label.front(), &node).second)
                throw std::logic_error("duplicate radix edge");
        } catch (...) {
            slab.release(node.disk);
            lru.erase(pos);
            throw;
        }
        if (state == Residency::InRam) {
            ++parent->ram_children;
            usage.ram_pages += label.size();
        } else {
            usage.disk_pages += label.size();
        }
        return &node;
    }

    void reference(Node* end, bool acquire) noexcept {
        for (auto* n = end; n != &root; n = n->parent) {
            auto& pages = n->state == Residency::InRam ? usage.pinned_ram_pages
                                                       : usage.pinned_disk_pages;
            if (acquire) {
                if (n->refs++ == 0) pages += n->edge.size();
            } else if (--n->refs == 0) {
                pages -= n->edge.size();
            }
        }
    }

    // Protect the hit path while making space for an extension or promotion.
    struct Guard {
        Impl& cache;
        Node* end;
        Guard(Impl& owner, Node* node) : cache(owner), end(node) { cache.reference(end, true); }
        ~Guard() { cache.reference(end, false); }
    };

    // The leaves of the RAM subtree may have disk children. Moving such a
    // frontier toward the root keeps every match a RAM run then a disk run.
    Node& oldest(Residency state) noexcept {
        auto& lru = tier(state);
        auto it = std::find_if(lru.begin(), lru.end(), [state](const Node& node) {
            return !node.refs && (state == Residency::InRam ? node.ram_children == 0
                                                           : node.children.empty());
        });
        assert(it != lru.end());
        return *it;
    }

    void remove_leaf(Node& node) noexcept {
        assert(!node.refs && node.children.empty());
        const auto count = node.edge.size();
        if (node.state == Residency::InRam) {
            usage.ram_pages -= count;
            --node.parent->ram_children;
        } else {
            usage.disk_pages -= count;
            slab.release(node.disk);
        }
        usage.evicted_pages += count;
        node.parent->children.erase(node.edge.front());
        auto& lru = tier(node.state);
        node.state = Residency::Evicted;
        lru.erase(node.position);
    }

    void make_disk_room(std::size_t pages) noexcept {
        assert(pages <= disk_limit - usage.pinned_disk_pages);
        while (pages > disk_limit - usage.disk_pages) {
            auto& node = oldest(Residency::OnDisk);
            const auto need = pages - (disk_limit - usage.disk_pages);
            if (need >= node.edge.size()) {
                remove_leaf(node);
            } else {
                const auto keep = node.edge.size() - need;
                slab.release(std::span(node.disk).subspan(keep));
                node.edge.resize(keep);
                node.disk.resize(keep);
                usage.disk_pages -= need;
                usage.evicted_pages += need;
            }
        }
    }

    void demote(Node& node, std::size_t count) {
        assert(!node.refs && !node.ram_children && count <= node.edge.size());
        const auto spill = std::min(count, disk_limit - usage.pinned_disk_pages);
        make_disk_room(spill);
        if (count < node.edge.size()) split(node, node.edge.size() - count);
        if (!spill) {
            remove_leaf(node);
            return;
        }
        // If spill < count, all unpinned disk descendants have been evicted.
        assert(spill == count || node.children.empty());
        node.disk = slab.store(std::span(node.ram).first(spill * width));
        std::vector<std::byte>().swap(node.ram);
        node.edge.resize(spill);
        --node.parent->ram_children;
        node.state = Residency::OnDisk;
        disk.splice(disk.end(), ram, node.position);
        usage.ram_pages -= count;
        usage.disk_pages += spill;
        usage.demoted_pages += spill;
        usage.evicted_pages += count - spill;
    }

    void trim_ram(std::size_t target) {
        while (usage.ram_pages > target) {
            auto& node = oldest(Residency::InRam);
            demote(node, std::min(node.edge.size(), usage.ram_pages - target));
        }
    }

    std::size_t insert(Tokens tokens, std::span<const std::byte> pages) {
        if (pages.size() % width || pages.size() / width != tokens.size())
            throw std::invalid_argument("expected one page per token");
        auto cursor = find(tokens);
        auto hits = cursor.counts.hits();
        if (hits == tokens.size()) return hits;
        Node* parent = boundary(cursor);
        Guard guard(*this, parent);
        // An extension of a disk path must also be on disk. If that would
        // truncate the admission, bring its ancestors back to RAM first.
        if (parent->state == Residency::OnDisk &&
            tokens.size() - hits > disk_limit - usage.pinned_disk_pages &&
            usage.pinned_ram_pages < ram_limit) {
            promote(tokens.first(hits));
        }
        if (parent->state != Residency::OnDisk) {
            auto count = std::min(tokens.size() - hits, ram_limit - usage.pinned_ram_pages);
            if (count) {
                trim_ram(ram_limit - count);
                parent = append(parent, tokens.subspan(hits, count),
                                pages.subspan(hits * width, count * width), Residency::InRam);
                hits += count;
            }
        }
        auto count = std::min(tokens.size() - hits, disk_limit - usage.pinned_disk_pages);
        if (count) {
            make_disk_room(count);
            append(parent, tokens.subspan(hits, count),
                   pages.subspan(hits * width, count * width), Residency::OnDisk);
            hits += count;
        }
        return hits;
    }

    // Coalesce adjacent slots even across a radix edge boundary. The callback
    // sees extents in token order, which need not be increasing file order.
    template<class Emit>
    Match scan(Tokens tokens, Emit emit, std::span<std::byte> ram_output = {}) {
        DiskExtent run{};
        auto cursor = walk(tokens, true, [&](const Node& node, std::size_t used) {
            if (node.state == Residency::InRam) {
                if (!ram_output.empty()) {
                    std::copy_n(node.ram.begin(), used * width, ram_output.begin());
                    ram_output = ram_output.subspan(used * width);
                }
                return;
            }
            for (const auto slot : std::span(node.disk).first(used)) {
                const auto offset = slab.offset(slot);
                if (run.byte_len && offset != run.file_offset + run.byte_len) {
                    emit(run);
                    run = {};
                }
                if (!run.byte_len) run.file_offset = offset;
                run.byte_len += width;
            }
        });
        if (run.byte_len) emit(run);
        return cursor.counts;
    }

    Match restore(Tokens tokens, const RestorePlan* plan, std::span<std::byte> output) {
        Match counts;
        if (plan) {
            std::size_t index = 0;
            counts = scan(tokens, [&](DiskExtent extent) {
                if (index == plan->disk_read_extents.size() ||
                    extent != plan->disk_read_extents[index++])
                    throw std::invalid_argument("stale disk read extents");
            });
            if (counts != static_cast<const Match&>(*plan) || index != plan->disk_read_extents.size())
                throw std::invalid_argument("stale restore plan");
        } else {
            counts = find(tokens, false).counts;
        }
        if (output.size() / width < counts.hits())
            throw std::invalid_argument("restore buffer too short");
        auto dest = output.subspan(counts.ram_hit_tokens * width);
        scan(tokens, [&](DiskExtent extent) {
            slab.read(extent, dest.first(extent.byte_len));
            dest = dest.subspan(extent.byte_len);
        }, output.first(counts.ram_hit_tokens * width));
        return counts;
    }

    std::size_t promote(Tokens tokens) {
        const auto hit = find(tokens);
        const auto in_ram = hit.counts.ram_hit_tokens;
        if (!hit.counts.disk_hit_tokens) return in_ram;
        Guard guard(*this, hit.last);
        const auto count = std::min(hit.counts.disk_hit_tokens, ram_limit - usage.pinned_ram_pages);
        if (!count) return in_ram;

        auto* end = boundary(find(tokens.first(in_ram + count), false));
        // Stage and verify the entire move before releasing any source slots.
        struct Pending {
            Node* node;
            std::vector<std::byte> bytes;
        };
        std::vector<Pending> moves;
        for (Node* n = end; n->state == Residency::OnDisk; n = n->parent) {
            auto& move = moves.emplace_back(Pending{n, std::vector<std::byte>(n->edge.size() * width)});
            for (std::size_t i = 0; i < n->disk.size();) {
                auto next = i + 1;
                while (next < n->disk.size() && n->disk[next] == n->disk[next - 1] + 1) ++next;
                const auto bytes = (next - i) * width;
                slab.read({slab.offset(n->disk[i]), bytes}, std::span(move.bytes).subspan(i * width, bytes));
                i = next;
            }
        }
        for (auto it = moves.rbegin(); it != moves.rend(); ++it) {
            Node& n = *it->node;
            slab.release(n.disk);
            std::vector<detail::Slot>().swap(n.disk);
            n.ram = std::move(it->bytes);
            n.state = Residency::InRam;
            ++n.parent->ram_children;
            ram.splice(ram.end(), disk, n.position);
        }
        usage.ram_pages += count;
        usage.pinned_ram_pages += count;
        usage.disk_pages -= count;
        usage.pinned_disk_pages -= count;
        usage.promoted_pages += count;
        // Reuse the just-vacated slots when both tiers are full.
        try {
            trim_ram(ram_limit);
        } catch (...) {
            // A failed write cannot strand a promoted pin or leave an overfull
            // cache. Discard unpinned leaves without allocating or doing I/O.
            while (usage.ram_pages > ram_limit) {
                auto* n = &oldest(Residency::InRam);
                while (!n->children.empty()) n = n->children.begin()->second;
                remove_leaf(*n);
            }
            throw;
        }
        return in_ram + count;
    }

    bool valid() const {
        if (usage.ram_pages > ram_limit || usage.disk_pages > disk_limit ||
            !slab.valid(usage.disk_pages)) return false;
        std::vector<bool> seen(slab.high_water());
        CacheStats tally;
        auto links_valid = [](const Node& parent) {
            std::size_t ram_count = 0;
            std::size_t child_refs = 0;
            for (auto [key, child] : parent.children) {
                if (child->parent != &parent || child->edge.empty() || key != child->edge.front())
                    return false;
                ram_count += child->state == Residency::InRam;
                child_refs += child->refs;
            }
            return ram_count == parent.ram_children && (!parent.parent || child_refs <= parent.refs);
        };
        if (!links_valid(root)) return false;
        auto valid_node = [&](const Node& node, Residency state) {
            if (node.state != state || !node.parent || node.edge.empty() ||
                &*node.position != &node || !links_valid(node)) return false;
            auto found = node.parent->children.find(node.edge.front());
            if (found == node.parent->children.end() || found->second != &node) return false;
            const auto size = node.edge.size();
            if (state == Residency::InRam) {
                if (node.ram.size() != size * width || !node.disk.empty()) return false;
                tally.ram_pages += size;
                if (node.refs) tally.pinned_ram_pages += size;
            } else {
                if (!node.ram.empty() || node.disk.size() != size || node.ram_children) return false;
                for (auto id : node.disk) {
                    if (!slab.occupied(id) || seen[id]) return false;
                    seen[id] = true;
                }
                tally.disk_pages += size;
                if (node.refs) tally.pinned_disk_pages += size;
            }
            return true;
        };
        for (const auto& n : ram) if (!valid_node(n, Residency::InRam)) return false;
        for (const auto& n : disk) if (!valid_node(n, Residency::OnDisk)) return false;
        return tally.ram_pages == usage.ram_pages && tally.disk_pages == usage.disk_pages &&
               tally.pinned_ram_pages == usage.pinned_ram_pages &&
               tally.pinned_disk_pages == usage.pinned_disk_pages;
    }
};

RadixPrefixCache::RadixPrefixCache(CacheConfig config) : impl_(std::make_shared<Impl>(config)) {}

RadixPrefixCache::Pin::Pin(std::shared_ptr<Impl> owner, Node* end, std::size_t length) noexcept
    : owner_(std::move(owner)), end_(end), length_(length) {
    owner_->reference(end_, true);
}

RadixPrefixCache::Pin::Pin(Pin&& other) noexcept
    : owner_(std::move(other.owner_)), end_(std::exchange(other.end_, nullptr)),
      length_(std::exchange(other.length_, 0)) {}

RadixPrefixCache::Pin& RadixPrefixCache::Pin::operator=(Pin&& other) noexcept {
    if (this != &other) {
        reset();
        owner_ = std::move(other.owner_);
        end_ = std::exchange(other.end_, nullptr);
        length_ = std::exchange(other.length_, 0);
    }
    return *this;
}

RadixPrefixCache::Pin::~Pin() { reset(); }

void RadixPrefixCache::Pin::reset() noexcept {
    if (owner_) owner_->reference(end_, false);
    end_ = nullptr;
    length_ = 0;
    owner_.reset();
}

RadixPrefixCache::Pin RadixPrefixCache::pin(Tokens tokens) {
    auto cursor = impl_->find(tokens);
    if (!cursor.counts.hits()) return {};
    return Pin(impl_, impl_->boundary(cursor), cursor.counts.hits());
}

std::size_t RadixPrefixCache::insert(Tokens tokens, std::span<const std::byte> pages) {
    return impl_->insert(tokens, pages);
}

std::size_t RadixPrefixCache::insert(Tokens tokens) {
    if (impl_->width != sizeof(Token)) throw std::invalid_argument("explicit pages required");
    return insert(tokens, std::as_bytes(tokens));
}

Match RadixPrefixCache::match(Tokens tokens) noexcept { return impl_->find(tokens).counts; }

RestorePlan RadixPrefixCache::match_and_plan_restore(Tokens tokens) {
    RestorePlan plan;
    match_and_plan_restore(tokens, plan);
    return plan;
}

void RadixPrefixCache::match_and_plan_restore(Tokens tokens, RestorePlan& plan) {
    plan.disk_read_extents.clear();
    static_cast<Match&>(plan) = impl_->scan(tokens, [&](DiskExtent extent) {
        plan.disk_read_extents.push_back(extent);
    });
}

Match RadixPrefixCache::restore(Tokens tokens, std::span<std::byte> output) {
    return impl_->restore(tokens, nullptr, output);
}

Match RadixPrefixCache::restore(Tokens tokens, const RestorePlan& plan, std::span<std::byte> output) {
    return impl_->restore(tokens, &plan, output);
}

std::size_t RadixPrefixCache::promote(Tokens tokens) { return impl_->promote(tokens); }

Residency RadixPrefixCache::residency(Tokens tokens) const noexcept {
    const auto hit = impl_->find(tokens, false);
    return hit.counts.miss_tokens ? Residency::Evicted : hit.last->state;
}

CacheStats RadixPrefixCache::stats() const noexcept {
    auto stats = impl_->usage;
    stats.nodes = impl_->ram.size() + impl_->disk.size();
    return stats;
}

bool RadixPrefixCache::check_invariants() const { return impl_->valid(); }

} // namespace prefill
