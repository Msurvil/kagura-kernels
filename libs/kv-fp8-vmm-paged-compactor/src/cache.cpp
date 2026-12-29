// SPDX-License-Identifier: MIT
#include "kv_vmm/cache.hpp"

#include <algorithm>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace kv_vmm {
namespace {

std::size_t pages_for(std::size_t length) { return (length + page_size - 1) / page_size; }

struct Node;
struct Slot {
    std::vector<Token> tokens;
    std::vector<Page> pages;
    Node* tip = nullptr;
    Slot* prev = nullptr;
    Slot* next = nullptr;
};

using Slots = std::unordered_map<SlotId, Slot>;

// A compressed edge borrows tokens [parent.depth, depth) from a live
// descendant. Terminals are intrusive, so detaching a slot never allocates.
struct Node {
    std::size_t depth = 0;
    Node* parent = nullptr;
    Slot* sample = nullptr;
    Slot* terminals = nullptr;
    std::map<Token, Node*> children;
    std::list<Node>::iterator position;
};

struct Match {
    Node* edge;
    std::size_t length;
};

class Radix {
    Node root_;
    std::list<Node> nodes_; // Stable links and non-recursive destruction.

    Node* insert(Node* parent, std::size_t depth, Slot& sample, Node* child) {
        auto& node = nodes_.emplace_front();
        node.position = nodes_.begin();
        node.parent = parent;
        node.depth = depth;
        node.sample = &sample;
        try {
            if (child) node.children.emplace(sample.tokens[depth], child);
            parent->children.insert_or_assign(sample.tokens[parent->depth], &node);
        } catch (...) {
            nodes_.pop_front();
            throw;
        }
        if (child) child->parent = &node;
        return &node;
    }

    Node* split(Match m) {
        if (m.edge->depth == m.length) return m.edge;
        return insert(m.edge->parent, m.length, *m.edge->sample, m.edge);
    }

    static void attach(Node* node, Slot& slot) {
        slot.tip = node;
        slot.next = node->terminals;
        if (slot.next) slot.next->prev = &slot;
        node->terminals = &slot;
        node->sample = &slot;
    }

    static void detach(Slot& slot) {
        if (slot.prev) slot.prev->next = slot.next;
        else slot.tip->terminals = slot.next;
        if (slot.next) slot.next->prev = slot.prev;
        slot.prev = slot.next = nullptr;
        slot.tip = nullptr;
    }

    // Merge a non-terminal unary node with its child without copying a label.
    Node* compress(Node* node) {
        if (!node->parent || node->terminals || node->children.size() != 1) return node;
        auto* parent = node->parent;
        auto* child = node->children.begin()->second;
        child->parent = parent;
        parent->children.at(child->sample->tokens[parent->depth]) = child;
        nodes_.erase(node->position);
        return parent;
    }

public:
    Match match(std::span<const Token> tokens) {
        auto* node = &root_;
        std::size_t length = 0;
        while (length < tokens.size()) {
            auto it = node->children.find(tokens[length]);
            if (it == node->children.end()) break;
            node = it->second;
            const auto limit = std::min(tokens.size(), node->depth);
            while (length < limit && node->sample->tokens[length] == tokens[length]) ++length;
            if (length != node->depth) break;
        }
        return {node, length};
    }

    void link(Slot& slot, Match m) { attach(split(m), slot); }

    // The new token is already in slot.tokens. Allocate before detaching so
    // that a failed split leaves the previous terminal intact.
    void extend(Slot& slot) {
        auto* old = slot.tip;
        if (old->parent && old->children.empty() && !slot.prev && !slot.next) {
            ++old->depth;
            return;
        }
        auto it = old->children.find(slot.tokens.back());
        auto* dest = it == old->children.end()
            ? insert(old, slot.tokens.size(), slot, nullptr)
            : split({it->second, slot.tokens.size()});
        detach(slot);
        attach(dest, slot);
        compress(old);
    }

    void erase(Slot& slot) {
        auto* node = slot.tip;
        detach(slot);
        if (node->parent && !node->terminals && node->children.empty()) {
            auto* parent = node->parent;
            parent->children.erase(slot.tokens[parent->depth]);
            nodes_.erase(node->position);
            node = parent;
        }
        node = compress(node);
        // Ancestors can borrow different representatives. Refresh all of them
        // before the slot and its token vector are destroyed.
        for (; node; node = node->parent) {
            node->sample = node->terminals;
            if (!node->sample && !node->children.empty()) {
                node->sample = node->children.begin()->second->sample;
            }
        }
    }

    bool verify(const Slots& slots) {
        std::unordered_set<const Slot*> active;
        for (const auto& [id, slot] : slots) active.insert(&slot);
        std::vector<Node*> queue{&root_};
        std::size_t terminals = 0;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            auto* node = queue[i];
            if (node != &root_ && (!active.contains(node->sample)
                || (!node->terminals && node->children.size() < 2))) return false;
            Slot* prev = nullptr;
            for (auto* s = node->terminals; s; s = s->next) {
                if (++terminals > slots.size() || !active.contains(s) || s->prev != prev
                    || s->tip != node || s->tokens.size() != node->depth) return false;
                prev = s;
            }
            for (const auto& [token, child] : node->children) {
                if (child->parent != node || child->depth <= node->depth
                    || !active.contains(child->sample) || child->sample->tokens.size() < child->depth
                    || child->sample->tokens[node->depth] != token) return false;
                queue.push_back(child);
            }
        }
        if (terminals != slots.size() || queue.size() != nodes_.size() + 1) return false;
        for (const auto& [id, slot] : slots) {
            auto m = match(slot.tokens);
            if (m.edge != slot.tip || m.length != slot.tokens.size()) return false;
        }
        return true;
    }
};

} // namespace

struct Cache::Impl {
    mutable std::mutex mutex;
    PagePool pool;
    Slots slots;
    Radix radix;
    const std::size_t token_bytes;

    explicit Impl(Config c) : pool(c), token_bytes(pool.page_bytes() / page_size) {}

    void add(SlotId id, Match m, const Slot* source) {
        auto [it, added] = slots.try_emplace(id);
        if (!added) throw std::invalid_argument("slot already exists");
        auto& slot = it->second;
        std::size_t retained = 0;
        try {
            if (m.length) {
                slot.tokens.assign(source->tokens.begin(), source->tokens.begin() + m.length);
                slot.pages.assign(source->pages.begin(), source->pages.begin() + pages_for(m.length));
                for (auto p : slot.pages) {
                    pool.retain(p);
                    ++retained;
                }
            }
            radix.link(slot, m);
        } catch (...) {
            while (retained) pool.release(slot.pages[--retained]);
            slots.erase(it);
            throw;
        }
    }

    void append(Slot& slot, Token token, std::span<const Byte> kv) {
        if (kv.size() != token_bytes) throw std::invalid_argument("invalid FP8 token width");
        if (slot.tokens.size() >= max_context) throw std::length_error("context full");
        const auto within = slot.tokens.size() % page_size;
        const bool cow = within && pool.refcount(slot.pages.back()) > 1;
        const auto old_count = slot.pages.size();
        slot.tokens.push_back(token);
        Page dst{};
        bool acquired = false;
        try {
            if (!within) {
                slot.pages.emplace_back();
                dst = pool.allocate();
                acquired = true;
            } else if (cow) {
                dst = pool.clone(slot.pages.back());
                acquired = true;
            } else {
                dst = slot.pages.back();
            }
            pool.write(dst, within * token_bytes, kv);
            radix.extend(slot);
        } catch (...) {
            if (acquired) pool.release(dst);
            slot.pages.resize(old_count);
            slot.tokens.pop_back();
            throw;
        }
        if (cow) pool.release(slot.pages.back());
        slot.pages.back() = dst;
    }
};

Cache::Cache(Config config) : impl_(std::make_unique<Impl>(config)) {}
Cache::~Cache() = default;

void Cache::create(SlotId slot) { share_prefix(slot, {}); }

std::size_t Cache::share_prefix(SlotId slot, std::span<const Token> tokens) {
    if (tokens.size() > max_context) throw std::length_error("context too long");
    std::lock_guard lock(impl_->mutex);
    const auto m = impl_->radix.match(tokens);
    impl_->add(slot, m, m.edge->sample);
    return m.length;
}

void Cache::fork(SlotId source, SlotId destination) {
    std::lock_guard lock(impl_->mutex);
    const auto& slot = impl_->slots.at(source);
    impl_->add(destination, {slot.tip, slot.tokens.size()}, &slot);
}

void Cache::append(SlotId slot, Token token, std::span<const Byte> kv) {
    std::lock_guard lock(impl_->mutex);
    impl_->append(impl_->slots.at(slot), token, kv);
}

void Cache::unshare(SlotId slot, std::size_t page_index) {
    std::lock_guard lock(impl_->mutex);
    auto& p = impl_->slots.at(slot).pages.at(page_index);
    if (impl_->pool.refcount(p) > 1) {
        const auto fresh = impl_->pool.clone(p);
        impl_->pool.release(p);
        p = fresh;
    }
}

void Cache::evict(SlotId slot) {
    std::lock_guard lock(impl_->mutex);
    auto& s = impl_->slots.at(slot);
    impl_->radix.erase(s);
    for (auto p : s.pages) impl_->pool.release(p);
    impl_->slots.erase(slot);
}

std::size_t Cache::size(SlotId slot) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->slots.at(slot).tokens.size();
}

Page Cache::page(SlotId slot, std::size_t page_index) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->slots.at(slot).pages.at(page_index);
}

std::size_t Cache::refcount(Page page) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->pool.refcount(page);
}

std::vector<Byte> Cache::read(SlotId slot, std::size_t token_index) const {
    std::lock_guard lock(impl_->mutex);
    const auto& s = impl_->slots.at(slot);
    if (token_index >= s.tokens.size()) throw std::out_of_range("token index");
    std::vector<Byte> data(impl_->token_bytes);
    impl_->pool.read(s.pages[token_index / page_size], (token_index % page_size) * data.size(), data);
    return data;
}

Compaction Cache::compact(Layout layout) {
    std::lock_guard lock(impl_->mutex);
    return impl_->pool.compact(layout);
}

Stats Cache::stats() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->pool.stats();
}

bool Cache::verify_invariants() const {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->pool.verify_invariants() || !impl_->radix.verify(impl_->slots)) return false;
    std::unordered_map<std::size_t, std::size_t> counts;
    std::size_t total = 0;
    for (const auto& [id, slot] : impl_->slots) {
        if (slot.tokens.size() > max_context || pages_for(slot.tokens.size()) != slot.pages.size()) {
            return false;
        }
        for (auto p : slot.pages) {
            ++counts[p.id];
            ++total;
        }
    }
    auto stats = impl_->pool.stats();
    if (total != stats.references || counts.size() != stats.live_pages) return false;
    try {
        for (const auto& [id, slot] : impl_->slots) {
            for (auto p : slot.pages) {
                if (impl_->pool.refcount(p) != counts.at(p.id)) return false;
            }
        }
    } catch (const std::out_of_range&) {
        return false;
    }
    return true;
}

} // namespace kv_vmm
