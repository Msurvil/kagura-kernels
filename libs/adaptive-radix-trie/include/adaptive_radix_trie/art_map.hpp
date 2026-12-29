// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(ART_DISABLE_SIMD) && (defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define ADAPTIVE_RADIX_TRIE_USE_SSE2 1
#endif

namespace art {

// Each path alternates compressed byte strings (nodes) and single bytes
// (edges). A branch may own a terminal leaf in addition to all 256 edges.
template<class V>
class ArtMap {
    static_assert(CHAR_BIT == 8);
    using Byte = std::uint8_t;
    using View = std::string_view;
    enum class Kind : Byte { leaf, n4, n16, n48, n256 };

    struct Node {
        static constexpr Byte inline_limit = 16;
        static constexpr Byte spilled = 255;
        Kind kind;
        Byte length = 0;
        std::uint16_t count = 0; // includes all 256 possible children, excludes terminal

        struct Buffer { char* data; std::size_t size; };
        union Storage {
            char bytes[inline_limit]{};
            Buffer buffer;
            Node* next; // intrusive work list used only during destruction
        } storage{};

        Node(Kind k, View s) : kind(k) { set_prefix(s); }
        Node(const Node&) = delete;
        Node& operator=(const Node&) = delete;
        ~Node() { release_prefix(); }

        View prefix() const noexcept {
            if (length == spilled) return {storage.buffer.data, storage.buffer.size};
            return {storage.bytes, length};
        }

        void release_prefix() noexcept {
            if (length == spilled) delete[] storage.buffer.data;
            length = 0;
        }

        // s may point into the old prefix. Finish every allocation before
        // replacing it, including when a split crosses the inline limit.
        void set_prefix(View s) {
            Storage fresh{};
            Byte n = spilled;
            if (s.size() <= inline_limit) {
                n = static_cast<Byte>(s.size());
                if (n) std::memcpy(fresh.bytes, s.data(), n);
            } else {
                fresh.buffer.data = new char[s.size()];
                fresh.buffer.size = s.size();
                std::memcpy(fresh.buffer.data, s.data(), s.size());
            }
            release_prefix();
            storage = fresh;
            length = n;
        }
    };

    struct Leaf : Node {
        V value;
        template<class U>
        Leaf(View suffix, U&& v) : Node(Kind::leaf, suffix), value(std::forward<U>(v)) {}
    };

    struct DeleteTree {
        void operator()(Node* p) const noexcept { destroy(p); }
    };
    using Link = std::unique_ptr<Node, DeleteTree>;

    struct Branch : Node {
        std::unique_ptr<Leaf> terminal;
        Branch(Kind k, View s) : Node(k, s) {}
    };

    template<unsigned N>
    struct Small : Branch {
        Byte keys[N]{};
        Link children[N];
        explicit Small(View s) : Branch(N == 4 ? Kind::n4 : Kind::n16, s) {}
    };
    using Node4 = Small<4>;
    using Node16 = Small<16>;

    struct Node48 : Branch {
        Byte index[256]{}; // zero means absent, otherwise dense slot + 1
        Link children[48];
        explicit Node48(View s) : Branch(Kind::n48, s) {}
    };

    struct Node256 : Branch {
        Link children[256];
        explicit Node256(View s) : Branch(Kind::n256, s) {}
    };

    Link root_;
    std::size_t size_ = 0;

    static Byte byte(char c) noexcept { return static_cast<Byte>(c); }
    static Branch& branch(Node& n) noexcept {
        assert(n.kind != Kind::leaf);
        return static_cast<Branch&>(n);
    }

    static std::span<Link> slots(Branch& b) noexcept {
        switch (b.kind) {
            case Kind::n4:   return static_cast<Node4&>(b).children;
            case Kind::n16:  return static_cast<Node16&>(b).children;
            case Kind::n48:  return static_cast<Node48&>(b).children;
            case Kind::n256: return static_cast<Node256&>(b).children;
            default: return {};
        }
    }

    // Dismantle even a very deep chain of terminal branches without recursion
    // or allocating memory from a destructor.
    static void destroy(Node* p) noexcept {
        Node* pending = nullptr;
        auto push = [&](Node* n) {
            n->release_prefix();
            n->storage.next = pending;
            pending = n;
        };
        push(p);
        while (pending) {
            Node* n = pending;
            pending = n->storage.next;
            if (n->kind != Kind::leaf) {
                for (auto& c : slots(branch(*n))) {
                    if (c) push(c.release());
                }
            }
            switch (n->kind) {
                case Kind::leaf: delete static_cast<Leaf*>(n); break;
                case Kind::n4:   delete static_cast<Node4*>(n); break;
                case Kind::n16:  delete static_cast<Node16*>(n); break;
                case Kind::n48:  delete static_cast<Node48*>(n); break;
                case Kind::n256: delete static_cast<Node256*>(n); break;
            }
        }
    }

    template<unsigned N>
    static Link* small_child(Small<N>& n, Byte key) noexcept {
#ifdef ADAPTIVE_RADIX_TRIE_USE_SSE2
        if constexpr (N == 16) {
            // One 128-bit compare covers the entire node, also on AVX2 targets.
            const auto keys = _mm_loadu_si128(reinterpret_cast<const __m128i*>(n.keys));
            const auto probe = _mm_set1_epi8(static_cast<char>(key));
            const auto mask = static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(keys, probe)));
            const unsigned hits = mask & ((1u << n.count) - 1u);
            return hits ? &n.children[std::countr_zero(hits)] : nullptr;
        }
#endif
        for (unsigned i = 0; i < n.count; ++i) {
            if (n.keys[i] == key) return &n.children[i];
        }
        return nullptr;
    }

    static Link* child(Branch& b, Byte key) noexcept {
        switch (b.kind) {
            case Kind::n4:  return small_child(static_cast<Node4&>(b), key);
            case Kind::n16: return small_child(static_cast<Node16&>(b), key);
            case Kind::n48: {
                auto& n = static_cast<Node48&>(b);
                const auto pos = n.index[key];
                return pos ? &n.children[pos - 1] : nullptr;
            }
            case Kind::n256: {
                auto& link = static_cast<Node256&>(b).children[key];
                return link ? &link : nullptr;
            }
            default: return nullptr;
        }
    }

    // For sorted nodes the cursor is a slot. For indexed nodes it is a byte.
    struct Edge { Byte key; Link* link; };
    static bool next_edge(Branch& b, unsigned& cursor, Edge& e) noexcept {
        if (b.kind == Kind::n4 || b.kind == Kind::n16) {
            if (cursor >= b.count) return false;
            unsigned i = cursor++;
            if (b.kind == Kind::n4) {
                auto& n = static_cast<Node4&>(b);
                e = {n.keys[i], &n.children[i]};
            } else {
                auto& n = static_cast<Node16&>(b);
                e = {n.keys[i], &n.children[i]};
            }
            return true;
        }
        while (cursor < 256) {
            const auto key = static_cast<Byte>(cursor++);
            if (auto* slot = child(b, key)) {
                e = {key, slot};
                return true;
            }
        }
        return false;
    }

    template<unsigned N>
    static void add(Small<N>& n, Byte key, Link link) noexcept {
        assert(n.count < N);
        unsigned i = n.count;
        while (i && n.keys[i - 1] > key) {
            n.keys[i] = n.keys[i - 1];
            n.children[i] = std::move(n.children[i - 1]);
            --i;
        }
        n.keys[i] = key;
        n.children[i] = std::move(link);
        ++n.count;
    }

    static void add(Node48& n, Byte key, Link link) noexcept {
        assert(n.count < 48 && !n.index[key]);
        n.children[n.count] = std::move(link);
        n.index[key] = static_cast<Byte>(++n.count);
    }

    static void add(Node256& n, Byte key, Link link) noexcept {
        assert(!n.children[key]);
        n.children[key] = std::move(link);
        ++n.count;
    }

    static void add(Branch& b, Byte key, Link link) noexcept {
        switch (b.kind) {
            case Kind::n4:   return add(static_cast<Node4&>(b), key, std::move(link));
            case Kind::n16:  return add(static_cast<Node16&>(b), key, std::move(link));
            case Kind::n48:  return add(static_cast<Node48&>(b), key, std::move(link));
            case Kind::n256: return add(static_cast<Node256&>(b), key, std::move(link));
            default: assert(false);
        }
    }

    // Grow or shrink by one class. During a shrink, leave the erased edge
    // behind in the old node. All moves after allocation are non-throwing.
    template<class Target>
    static void repack(Link& owner, int skip = -1) {
        auto& old = branch(*owner);
        Link replacement(new Target(View{}));
        auto& fresh = static_cast<Target&>(*replacement);
        std::swap(old.storage, fresh.storage);
        std::swap(old.length, fresh.length);
        fresh.terminal = std::move(old.terminal);
        unsigned cursor = 0;
        Edge e;
        while (next_edge(old, cursor, e)) {
            if (e.key != skip) add(fresh, e.key, std::move(*e.link));
        }
        owner = std::move(replacement);
    }

    static void grow_if_full(Link& owner) {
        switch (owner->count) {
            case 4:  repack<Node16>(owner); break;
            case 16: repack<Node48>(owner); break;
            case 48: repack<Node256>(owner); break;
            default: break;
        }
    }

    template<unsigned N>
    static void remove_small(Small<N>& n, Byte key) noexcept {
        unsigned i = 0;
        while (n.keys[i] != key) ++i;
        for (; i + 1 < n.count; ++i) {
            n.keys[i] = n.keys[i + 1];
            n.children[i] = std::move(n.children[i + 1]);
        }
        n.children[i].reset();
    }

    static void collapse(Link& owner, int skip) {
        auto& b = branch(*owner);
        unsigned cursor = 0;
        Edge e;
        while (next_edge(b, cursor, e)) {
            if (e.key == skip) continue;
            std::string joined(b.prefix());
            joined.push_back(static_cast<char>(e.key));
            joined.append((*e.link)->prefix());
            (*e.link)->set_prefix(joined);
            Link survivor = std::move(*e.link);
            owner = std::move(survivor);
            return;
        }
        assert(false);
    }

    static void remove_edge(Link& owner, Byte key) {
        auto& b = branch(*owner);
        if (b.count == 1) {
            // The old terminal becomes a standalone leaf.
            assert(b.terminal);
            b.terminal->set_prefix(b.prefix());
            owner.reset(b.terminal.release());
            return;
        }
        if (b.count == 2 && !b.terminal) return collapse(owner, key);
        switch (b.count) {
            case 5:  return repack<Node4>(owner, key);
            case 17: return repack<Node16>(owner, key);
            case 49: return repack<Node48>(owner, key);
            default: break;
        }
        switch (b.kind) {
            case Kind::n4:  remove_small(static_cast<Node4&>(b), key); break;
            case Kind::n16: remove_small(static_cast<Node16&>(b), key); break;
            case Kind::n48: {
                auto& n = static_cast<Node48&>(b);
                const Byte pos = std::exchange(n.index[key], Byte{0});
                if (pos != b.count) {
                    n.children[pos - 1] = std::move(n.children[b.count - 1]);
                    for (auto& index : n.index) {
                        if (index == b.count) { index = pos; break; }
                    }
                } else {
                    n.children[pos - 1].reset();
                }
                break;
            }
            case Kind::n256: static_cast<Node256&>(b).children[key].reset(); break;
            default: assert(false);
        }
        --b.count;
    }

    template<bool Longest>
    const V* lookup(View key, std::size_t* matched) const noexcept {
        const V* result = nullptr;
        const auto total = key.size();
        Node* node = root_.get();
        while (node) {
            const auto p = node->prefix();
            if (!key.starts_with(p)) break;
            key.remove_prefix(p.size());
            const bool leaf = node->kind == Kind::leaf;
            auto* value = leaf ? static_cast<Leaf*>(node) : branch(*node).terminal.get();
            if (value && (Longest || key.empty())) {
                result = &value->value;
                if (matched) *matched = total - key.size();
            }
            if (leaf || key.empty()) break;
            auto* link = child(branch(*node), byte(key.front()));
            if (!link) break;
            node = link->get();
            key.remove_prefix(1);
        }
        return result;
    }

    static bool valid_branch(Branch& b) noexcept {
        const auto links = slots(b);
        if (b.count > links.size() || b.count < (b.terminal ? 1u : 2u)) return false;
        if (b.terminal && (b.terminal->kind != Kind::leaf || b.terminal->length != 0)) return false;
        if (b.kind == Kind::n256) {
            if (b.count <= 48) return false;
            unsigned live = 0;
            for (auto& link : links) live += bool(link);
            return live == b.count;
        }
        // All other layouts must be dense, with clear unused slots.
        for (unsigned i = 0; i < links.size(); ++i) {
            if (bool(links[i]) != (i < b.count)) return false;
        }
        if (b.kind == Kind::n48) {
            if (b.count <= 16) return false;
            bool seen[49]{};
            unsigned live = 0;
            for (Byte pos : static_cast<Node48&>(b).index) {
                if (!pos) continue;
                if (pos > b.count || seen[pos]) return false;
                seen[pos] = true;
                ++live;
            }
            return live == b.count;
        }
        if (b.kind == Kind::n16 && b.count <= 4) return false;
        const Byte* keys = b.kind == Kind::n4 ? static_cast<Node4&>(b).keys
                                             : static_cast<Node16&>(b).keys;
        for (unsigned i = 0; i < b.count; ++i) {
            if (i && keys[i - 1] >= keys[i]) return false;
            if (child(b, keys[i]) != &links[i]) return false;
        }
        return true;
    }

    template<bool Audit>
    bool inspect(std::size_t& bytes) const {
        std::vector<Node*> todo;
        std::unordered_set<const Node*> visited;
        std::size_t leaves = 0;
        bytes = sizeof(*this);
        if (root_) todo.push_back(root_.get());
        while (!todo.empty()) {
            Node* n = todo.back();
            todo.pop_back();
            if constexpr (Audit) {
                if (!visited.insert(n).second) return false;
                if (n->length == Node::spilled) {
                    if (!n->storage.buffer.data || n->storage.buffer.size <= Node::inline_limit)
                        return false;
                } else if (n->length > Node::inline_limit) return false;
            }
            if (n->length == Node::spilled) bytes += n->storage.buffer.size;
            switch (n->kind) {
                case Kind::leaf:
                    if (n->count) return false;
                    bytes += sizeof(Leaf);
                    ++leaves;
                    continue;
                case Kind::n4:   bytes += sizeof(Node4); break;
                case Kind::n16:  bytes += sizeof(Node16); break;
                case Kind::n48:  bytes += sizeof(Node48); break;
                case Kind::n256: bytes += sizeof(Node256); break;
                default: return false;
            }
            auto& b = branch(*n);
            if constexpr (Audit) {
                if (!valid_branch(b)) return false;
            }
            if (b.terminal) todo.push_back(b.terminal.get());
            for (auto& link : slots(b)) {
                if (link) todo.push_back(link.get());
            }
        }
        return leaves == size_;
    }

public:
    ArtMap() = default;
    ArtMap(const ArtMap&) = delete;
    ArtMap& operator=(const ArtMap&) = delete;
    // A moved-from tree is empty and may immediately be reused.
    ArtMap(ArtMap&& other) noexcept
        : root_(std::move(other.root_)), size_(std::exchange(other.size_, 0)) {}
    ArtMap& operator=(ArtMap&& other) noexcept {
        if (this != &other) {
            root_ = std::move(other.root_);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    // Insert or replace. Returns true only for a newly inserted key.
    template<class U = V>
    bool insert(View key, U&& value) {
        Link* owner = &root_;
        while (*owner) {
            Node& n = **owner;
            const View p = n.prefix();
            // Assume the whole compressed segment matches on the hot path.
            // Only a split needs the position of the first mismatching byte.
            if (!key.starts_with(p)) {
                std::size_t i = 0;
                while (i < key.size() && i < p.size() && key[i] == p[i]) ++i;
                Link fork(new Node4(p.substr(0, i)));
                auto& b = static_cast<Node4&>(*fork);
                if (i == key.size()) {
                    b.terminal = std::make_unique<Leaf>(View{}, std::forward<U>(value));
                } else {
                    const Byte incoming = byte(key[i]);
                    add(b, incoming, Link(new Leaf(key.substr(i + 1), std::forward<U>(value))));
                }
                const auto edge = byte(p[i]);
                n.set_prefix(p.substr(i + 1));
                add(b, edge, std::move(*owner));
                *owner = std::move(fork);
                ++size_;
                return true;
            }

            key.remove_prefix(p.size());
            if (n.kind == Kind::leaf) {
                if (key.empty()) {
                    owner->reset(new Leaf(p, std::forward<U>(value)));
                    return false;
                }
                Link fork(new Node4(p));
                auto& b = static_cast<Node4&>(*fork);
                const Byte incoming = byte(key.front());
                add(b, incoming, Link(new Leaf(key.substr(1), std::forward<U>(value))));
                n.set_prefix({});
                b.terminal.reset(static_cast<Leaf*>(owner->release()));
                *owner = std::move(fork);
                ++size_;
                return true;
            }

            auto& b = branch(n);
            if (key.empty()) {
                const bool added = !b.terminal;
                b.terminal = std::make_unique<Leaf>(View{}, std::forward<U>(value));
                size_ += added;
                return added;
            }
            const Byte edge = byte(key.front());
            key.remove_prefix(1);
            if (auto* next = child(b, edge)) {
                owner = next;
            } else {
                Link leaf(new Leaf(key, std::forward<U>(value)));
                grow_if_full(*owner);
                add(branch(**owner), edge, std::move(leaf));
                ++size_;
                return true;
            }
        }
        owner->reset(new Leaf(key, std::forward<U>(value)));
        ++size_;
        return true;
    }

    [[nodiscard]] const V* find(View key) const noexcept { return lookup<false>(key, nullptr); }
    [[nodiscard]] V* find(View key) noexcept {
        return const_cast<V*>(std::as_const(*this).find(key));
    }

    // On a miss, both the returned pointer and the optional matched length are zero.
    [[nodiscard]] const V* longest_prefix_match(View key, std::size_t* matched = nullptr) const noexcept {
        if (matched) *matched = 0;
        return lookup<true>(key, matched);
    }
    [[nodiscard]] V* longest_prefix_match(View key, std::size_t* matched = nullptr) noexcept {
        return const_cast<V*>(std::as_const(*this).longest_prefix_match(key, matched));
    }

    bool erase(View key) {
        Link* owner = &root_;
        Link* parent = nullptr;
        Byte edge = 0;
        while (*owner) {
            Node& n = **owner;
            const auto p = n.prefix();
            if (!key.starts_with(p)) return false;
            key.remove_prefix(p.size());
            if (n.kind == Kind::leaf) {
                if (!key.empty()) return false;
                if (parent) remove_edge(*parent, edge);
                else root_.reset();
            } else {
                auto& b = branch(n);
                if (!key.empty()) {
                    edge = byte(key.front());
                    auto* next = child(b, edge);
                    if (!next) return false;
                    key.remove_prefix(1);
                    parent = owner;
                    owner = next;
                    continue;
                }
                if (!b.terminal) return false;
                if (b.count == 1) collapse(*owner, -1);
                else b.terminal.reset();
            }
            --size_;
            return true;
        }
        return false;
    }

    // fn receives a transient full key and a const value, in unsigned byte order.
    template<class Fn>
    void for_each_with_prefix(View prefix, Fn&& fn) const {
        Node* node = root_.get();
        View rest = prefix;
        while (node) {
            const auto p = node->prefix();
            if (p.starts_with(rest)) break; // prefix ends at or inside this node
            if (!rest.starts_with(p) || node->kind == Kind::leaf) return;
            rest.remove_prefix(p.size());
            auto* next = child(branch(*node), byte(rest.front()));
            if (!next) return;
            node = next->get();
            rest.remove_prefix(1);
        }
        if (!node) return;
        std::string key(prefix.substr(0, prefix.size() - rest.size()));
        struct Frame { Branch* b; unsigned cursor; std::size_t length; };
        std::vector<Frame> path;
        for (;;) {
            key.append(node->prefix());
            if (node->kind == Kind::leaf) {
                std::invoke(fn, View(key), std::as_const(static_cast<Leaf*>(node)->value));
            } else {
                auto& b = branch(*node);
                if (b.terminal) std::invoke(fn, View(key), std::as_const(b.terminal->value));
                path.push_back({&b, 0, key.size()});
            }
            for (;;) {
                if (path.empty()) return;
                auto& frame = path.back();
                Edge e;
                if (next_edge(*frame.b, frame.cursor, e)) {
                    key.resize(frame.length);
                    key.push_back(static_cast<char>(e.key));
                    node = e.link->get();
                    break;
                }
                path.pop_back();
            }
        }
    }

    // Persistent storage requested by the tree, excluding allocator metadata
    // and any allocations managed separately by V.
    [[nodiscard]] std::size_t memory_bytes() const {
        std::size_t bytes;
        inspect<false>(bytes);
        return bytes;
    }

    [[nodiscard]] bool verify_invariants() const {
        std::size_t bytes;
        return inspect<true>(bytes);
    }
};

} // namespace art

#ifdef ADAPTIVE_RADIX_TRIE_USE_SSE2
#undef ADAPTIVE_RADIX_TRIE_USE_SSE2
#endif
