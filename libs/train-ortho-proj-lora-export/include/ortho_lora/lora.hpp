#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ortho_lora {

struct Shape {
    std::size_t in;
    std::size_t out;
    std::size_t rank;
    bool operator==(const Shape&) const = default;
};

enum class Precision : std::uint32_t { fp32 = 0, fp16 = 1, bf16 = 30 };

// All matrices are row-major. The name is the complete base tensor name.
struct Layer {
    std::string name;
    Shape shape;
    std::vector<float> a; // [rank, in]
    std::vector<float> b; // [out, rank]
    Precision a_type = Precision::fp32;
    Precision b_type = Precision::fp32;
};

struct Adapter {
    std::string architecture;
    float alpha;
    std::vector<Layer> layers;
};

// W[out, in], U[in, rank]. Output spans must be disjoint from both inputs
// and each other. Orthonormality of U is a caller precondition for projection.
void factorize_into(Shape shape, std::span<const float> w, std::span<const float> u,
                    float scale, std::span<float> a, std::span<float> b);

Layer factorize(std::string name, Shape shape, std::span<const float> w,
                std::span<const float> u, float scale);

// y = W x + (alpha / rank) B (A x). Work has rank entries.
void matvec(const Layer& layer, float alpha, std::span<const float> w,
            std::span<const float> x, std::span<float> y, std::span<double> work);

// The layer and both disjoint buffers must remain alive and unchanged by the
// caller. The constructor saves W into backup. apply adds to the active alpha.
class WeightEdit {
public:
    WeightEdit(const Layer& layer, std::span<float> weights, std::span<float> backup);
    WeightEdit(Layer&&, std::span<float>, std::span<float>) = delete;
    WeightEdit(const WeightEdit&) = delete;
    WeightEdit& operator=(const WeightEdit&) = delete;

    void apply(float signed_alpha);
    double alpha() const noexcept { return alpha_; }

private:
    void render(double alpha);
    const Layer& layer_;
    std::span<float> weights_;
    std::span<const float> backup_;
    double alpha_ = 0;
};

// Combine effective updates, including each input's alpha / layer rank.
Adapter merge(const Adapter& left, const Adapter& right);
Adapter diff(const Adapter& left, const Adapter& right);

} // namespace ortho_lora
