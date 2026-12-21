// Tensor order for the LocalVQE v1.4-AEC 2.7K weight file. See SOURCE.md.
#pragma once

#include <array>
#include <cstddef>
#include <type_traits>

struct ControllerWeights {
    static constexpr std::size_t count = 2742;

    std::array<float, 6> g_ln_w;
    std::array<float, 6> g_ln_b;
    std::array<float, 240> g_wih;
    std::array<float, 192> g_whh;
    std::array<float, 24> g_bih;
    std::array<float, 24> g_bhh;
    std::array<float, 6> b_ln_w;
    std::array<float, 6> b_ln_b;
    std::array<float, 864> b_wih;
    std::array<float, 768> b_whh;
    std::array<float, 48> b_bih;
    std::array<float, 48> b_bhh;
    std::array<float, 2> p_ln_w;
    std::array<float, 2> p_ln_b;
    std::array<float, 240> p_wih;
    std::array<float, 192> p_whh;
    std::array<float, 24> p_bih;
    std::array<float, 24> p_bhh;
    std::array<float, 16> head_w;
    std::array<float, 1> head_b;
    std::array<float, 8> p_head_w;
    std::array<float, 1> p_head_b;
};

static_assert(std::is_trivially_copyable_v<ControllerWeights>);
static_assert(sizeof(ControllerWeights) == ControllerWeights::count * sizeof(float));
